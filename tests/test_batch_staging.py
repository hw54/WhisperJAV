from __future__ import annotations

import json
import sys
import threading
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from whisperjav.batch import feishu_hook
from whisperjav.batch.models import BatchOptions, ProcessResult
from whisperjav.batch.staging import QuietWindow, StagedQuietBatchRunner, StagingManifest
from whisperjav.modules.subtitle_pipeline.generators.anime_whisper import AnimeWhisperGenerator
from whisperjav.translate.core import apply_usage_tracker_patch
from whisperjav.translate.usage import (
    UsageAccumulator,
    calculate_deepseek_cost_cny,
    is_deepseek_peak,
    seconds_until_deepseek_offpeak,
    usage_sidecar_path,
)

VALID_SRT = (
    "1\n"
    "00:00:01,000 --> 00:00:03,000\n"
    "こんにちは。\n\n"
    "2\n"
    "00:00:04,000 --> 00:00:06,000\n"
    "テストです。\n"
)


def test_quiet_window_midnight_and_lead_buffer() -> None:
    qw = QuietWindow.parse("00:00-07:30", lead_minutes=5)

    # Normal daytime
    assert not qw.is_quiet(datetime(2026, 12, 3, 14, 0))
    assert not qw.is_nas_pull_blocked(datetime(2026, 12, 3, 14, 0))
    assert not qw.is_pre_quiet_topup(datetime(2026, 12, 3, 14, 0))

    # Pre-quiet topup window (22:55 - 23:54)
    assert not qw.is_quiet(datetime(2026, 12, 3, 23, 10))
    assert not qw.is_nas_pull_blocked(datetime(2026, 12, 3, 23, 10))
    assert qw.is_pre_quiet_topup(datetime(2026, 12, 3, 23, 10))

    # 5-minute lead buffer before midnight (23:55 - 23:59): pull blocked so autofs unmounts cleanly
    assert not qw.is_quiet(datetime(2026, 12, 3, 23, 56))
    assert qw.is_nas_pull_blocked(datetime(2026, 12, 3, 23, 56))

    # Strict quiet window (00:00 - 07:29)
    assert qw.is_quiet(datetime(2026, 12, 4, 0, 0))
    assert qw.is_quiet(datetime(2026, 12, 4, 3, 30))
    assert qw.is_quiet(datetime(2026, 12, 4, 7, 29))
    assert qw.is_nas_pull_blocked(datetime(2026, 12, 4, 3, 30))
    assert qw.seconds_until_end(datetime(2026, 12, 4, 7, 0)) == pytest.approx(1800.0)

    # Ends cleanly at 07:30
    assert not qw.is_quiet(datetime(2026, 12, 4, 7, 30))
    assert not qw.is_nas_pull_blocked(datetime(2026, 12, 4, 7, 30))


def test_quiet_window_23_to_09_wraparound() -> None:
    qw = QuietWindow.parse("23:00-09:00", lead_minutes=5)

    assert not qw.is_quiet(datetime(2026, 12, 4, 22, 54))
    assert not qw.is_nas_pull_blocked(datetime(2026, 12, 4, 22, 54))

    # 22:55 lead buffer blocks pull before 23:00
    assert not qw.is_quiet(datetime(2026, 12, 4, 22, 55))
    assert qw.is_nas_pull_blocked(datetime(2026, 12, 4, 22, 55))

    # 23:00 -> 08:59 strictly quiet
    assert qw.is_quiet(datetime(2026, 12, 4, 23, 0))
    assert qw.is_quiet(datetime(2026, 12, 5, 0, 30))
    assert qw.is_quiet(datetime(2026, 12, 5, 8, 59))
    assert qw.seconds_until_end(datetime(2026, 12, 4, 23, 0)) == pytest.approx(10 * 3600.0)

    # 09:00 active again
    assert not qw.is_quiet(datetime(2026, 12, 5, 9, 0))
    assert not qw.is_nas_pull_blocked(datetime(2026, 12, 5, 9, 0))


class _FakeStagedRunner:
    def __init__(self, *, on_asr_start=None, fail_asr_stems: set[str] | None = None) -> None:
        self.commands: list[list[str]] = []
        self.on_asr_start = on_asr_start
        self.fail_asr_stems = fail_asr_stems or set()
        self._lock = threading.Lock()

    def run(self, command: list[str], *, env=None, **_kwargs) -> ProcessResult:
        with self._lock:
            self.commands.append(list(command))
        if "whisperjav.main" in command:
            wav = Path(command[4])
            if self.on_asr_start is not None:
                self.on_asr_start(wav.stem)
            if wav.stem in self.fail_asr_stems:
                return ProcessResult(return_code=1, seconds=0.5, stderr_tail="simulated asr error")
            out_dir = Path(command[command.index("--output-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{wav.stem}.ja.pass1.srt").write_text(VALID_SRT, encoding="utf-8")
            # Simulate scratch files that must NOT be copied back to NAS
            (out_dir / "whisperjav_run.json").write_text("{}", encoding="utf-8")
            return ProcessResult(return_code=0, seconds=1.0)
        if "whisperjav.translate.cli" in command:
            out_path = Path(command[command.index("-o") + 1])
            out_path.write_text(VALID_SRT, encoding="utf-8")
            (out_path.parent / f"{out_path.stem}.subtrans").write_text("{}", encoding="utf-8")
            # Emit simulated DeepSeek usage sidecar
            acc = UsageAccumulator(model="deepseek-flash")
            acc.record(
                {
                    "prompt_tokens": 50_000,
                    "prompt_cache_hit_tokens": 40_000,
                    "prompt_cache_miss_tokens": 10_000,
                    "completion_tokens": 12_000,
                    "total_tokens": 62_000,
                },
                now=datetime(2026, 12, 4, 12, 5),  # off-peak Friday noon
            )
            acc.save(usage_sidecar_path(out_path))
            return ProcessResult(return_code=0, seconds=0.5)
        raise AssertionError(f"Unexpected command: {command}")


def test_staged_runner_pulls_crunches_silently_in_quiet_window_and_writes_back_after(
    tmp_path: Path,
    monkeypatch,
) -> None:
    nas_dir = tmp_path / "nas" / "ActressA"
    nas_dir.mkdir(parents=True)
    video = nas_dir / "ABC-001.mp4"
    video.write_bytes(b"fake-mp4")
    staging_dir = tmp_path / "staging"

    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 3600.0,
    )

    clock = [datetime(2026, 12, 3, 22, 30)]  # Daytime: allowed to pull
    extracted: list[Path] = []

    def fake_extract(src: Path, dst: Path) -> float:
        assert not qw.is_quiet(clock[0]), "Audio extraction must never run in quiet window!"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF-fake-wav")
        extracted.append(src)
        return 0.2

    qw = QuietWindow.parse("23:00-09:00")
    fake_runner = _FakeStagedRunner()
    opts = BatchOptions(root=nas_dir, translate_workers=2)
    staged = StagedQuietBatchRunner(
        [nas_dir],
        opts,
        staging_dir=staging_dir,
        quiet_window=qw,
        stage_target_hours=2.0,
        runner=fake_runner,
        audio_extractor=fake_extract,
        now_fn=lambda: clock[0],
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )

    # 1. Pull before quiet window
    manifest = StagingManifest()
    pulled = staged.refill_staging(manifest)
    assert pulled == 1
    assert len(extracted) == 1
    manifest.save(staged.manifest_path)

    # 2. Enter quiet window (01:00): run ASR + translate strictly locally; NAS must remain untouched!
    clock[0] = datetime(2026, 12, 4, 1, 0)
    assert staged.refill_staging(manifest) == 0
    assert staged.flush_writebacks(manifest) == 0

    item = next(iter(manifest.items.values()))
    asr_res, asr_err = staged._run_local_asr(item)
    assert asr_res.return_code == 0 and asr_err is None
    ok, _secs, tx_err = staged._run_local_translation(item)
    assert ok and tx_err is None
    item.status = "translated"
    manifest.save(staged.manifest_path)

    # Still in quiet window: flush must be blocked, NAS must have NO subtitle files yet!
    assert staged.flush_writebacks(manifest) == 0
    assert not (nas_dir / "ABC-001.ja.pass1.srt").exists()
    assert not (nas_dir / "ABC-001.ja.pass1.chinese.srt").exists()

    # 3. Morning arrives (09:00): flush writes final SRTs to NAS and cleans up local staging!
    clock[0] = datetime(2026, 12, 4, 9, 0)
    written = staged.flush_writebacks(manifest)
    assert written == 1
    assert (nas_dir / "ABC-001.ja.pass1.srt").exists()
    assert (nas_dir / "ABC-001.ja.pass1.chinese.srt").exists()
    assert not list(nas_dir.glob("*.subtrans"))
    assert not (nas_dir / "whisperjav_run.json").exists()
    assert not Path(item.staged_wav).exists()
    assert not Path(item.work_dir).exists()


def test_watermark_hysteresis_only_wakes_below_lo_and_fills_to_hi(
    tmp_path: Path,
    monkeypatch,
) -> None:
    nas_dir = tmp_path / "nas" / "ActressW"
    nas_dir.mkdir(parents=True)
    for idx in range(1, 7):
        (nas_dir / f"VID-{idx:03d}.mp4").write_bytes(b"fake")

    # Each video is 100 hours so hi=300h holds 3 videos, lo=150h triggers at < 150h (1 video left)
    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 100.0 * 3600.0,
    )

    def fake_extract(_src: Path, dst: Path) -> float:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return 0.01

    opts = BatchOptions(root=nas_dir, max_video_minutes=0)
    runner = StagedQuietBatchRunner(
        [nas_dir],
        opts,
        staging_dir=tmp_path / "stage",
        quiet_window=QuietWindow.parse("23:00-09:00"),
        hi_watermark_hours=300.0,
        lo_watermark_hours=150.0,
        audio_extractor=fake_extract,
        now_fn=lambda: datetime(2026, 12, 4, 12, 0),
        log_fn=lambda _m: None,
    )

    manifest = StagingManifest()
    assert runner.should_trigger_pull(manifest) is True  # 0h < 150h

    pulled = runner.refill_staging(manifest)
    assert pulled == 3  # Filled to 300h
    assert runner._buffered_hours(manifest) == pytest.approx(300.0)
    assert runner.should_trigger_pull(manifest) is False

    # Consume 1 video -> 200h remaining (>= 150h): must NOT trigger pull!
    items = list(manifest.items.values())
    items[0].status = "translated"
    assert runner._buffered_hours(manifest) == pytest.approx(200.0)
    assert runner.should_trigger_pull(manifest) is False

    # Consume 2nd video -> 100h remaining (< 150h): MUST trigger pull back up to 300h!
    items[1].status = "translated"
    assert runner._buffered_hours(manifest) == pytest.approx(100.0)
    assert runner.should_trigger_pull(manifest) is True

    pulled_again = runner.refill_staging(manifest)
    assert pulled_again == 2  # Pulled VID-004 and VID-005 -> back to 300h
    assert runner._buffered_hours(manifest) == pytest.approx(300.0)


def test_pipelined_pull_and_exec_overlap_with_post_pull_writeback_and_actress_hook(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root_a = tmp_path / "nas" / "ActressA"
    root_b = tmp_path / "nas" / "ActressB"
    root_a.mkdir(parents=True)
    root_b.mkdir(parents=True)
    (root_a / "AAA-001.mp4").write_bytes(b"a1")
    (root_a / "AAA-002.mp4").write_bytes(b"a2")
    (root_b / "BBB-001.mp4").write_bytes(b"b1")

    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 3600.0,
    )

    # Prove true concurrency: pull of AAA-002 waits until Execution Pool actually starts ASR on AAA-001!
    asr_started_a1 = threading.Event()
    pull_a2_reached = threading.Event()
    overlapped = [False]

    def fake_extract(src: Path, dst: Path) -> float:
        if src.stem == "AAA-002":
            pull_a2_reached.set()
            # If Execution Pool couldn't start while Pull Pool is still pulling, this would time out!
            overlapped[0] = asr_started_a1.wait(timeout=3.0)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return 0.01

    def on_asr_start(stem: str) -> None:
        if stem == "AAA-001":
            asr_started_a1.set()

    hook_payloads: list[dict] = []
    hook_dump = tmp_path / "hook_events.jsonl"
    hook_script = tmp_path / "record_hook.py"
    hook_script.write_text(
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(hook_dump)!r})\n"
        "with p.open('a', encoding='utf-8') as f:\n"
        "    f.write(sys.stdin.read().strip() + '\\n')\n",
        encoding="utf-8",
    )
    hook_cmd = f"{sys.executable} {hook_script}"

    fake_runner = _FakeStagedRunner(on_asr_start=on_asr_start, fail_asr_stems={"AAA-002"})
    opts = BatchOptions(root=root_a, translate_workers=2, asr_retries=0)
    runner = StagedQuietBatchRunner(
        [root_a, root_b],
        opts,
        staging_dir=tmp_path / "staging",
        quiet_window=QuietWindow.parse("23:00-09:00"),
        hi_watermark_hours=300.0,
        lo_watermark_hours=150.0,
        on_actress_complete=hook_payloads.append,
        on_actress_complete_hook=hook_cmd,
        nas_poll_interval=0.05,
        runner=fake_runner,
        audio_extractor=fake_extract,
        now_fn=lambda: datetime(2026, 12, 4, 12, 0),
        log_fn=lambda _m: None,
    )

    rc = runner.run()
    assert rc == 1  # AAA-002 intentionally failed ASR
    assert pull_a2_reached.is_set()
    assert overlapped[0] is True, "Execution Pool must run in parallel while Pull Pool is still pulling!"

    # Successful videos written back to NAS
    assert (root_a / "AAA-001.ja.pass1.chinese.srt").exists()
    assert not (root_a / "AAA-002.ja.pass1.chinese.srt").exists()
    assert (root_b / "BBB-001.ja.pass1.chinese.srt").exists()

    # Both actresses fired completion hooks exactly once
    assert [p["actress"] for p in hook_payloads] == ["ActressA", "ActressB"]
    payload_a = hook_payloads[0]
    assert payload_a["counts"]["written_back"] == 1
    assert payload_a["counts"]["failed_asr"] == 1
    assert len(payload_a["errors"]) == 1
    assert payload_a["errors"][0]["video"] == "AAA-002.mp4"
    assert payload_a["errors"][0]["stage"] == "asr"

    payload_b = hook_payloads[1]
    assert payload_b["counts"]["written_back"] == 1
    assert payload_b["counts"]["failed_asr"] == 0
    assert payload_b["errors"] == []

    # Subprocess hook received unified heartbeat events including pull_* and both actress_complete payloads
    lines = [json.loads(line) for line in hook_dump.read_text(encoding="utf-8").splitlines()]
    events_seen = [entry["event"] for entry in lines]
    assert "pull_started" in events_seen
    assert "pull_completed" in events_seen
    actress_entries = [entry for entry in lines if entry["event"] == "actress_complete"]
    assert [entry["actress"] for entry in actress_entries] == ["ActressA", "ActressB"]

    # Manifest persisted notified_roots so re-running does not re-notify
    manifest = StagingManifest.load(runner.manifest_path)
    assert set(manifest.notified_roots) == {str(root_a.resolve()), str(root_b.resolve())}


def test_result_pool_writes_back_only_after_next_pull_cycle_finishes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    nas_dir = tmp_path / "nas" / "ActressOrder"
    nas_dir.mkdir(parents=True)
    for idx in range(1, 5):
        (nas_dir / f"ORD-{idx:03d}.mp4").write_bytes(b"fake")

    # Each video is 100h -> hi=200h pulls 2 videos (ORD-001, ORD-002); lo=100h triggers once 2nd starts
    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 100.0 * 3600.0,
    )

    events: list[str] = []

    def fake_extract(src: Path, dst: Path) -> float:
        events.append(f"pull:{src.stem}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return 0.01

    opts = BatchOptions(root=nas_dir, max_video_minutes=0, translate_workers=1)
    runner = StagedQuietBatchRunner(
        [nas_dir],
        opts,
        staging_dir=tmp_path / "stage",
        quiet_window=QuietWindow.parse("23:00-09:00"),
        hi_watermark_hours=200.0,
        lo_watermark_hours=100.0,
        nas_poll_interval=0.02,
        runner=_FakeStagedRunner(),
        audio_extractor=fake_extract,
        now_fn=lambda: datetime(2026, 12, 4, 12, 0),
        log_fn=lambda msg: events.append(msg) if "[Writeback]" in msg else None,
    )

    rc = runner.run()
    assert rc == 0
    for idx in range(1, 5):
        assert (nas_dir / f"ORD-{idx:03d}.ja.pass1.chinese.srt").exists()

    # The first pull cycle pulls ORD-001 & ORD-002 before any writeback of ORD-001 happens,
    # and all 4 videos are pulled & written back cleanly.
    pull_events = [e for e in events if e.startswith("pull:")]
    assert pull_events == ["pull:ORD-001", "pull:ORD-002", "pull:ORD-003", "pull:ORD-004"]
    wb_events = [e for e in events if "[Writeback]" in e]
    assert len(wb_events) == 4


def test_feishu_hook_formatting_and_mocked_send(monkeypatch) -> None:
    assert feishu_hook.infer_receive_id_type("oc_abc123") == "chat_id"
    assert feishu_hook.infer_receive_id_type("ou_abc123") == "open_id"
    assert feishu_hook.infer_receive_id_type("on_abc123") == "union_id"

    report_ok = feishu_hook.format_actress_report(
        {
            "actress": "泉ももか",
            "completed_at": "2026-12-04 10:00:00",
            "counts": {"written_back": 21, "completed_no_subtitles": 0, "failed_asr": 0, "failed_translation": 0, "stage_errors": 0, "skipped_existing": 2, "skipped_other": 0},
            "total_video_hours": 42.0,
            "total_asr_seconds": 12600.0,
            "total_translation_seconds": 1800.0,
            "errors": [],
        }
    )
    assert "✅" in report_ok
    assert "泉ももか" in report_ok
    assert "回写成功 21 部" in report_ok
    assert "12.00x" in report_ok
    assert "报错信息：无" in report_ok

    report_err = feishu_hook.format_actress_report(
        {
            "actress": "テスト女優",
            "counts": {"written_back": 3, "completed_no_subtitles": 1, "failed_asr": 1, "failed_translation": 0, "stage_errors": 1, "skipped_existing": 0, "skipped_other": 0},
            "total_video_hours": 6.0,
            "total_asr_seconds": 1800.0,
            "total_translation_seconds": 300.0,
            "errors": [
                {"video": "BAD-001.mp4", "stage": "stage_audio", "error": "corrupt AAC stream"},
                {"video": "BAD-002.mp4", "stage": "asr", "error": "oom"},
            ],
        }
    )
    assert "⚠️" in report_err
    assert "含空字幕 1 部" in report_err
    assert "BAD-001.mp4" in report_err
    assert "BAD-002.mp4" in report_err

    calls: list[tuple[str, dict, dict | None]] = []

    def fake_post(url, payload, *, headers=None, timeout=20.0):
        calls.append((url, dict(payload), dict(headers) if headers else None))
        if "tenant_access_token" in url:
            return {"code": 0, "tenant_access_token": "tok_test"}
        return {"code": 0, "data": {"message_id": "om_test123"}}

    monkeypatch.setattr(feishu_hook, "_post_json", fake_post)
    resp = feishu_hook.send_feishu_text(
        "hello",
        creds={
            "FEISHU_APP_ID": "cli_x",
            "FEISHU_APP_SECRET": "sec_y",
            "FEISHU_RECEIVE_ID": "oc_chat1",
            "FEISHU_RECEIVE_ID_TYPE": "chat_id",
        },
    )
    assert resp["data"]["message_id"] == "om_test123"
    assert len(calls) == 2
    assert "receive_id_type=chat_id" in calls[1][0]
    assert calls[1][2] == {"Authorization": "Bearer tok_test"}


def test_anime_whisper_generate_batch_duration_sorts_and_preserves_order() -> None:
    gen = AnimeWhisperGenerator(batch_size=2)
    seen_batch_lengths: list[list[int]] = []

    class _Features:
        def __init__(self, lengths):
            self.lengths = lengths

        def to(self, device=None, dtype=None):
            return self.lengths

    class _Processor:
        def __call__(self, waves, sampling_rate, return_tensors, return_attention_mask=False):
            assert return_attention_mask is True
            lengths = [len(w) for w in waves]
            seen_batch_lengths.append(lengths)
            return types.SimpleNamespace(
                input_features=_Features(lengths),
                attention_mask=_Features(lengths),
            )

        def batch_decode(self, ids, skip_special_tokens, clean_up_tokenization_spaces=True):
            assert clean_up_tokenization_spaces is False
            return [f"len={x}" for x in ids]

    class _Model:
        generation_config = types.SimpleNamespace(max_length=448)

        def generate(self, input_features, **_kwargs):
            return input_features

    gen._loaded = True
    gen._processor = _Processor()
    gen._model = _Model()
    gen._device = "cuda:0"
    gen._dtype = None

    clips = [
        np.zeros(4000, dtype=np.float32),
        np.zeros(1000, dtype=np.float32),
        np.zeros(3000, dtype=np.float32),
        np.zeros(2000, dtype=np.float32),
    ]
    results = gen.generate_batch(clips, audio_durations=[4.0, 1.0, 3.0, 2.0])

    assert seen_batch_lengths == [[1000, 2000], [3000, 4000]]
    assert [r.text for r in results] == ["len=4000", "len=1000", "len=3000", "len=2000"]


def test_amd_cli_routes_quiet_window_to_staged_runner(tmp_path: Path, monkeypatch) -> None:
    from whisperjav.batch import amd_cli

    captured: dict[str, object] = {}

    class _FakeQuietRunner:
        def __init__(
            self,
            roots,
            options,
            *,
            staging_dir,
            quiet_window,
            hi_watermark_hours,
            lo_watermark_hours,
            on_actress_complete_hook,
            heartbeat_every_videos,
            offpeak_translate,
            offpeak_lead_minutes,
            duration_catalog_path,
            enable_dual_asr=False,
            dual_asr_model="",
            polish_model="",
            asr_only=False,
            hardware_adapter=None,
        ):
            captured["roots"] = list(roots)
            captured["options"] = options
            captured["staging_dir"] = staging_dir
            captured["quiet_window"] = quiet_window
            captured["hi_watermark_hours"] = hi_watermark_hours
            captured["lo_watermark_hours"] = lo_watermark_hours
            captured["on_actress_complete_hook"] = on_actress_complete_hook
            captured["heartbeat_every_videos"] = heartbeat_every_videos
            captured["offpeak_translate"] = offpeak_translate
            captured["offpeak_lead_minutes"] = offpeak_lead_minutes
            captured["duration_catalog_path"] = duration_catalog_path
            captured["enable_dual_asr"] = enable_dual_asr
            captured["dual_asr_model"] = dual_asr_model
            captured["polish_model"] = polish_model

        def run(self) -> int:
            captured["ran"] = True
            return 0

    monkeypatch.setattr(amd_cli, "reexec_with_render_group_if_needed", lambda _a, *, env: None)
    monkeypatch.setattr(amd_cli, "StagedQuietBatchRunner", _FakeQuietRunner)

    code = amd_cli.main([
        str(tmp_path),
        "--quiet-window",
        "23:00-09:00",
        "--stage-hi-hours",
        "300",
        "--stage-lo-hours",
        "150",
        "--offpeak-translate",
        "--offpeak-lead-minutes",
        "5",
        "--duration-catalog",
        str(tmp_path / "catalog.json"),
        "--on-event-hook",
        "python scripts/notify_feishu_actress.py",
        "--heartbeat-every-videos",
        "10",
        "--staging-dir",
        str(tmp_path / "stage"),
    ])

    assert code == 0
    assert captured["ran"] is True
    assert captured["roots"] == [tmp_path]
    assert captured["staging_dir"] == tmp_path / "stage"
    assert captured["hi_watermark_hours"] == 300.0
    assert captured["lo_watermark_hours"] == 150.0
    assert captured["offpeak_translate"] is True
    assert captured["offpeak_lead_minutes"] == 5
    assert captured["duration_catalog_path"] == tmp_path / "catalog.json"
    assert captured["on_actress_complete_hook"] == "python scripts/notify_feishu_actress.py"
    assert captured["heartbeat_every_videos"] == 10
    assert captured["quiet_window"] == QuietWindow.parse("23:00-09:00")


def test_deepseek_peak_schedule_and_cny_pricing() -> None:
    # 2026-12-04 is a Friday
    assert not is_deepseek_peak(datetime(2026, 12, 4, 8, 54), lead_minutes=5)
    assert is_deepseek_peak(datetime(2026, 12, 4, 8, 55), lead_minutes=5)
    assert not is_deepseek_peak(datetime(2026, 12, 4, 8, 59), lead_minutes=0)
    assert is_deepseek_peak(datetime(2026, 12, 4, 9, 0), lead_minutes=0)
    assert is_deepseek_peak(datetime(2026, 12, 4, 11, 59), lead_minutes=0)
    assert not is_deepseek_peak(datetime(2026, 12, 4, 12, 0), lead_minutes=5)
    assert not is_deepseek_peak(datetime(2026, 12, 4, 13, 54), lead_minutes=5)
    assert is_deepseek_peak(datetime(2026, 12, 4, 13, 55), lead_minutes=5)
    assert is_deepseek_peak(datetime(2026, 12, 4, 17, 59), lead_minutes=0)
    assert not is_deepseek_peak(datetime(2026, 12, 4, 18, 0), lead_minutes=5)

    assert seconds_until_deepseek_offpeak(datetime(2026, 12, 4, 11, 30)) == pytest.approx(1800.0)
    assert seconds_until_deepseek_offpeak(datetime(2026, 12, 4, 12, 0)) == 0.0

    # Weekend (2026-12-05 Sat, 2026-12-06 Sun) is ALWAYS off-peak
    assert not is_deepseek_peak(datetime(2026, 12, 5, 10, 0), lead_minutes=5)
    assert not is_deepseek_peak(datetime(2026, 12, 6, 15, 0), lead_minutes=5)

    # Exact deepseek-flash CNY math: offpeak = (0.02*hit + 1.00*miss + 4.00*out)/1e6
    offpeak_cost = calculate_deepseek_cost_cny(
        "deepseek-flash",
        cache_hit_tokens=1_000_000,
        cache_miss_tokens=1_000_000,
        output_tokens=1_000_000,
        is_peak=False,
    )
    peak_cost = calculate_deepseek_cost_cny(
        "deepseek-flash",
        cache_hit_tokens=1_000_000,
        cache_miss_tokens=1_000_000,
        output_tokens=1_000_000,
        is_peak=True,
    )
    assert offpeak_cost == pytest.approx(5.02)
    assert peak_cost == pytest.approx(10.04)


def test_usage_tracker_patch_captures_deepseek_cache_hit_miss_without_double_count() -> None:
    seen_stream_bodies: list[dict] = []

    class _FakeClient:
        def _update_usage(self, response, usage):
            if isinstance(usage, dict):
                response["prompt_tokens"] = usage.get("prompt_tokens")

        def _handle_streaming_request(self, request, request_body):
            seen_stream_bodies.append(dict(request_body))
            resp: dict = {}
            # Simulate multiple SSE chunks where final chunk carries usage
            self._update_usage(resp, None)
            self._update_usage(
                resp,
                {
                    "prompt_tokens": 20_000,
                    "prompt_cache_hit_tokens": 15_000,
                    "prompt_cache_miss_tokens": 5_000,
                    "completion_tokens": 4_000,
                    "total_tokens": 24_000,
                },
            )
            return resp

        def _make_request(self, request, temperature):
            return self._handle_streaming_request(request, {"model": "deepseek-flash"})

    translator = types.SimpleNamespace(client=_FakeClient())
    tracker = apply_usage_tracker_patch(translator, "deepseek-flash", include_stream_usage=True)
    assert tracker is not None

    translator.client._make_request(object(), 0.8)
    assert seen_stream_bodies[0].get("stream_options") == {"include_usage": True}
    assert tracker.requests == 1
    assert tracker.cache_hit_tokens == 15_000
    assert tracker.cache_miss_tokens == 5_000
    assert tracker.output_tokens == 4_000
    assert tracker.total_tokens == 24_000
    assert tracker.cost_cny > 0


def test_offpeak_translate_defers_during_peak_and_emits_enriched_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    roots = [tmp_path / "nas" / name for name in ("ActA", "ActB", "ActC", "ActD")]
    for r in roots:
        r.mkdir(parents=True)
    (roots[0] / "ACTA-001.mp4").write_bytes(b"a1")
    # Leave ActB/ActC/ActD empty on disk, populate duration_catalog to verify upcoming ETA without NAS!
    catalog_path = tmp_path / "staging" / "duration_catalog.json"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        json.dumps({"ActB": 20.0, "ActC": 30.0, "ActD": 40.0}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 3600.0,
    )

    # Start during Friday peak (10:00). After ASR finishes, flip clock to 12:00 (off-peak)!
    clock = [datetime(2026, 12, 4, 10, 0)]
    tx_called_times: list[datetime] = []

    class _ClockAwareRunner(_FakeStagedRunner):
        def run(self, command: list[str], *, env=None, **_kwargs) -> ProcessResult:
            if "whisperjav.translate.cli" in command:
                tx_called_times.append(clock[0])
            res = super().run(command, env=env, **_kwargs)
            return res

    def fake_extract(_src: Path, dst: Path) -> float:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return 0.01

    # Background flipper: once ActA's ASR finishes and item enters asr_done during peak,
    # verify WAV was freed and NO translation ran during peak, then advance clock to 12:00!
    staging_dir = tmp_path / "staging"
    observed_peak_deferral = [False]
    observed_wav_freed_after_asr = [False]

    def clock_flipper():
        manifest_path = staging_dir / "manifest.json"
        for _ in range(100):
            if manifest_path.exists():
                m = StagingManifest.load(manifest_path)
                for it in m.items.values():
                    if it.status == "asr_done":
                        observed_peak_deferral[0] = (len(tx_called_times) == 0)
                        observed_wav_freed_after_asr[0] = not Path(it.staged_wav).exists()
                        clock[0] = datetime(2026, 12, 4, 12, 0)
                        return
            threading.Event().wait(0.02)

    flipper = threading.Thread(target=clock_flipper, daemon=True)
    flipper.start()

    hook_payloads: list[dict] = []
    opts = BatchOptions(root=roots[0], translate_workers=2)
    runner = StagedQuietBatchRunner(
        roots,
        opts,
        staging_dir=staging_dir,
        quiet_window=QuietWindow.parse("23:00-09:00"),
        hi_watermark_hours=300.0,
        lo_watermark_hours=150.0,
        offpeak_translate=True,
        offpeak_lead_minutes=5,
        enable_name_repair=False,
        enable_story_polish=False,
        duration_catalog_path=catalog_path,
        on_actress_complete=hook_payloads.append,
        nas_poll_interval=0.05,
        runner=_ClockAwareRunner(),
        audio_extractor=fake_extract,
        now_fn=lambda: clock[0],
        log_fn=lambda _m: None,
    )

    rc = runner.run()
    flipper.join(timeout=2.0)

    assert rc == 0
    assert observed_peak_deferral[0] is True, "Translation must NOT run during weekday peak!"
    assert observed_wav_freed_after_asr[0] is True, "Staged WAV should be freed immediately after ASR!"
    assert tx_called_times == [datetime(2026, 12, 4, 12, 0)]

    assert len(hook_payloads) == 1
    p = hook_payloads[0]
    assert p["actress"] == "ActA"
    assert p["usage"]["tracked_videos"] == 1
    assert p["usage"]["cache_hit_tokens"] == 40_000
    assert p["usage"]["cache_miss_tokens"] == 10_000
    assert p["usage"]["output_tokens"] == 12_000
    assert p["usage"]["total_tokens"] == 62_000
    # Off-peak flash cost: (0.02*40k + 1.00*10k + 4.00*12k)/1e6 = 0.0588 CNY
    assert p["usage"]["total_cost_cny"] == pytest.approx(0.0588)
    assert p["usage"]["avg_cost_cny_per_video"] == pytest.approx(0.0588)
    assert p["pool_status"]["hi_watermark_hours"] == 300.0
    assert p["pool_status"]["lo_watermark_hours"] == 150.0

    # Format rendered report and verify key fields appear cleanly
    rendered = feishu_hook.format_actress_report(p)
    assert "¥0.0588" in rendered
    assert "62.0K" in rendered
    assert "当前音频水位" in rendered


def test_upcoming_actresses_uses_catalog_and_computes_eta_without_nas(tmp_path: Path) -> None:
    roots = [tmp_path / "nas" / name for name in ("Done1", "Next1", "Next2", "Next3", "Next4")]
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True)
    catalog_path = staging_dir / "duration_catalog.json"
    catalog_path.write_text(
        json.dumps({"Next1": 20.0, "Next2": 30.0, "Next3": 40.0, "Next4": 50.0}),
        encoding="utf-8",
    )

    opts = BatchOptions(root=roots[0])
    runner = StagedQuietBatchRunner(
        roots,
        opts,
        staging_dir=staging_dir,
        duration_catalog_path=catalog_path,
        now_fn=lambda: datetime(2026, 12, 4, 12, 0),
        log_fn=lambda _m: None,
    )
    manifest = StagingManifest(
        roots=[str(r) for r in roots],
        exhausted_roots=[str(roots[0])],
    )
    # Effective speed = 10.0x fallback -> 20h = +2h (14:00), 20+30=50h = +5h (17:00), 90h = +9h (21:00)
    upcoming = runner._build_upcoming_actresses(
        manifest,
        exclude_root=str(roots[0]),
        effective_speed=10.0,
        limit=3,
    )
    assert [u["actress"] for u in upcoming] == ["Next1", "Next2", "Next3"]
    assert [u["total_hours"] for u in upcoming] == [20.0, 30.0, 40.0]
    assert [u["eta"] for u in upcoming] == [
        "2026-12-04 14:00",
        "2026-12-04 17:00",
        "2026-12-04 21:00",
    ]
    assert [u["eta_hours"] for u in upcoming] == [2.0, 5.0, 9.0]


def test_unified_heartbeats_transitions_and_10_video_milestone_reset(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "nas" / "ActMilestone"
    root.mkdir(parents=True)
    for idx in range(1, 6):
        (root / f"MS-{idx:03d}.mp4").write_bytes(b"fake")

    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 3600.0,
    )

    clock = [datetime(2026, 12, 4, 13, 50)]  # Friday 13:50 (off-peak, pre-14:00 peak)
    heartbeats: list[dict] = []

    def fake_extract(_src: Path, dst: Path) -> float:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"wav")
        return 0.01

    opts = BatchOptions(root=root, translate_workers=2)
    runner = StagedQuietBatchRunner(
        [root],
        opts,
        staging_dir=tmp_path / "staging",
        quiet_window=QuietWindow.parse("23:00-09:00"),
        hi_watermark_hours=300.0,
        lo_watermark_hours=150.0,
        offpeak_translate=True,
        offpeak_lead_minutes=5,
        heartbeat_every_videos=2,
        on_heartbeat=heartbeats.append,
        nas_poll_interval=0.05,
        runner=_FakeStagedRunner(),
        audio_extractor=fake_extract,
        now_fn=lambda: clock[0],
        log_fn=lambda _m: None,
    )

    # 1. Test edge-triggered schedule transitions directly (peak_pause, offpeak_resume, quiet_pause)
    manifest = StagingManifest(roots=[str(root)])
    manifest.videos_since_last_heartbeat = 1
    runner._in_peak_pause_state = False
    runner._in_quiet_pause_state = False

    # Cross into 13:56 (lead buffer for 14:00 peak) -> fires peak_pause ONCE and resets counter!
    clock[0] = datetime(2026, 12, 4, 13, 56)
    runner._check_schedule_transitions(manifest)
    runner._check_schedule_transitions(manifest)  # Must NOT duplicate!
    assert [h["event"] for h in heartbeats] == ["peak_pause"]
    assert manifest.videos_since_last_heartbeat == 0
    assert "暂停翻译请求" in feishu_hook.format_heartbeat_report(heartbeats[-1])

    # Cross into 18:00 (off-peak resumes) -> fires offpeak_resume ONCE!
    clock[0] = datetime(2026, 12, 4, 18, 0)
    runner._check_schedule_transitions(manifest)
    runner._check_schedule_transitions(manifest)
    assert [h["event"] for h in heartbeats] == ["peak_pause", "offpeak_resume"]
    assert "恢复半价翻译" in feishu_hook.format_heartbeat_report(heartbeats[-1])

    # Cross into 22:56 (lead buffer for 23:00 quiet window) -> fires quiet_pause ONCE!
    clock[0] = datetime(2026, 12, 4, 22, 56)
    runner._check_schedule_transitions(manifest)
    runner._check_schedule_transitions(manifest)
    assert [h["event"] for h in heartbeats] == ["peak_pause", "offpeak_resume", "quiet_pause"]
    assert "夜间静音期" in feishu_hook.format_heartbeat_report(heartbeats[-1])
    assert heartbeats[-1]["detail"]["resume_at"] == "2026-12-05 09:00"

    # 2. Full end-to-end run of 5 videos with heartbeat_every_videos=2 during daytime off-peak
    heartbeats.clear()
    clock[0] = datetime(2026, 12, 4, 18, 30)
    rc = runner.run()
    assert rc == 0

    event_types = [h["event"] for h in heartbeats]
    assert "pull_started" in event_types
    assert "pull_completed" in event_types
    assert "progress_milestone" in event_types
    assert "actress_complete" in event_types
    # Every emitted event renders cleanly via the unified Feishu formatter!
    for payload in heartbeats:
        rendered = feishu_hook.format_heartbeat_report(payload)
        assert "当前音频水位" in rendered
        assert "总体进度" in rendered
        assert "流水线态" in rendered


def test_progress_and_watermark_bars_and_mutually_exclusive_counts(tmp_path: Path) -> None:
    # Watermark bar notch at 150/300 -> slot 5
    assert feishu_hook._render_watermark_bar(194.2, 300.0, 150.0) == "▰▰▰▰▰┆▰▱▱▱▱"
    assert feishu_hook._render_watermark_bar(120.0, 300.0, 150.0) == "▰▰▰▰▱┆▱▱▱▱▱"
    assert feishu_hook._render_watermark_bar(300.0, 300.0, 150.0) == "▰▰▰▰▰┆▰▰▰▰▰"
    assert feishu_hook._render_progress_bar(68 / 644) == "▰▱▱▱▱▱▱▱▱▱"

    roots = [tmp_path / "nas" / name for name in ("A", "B")]
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True)
    catalog_path = staging_dir / "duration_catalog.json"
    catalog_path.write_text(
        json.dumps({"A": {"hours": 10.0, "count": 5}, "B": {"hours": 20.0, "count": 10}}),
        encoding="utf-8",
    )

    from whisperjav.batch.staging import StagedItem

    manifest = StagingManifest(
        roots=[str(r) for r in roots],
        exhausted_roots=[str(roots[0])],
        items={
            "i1": StagedItem("i1", str(roots[0]), str(roots[0] / "1.mp4"), "1", 3600.0, "", "", "", "", status="written_back"),
            "i2": StagedItem("i2", str(roots[0]), str(roots[0] / "2.mp4"), "2", 3600.0, "", "", "", "", status="translated"),
            "i3": StagedItem("i3", str(roots[0]), str(roots[0] / "3.mp4"), "3", 3600.0, "", "", "", "", status="asr_done"),
            "i4": StagedItem("i4", str(roots[0]), str(roots[0] / "4.mp4"), "4", 3600.0, "", "", "", "", status="staged"),
            "i5": StagedItem("i5", str(roots[0]), str(roots[0] / "5.mp4"), "5", 3600.0, "", "", "", "", status="failed_asr"),
            "i6": StagedItem("i6", str(roots[1]), str(roots[1] / "6.mp4"), "6", 3600.0, "", "", "", "", status="staged"),
        },
    )
    runner = StagedQuietBatchRunner(
        roots,
        BatchOptions(root=roots[0]),
        staging_dir=staging_dir,
        hi_watermark_hours=300.0,
        lo_watermark_hours=150.0,
        duration_catalog_path=catalog_path,
        now_fn=lambda: datetime(2026, 12, 4, 15, 0),
        log_fn=lambda _m: None,
    )
    payload = runner._build_heartbeat_payload("progress_milestone", manifest, detail={"completed_since_last": 10})
    p = payload["overall_progress"]
    # Root A exhausted (5 items), Root B catalog count=10 -> total=15
    assert p["total_videos"] == 15
    assert p["pending_pull"] == 9
    assert p["staged"] == 2
    assert p["pending_translate"] == 1
    assert p["pending_writeback"] == 1
    assert p["written_back"] == 1
    assert p["failed_total"] == 1
    assert p["asr_done_total"] == 3
    assert (
        p["pending_pull"]
        + p["staged"]
        + p["pending_translate"]
        + p["pending_writeback"]
        + p["written_back"]
        + p["failed_total"]
        == p["total_videos"]
    )
    rendered = feishu_hook.format_heartbeat_report(payload)
    assert "• 总体进度：▰▰▱▱▱▱▱▱▱▱ 20.0% 3/15 已转录，女优 0/2" in rendered
    assert "• 流水线态：待拉取 9 → 待转录 2 → 待翻译 1 → 待回写 1 → 已回写 1（失败 1）" in rendered
    assert "┆" in rendered


def test_name_glossary_phonetic_retrieval_and_whitelist_guardrail(tmp_path: Path) -> None:
    from whisperjav.batch import name_glossary as ng

    # 1. Iteration mark '々' expansion
    toks = ng.kakasi_tokens_hira("菜々ちゃん")
    assert any("なな" in h for _, h in toks)

    profile = {
        "characters": [
            {
                "canonical_ja": "石川澪",
                "surname_ja": "石川",
                "given_ja": "澪",
                "readings_hiragana": ["いしかわみお", "いしかわ", "みお"],
                "nicknames_ja": ["みーちゃん"],
                "asr_homophones_ja": ["美桜", "美央", "ミオ"],
                "canonical_zh_full": "石川澪",
                "canonical_zh_given": "澪",
                "canonical_zh_nickname": "小澪",
                "role": "lead_actress",
            }
        ]
    }
    srt_path = tmp_path / "MIDV-699.ja.pass1.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n美桜は相変わらずか…\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\n美代はまだ部屋にいたか?\n\n"
        "3\n00:00:07,000 --> 00:00:09,000\nイチカンミオです。\n\n"
        "4\n00:00:10,000 --> 00:00:12,000\nみんなで見送りに行ったよ。\n",
        encoding="utf-8",
    )

    entries = ng.parse_srt_entries(srt_path.read_text(encoding="utf-8"))
    matched, _windows = ng.retrieve_phonetic_candidates(entries, profile, radius=1)
    # Catches 美桜 (lexicon), 美代 (pykakasi みよ ~ みお), イチカンミオ (contains みお), skips non-name line #4!
    assert 1 in matched and 2 in matched and 3 in matched
    assert 4 not in matched

    # 2. Guardrail rejects non-whitelisted edits (e.g. rewriting non-name words) while applying valid fixes
    def fake_llm(messages, **_kwargs):
        return (
            {
                "edits": [
                    {"line": 1, "old": "美桜", "new": "澪"},
                    {"line": 2, "old": "美代", "new": "澪"},
                    {"line": 3, "old": "イチカンミオ", "new": "石川澪"},
                    # Malicious/non-name edit that MUST be blocked by Python whitelist guardrail!
                    {"line": 4, "old": "見送り", "new": "お見送り"},
                ]
            },
            {"prompt_tokens": 500, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 500, "completion_tokens": 100, "total_tokens": 600},
        )

    cache = ng.ActressProfileCache(tmp_path / "profiles.json")
    cache.put("石川澪", profile["characters"][0])
    marker = tmp_path / ".ja_names_repaired.json"
    glossary, applied, usage = ng.repair_and_build_glossary(
        srt_path,
        ["石川澪"],
        title="MIDV-699",
        plot="test",
        cache=cache,
        api_key="dummy",
        marker_path=marker,
        llm_call=fake_llm,
        now_fn=lambda: datetime(2026, 12, 4, 12, 5),
    )

    assert applied == 3
    assert usage.total_tokens == 600
    assert "石川澪" in glossary and "小澪" in glossary
    repaired_text = srt_path.read_text(encoding="utf-8")
    assert "澪は相変わらずか…" in repaired_text
    assert "澪はまだ部屋にいたか?" in repaired_text
    assert "石川澪です。" in repaired_text
    assert "みんなで見送りに行ったよ。" in repaired_text  # Non-name line untouched!

    # 3. Idempotent on retry when marker exists
    glossary2, applied2, usage2 = ng.repair_and_build_glossary(
        srt_path,
        ["石川澪"],
        cache=cache,
        api_key="dummy",
        marker_path=marker,
        llm_call=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not call LLM on retry!")),
    )
    assert glossary2 == glossary
    assert applied2 == 0
    assert usage2.requests == 0


def test_story_polish_card_subtrans_alignment_leaked_tags_and_antibleed(tmp_path):
    """P2-v2 Story Card + P3-v2 exact .subtrans alignment, <scene> cleanup, and anti-bleed guard."""
    from whisperjav.batch import story_polish as sp
    from whisperjav.batch.commands import build_translation_command
    from whisperjav.batch.nfo import MAX_MOVIE_PLOT_CONTEXT_CHARS

    assert MAX_MOVIE_PLOT_CONTEXT_CHARS == 1500

    ja_srt = tmp_path / "SONE-854.ja.pass1.srt"
    ja_srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nお前田さん、今日もよろしく。\n\n"
        "2\n00:00:03,500 --> 00:00:05,500\n柊史さまって変態なんですね。\n\n"
        "3\n00:00:06,000 --> 00:00:08,000\n美味しいけどベタベタになっちゃった。\n",
        encoding="utf-8",
    )

    # 1. Story Card + supporting role JA repair (idempotent via marker)
    call_idx = {"n": 0}

    def fake_card_and_role_llm(messages, **_kwargs):
        call_idx["n"] += 1
        usage = {
            "prompt_tokens": 400,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 400,
            "completion_tokens": 120,
            "total_tokens": 520,
        }
        if call_idx["n"] == 1:
            return (
                {
                    "setting": "专属女仆奈奈服侍主人。",
                    "plot_arc": "前期恭敬奉仕，后期痴迷沉溺。",
                    "roles": [
                        {
                            "who": "女主/女仆",
                            "canonical_zh_name": "奈奈",
                            "zh_address_rules": "称男主为主人/您",
                            "persona_voice": "恭敬甜美",
                        }
                    ],
                    "asr_trap_warnings": ["メイドさん->前田さん 应纠偏为女仆"],
                    "supporting_characters_for_ja_repair": [
                        {
                            "canonical_ja": "メイドさん",
                            "readings_hiragana": ["めいどさん"],
                            "asr_homophones_ja": ["前田さん"],
                        }
                    ],
                },
                usage,
            )
        return ({"edits": [{"line": 1, "old": "前田さん", "new": "メイドさん"}]}, usage)

    card_marker = tmp_path / ".story_persona_card.json"
    guide, role_fixes, card_usage = sp.build_story_card_and_repair_roles(
        ja_srt,
        ["未歩なな"],
        title="SONE-854 专属女仆",
        plot="女仆奈奈服侍主人。",
        name_glossary="- 未歩なな -> 奈奈",
        api_key="dummy",
        marker_path=card_marker,
        llm_call=fake_card_and_role_llm,
        now_fn=lambda: datetime(2026, 12, 4, 12, 5),
    )
    assert role_fixes == 1
    assert "Story & Persona Translation Guide" in guide
    assert "称男主为主人/您" in guide
    assert "メイドさん" in ja_srt.read_text(encoding="utf-8")
    assert card_usage.requests == 2

    # Idempotent retry skips LLM
    guide2, rf2, u2 = sp.build_story_card_and_repair_roles(
        ja_srt,
        ["未歩なな"],
        title="SONE-854",
        api_key="dummy",
        marker_path=card_marker,
        llm_call=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not re-run card!")),
    )
    assert guide2 == guide and rf2 == 0 and u2.requests == 0

    # Verify --story-guide passes cleanly in build_translation_command
    cmd = build_translation_command(ja_srt, BatchOptions(root=tmp_path), story_guide=guide)
    assert "--story-guide" in cmd and guide in cmd

    # 2. Whole-movie sparse polish with exact .subtrans (including original=None fallback),
    #    leaked <scene> cleanup, pure-ellipsis rejection, and adjacent-line bleed rejection.
    zh_srt = tmp_path / "SONE-854.ja.pass1.chinese.srt"
    zh_srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n女仆小姐，今天也拜托了。 <scene> 场景一：女仆登场\n\n"
        "2\n00:00:03,500 --> 00:00:05,500\n…柊史大人原来是个变态呢。\n\n"
        "3\n00:00:06,000 --> 00:00:08,000\n好吃是好吃，就是弄得黏糊糊的了。\n",
        encoding="utf-8",
    )
    subtrans = ja_srt.with_suffix(".subtrans")
    subtrans.write_text(
        json.dumps(
            {
                "scenes": [
                    {
                        "batches": [
                            {
                                "originals": [
                                    {"index": 1, "content": "メイドさん、今日もよろしく。"},
                                    {"index": 2, "content": "柊史さまって変態なんですね。"},
                                    {"index": 3, "content": "美味しいけどベタベタになっちゃった。"},
                                ],
                                "translated": [
                                    {"index": 1, "content": "女仆小姐，今天也拜托了。", "original": None},
                                    {"index": 2, "content": "…柊史大人原来是个变态呢。", "original": "柊史さまって変態なんですね。\n"},
                                    {"index": 3, "content": "好吃是好吃，就是弄得黏糊糊的了。", "original": "美味しいけどベタベタになっちゃった。\n"},
                                ],
                            }
                        ]
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    seen_prompts: list[str] = []

    def fake_polish_llm(messages, **_kwargs):
        seen_prompts.append(messages[1]["content"])
        return (
            {
                "edits": [
                    # Valid phantom-cast fix
                    {"line": 2, "category": "phantom_cast_fix", "zh": "…主人原来是个变态呢。", "reason": "幻听人名"},
                    # Adjacent-line bleed attempt (borrows >=6 chars from #2 into #1) -> MUST BE REJECTED!
                    {"line": 1, "category": "asr_plot_fix", "zh": "女仆小姐，今天也拜托了。柊史大人原来是个变态呢。", "reason": "bleed"},
                    # Pure ellipsis-only cosmetic change -> MUST BE REJECTED!
                    {"line": 3, "category": "persona_voice", "zh": "好吃是好吃，就是弄得黏糊糊的了。", "reason": "noop"},
                ]
            },
            {
                "prompt_tokens": 900,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 900,
                "completion_tokens": 100,
                "total_tokens": 1000,
            },
        )

    pol_marker = tmp_path / ".zh_polished.json"
    fixed_n, pol_usage = sp.whole_movie_sparse_polish(
        zh_srt,
        subtrans_path=subtrans,
        ja_srt_path=ja_srt,
        name_glossary="- 未歩なな -> 奈奈",
        story_guide=guide,
        api_key="dummy",
        marker_path=pol_marker,
        llm_call=fake_polish_llm,
        now_fn=lambda: datetime(2026, 12, 4, 12, 5),
    )
    # 1 leaked <scene> tag fix + 1 valid phantom-cast fix = 2
    assert fixed_n == 2
    assert pol_usage.total_tokens == 1000
    # Verify original=None on #1 fell back cleanly to batch["originals"] in sparse P4 prompt
    assert "#1|メイドさん、今日もよろしく。" in seen_prompts[0]
    final_zh = zh_srt.read_text(encoding="utf-8")
    assert "<scene>" not in final_zh
    assert "…主人原来是个变态呢。" in final_zh
    assert "柊史大人" not in final_zh  # Bleed edit was blocked AND #2 fixed!
    saved_pol = json.loads(pol_marker.read_text(encoding="utf-8"))
    assert saved_pol["rejected_bleed"] == 1
    assert saved_pol["tag_fixes"] == 1
    assert saved_pol["applied_edits"] == 1


def test_ja_phonetic_doctor_moan_trim_homophone_guard_and_json_salvage(tmp_path):
    """V2.1 safeguards: moan-wall compression, 藍咲≈相沢 phonetic guard, truncated JSON salvage, note stripping."""
    from whisperjav.batch import story_polish as sp

    # 1. Moan-wall compression trims >28-char pure moan while preserving dialogue
    moan_line = "んっ、んんっ…んふぅ…んむっ、んんっ…はぁ、はぁ、はぁ…んんっ、んむっ、んむぅ…"
    entries = [
        (1, "00:00:01,000 --> 00:00:04,000", moan_line),
        (2, "00:00:05,000 --> 00:00:08,000", "この半年間、ずっと義父を軽蔑していた。"),
    ]
    trimmed, n_trim = sp.compress_ja_moan_walls(entries)
    assert n_trim == 1
    assert len(trimmed[0][2]) < 20
    assert trimmed[1][2] == entries[1][2]

    # 2. Phonetic actress homophone guard blocks 藍咲先生 (あいざき ≈ 相沢 あいざわ)
    #    while allowing genuine unrelated fictional character name 美雪 (みゆき)
    assert sp._is_phonetic_actress_homophone("藍咲先生", ["あいざわみなみ", "あいざわ", "みなみ"]) is True
    assert sp._is_phonetic_actress_homophone("美雪", ["みさきななみ", "みさき", "ななみ"]) is False

    # 3. Truncated JSON salvage recovers complete edit dicts
    truncated = '{"edits": [{"line": 12, "zh": "您回来了。", "reason": "ok"}, {"line": 19, "zh": "truncated...'
    salvaged = sp._salvage_truncated_edits_json(truncated)
    assert len(salvaged["edits"]) == 1
    assert salvaged["edits"][0]["line"] == 12

    # 4. Deterministic translator-note stripping
    srt_note = tmp_path / "note.zh.srt"
    srt_note.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n……我知道了……（注：原文吐字不清）\n",
        encoding="utf-8",
    )
    assert sp.clean_leaked_context_tags_in_srt(srt_note) == 1
    assert "注：" not in srt_note.read_text(encoding="utf-8")

    # 5. run_ja_asr_phonetic_doctor filters actress homophone from discovered_characters & is idempotent
    ja_srt = tmp_path / "IPZZ-003.ja.pass1.srt"
    ja_srt.write_text(
        f"1\n00:00:01,000 --> 00:00:04,000\n{moan_line}\n\n"
        "2\n00:00:05,000 --> 00:00:08,000\n拭かれなさい。\n",
        encoding="utf-8",
    )
    actress_prof = {
        "characters": [
            {
                "canonical_ja": "相沢みなみ",
                "surname_ja": "相沢",
                "given_ja": "みなみ",
                "readings_hiragana": ["あいざわみなみ", "あいざわ", "みなみ"],
            }
        ]
    }

    def fake_doc_llm(_msgs, **_kw):
        return (
            {
                "discovered_characters": [
                    {"ja_canonical": "藍咲先生", "zh_canonical": "蓝咲老师", "who": "误判"},
                    {"ja_canonical": "篤志", "zh_canonical": "笃志", "who": "学生"},
                ],
                "edits": [{"line": 2, "kind": "phonetic_garble", "ja": "おかえりなさい。", "reason": "误听"}],
            },
            {
                "prompt_tokens": 500,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 500,
                "completion_tokens": 80,
                "total_tokens": 580,
            },
        )

    marker = tmp_path / ".ja_doctor.json"
    disc, fixes, usage = sp.run_ja_asr_phonetic_doctor(
        ja_srt,
        ["相沢みなみ"],
        title="IPZZ-003",
        plot="女教师家访",
        actress_profile=actress_prof,
        api_key="dummy",
        marker_path=marker,
        llm_call=fake_doc_llm,
        now_fn=lambda: datetime(2026, 12, 4, 12, 5),
    )
    # 藍咲先生 MUST be filtered out; 篤志 MUST be preserved!
    assert [d["ja_canonical"] for d in disc] == ["篤志"]
    assert fixes == 2  # 1 moan trim + 1 phonetic garble edit
    assert "おかえりなさい。" in ja_srt.read_text(encoding="utf-8")
    assert usage.total_tokens == 580

    # Idempotent retry skips LLM
    disc2, fixes2, usage2 = sp.run_ja_asr_phonetic_doctor(
        ja_srt,
        ["相沢みなみ"],
        api_key="dummy",
        marker_path=marker,
        llm_call=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Must not re-run doctor!")),
    )
    assert disc2 == disc and fixes2 == 0 and usage2.requests == 0


def test_option_b_nfo_tags_no_preprocess_smart_wrap_and_two_pass_polish(tmp_path):
    """Option B (Arm_B 9.3pt): NFO tags, --no-preprocess/--temperature 0.4, smart 2-line wrap, 2-pass polish."""
    from whisperjav.batch import story_polish as sp
    from whisperjav.batch.commands import build_translation_command
    from whisperjav.batch.nfo import extract_metadata_from_nfo

    assert sp.DEFAULT_EDGE_MODEL == "deepseek-v4-pro"

    # 1. NFO <tag>/<genre> extraction (deduplicated)
    nfo = tmp_path / "ADN-475.nfo"
    nfo.write_text(
        "<movie><title>ADN-475</title><plot>剧情</plot>"
        "<actor><name>岬ななみ</name></actor>"
        "<tag>巨乳</tag><tag>中出</tag><genre>已婚妇女</genre><genre>巨乳</genre></movie>",
        encoding="utf-8",
    )
    meta = extract_metadata_from_nfo(nfo)
    assert meta.movie_tags == ("巨乳", "中出", "已婚妇女")

    # 2. build_translation_command passes --temperature 0.4, --no-preprocess, and --movie-tags
    ja_srt = tmp_path / "ADN-475.ja.pass1.srt"
    ja_srt.write_text("1\n00:00:01,000 --> 00:00:04,000\nおかえりなさい。\n", encoding="utf-8")
    cmd = build_translation_command(ja_srt, BatchOptions(root=tmp_path), movie_tags=meta.movie_tags)
    assert "--no-preprocess" in cmd
    assert "--temperature" in cmd and cmd[cmd.index("--temperature") + 1] == "0.4"
    assert "--movie-tags" in cmd and "巨乳, 中出, 已婚妇女" in cmd

    # 3. smart_wrap_cinema_line wraps inline speaker turns and >22-char lines cleanly
    assert sp.smart_wrap_cinema_line("- 要吃饭吗？ - 发短信说过不吃了。") == "- 要吃饭吗？\n- 发短信说过不吃了。"
    wrapped = sp.smart_wrap_cinema_line("那之后我查了监控录像，太太您可真厉害啊，每天都在偷吧？")
    assert "\n" in wrapped and all(len(part) <= 22 for part in wrapped.splitlines())

    # 4. clean_leaked_context_tags_in_srt strips inline glosses, [speaker] prefixes, ASCII commas
    zh_srt = tmp_path / "ADN-475.zh.srt"
    zh_srt.write_text(
        "1\n00:00:01,000 --> 00:00:04,000\n[妻] 这么容易就去（高潮）了啊,真的吗（原意：太爽）\n",
        encoding="utf-8",
    )
    assert sp.clean_leaked_context_tags_in_srt(zh_srt) == 1
    cleaned = zh_srt.read_text(encoding="utf-8")
    assert "[妻]" not in cleaned and "（高潮）" not in cleaned and "（原意" not in cleaned
    assert "，" in cleaned and "," not in cleaned.splitlines()[2]

    # 5. write_speaker_tagged_ja_srt preserves clean JA untouched while creating tagged temp file
    tagged = sp.write_speaker_tagged_ja_srt(ja_srt, tmp_path / "tagged.ja.srt", {1: "妻"})
    assert "[妻] おかえりなさい。" in tagged.read_text(encoding="utf-8")
    assert "[妻]" not in ja_srt.read_text(encoding="utf-8")


def test_dual_asr_dialogue_windows_phonetic_alignment_and_diff_gate(tmp_path):
    """Order A Dual-ASR: dialogue-window extraction, anchor-pinned 1-to-1 alignment, CER>0.10 gate, Direct-Dual SRT."""
    from whisperjav.batch import dual_asr as da

    entries = [
        (1, "00:00:05,000 --> 00:00:08,000", "あっ…んっ…はぁ…"),
        (2, "00:01:38,000 --> 00:01:41,000", "…ごかえりなさい。"),
        (3, "00:01:42,000 --> 00:01:48,000", "ご飯、食べる?いらないってメールしとろ。"),
        (4, "00:01:49,000 --> 00:01:53,000", "風呂入るわ…抜いちゃった…は?"),
        (5, "00:01:54,000 --> 00:02:01,000", "…ごめんなさい、レノンスよ。まあいいよ。"),
        (6, "00:03:04,000 --> 00:03:08,000", "じゃ、いってくれ。…いらっしゃい。"),
        (7, "00:34:30,000 --> 00:34:38,000", "最近ご来店がないんで心配してました。帰ってください、オフェだしょ。"),
        (8, "00:34:59,000 --> 00:35:05,000", "あれからね、防犯カメラ調べたんですけども、奥さんすごいね。"),
    ]
    # 1. Dialogue windows skip pure moan at 00:00:05 and merge contiguous dialogue
    wins = da.extract_dialogue_windows(entries, total_duration_sec=2200.0)
    assert len(wins) == 4  # [1:37-2:02], [3:03-3:09], [34:29-34:39], [34:58-35:06] — 00:00:05 moan skipped!
    assert wins[0][0] >= 90.0

    # 2. Anchor-pinned alignment maps continuous 15s kotoba chunks 1-to-1 with ZERO duplication across #4/#5
    kotoba_chunks = [
        (98.0, 113.0, "お帰りなさいご飯食べる?いらないってメールしたろ抜いちゃった"),
        (112.0, 127.0, "ごめんなさい出直す?まあいいよ"),
        (182.0, 197.0, "じゃあ行ってくれいってらっしゃい"),
        (2068.0, 2083.0, "最近ご来店がないんで心配してました帰ってください大声出しますよ"),
        (2095.0, 2110.0, "あれからね防犯カメラ調べたんですけども奥さんすごいね"),
    ]
    aligned = da.align_kotoba_chunks_to_asr1(entries, kotoba_chunks)
    by_no = {it["no"]: it["asr2"] for it in aligned}
    assert "出直す" in by_no[5] and "出直す" not in by_no[4]
    assert "いってらっしゃい" in by_no[6]
    assert "大声出しますよ" in by_no[7]
    assert "防犯カメラ" in by_no[8]

    # 3. CER > 0.10 & dist >= 2 flags #6 (いらっしゃい vs いってらっしゃい) & #7 (オフェだしょ), skips exact #8
    diff_nos = da.select_dual_asr_diff_lines(aligned)
    assert 6 in diff_nos and 7 in diff_nos
    assert 8 not in diff_nos

    # 4. Direct-Dual temp SRT injects 【別聴:...】 ONLY on diff lines, keeping source JA untouched
    src_ja = tmp_path / "ADN-475.ja.pass1.srt"
    src_ja.write_text("\n\n".join(f"{n}\n{ts}\n{t}" for n, ts, t in entries) + "\n", encoding="utf-8")
    tx_ja = da.write_direct_dual_ja_srt(src_ja, tmp_path / "ADN-475.ja.tx_input.srt", asr2_by_no=by_no, diff_nos=diff_nos)
    tx_text = tx_ja.read_text(encoding="utf-8")
    assert "【別聴:" in tx_text and "大声出しますよ" in tx_text and "いってらっしゃい" in tx_text
    assert "【別聴:" not in src_ja.read_text(encoding="utf-8")

    # 5. Raw archive schema preserves untouched anime_whisper_raw + kotoba_raw_spans + aligned items
    payload = da.build_dual_asr_archive_payload(
        entries,
        kotoba_chunks,
        video_stem="ADN-475",
        total_sec=2200.0,
        speech_sec=100.0,
        windows=wins,
        chunks=len(kotoba_chunks),
        elapsed_sec=12.3,
    )
    assert payload["schema_version"] == 1
    assert len(payload["anime_whisper_raw"]) == len(entries)
    assert len(payload["kotoba_raw_spans"]) == len(kotoba_chunks)
    assert payload["anime_whisper_raw"][6]["text"].endswith("オフェだしょ。")
    assert "大声出しますよ" in payload["kotoba_raw_spans"][3]["text"]
    assert len(payload["items"]) == len(entries)


def test_p4_sparse_cached_two_pass_polish_shared_prefix_and_deterministic_cleanup(tmp_path):
    """P4 Stage 4: flash default, moan-run compression, kanji-only H:, shared-prefix 4A->4B cache, CJK/turn cleanup."""
    from whisperjav.batch import story_polish as sp

    assert sp.DEFAULT_POLISH_MODEL == "deepseek-flash"

    ja_lines = [
        (1, "00:00:01,000 --> 00:00:03,000", "あっ…"),
        (2, "00:00:04,000 --> 00:00:06,000", "んっ…"),
        (3, "00:00:07,000 --> 00:00:09,000", "はぁ…"),
    ] + [
        (i, f"00:00:{10+i:02d},000 --> 00:00:{11+i:02d},000", f"部長にお世話を送った第{i}句。")
        for i in range(4, 18)
    ]
    zh_lines = [
        (1, "00:00:01,000 --> 00:00:03,000", "啊……"),
        (2, "00:00:04,000 --> 00:00:06,000", "嗯……"),
        (3, "00:00:07,000 --> 00:00:09,000", "哈……"),
    ] + [
        (
            i,
            f"00:00:{10+i:02d},000 --> 00:00:{11+i:02d},000",
            "那天的 事您真的会放过我吗？ - 啊，当然。【別聴: テスト】" if i == 4 else f"给部长送照顾第{i}句。",
        )
        for i in range(4, 18)
    ]
    ja_srt = tmp_path / "m.ja.pass1.srt"
    zh_srt = tmp_path / "m.zh.srt"
    ja_srt.write_text("\n\n".join(f"{n}\n{ts}\n{t}" for n, ts, t in ja_lines) + "\n", encoding="utf-8")
    zh_srt.write_text("\n\n".join(f"{n}\n{ts}\n{t}" for n, ts, t in zh_lines) + "\n", encoding="utf-8")

    captured_calls: list[tuple[str, list[dict[str, str]]]] = []

    def fake_llm(msgs, *, model="", **_kw):
        captured_calls.append((model, msgs))
        if len(captured_calls) == 1:
            return (
                {"edits": [{"l": 5, "z": "给部长的年终礼送了吗？"}]},
                {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040},
            )
        return (
            {"edits": [{"l": 6, "z": "那种事渐渐成了瘾。"}]},
            {"prompt_tokens": 1080, "prompt_cache_hit_tokens": 1024, "prompt_cache_miss_tokens": 56, "completion_tokens": 35, "total_tokens": 1115},
        )

    marker = tmp_path / ".zh_polished.json"
    n_fix, usage = sp.whole_movie_sparse_polish(
        zh_srt,
        ja_srt_path=ja_srt,
        asr2_by_no={5: "部長にお歳暮を送った"},
        diff_nos={5},
        api_key="dummy",
        marker_path=marker,
        llm_call=fake_llm,
        now_fn=lambda: datetime(2026, 12, 4, 12, 5),
    )
    assert len(captured_calls) == 2
    assert all(m == "deepseek-flash" for m, _ in captured_calls)
    # Pass 4B MUST share exact system + user_4a prefix for ~95%+ DeepSeek prompt caching!
    assert captured_calls[1][1][0] == captured_calls[0][1][0]
    assert captured_calls[1][1][1] == captured_calls[0][1][1]
    assert captured_calls[1][1][2]["role"] == "assistant"
    # Sparse prompt collapses #1-#3 moans, attaches H: on kanji lines, A2: on #5
    p4a_user = captured_calls[0][1][1]["content"]
    assert "[#1-#3: 3 moan lines]" in p4a_user
    assert "| H:" in p4a_user and "| A2:部長にお歳暮を送った" in p4a_user

    final_zh = zh_srt.read_text(encoding="utf-8")
    assert "【別聴" not in final_zh
    assert "那天的事您真的会放过我吗？\n- 啊，当然。" in final_zh
    assert "给部长的年终礼送了吗？" in final_zh
    assert "那种事渐渐成了瘾。" in final_zh
    saved = json.loads(marker.read_text(encoding="utf-8"))
    assert saved["p4b_cache_hit_pct"] > 90.0
    assert n_fix >= 3 and usage.requests == 2


def test_staged_runner_dual_asr_stage1b_zero_arb_direct_dual(tmp_path, monkeypatch):
    """StagedQuietBatchRunner with enable_dual_asr=True runs Stage 1B before WAV unlink, skips Stage 1.5, and uses P4 flash polish."""
    from whisperjav.batch import dual_asr as da

    monkeypatch.setattr("whisperjav.batch.discovery._probe_duration_seconds", lambda _p: 3600.0)

    root = tmp_path / "ActressA"
    root.mkdir()
    video = root / "ADN-475.mp4"
    video.write_bytes(b"fake-video")
    (root / "ADN-475.nfo").write_text(
        "<movie><title>ADN-475</title><plot>剧情简介</plot><actor><name>岬ななみ</name></actor></movie>",
        encoding="utf-8",
    )

    seen_cmds: list[list[str]] = []
    seen_tx_ja_content: list[str] = []
    polish_calls: list[dict[str, object]] = []

    class _FakeRunner:
        def run(self, command, *, env=None):
            cmd = list(command)
            seen_cmds.append(cmd)
            if "-m" in cmd and "whisperjav.batch.dual_asr" in cmd:
                wav_p = Path(cmd[cmd.index("--wav") + 1])
                assert wav_p.exists(), "Staged WAV must still exist when Stage 1B Dual-ASR runs!"
                out_p = Path(cmd[cmd.index("--out") + 1])
                out_p.write_text(
                    json.dumps(
                        {
                            "windows": 1,
                            "skipped_pct": 55.0,
                            "diff_count": 1,
                            "total_cues": 2,
                            "items": [
                                {
                                    "no": 1,
                                    "ts": "00:00:01,000 --> 00:00:04,000",
                                    "asr1": "最近ご来店がないんで心配してました。帰ってください、オフェだしょ。",
                                    "asr2": "最近ご来店がないんで心配してました帰ってください大声出しますよ",
                                },
                                {
                                    "no": 2,
                                    "ts": "00:00:05,000 --> 00:00:09,000",
                                    "asr1": "あれからね、防犯カメラ調べたんですけども、奥さんすごいね。",
                                    "asr2": "あれからね防犯カメラ調べたんですけども奥さんすごいね",
                                },
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                return ProcessResult(return_code=0, seconds=1.2)
            if "whisperjav-translate" in cmd[0] or "-i" in cmd:
                in_ja = Path(cmd[cmd.index("-i") + 1])
                out_zh = Path(cmd[cmd.index("-o") + 1])
                seen_tx_ja_content.append(in_ja.read_text(encoding="utf-8"))
                out_zh.write_text(
                    "1\n00:00:01,000 --> 00:00:04,000\n最近都没见您来店里，我很担心。请回去吧，我要喊人了。\n\n"
                    "2\n00:00:05,000 --> 00:00:09,000\n那之后我查了监控录像，太太您可真厉害啊。\n",
                    encoding="utf-8",
                )
                return ProcessResult(return_code=0, seconds=0.5)
            # Stage 1 anime-whisper
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            wav_in = next(Path(a) for a in cmd if a.endswith(".wav"))
            (out_dir / f"{wav_in.stem}.ja.pass1.srt").write_text(
                "1\n00:00:01,000 --> 00:00:04,000\n最近ご来店がないんで心配してました。帰ってください、オフェだしょ。\n\n"
                "2\n00:00:05,000 --> 00:00:09,000\nあれからね、防犯カメラ調べたんですけども、奥さんすごいね。\n",
                encoding="utf-8",
            )
            return ProcessResult(return_code=0, seconds=2.0)

    def fake_extractor(_src: Path, dst: Path) -> float:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFFfakewav")
        return 0.1

    def fake_polish(zh_srt, **kw):
        polish_calls.append(kw)
        return 0, UsageAccumulator(model=str(kw.get("model") or "deepseek-flash"))

    runner = StagedQuietBatchRunner(
        [root],
        BatchOptions(root=root, translate_workers=1),
        staging_dir=tmp_path / "staging",
        enable_dual_asr=True,
        enable_name_repair=False,
        story_card_fn=lambda *_a, **_k: ("Story Guide", 0, UsageAccumulator(model="deepseek-v4-pro")),
        whole_movie_polish_fn=fake_polish,
        runner=_FakeRunner(),
        audio_extractor=fake_extractor,
        nas_poll_interval=0.05,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    assert runner.run() == 0
    assert any("whisperjav.batch.dual_asr" in c for c in seen_cmds)
    assert seen_tx_ja_content and "【別聴: 最近ご来店がないんで心配してました帰ってください大声出しますよ】" in seen_tx_ja_content[0]
    # NAS JA SRT MUST remain pure Japanese (no 【別聴】 marker!)
    nas_ja = (root / "ADN-475.ja.pass1.srt").read_text(encoding="utf-8")
    assert "【別聴" not in nas_ja
    # Stage 4 polish used P4 default deepseek-flash
    assert polish_calls and polish_calls[0]["model"] == "deepseek-flash"
    # Zero Stage 1.5 doctor marker written when Dual-ASR present, and NAS zh SRT was written back cleanly!
    assert not list((tmp_path / "staging").rglob(".ja_doctor.json"))
    assert (root / "ADN-475.ja.pass1.chinese.srt").is_file()
    # Option A: persistent local asr_archive survives work_dir cleanup with anime_whisper_raw + items
    arch_a = tmp_path / "staging" / da.DEFAULT_DUAL_ASR_ARCHIVE_SUBDIR / "ActressA" / "ADN-475.dual_asr.json"
    assert arch_a.is_file()
    arch_data = json.loads(arch_a.read_text(encoding="utf-8"))
    assert arch_data["schema_version"] == 1
    assert len(arch_data["anime_whisper_raw"]) == 2
    assert len(arch_data["items"]) == 2
    # Option B: NAS same-directory writeback <stem>.dual_asr.json written alongside SRTs
    nas_b = root / "ADN-475.dual_asr.json"
    assert nas_b.is_file()
    assert json.loads(nas_b.read_text(encoding="utf-8")) == arch_data


def test_staged_runner_asr_only_writes_dual_schema_without_translation(tmp_path, monkeypatch):
    """--asr-only runs Dual-ASR (anime + kotoba), archives A+B raw schema, writes back JA+JSON to NAS, and skips ALL LLM translation."""
    from whisperjav.batch import dual_asr as da

    monkeypatch.setattr("whisperjav.batch.discovery._probe_duration_seconds", lambda _p: 3600.0)
    root = tmp_path / "ActressB"
    root.mkdir()
    (root / "GVH-712.mp4").write_bytes(b"fake-video")

    seen_cmds: list[list[str]] = []

    class _FakeRunner:
        def run(self, command, *, env=None):
            cmd = list(command)
            seen_cmds.append(cmd)
            if "-m" in cmd and "whisperjav.batch.dual_asr" in cmd:
                out_p = Path(cmd[cmd.index("--out") + 1])
                out_p.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "windows": 1,
                            "skipped_pct": 60.0,
                            "diff_count": 1,
                            "total_cues": 2,
                            "anime_whisper_raw": [
                                {"no": 1, "ts": "00:00:01,000 --> 00:00:04,000", "start": 1.0, "end": 4.0, "text": "気にせずかしいな…この問題でよろしいですか?"},
                                {"no": 2, "ts": "00:00:05,000 --> 00:00:09,000", "start": 5.0, "end": 9.0, "text": "はい、分かりました。"},
                            ],
                            "kotoba_raw_spans": [{"start": 1.0, "end": 9.0, "text": "難しいなこの問題でよろしいですかはい分かりました"}],
                            "items": [
                                {"no": 1, "ts": "00:00:01,000 --> 00:00:04,000", "asr1": "気にせずかしいな…この問題でよろしいですか?", "asr2": "難しいなこの問題でよろしいですか"},
                                {"no": 2, "ts": "00:00:05,000 --> 00:00:09,000", "asr1": "はい、分かりました。", "asr2": "はい分かりました"},
                            ],
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                return ProcessResult(return_code=0, seconds=1.0)
            if "whisperjav-translate" in cmd[0] or "-i" in cmd:
                raise AssertionError("Translation must NEVER run in --asr-only mode!")
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            wav_in = next(Path(a) for a in cmd if a.endswith(".wav"))
            (out_dir / f"{wav_in.stem}.ja.pass1.srt").write_text(
                "1\n00:00:01,000 --> 00:00:04,000\n気にせずかしいな…この問題でよろしいですか?\n\n"
                "2\n00:00:05,000 --> 00:00:09,000\nはい、分かりました。\n",
                encoding="utf-8",
            )
            return ProcessResult(return_code=0, seconds=2.0)

    def fake_extractor(_src: Path, dst: Path) -> float:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFFfakewav")
        return 0.1

    runner = StagedQuietBatchRunner(
        [root],
        BatchOptions(root=root, translate_workers=1),
        staging_dir=tmp_path / "staging",
        enable_dual_asr=True,
        asr_only=True,
        runner=_FakeRunner(),
        audio_extractor=fake_extractor,
        nas_poll_interval=0.05,
        sleep_fn=lambda _s: None,
        log_fn=lambda _m: None,
    )
    assert runner.run() == 0
    assert any("whisperjav.batch.dual_asr" in c for c in seen_cmds)
    assert (root / "GVH-712.ja.pass1.srt").is_file()
    assert (root / "GVH-712.dual_asr.json").is_file()
    assert not (root / "GVH-712.ja.pass1.chinese.srt").exists()
    arch = tmp_path / "staging" / da.DEFAULT_DUAL_ASR_ARCHIVE_SUBDIR / "ActressB" / "GVH-712.dual_asr.json"
    assert arch.is_file()
    data = json.loads(arch.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1 and len(data["kotoba_raw_spans"]) == 1
