from __future__ import annotations

import types
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from whisperjav.batch.models import BatchOptions, ProcessResult
from whisperjav.batch.staging import QuietWindow, StagedQuietBatchRunner, StagingManifest
from whisperjav.modules.subtitle_pipeline.generators.anime_whisper import AnimeWhisperGenerator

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


class _FakeStagedRunner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def run(self, command: list[str], *, env=None, **_kwargs) -> ProcessResult:
        self.commands.append(list(command))
        if "whisperjav.main" in command:
            wav = Path(command[4])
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

    # Mock ffprobe duration inside discovery
    monkeypatch.setattr(
        "whisperjav.batch.discovery._probe_duration_seconds",
        lambda _p: 3600.0,
    )

    clock = [datetime(2026, 12, 3, 23, 30)]  # Pre-quiet daytime: allowed to pull
    extracted: list[Path] = []

    def fake_extract(src: Path, dst: Path) -> float:
        assert not qw.is_quiet(clock[0]), "Audio extraction must never run in quiet window!"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF-fake-wav")
        extracted.append(src)
        return 0.2

    qw = QuietWindow.parse("00:00-07:30")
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

    # 1. Pull before midnight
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

    # 3. Morning arrives (07:30): flush writes final SRTs to NAS and cleans up local staging!
    clock[0] = datetime(2026, 12, 4, 7, 30)
    written = staged.flush_writebacks(manifest)
    assert written == 1
    assert (nas_dir / "ABC-001.ja.pass1.srt").exists()
    assert (nas_dir / "ABC-001.ja.pass1.chinese.srt").exists()
    # Scratch files (.subtrans / whisperjav_run.json) must NEVER pollute NAS
    assert not list(nas_dir.glob("*.subtrans"))
    assert not (nas_dir / "whisperjav_run.json").exists()
    # Local staged WAV and work dir cleaned up
    assert not Path(item.staged_wav).exists()
    assert not Path(item.work_dir).exists()


def test_anime_whisper_generate_batch_duration_sorts_and_preserves_order() -> None:
    gen = AnimeWhisperGenerator(batch_size=2)
    seen_batch_lengths: list[list[int]] = []

    class _Features:
        def __init__(self, lengths):
            self.lengths = lengths

        def to(self, device=None, dtype=None):
            return self.lengths

    class _Processor:
        def __call__(self, waves, sampling_rate, return_tensors):
            lengths = [len(w) for w in waves]
            seen_batch_lengths.append(lengths)
            return types.SimpleNamespace(input_features=_Features(lengths))

        def batch_decode(self, ids, skip_special_tokens):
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

    # Unsorted durations: [4.0, 1.0, 3.0, 2.0]
    clips = [
        np.zeros(4000, dtype=np.float32),
        np.zeros(1000, dtype=np.float32),
        np.zeros(3000, dtype=np.float32),
        np.zeros(2000, dtype=np.float32),
    ]
    results = gen.generate_batch(clips, audio_durations=[4.0, 1.0, 3.0, 2.0])

    # Batches must have paired [1000, 2000] and [3000, 4000]
    assert seen_batch_lengths == [[1000, 2000], [3000, 4000]]
    # Returned results must preserve original caller order!
    assert [r.text for r in results] == ["len=4000", "len=1000", "len=3000", "len=2000"]


def test_amd_cli_routes_quiet_window_to_staged_runner(tmp_path: Path, monkeypatch) -> None:
    from whisperjav.batch import amd_cli

    captured: dict[str, object] = {}

    class _FakeQuietRunner:
        def __init__(self, roots, options, *, staging_dir, quiet_window, stage_target_hours):
            captured["roots"] = list(roots)
            captured["options"] = options
            captured["staging_dir"] = staging_dir
            captured["quiet_window"] = quiet_window
            captured["stage_target_hours"] = stage_target_hours

        def run(self) -> int:
            captured["ran"] = True
            return 0

    monkeypatch.setattr(amd_cli, "reexec_with_render_group_if_needed", lambda _a, *, env: None)
    monkeypatch.setattr(amd_cli, "StagedQuietBatchRunner", _FakeQuietRunner)

    code = amd_cli.main([
        str(tmp_path),
        "--quiet-window",
        "00:00-07:30",
        "--stage-target-hours",
        "140",
        "--staging-dir",
        str(tmp_path / "stage"),
    ])

    assert code == 0
    assert captured["ran"] is True
    assert captured["roots"] == [tmp_path]
    assert captured["staging_dir"] == tmp_path / "stage"
    assert captured["stage_target_hours"] == 140.0
    assert captured["quiet_window"] == QuietWindow.parse("00:00-07:30")
