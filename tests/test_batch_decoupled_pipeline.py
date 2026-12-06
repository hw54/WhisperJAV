from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from whisperjav.batch.agy_translate import (
    AgyQuota,
    AgyQuotaExhaustedError,
    MovieTranslationResult,
    TranslationTarget,
    parse_agy_reset_time,
)
from whisperjav.batch.feishu_hook import format_heartbeat_report
from whisperjav.batch.hardware import (
    AmdRocmAdapter,
    CpuAdapter,
    NvidiaCudaAdapter,
    detect_hardware_profile,
    resolve_hardware_adapter,
)
from whisperjav.batch.staging import QuietWindow
from whisperjav.batch.translate_daemon import StagedTranslationDaemon


def test_hardware_adapter_isolates_amd_from_win_cuda():
    # Windows + NVIDIA CUDA must NEVER get AMD/ROCm env vars
    prof = detect_hardware_profile(
        platform_name="win32",
        env={},
        kfd_exists=False,
        nvidia_smi_path=r"C:\Windows\System32\nvidia-smi.exe",
    )
    assert prof == "nvidia-cuda"
    cuda_adapter = resolve_hardware_adapter(prof)
    assert isinstance(cuda_adapter, NvidiaCudaAdapter)
    env: dict[str, str] = {"PATH": ""}
    cuda_adapter.prepare_process_env(env)
    assert "HSA_OVERRIDE_GFX_VERSION" not in env
    assert "AMD_SERIALIZE_KERNEL" not in env
    assert "ORT_MIGRAPHX_MODEL_CACHE_PATH" not in env
    assert cuda_adapter.dual_asr_attn_implementation() == "sdpa"
    assert cuda_adapter.gpu_retry_env(env) is None
    assert "HSA_OVERRIDE_GFX_VERSION" not in cuda_adapter.dual_asr_env({})

    # Linux + AMD ROCm keeps all AMD specifics strictly inside AmdRocmAdapter
    amd_prof = detect_hardware_profile(
        platform_name="linux",
        env={},
        kfd_exists=True,
        nvidia_smi_path=None,
    )
    assert amd_prof == "amd-rocm"
    amd_adapter = resolve_hardware_adapter(amd_prof)
    assert isinstance(amd_adapter, AmdRocmAdapter)
    amd_env: dict[str, str] = {"PATH": ""}
    amd_adapter.prepare_process_env(amd_env)
    assert amd_env["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"
    assert amd_adapter.dual_asr_attn_implementation() == "eager"
    retry = amd_adapter.gpu_retry_env({})
    assert retry is not None and retry[0]["AMD_SERIALIZE_KERNEL"] == "3"

    assert isinstance(resolve_hardware_adapter("cpu"), CpuAdapter)


def test_feishu_asr_only_hides_token_cost_and_translate_stage():
    payload = {
        "pipeline_role": "asr",
        "event": "actress_complete",
        "actress": "椎名心春",
        "completed_at": "2026-12-05 12:30:00",
        "counts": {"written_back": 10, "completed_no_subtitles": 0, "failed_asr": 0, "failed_translation": 0, "stage_errors": 0},
        "total_video_hours": 20.0,
        "total_asr_seconds": 7200.0,
        "total_translation_seconds": 0.0,
        "usage": {},
        "overall_progress": {
            "completed_actresses": 1,
            "total_actresses": 10,
            "total_videos": 100,
            "pending_pull": 70,
            "staged": 15,
            "pending_translate": 0,
            "pending_writeback": 5,
            "written_back": 10,
            "asr_done_total": 15,
            "failed_total": 0,
        },
        "pool_status": {"staged_hours": 30.0, "hi_watermark_hours": 300.0, "lo_watermark_hours": 150.0, "quiet_active": False, "peak_active": False},
        "errors": [],
    }
    msg = format_heartbeat_report(payload)
    assert "[WhisperJAV ASR]" in msg
    assert "女优双 ASR 日文回写完成" in msg
    assert "Token" not in msg
    assert "翻译费用" not in msg
    assert "待翻译" not in msg
    assert "待拉取 70 → 待转录 15 → 待回写 5 → 已回写 10" in msg


def test_parse_agy_reset_time_supports_utc_iso_and_local_cst():
    tz8 = timezone(timedelta(hours=8))
    ref = datetime(2026, 12, 5, 12, 0, tzinfo=tz8)
    dt_utc = parse_agy_reset_time("2026-12-05T07:01:15Z", now=ref)
    assert dt_utc is not None
    assert dt_utc.hour == 15 and dt_utc.minute == 1

    dt_cst = parse_agy_reset_time("2026-12-05 15:01 CST", now=ref)
    assert dt_cst is not None
    assert dt_cst.hour == 15 and dt_cst.minute == 1

    assert parse_agy_reset_time("1970-01-01T00:00:00Z", now=ref) is None


def test_translation_daemon_upgrades_deepseek_respects_quiet_and_quota_resume(tmp_path: Path):
    nas_actress = tmp_path / "NAS" / "椎名心春"
    m1 = nas_actress / "MOVIE-1"
    m2 = nas_actress / "MOVIE-2"
    m3 = nas_actress / "MOVIE-3"
    for d in (m1, m2, m3):
        d.mkdir(parents=True)

    # MOVIE-1: has Dual-ASR + old DeepSeek .chinese.srt (NO .agy_meta.json) + .nfo -> MUST upgrade, backup .deepseek.bak, and dual-write summary + NFO!
    (m1 / "MOVIE-1.dual_asr.json").write_text('{"schema_version": 1, "items": [{"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "おはよう", "asr2": "おはよう", "cer": 0, "dist": 0}]}', encoding="utf-8")
    (m1 / "MOVIE-1.ja.pass1.chinese.srt").write_text("OLD_DEEPSEEK_SUB\n", encoding="utf-8")
    (m1 / "MOVIE-1.nfo").write_text("<?xml version='1.0' encoding='utf-8'?>\n<movie><title>M1</title><plot>原始剧情简介</plot></movie>\n", encoding="utf-8")

    # MOVIE-2: new Dual-ASR without Chinese SRT -> MUST translate
    (m2 / "MOVIE-2.dual_asr.json").write_text('{"schema_version": 1, "items": [{"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "こんばんは", "asr2": "こんばんは", "cer": 0, "dist": 0}]}', encoding="utf-8")

    # MOVIE-3: already translated by agy (.agy_meta.json exists) -> MUST skip!
    (m3 / "MOVIE-3.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")
    (m3 / "MOVIE-3.ja.pass1.chinese.srt").write_text("ALREADY_AGY\n", encoding="utf-8")
    (m3 / "MOVIE-3.ja.pass1.chinese.srt.agy_meta.json").write_text('{"status": "ok"}', encoding="utf-8")

    tz8 = timezone(timedelta(hours=8))
    clock = [datetime(2026, 12, 5, 22, 50, tzinfo=tz8)]  # 10 min before 23:00 quiet window!
    events: list[dict] = []

    def fake_now():
        return clock[0]

    def fake_sleep(sec: float):
        clock[0] = clock[0] + timedelta(seconds=sec)

    quota_calls = {"n": 0}
    exhausted_once = {"done": False}

    def fake_quota():
        quota_calls["n"] += 1
        # During sleep, quota resets once clock passes 03:00
        if exhausted_once["done"] and clock[0] < datetime(2026, 12, 6, 3, 0, tzinfo=tz8):
            return AgyQuota(
                gemini_weekly_pct=90,
                gemini_five_hour_pct=3,
                gemini_five_hour_reset="2026-12-06 03:00 CST",
            )
        return AgyQuota(
            gemini_weekly_pct=90,
            gemini_five_hour_pct=80,
            gemini_five_hour_reset="2026-12-06 08:00 CST",
        )

    def fake_translate(tgt: TranslationTarget, **kwargs) -> MovieTranslationResult:
        # Movie 1 finishes right at 23:05 (inside quiet window -> MUST NOT write back to NAS yet!)
        if tgt.video_stem == "MOVIE-1":
            clock[0] = datetime(2026, 12, 5, 23, 5, tzinfo=tz8)
            assert kwargs.get("write_summary") is True
            assert kwargs.get("update_nfo") is False  # NEVER touch NAS NFO inside local translate turn
            tgt.output_zh_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nAGY_MOVIE_1\n", encoding="utf-8")
            tgt.output_zh_srt.with_name(f"{tgt.output_zh_srt.name}.agy_meta.json").write_text('{"status":"ok"}', encoding="utf-8")
            tgt.output_zh_srt.with_name("MOVIE-1.summary.txt").write_text("【剧情总览】\n测试剧情1\n", encoding="utf-8")
            return MovieTranslationResult(
                video_stem="MOVIE-1", source_kind="dual_asr", status="ok",
                output_zh_srt=str(tgt.output_zh_srt), total_cues=1, elapsed_sec=10.0, nominal_cny=0.5,
            )
        # Movie 2 hits 5-hour quota on first attempt, then succeeds after daemon sleeps until 03:00 reset!
        if not exhausted_once["done"]:
            exhausted_once["done"] = True
            raise AgyQuotaExhaustedError(
                "5小时限额已触及保护阈值（剩余 3% <= 5%）",
                quota=AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=3, gemini_five_hour_reset="2026-12-06 03:00 CST"),
            )
        # After quota recovery at 03:02 (still in quiet window!), verify MOVIE-1 STILL hasn't touched NAS SRT or NFO!
        assert (m1 / "MOVIE-1.ja.pass1.chinese.srt").read_text(encoding="utf-8") == "OLD_DEEPSEEK_SUB\n"
        assert "测试剧情1" not in (m1 / "MOVIE-1.nfo").read_text(encoding="utf-8")
        # Advance to 09:05 (quiet window ended!) when Movie 2 finishes so writeback flushes both!
        clock[0] = datetime(2026, 12, 6, 9, 5, tzinfo=tz8)
        tgt.output_zh_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nAGY_MOVIE_2\n", encoding="utf-8")
        tgt.output_zh_srt.with_name(f"{tgt.output_zh_srt.name}.agy_meta.json").write_text('{"status":"ok"}', encoding="utf-8")
        return MovieTranslationResult(
            video_stem="MOVIE-2", source_kind="dual_asr", status="ok",
            output_zh_srt=str(tgt.output_zh_srt), total_cues=1, elapsed_sec=12.0, nominal_cny=0.6,
        )

    daemon = StagedTranslationDaemon(
        [nas_actress],
        staging_dir=tmp_path / "tx_staging",
        quiet_window=QuietWindow.parse("23:00-09:00"),
        upgrade_deepseek=True,
        workers=1,
        writeback_batch_size=30,
        heartbeat_every_videos=2,  # trigger milestone after 2 movies
        quota_resume_margin_sec=60.0,
        quota_recheck_sec=60.0,
        once=False,
        on_event=events.append,
        quota_fn=fake_quota,
        translate_fn=fake_translate,
        now_fn=fake_now,
        sleep_fn=fake_sleep,
        log_fn=lambda _: None,
    )

    # Stop daemon loop cleanly once queue is drained in daytime
    orig_sleep = daemon.sleep_fn

    def stop_when_idle(sec: float):
        if (m2 / "MOVIE-2.ja.pass1.chinese.srt").is_file():
            raise SystemExit(0)
        orig_sleep(sec)

    daemon.sleep_fn = stop_when_idle
    with pytest.raises(SystemExit):
        daemon.run()

    # Verify A1: MOVIE-1 upgraded + backed up old DeepSeek; MOVIE-2 written; MOVIE-3 untouched
    assert (m1 / "MOVIE-1.ja.pass1.chinese.srt").read_text(encoding="utf-8").strip().endswith("AGY_MOVIE_1")
    assert (m1 / "MOVIE-1.ja.pass1.chinese.srt.deepseek.bak").read_text(encoding="utf-8") == "OLD_DEEPSEEK_SUB\n"
    assert (m1 / "MOVIE-1.ja.pass1.chinese.srt.agy_meta.json").is_file()
    assert "测试剧情1" in (m1 / "MOVIE-1.summary.txt").read_text(encoding="utf-8")
    nfo_after = (m1 / "MOVIE-1.nfo").read_text(encoding="utf-8")
    assert "原始剧情简介" in nfo_after and "测试剧情1" in nfo_after and "--- 字幕分场摘要 ---" in nfo_after
    assert (m2 / "MOVIE-2.ja.pass1.chinese.srt").read_text(encoding="utf-8").strip().endswith("AGY_MOVIE_2")
    assert (m3 / "MOVIE-3.ja.pass1.chinese.srt").read_text(encoding="utf-8") == "ALREADY_AGY\n"

    # Verify full lifecycle Feishu events & formatting
    ev_names = [e["event"] for e in events]
    assert "tx_pull_completed" in ev_names
    assert "tx_quiet_pause" in ev_names
    assert "tx_quota_pause" in ev_names
    assert "tx_quota_resume" in ev_names
    assert "tx_progress_milestone" in ev_names
    assert "tx_writeback_completed" in ev_names
    assert "tx_actress_complete" in ev_names

    for ev in events:
        rendered = format_heartbeat_report(ev)
        assert "[WhisperJAV 翻译]" in rendered


def test_translation_daemon_parallel_workers_and_dual_asr_only_archive_root(tmp_path: Path):
    import threading
    import time

    av_root = tmp_path / "AV"
    # 2 dual-asr movies under actress A, 1 dual-asr movie under actress B, 1 legacy single-asr movie (MUST skip!)
    d1 = av_root / "椎名心春" / "2025" / "M-001"
    d2 = av_root / "椎名心春" / "2025" / "M-002"
    d3 = av_root / "宮下玲奈" / "2025" / "M-003"
    d4 = av_root / "A已引退" / "星野遥" / "2015" / "OLD-001"
    hidden = av_root / "A已引退" / "星野遥" / ".whisperjav_batch"
    for d in (d1, d2, d3, d4, hidden):
        d.mkdir(parents=True)

    for stem, d in (("M-001", d1), ("M-002", d2), ("M-003", d3)):
        (d / f"{stem}.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")
        (d / f"{stem}.nfo").write_text(f"<?xml version='1.0' encoding='utf-8'?><movie><plot>ORIG {stem}</plot></movie>", encoding="utf-8")
    # Legacy single-ASR without .dual_asr.json -> MUST be ignored when dual_asr_only=True
    (d4 / "OLD-001.ja.pass1.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nあ\n", encoding="utf-8")
    # Hidden batch dir -> MUST be pruned during os.walk
    (hidden / "GHOST.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")

    in_flight_lock = threading.Lock()
    state = {"cur": 0, "peak": 0}

    def fake_translate(tgt: TranslationTarget, **kwargs) -> MovieTranslationResult:
        with in_flight_lock:
            state["cur"] += 1
            state["peak"] = max(state["peak"], state["cur"])
        time.sleep(0.05)
        tgt.output_zh_srt.write_text(f"1\n00:00:01,000 --> 00:00:02,000\nZH-{tgt.video_stem}\n", encoding="utf-8")
        tgt.output_zh_srt.with_name(f"{tgt.output_zh_srt.name}.agy_meta.json").write_text('{"status":"ok"}', encoding="utf-8")
        tgt.output_zh_srt.with_name(f"{tgt.video_stem}.summary.txt").write_text(f"【剧情总览】\nSUM-{tgt.video_stem}\n", encoding="utf-8")
        with in_flight_lock:
            state["cur"] -= 1
        return MovieTranslationResult(
            video_stem=tgt.video_stem, source_kind="dual_asr", status="ok",
            output_zh_srt=str(tgt.output_zh_srt), total_cues=1, elapsed_sec=1.0, nominal_cny=0.2,
        )

    events: list[dict] = []
    daemon = StagedTranslationDaemon(
        [av_root],
        staging_dir=tmp_path / "tx_staging",
        quiet_window=None,
        dual_asr_only=True,
        workers=3,
        once=True,
        on_event=events.append,
        quota_fn=lambda: AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=85),
        translate_fn=fake_translate,
        log_fn=lambda _: None,
    )
    assert daemon.run() == 0
    assert state["peak"] >= 2  # proved genuine concurrent execution!
    assert not (d4 / "OLD-001.ja.pass1.chinese.srt").exists()
    assert not (hidden / "GHOST.ja.pass1.chinese.srt").exists()
    for stem, d in (("M-001", d1), ("M-002", d2), ("M-003", d3)):
        assert f"ZH-{stem}" in (d / f"{stem}.ja.pass1.chinese.srt").read_text(encoding="utf-8")
        assert f"SUM-{stem}" in (d / f"{stem}.summary.txt").read_text(encoding="utf-8")
        nfo_txt = (d / f"{stem}.nfo").read_text(encoding="utf-8")
        assert f"ORIG {stem}" in nfo_txt and f"SUM-{stem}" in nfo_txt
    actress_done = {e["detail"]["actress"] for e in events if e["event"] == "tx_actress_complete"}
    assert actress_done == {"椎名心春", "宮下玲奈"}

