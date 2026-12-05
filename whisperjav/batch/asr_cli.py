from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .dual_asr import DEFAULT_DUAL_ASR_MODEL
from .hardware import resolve_hardware_adapter
from .scheduler import BatchOptions
from .staging import (
    DEFAULT_HEARTBEAT_EVERY_VIDEOS,
    DEFAULT_STAGE_HI_HOURS,
    DEFAULT_STAGE_LO_HOURS,
    QuietWindow,
    StagedQuietBatchRunner,
    default_staging_dir,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="whisperjav-asr-batch",
        description=(
            "Cross-platform Dual-ASR batch daemon (Linux/AMD ROCm, Windows/Linux NVIDIA CUDA, CPU). "
            "Stages audio in batches, runs anime-whisper + kotoba-whisper Dual-ASR, and writes Japanese "
            "SRT + .dual_asr.json back to original directories without LLM translation."
        ),
    )
    parser.add_argument(
        "roots",
        nargs="+",
        type=Path,
        help="One or more actress/media directories to scan for videos.",
    )
    parser.add_argument(
        "--device-profile",
        choices=("auto", "amd-rocm", "cuda", "cpu"),
        default="auto",
        help="Hardware adapter profile (default: auto-detect; isolates ROCm/CUDA specifics in adapter layer).",
    )
    parser.add_argument(
        "--asr-mode",
        choices=("subprocess", "staged"),
        default="subprocess",
        help="Pass-1 WhisperJAV ASR execution mode (default: subprocess).",
    )
    parser.add_argument(
        "--asr-retries",
        type=int,
        default=2,
        help="Retries per video on ASR failure (default: 2).",
    )
    parser.add_argument(
        "--asr-cpu-workers",
        type=int,
        default=1,
        help="Concurrent CPU ASR workers when running on CPU (default: 1).",
    )
    parser.add_argument(
        "--max-video-minutes",
        type=float,
        default=230.0,
        help="Skip videos longer than this duration in minutes (default: 230).",
    )
    parser.add_argument(
        "--run-minutes",
        type=float,
        default=None,
        help="Optional runtime budget in minutes.",
    )
    parser.add_argument(
        "--max-consecutive-gpu-errors",
        type=int,
        default=3,
        help="Stop after N consecutive fatal GPU ASR errors (default: 3).",
    )
    parser.add_argument(
        "--dual-asr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stage 1B kotoba-whisper Dual-ASR on dialogue windows (default: enabled).",
    )
    parser.add_argument(
        "--dual-asr-model",
        type=str,
        default=DEFAULT_DUAL_ASR_MODEL,
        help=f"Secondary HuggingFace Whisper model for Stage 1B Dual-ASR (default: {DEFAULT_DUAL_ASR_MODEL}).",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Local staging cache directory (default: ~/.cache/whisperjav_staging).",
    )
    parser.add_argument(
        "--quiet-window",
        type=str,
        default=None,
        help="Optional local HH:MM-HH:MM window during which NAS reads/writes are blocked (e.g. 23:00-09:00).",
    )
    parser.add_argument(
        "--stage-hi-hours",
        type=float,
        default=DEFAULT_STAGE_HI_HOURS,
        help=f"High-watermark audio hours to pull per NAS wake-up (default: {DEFAULT_STAGE_HI_HOURS:g}).",
    )
    parser.add_argument(
        "--stage-lo-hours",
        type=float,
        default=DEFAULT_STAGE_LO_HOURS,
        help=f"Low-watermark audio hours that triggers next NAS pull (default: {DEFAULT_STAGE_LO_HOURS:g}).",
    )
    parser.add_argument(
        "--on-event-hook",
        "--on-actress-complete-hook",
        dest="on_event_hook",
        type=str,
        default=None,
        help="Shell command receiving JSON heartbeat/event payloads on stdin (e.g. scripts/notify_feishu_actress.py).",
    )
    parser.add_argument(
        "--heartbeat-every-videos",
        type=int,
        default=DEFAULT_HEARTBEAT_EVERY_VIDEOS,
        help=f"Send progress heartbeat after N newly completed videos (0 to disable, default: {DEFAULT_HEARTBEAT_EVERY_VIDEOS}).",
    )
    parser.add_argument(
        "--duration-catalog",
        type=Path,
        default=None,
        help="Optional JSON catalog mapping directory names to estimated audio hours for ETA.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream subprocess ASR output directly to terminal.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv if argv is not None else sys.argv[1:])
    args = parse_args(raw_argv)
    adapter = resolve_hardware_adapter(args.device_profile, env=os.environ)
    adapter.maybe_reexec(raw_argv, env=os.environ)
    adapter.prepare_process_env(os.environ)

    quiet_window = QuietWindow.parse(args.quiet_window) if args.quiet_window else None
    staging_dir = args.staging_dir or default_staging_dir(os.environ)
    options = BatchOptions(
        root=args.roots[0],
        translate_workers=1,
        translation_queue_size=1,
        asr_retries=args.asr_retries,
        asr_mode=args.asr_mode,
        asr_cpu_workers=args.asr_cpu_workers,
        translation_retries=0,
        max_video_minutes=float(args.max_video_minutes),
        run_minutes=float(args.run_minutes) if args.run_minutes is not None else None,
        max_consecutive_gpu_errors=args.max_consecutive_gpu_errors,
        stream=args.stream,
    )
    return StagedQuietBatchRunner(
        args.roots,
        options,
        staging_dir=staging_dir,
        quiet_window=quiet_window,
        hi_watermark_hours=args.stage_hi_hours,
        lo_watermark_hours=args.stage_lo_hours,
        on_actress_complete_hook=args.on_event_hook,
        heartbeat_every_videos=args.heartbeat_every_videos,
        offpeak_translate=False,
        duration_catalog_path=args.duration_catalog,
        enable_dual_asr=args.dual_asr,
        dual_asr_model=args.dual_asr_model,
        asr_only=True,
        hardware_adapter=adapter,
    ).run()


if __name__ == "__main__":
    raise SystemExit(main())
