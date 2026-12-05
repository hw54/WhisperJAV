from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path

from . import cli as batch_cli
from .dual_asr import DEFAULT_DUAL_ASR_MODEL
from .hardware import AmdRocmAdapter
from .models import BatchOptions
from .story_polish import DEFAULT_POLISH_MODEL
from .staging import (
    DEFAULT_HEARTBEAT_EVERY_VIDEOS,
    DEFAULT_OFFPEAK_LEAD_MINUTES,
    DEFAULT_STAGE_HI_HOURS,
    DEFAULT_STAGE_LO_HOURS,
    QuietWindow,
    StagedQuietBatchRunner,
    default_staging_dir,
)

AMD_GFX_OVERRIDE = "11.0.0"
AMD_SERIALIZE_KERNEL = "0"
MIGRAPHX_MODEL_CACHE_ENV = "ORT_MIGRAPHX_MODEL_CACHE_PATH"
MIGRAPHX_MODEL_CACHE_SUBDIR = Path("whisperjav") / "migraphx"
AMD_DEFAULT_ASR_RETRIES = 2
AMD_DEFAULT_ASR_MODE = "subprocess"
AMD_DEFAULT_ASR_CPU_WORKERS = 1
AMD_DEFAULT_TRANSLATE_WORKERS = 20
AMD_TRANSLATION_QUEUE_AHEAD = 1
_REEXEC_MARKER = "WHISPERJAV_AMD_BATCH_SG"
_KFD_DEVICE = "/dev/kfd"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AMD APU one-command batch transcription and translation."
    )
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--max-video-minutes", type=_max_video_minutes)
    parser.add_argument("--run-minutes", type=_run_minutes)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument(
        "--asr-mode",
        choices=("subprocess", "staged"),
        default=AMD_DEFAULT_ASR_MODE,
    )
    parser.add_argument(
        "--asr-retries",
        type=_nonnegative_int,
        default=AMD_DEFAULT_ASR_RETRIES,
    )
    parser.add_argument(
        "--asr-cpu-workers",
        type=_positive_int,
        default=AMD_DEFAULT_ASR_CPU_WORKERS,
    )
    parser.add_argument(
        "--translate-workers",
        type=_translate_workers,
        default=AMD_DEFAULT_TRANSLATE_WORKERS,
    )
    parser.add_argument("--translation-queue-size", type=_positive_int)
    parser.add_argument("--max-consecutive-gpu-errors", type=_nonnegative_int)
    parser.add_argument(
        "--quiet-window",
        type=str,
        default=None,
        help="Daily local quiet window HH:MM-HH:MM (e.g. 23:00-09:00) with zero NAS I/O via local NVMe staging.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Local NVMe staging directory for pipelined pull pool + offline crunch + post-pull writeback.",
    )
    parser.add_argument(
        "--stage-hi-hours",
        "--stage-target-hours",
        dest="stage_hi_hours",
        type=float,
        default=DEFAULT_STAGE_HI_HOURS,
        help=f"Pull pool high watermark in video hours on local NVMe (default: {DEFAULT_STAGE_HI_HOURS}).",
    )
    parser.add_argument(
        "--stage-lo-hours",
        type=float,
        default=None,
        help=(
            f"Pull pool low watermark in video hours that triggers a NAS refill up to high watermark "
            f"(default: {DEFAULT_STAGE_LO_HOURS} when hi >= {DEFAULT_STAGE_HI_HOURS}, else hi/2)."
        ),
    )
    parser.add_argument(
        "--on-event-hook",
        "--on-actress-complete-hook",
        dest="on_actress_complete_hook",
        type=str,
        default=None,
        help="Shell command invoked with JSON heartbeat/event payload on stdin (actress_complete, pull, quiet/peak transitions, progress milestones).",
    )
    parser.add_argument(
        "--heartbeat-every-videos",
        type=_nonnegative_int,
        default=DEFAULT_HEARTBEAT_EVERY_VIDEOS,
        help=f"Send a progress heartbeat after N newly completed videos since the last heartbeat (0 to disable, default: {DEFAULT_HEARTBEAT_EVERY_VIDEOS}).",
    )
    parser.add_argument(
        "--offpeak-translate",
        action="store_true",
        help="Defer DeepSeek translation submissions during weekday peak hours (Mon-Fri 09:00-12:00 & 14:00-18:00 BJT).",
    )
    parser.add_argument(
        "--offpeak-lead-minutes",
        type=_nonnegative_int,
        default=DEFAULT_OFFPEAK_LEAD_MINUTES,
        help=f"Stop dispatching new translations N minutes before peak starts (default: {DEFAULT_OFFPEAK_LEAD_MINUTES}).",
    )
    parser.add_argument(
        "--duration-catalog",
        type=Path,
        default=None,
        help="Optional local JSON catalog mapping actress directory names to estimated audio hours (avoids NAS scans for ETA).",
    )
    parser.add_argument(
        "--dual-asr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage 1B GPU FP16 kotoba-whisper-v2.0 on non-moan dialogue windows after anime-whisper (default: enabled).",
    )
    parser.add_argument(
        "--dual-asr-model",
        type=str,
        default=DEFAULT_DUAL_ASR_MODEL,
        help=f"Secondary HuggingFace Whisper model for Stage 1B Dual-ASR (default: {DEFAULT_DUAL_ASR_MODEL}).",
    )
    parser.add_argument(
        "--polish-model",
        type=str,
        default=DEFAULT_POLISH_MODEL,
        help=f"DeepSeek model for Stage 4 sparse cached 2-pass chief-editor polish (default: {DEFAULT_POLISH_MODEL}).",
    )
    parser.add_argument(
        "--asr-only",
        action="store_true",
        help="Run Dual-ASR only and output Japanese SRT + .dual_asr.json (local archive + NAS writeback), skipping LLM translation.",
    )
    return parser.parse_args(argv)


def configure_amd_rocm_environment(
    env: MutableMapping[str, str],
    *,
    python_bin: Path | None = None,
) -> None:
    bin_dir = python_bin or Path(sys.executable).resolve().parent
    _prepend_path(env, str(bin_dir))
    env["HSA_OVERRIDE_GFX_VERSION"] = AMD_GFX_OVERRIDE
    # PyTorch 2.11+rocm7.2 runs faster with async kernels (0); GPU-fatal retries
    # automatically escalate to AMD_SERIALIZE_KERNEL=3 inside the scheduler.
    env.setdefault("AMD_SERIALIZE_KERNEL", AMD_SERIALIZE_KERNEL)
    env["PYTHONFAULTHANDLER"] = "1"
    cache_path = env.get(MIGRAPHX_MODEL_CACHE_ENV)
    if cache_path is None:
        cache_path = _default_migraphx_model_cache_path(env)
        env[MIGRAPHX_MODEL_CACHE_ENV] = cache_path
    if cache_path:
        Path(cache_path).expanduser().mkdir(parents=True, exist_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv if argv is not None else sys.argv[1:])
    reexec_with_render_group_if_needed(raw_argv, env=os.environ)
    args = parse_args(raw_argv)
    configure_amd_rocm_environment(os.environ)
    if args.quiet_window is not None or args.staging_dir is not None:
        quiet_window = QuietWindow.parse(args.quiet_window) if args.quiet_window else None
        staging_dir = args.staging_dir or default_staging_dir(os.environ)
        options = BatchOptions(
            root=args.roots[0],
            translate_workers=args.translate_workers,
            translation_queue_size=(
                args.translation_queue_size
                or args.translate_workers + AMD_TRANSLATION_QUEUE_AHEAD
            ),
            asr_retries=args.asr_retries,
            asr_mode=args.asr_mode,
            asr_cpu_workers=args.asr_cpu_workers,
            translation_retries=2,
            max_video_minutes=(
                float(args.max_video_minutes)
                if args.max_video_minutes is not None
                else 230.0
            ),
            run_minutes=float(args.run_minutes) if args.run_minutes is not None else None,
            max_consecutive_gpu_errors=(
                args.max_consecutive_gpu_errors
                if args.max_consecutive_gpu_errors is not None
                else 3
            ),
            stream=args.stream,
        )
        return StagedQuietBatchRunner(
            args.roots,
            options,
            staging_dir=staging_dir,
            quiet_window=quiet_window,
            hi_watermark_hours=args.stage_hi_hours,
            lo_watermark_hours=args.stage_lo_hours,
            on_actress_complete_hook=args.on_actress_complete_hook,
            heartbeat_every_videos=args.heartbeat_every_videos,
            offpeak_translate=args.offpeak_translate,
            offpeak_lead_minutes=args.offpeak_lead_minutes,
            duration_catalog_path=args.duration_catalog,
            enable_dual_asr=args.dual_asr,
            dual_asr_model=args.dual_asr_model,
            polish_model=args.polish_model,
            asr_only=args.asr_only,
            hardware_adapter=AmdRocmAdapter(),
        ).run()

    batch_args = [
        *(str(root) for root in args.roots),
        "--asr-retries",
        str(args.asr_retries),
        "--asr-mode",
        args.asr_mode,
        "--asr-cpu-workers",
        str(args.asr_cpu_workers),
        "--translation-retries",
        "2",
        "--translate-workers",
        str(args.translate_workers),
        "--translation-queue-size",
        str(
            args.translation_queue_size
            or args.translate_workers + AMD_TRANSLATION_QUEUE_AHEAD
        ),
    ]
    if args.max_video_minutes is not None:
        batch_args.extend(["--max-video-minutes", args.max_video_minutes])
    if args.run_minutes is not None:
        batch_args.extend(["--run-minutes", args.run_minutes])
    if args.max_consecutive_gpu_errors is not None:
        batch_args.extend(
            ["--max-consecutive-gpu-errors", str(args.max_consecutive_gpu_errors)]
        )
    if args.stream:
        batch_args.append("--stream")
    return batch_cli.main(batch_args)


def _prepend_path(env: MutableMapping[str, str], path: str) -> None:
    parts = [part for part in env.get("PATH", "").split(os.pathsep) if part]
    env["PATH"] = os.pathsep.join([path, *[part for part in parts if part != path]])


def _max_video_minutes(value: str) -> str:
    return _nonnegative_minutes(value, "--max-video-minutes")


def _run_minutes(value: str) -> str:
    return _nonnegative_minutes(value, "--run-minutes")


def _nonnegative_minutes(value: str, option: str) -> str:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{option} must be a number") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"{option} must be at least 0")
    return value


def _translate_workers(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--translate-workers must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("--translate-workers must be at least 1")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be at least 0")
    return parsed


def _default_migraphx_model_cache_path(env: MutableMapping[str, str]) -> str:
    cache_home = env.get("XDG_CACHE_HOME")
    if cache_home:
        return str(Path(cache_home) / MIGRAPHX_MODEL_CACHE_SUBDIR)

    home = env.get("HOME")
    if home:
        return str(Path(home) / ".cache" / MIGRAPHX_MODEL_CACHE_SUBDIR)

    return str(Path.home() / ".cache" / MIGRAPHX_MODEL_CACHE_SUBDIR)


def reexec_with_render_group_if_needed(
    argv: Sequence[str],
    *,
    env: MutableMapping[str, str],
) -> None:
    if env.get(_REEXEC_MARKER) == "1":
        return
    if os.access(_KFD_DEVICE, os.R_OK | os.W_OK):
        return
    if shutil.which("sg") is None:
        raise RuntimeError(
            "/dev/kfd is not readable/writable and the sg command is unavailable. "
            "Run from a session with render group access."
        )

    reexec_env = dict(env)
    configure_amd_rocm_environment(reexec_env)
    reexec_env[_REEXEC_MARKER] = "1"
    command = shlex.join([sys.executable, "-m", "whisperjav.batch.amd_cli", *argv])
    os.execvpe("sg", ["sg", "render", "-c", command], reexec_env)


if __name__ == "__main__":
    raise SystemExit(main())
