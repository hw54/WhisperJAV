from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .commands import (
    build_asr_command,
    build_translation_command,
    build_translation_env,
)
from . import discovery as batch_discovery
from .discovery import (
    classify_video,
    discover_media_files,
    is_complete_translation_srt,
    is_valid_srt,
)
from .models import BatchOptions, ProcessResult
from .name_glossary import (
    DEFAULT_PROFILE_CACHE_NAME,
    ActressProfileCache,
    repair_and_build_glossary,
)
from .dual_asr import (
    DEFAULT_DUAL_ASR_ARCHIVE_SUBDIR,
    DEFAULT_DUAL_ASR_MARKER,
    DEFAULT_DUAL_ASR_MODEL,
    DEFAULT_DUAL_ASR_NAS_SUFFIX,
    archive_dual_asr_artifact,
    build_dual_asr_command,
    load_dual_asr_alignment,
    write_direct_dual_ja_srt,
)
from .hardware import HardwareAdapter, resolve_hardware_adapter
from .story_polish import (
    DEFAULT_EDGE_MODEL,
    DEFAULT_POLISH_MODEL,
    build_story_card_and_repair_roles,
    clean_leaked_context_tags_in_srt,
    load_speaker_tags_from_marker,
    run_ja_asr_phonetic_doctor,
    whole_movie_sparse_polish,
    write_speaker_tagged_ja_srt,
)
from .nfo import extract_metadata_from_nfo, find_nfo_for_video
from .runners import SubprocessRunner
from .scheduler import (
    NO_SUBTITLES_REASON,
    _is_empty_srt,
    _is_fatal_gpu_asr_error,
    _is_interrupted_return_code,
)
from ..translate.usage import (
    UsageAccumulator,
    is_deepseek_peak,
    seconds_until_deepseek_offpeak,
    usage_sidecar_path,
)

DEFAULT_STAGING_SUBDIR = Path("whisperjav_staging")
DEFAULT_STAGE_HI_HOURS = 300.0
DEFAULT_STAGE_LO_HOURS = 150.0
DEFAULT_STAGE_TARGET_HOURS = DEFAULT_STAGE_HI_HOURS
DEFAULT_QUIET_LEAD_MINUTES = 5
DEFAULT_PRE_QUIET_TOPUP_MINUTES = 60
DEFAULT_NAS_POLL_INTERVAL = 30.0
DEFAULT_OFFPEAK_LEAD_MINUTES = 5
DEFAULT_HEARTBEAT_EVERY_VIDEOS = 10
DEFAULT_DURATION_CATALOG_NAME = "duration_catalog.json"
DEFAULT_FALLBACK_ASR_SPEED = 10.0
_PENDING_ITEM_STATUSES = ("staged", "asr_done", "translated", "completed_no_subtitles")
_EXISTING_SUBTITLE_SKIP_REASONS = ("skip_translated", "skip_external_subtitle", "completed_no_subtitles")
_MAX_HOOK_RETRIES = 3


@dataclass(frozen=True)
class QuietWindow:
    """Daily local-time window during which all NAS I/O is strictly forbidden."""

    start_minute: int  # 0..1439
    end_minute: int  # 0..1439
    lead_minutes: int = DEFAULT_QUIET_LEAD_MINUTES
    pre_quiet_topup_minutes: int = DEFAULT_PRE_QUIET_TOPUP_MINUTES

    @classmethod
    def parse(cls, spec: str, *, lead_minutes: int = DEFAULT_QUIET_LEAD_MINUTES) -> QuietWindow:
        parts = spec.strip().split("-")
        if len(parts) != 2:
            raise ValueError(f"quiet window must be HH:MM-HH:MM, got: {spec!r}")
        start_m = _parse_hhmm(parts[0])
        end_m = _parse_hhmm(parts[1])
        if start_m == end_m:
            raise ValueError("quiet window start and end cannot be identical")
        return cls(start_minute=start_m, end_minute=end_m, lead_minutes=lead_minutes)

    def _in_range(self, minute_of_day: int, start: int, end: int) -> bool:
        if start < end:
            return start <= minute_of_day < end
        # Wraps past midnight (e.g., 23:00 -> 09:00)
        return minute_of_day >= start or minute_of_day < end

    def is_quiet(self, now: datetime) -> bool:
        m = now.hour * 60 + now.minute
        return self._in_range(m, self.start_minute, self.end_minute)

    def is_nas_pull_blocked(self, now: datetime) -> bool:
        m = now.hour * 60 + now.minute
        blocked_start = (self.start_minute - self.lead_minutes) % 1440
        return self._in_range(m, blocked_start, self.end_minute)

    def is_pre_quiet_topup(self, now: datetime) -> bool:
        if self.is_nas_pull_blocked(now):
            return False
        m = now.hour * 60 + now.minute
        topup_start = (self.start_minute - self.lead_minutes - self.pre_quiet_topup_minutes) % 1440
        blocked_start = (self.start_minute - self.lead_minutes) % 1440
        return self._in_range(m, topup_start, blocked_start)

    def seconds_until_end(self, now: datetime) -> float:
        if not self.is_quiet(now):
            return 0.0
        target = now.replace(
            hour=self.end_minute // 60,
            minute=self.end_minute % 60,
            second=0,
            microsecond=0,
        )
        if target <= now:
            target += timedelta(days=1)
        return max(1.0, (target - now).total_seconds())

    def seconds_until_pull_resume(self, now: datetime) -> float:
        if not self.is_nas_pull_blocked(now):
            return 0.0
        target = now.replace(
            hour=self.end_minute // 60,
            minute=self.end_minute % 60,
            second=0,
            microsecond=0,
        )
        if target <= now:
            target += timedelta(days=1)
        return max(1.0, (target - now).total_seconds())


def _parse_hhmm(raw: str) -> int:
    text = raw.strip()
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"expected HH:MM, got: {raw!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"invalid HH:MM value: {raw!r}")
    return hour * 60 + minute


@dataclass
class StagedItem:
    item_id: str
    root: str
    video_path: str
    video_stem: str
    duration_seconds: float
    staged_wav: str
    work_dir: str
    local_ja_srt: str
    local_zh_srt: str
    actresses: list[str] = field(default_factory=list)
    movie_title: str | None = None
    movie_plot: str | None = None
    movie_tags: list[str] = field(default_factory=list)
    status: str = "staged"
    error: str | None = None
    asr_seconds: float = 0.0
    translation_seconds: float = 0.0
    no_subtitles: bool = False
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_cny: float = 0.0
    usage_tracked: bool = False


@dataclass
class StagingManifest:
    roots: list[str] = field(default_factory=list)
    items: dict[str, StagedItem] = field(default_factory=dict)
    exhausted_roots: list[str] = field(default_factory=list)
    skipped_videos: dict[str, str] = field(default_factory=dict)
    notified_roots: list[str] = field(default_factory=list)
    videos_since_last_heartbeat: int = 0

    @classmethod
    def load(cls, path: Path) -> StagingManifest:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        known_fields = set(StagedItem.__dataclass_fields__)
        items = {
            item_id: StagedItem(**{k: v for k, v in payload.items() if k in known_fields})
            for item_id, payload in (raw.get("items") or {}).items()
        }
        return cls(
            roots=list(raw.get("roots") or []),
            items=items,
            exhausted_roots=list(raw.get("exhausted_roots") or []),
            skipped_videos=dict(raw.get("skipped_videos") or {}),
            notified_roots=list(raw.get("notified_roots") or []),
            videos_since_last_heartbeat=int(raw.get("videos_since_last_heartbeat") or 0),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "roots": self.roots,
            "exhausted_roots": self.exhausted_roots,
            "notified_roots": self.notified_roots,
            "videos_since_last_heartbeat": self.videos_since_last_heartbeat,
            "skipped_videos": self.skipped_videos,
            "items": {k: asdict(v) for k, v in self.items.items()},
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)


def _item_id_for(video_path: Path) -> str:
    return hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:16]


def default_staging_dir(env: dict[str, str] | None = None) -> Path:
    source = env if env is not None else os.environ
    xdg_cache = source.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / DEFAULT_STAGING_SUBDIR


def extract_audio_to_wav(video_path: Path, wav_path: Path) -> float:
    """Sequentially extract 16kHz mono PCM WAV from a NAS video onto local NVMe."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = wav_path.with_suffix(".tmp.wav")
    if tmp_wav.exists():
        tmp_wav.unlink()
    started = time.perf_counter()
    command = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size == 0:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        err = (proc.stderr or "").strip() or f"ffmpeg exited with code {proc.returncode}"
        raise RuntimeError(f"audio staging failed for {video_path.name}: {err}")
    os.replace(tmp_wav, wav_path)
    return time.perf_counter() - started


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _path_belongs_to_root(video_path_str: str, root_str: str) -> bool:
    prefix = root_str.rstrip(os.sep) + os.sep
    return video_path_str.startswith(prefix) or video_path_str == root_str


class StagedQuietBatchRunner:
    """Pipelined dual-pool NVMe staging + quiet-window NAS scheduler.

    Architecture:
      1. Pull Pool (dedicated NAS I/O thread, runs IN PARALLEL with Execution Pool):
         - Uses hi/lo watermark hysteresis (default: lo=150h, hi=300h).
         - Only wakes NAS when unprocessed staged audio drops below ``lo_watermark_hours``
           and outside the quiet window (e.g. 23:00-09:00, with 5-min lead buffer).
         - Sequentially extracts 16kHz mono WAV + NFO metadata up to ``hi_watermark_hours``,
           notifying the Execution Pool immediately after every single file.
      2. Execution Pool (main thread ROCm GPU ASR + background DeepSeek translation pool):
         - Runs continuously 24/7 strictly against local NVMe staging files.
         - Consumes items directly from the Pull Pool in priority order, outputs completed
           SRTs into the Result Pool, and frees staged WAVs immediately after translation.
      3. Result Pool Writeback + Per-Actress Completion Hook:
         - Right after each Pull Pool cycle finishes (while NAS disks are already awake),
           flushes all accumulated Result Pool SRTs back to NAS in one burst.
         - Also performs a final tail flush when all roots are exhausted and outside the
           quiet window.
         - Whenever an actress root completes NAS writeback, invokes the configured
           completion hook (e.g. Feishu bot script) with a JSON summary and error report.
    """

    def __init__(
        self,
        roots: Sequence[Path],
        options: BatchOptions,
        *,
        staging_dir: Path,
        quiet_window: QuietWindow | None = None,
        stage_target_hours: float | None = None,
        hi_watermark_hours: float | None = None,
        lo_watermark_hours: float | None = None,
        on_actress_complete_hook: str | None = None,
        on_actress_complete: Callable[[dict[str, Any]], None] | None = None,
        on_heartbeat: Callable[[dict[str, Any]], None] | None = None,
        heartbeat_every_videos: int = DEFAULT_HEARTBEAT_EVERY_VIDEOS,
        offpeak_translate: bool = False,
        offpeak_lead_minutes: int = DEFAULT_OFFPEAK_LEAD_MINUTES,
        enable_name_repair: bool = True,
        name_repair_fn: Callable[..., tuple[str, int, UsageAccumulator]] | None = None,
        enable_story_polish: bool = True,
        edge_model: str = DEFAULT_EDGE_MODEL,
        polish_model: str = DEFAULT_POLISH_MODEL,
        enable_dual_asr: bool = False,
        dual_asr_model: str = DEFAULT_DUAL_ASR_MODEL,
        asr_only: bool = False,
        hardware_adapter: HardwareAdapter | None = None,
        ja_doctor_fn: Callable[..., tuple[list[dict[str, Any]], int, UsageAccumulator]] | None = None,
        story_card_fn: Callable[..., tuple[str, int, UsageAccumulator]] | None = None,
        whole_movie_polish_fn: Callable[..., tuple[int, UsageAccumulator]] | None = None,
        duration_catalog_path: Path | None = None,
        nas_poll_interval: float = DEFAULT_NAS_POLL_INTERVAL,
        runner: SubprocessRunner | None = None,
        audio_extractor: Callable[[Path, Path], float] = extract_audio_to_wav,
        now_fn: Callable[[], datetime] = datetime.now,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self.options = options
        self.staging_dir = Path(staging_dir).expanduser().resolve()
        self.manifest_path = self.staging_dir / "manifest.json"
        self.asr_archive_dir = self.staging_dir / DEFAULT_DUAL_ASR_ARCHIVE_SUBDIR
        self.duration_catalog_path = (
            Path(duration_catalog_path).expanduser().resolve()
            if duration_catalog_path is not None
            else self.staging_dir / DEFAULT_DURATION_CATALOG_NAME
        )
        self.quiet_window = quiet_window

        resolved_hi = (
            hi_watermark_hours
            if hi_watermark_hours is not None
            else (stage_target_hours if stage_target_hours is not None else DEFAULT_STAGE_HI_HOURS)
        )
        self.hi_watermark_hours = max(0.5, float(resolved_hi))
        self.stage_target_hours = self.hi_watermark_hours
        if lo_watermark_hours is not None:
            self.lo_watermark_hours = max(0.0, min(float(lo_watermark_hours), self.hi_watermark_hours))
        else:
            self.lo_watermark_hours = min(DEFAULT_STAGE_LO_HOURS, self.hi_watermark_hours * 0.5)

        self.on_actress_complete_hook = on_actress_complete_hook
        self.on_actress_complete = on_actress_complete
        self.on_heartbeat = on_heartbeat
        self.heartbeat_every_videos = max(0, int(heartbeat_every_videos))
        self.offpeak_translate = bool(offpeak_translate)
        self.offpeak_lead_minutes = max(0, int(offpeak_lead_minutes))
        self.enable_name_repair = bool(enable_name_repair)
        self.name_repair_fn = name_repair_fn or repair_and_build_glossary
        self.enable_story_polish = bool(enable_story_polish)
        self.edge_model = str(edge_model or DEFAULT_EDGE_MODEL)
        self.polish_model = str(polish_model or DEFAULT_POLISH_MODEL)
        self.enable_dual_asr = bool(enable_dual_asr)
        self.dual_asr_model = str(dual_asr_model or DEFAULT_DUAL_ASR_MODEL)
        self.asr_only = bool(asr_only)
        self.hardware_adapter = hardware_adapter or resolve_hardware_adapter("auto")
        self.ja_doctor_fn = ja_doctor_fn or run_ja_asr_phonetic_doctor
        self.story_card_fn = story_card_fn or build_story_card_and_repair_roles
        self.whole_movie_polish_fn = whole_movie_polish_fn or whole_movie_sparse_polish
        self._profile_cache = ActressProfileCache(self.staging_dir / DEFAULT_PROFILE_CACHE_NAME)
        self.nas_poll_interval = max(0.01, float(nas_poll_interval))
        self.runner = runner or SubprocessRunner(stream=options.stream)
        self.audio_extractor = audio_extractor
        self.now_fn = now_fn
        self.sleep_fn = sleep_fn
        self.log = log_fn

        self._consecutive_gpu_errors = 0
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._hook_lock = threading.Lock()
        self._in_flight_item_id: str | None = None
        self._exec_done = False
        self._no_more_tx_submissions = False
        self._abort_nas = False
        self._nas_error: BaseException | None = None
        self._hook_fail_counts: dict[str, int] = {}
        self._in_quiet_pause_state = False
        self._in_peak_pause_state = False
        self._last_pull_stats: dict[str, Any] = {}
        self._tx_pool: ThreadPoolExecutor | None = None
        self._pending_translations: dict[Future[tuple[bool, float, str | None]], StagedItem] | None = None
        self._in_flight_tx_ids: set[str] | None = None

    def _is_quiet(self) -> bool:
        return self.quiet_window is not None and self.quiet_window.is_quiet(self.now_fn())

    def _is_pull_blocked(self) -> bool:
        return self.quiet_window is not None and self.quiet_window.is_nas_pull_blocked(self.now_fn())

    def _buffered_hours(self, manifest: StagingManifest) -> float:
        with self._lock:
            return (
                sum(
                    item.duration_seconds
                    for item in manifest.items.values()
                    if item.status == "staged" and item.item_id != self._in_flight_item_id
                )
                / 3600.0
            )

    def _writeback_ready_statuses(self) -> tuple[str, ...]:
        if self.asr_only:
            return ("asr_done", "translated", "completed_no_subtitles")
        return ("translated", "completed_no_subtitles")

    def _has_pending_writebacks(self, manifest: StagingManifest) -> bool:
        ready = self._writeback_ready_statuses()
        with self._lock:
            return any(
                item.status in ready
                for item in manifest.items.values()
            )

    def _all_roots_exhausted(self, manifest: StagingManifest) -> bool:
        with self._lock:
            exhausted = set(manifest.exhausted_roots)
            return all(str(r) in exhausted for r in self.roots)

    def _can_submit_translation(self) -> bool:
        if self.asr_only:
            return False
        if not self.offpeak_translate:
            return True
        return not is_deepseek_peak(self.now_fn(), lead_minutes=self.offpeak_lead_minutes)

    def _load_duration_catalog(self) -> dict[str, float]:
        path = self.duration_catalog_path
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        catalog: dict[str, float] = {}
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(val, (int, float)):
                    catalog[str(key)] = float(val)
                elif isinstance(val, dict) and isinstance(val.get("hours"), (int, float)):
                    catalog[str(key)] = float(val["hours"])
        return catalog

    def _load_catalog_video_counts(self) -> dict[str, int]:
        path = self.duration_catalog_path
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        counts: dict[str, int] = {}
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(val, dict) and isinstance(val.get("count"), (int, float)):
                    counts[str(key)] = max(0, int(val["count"]))
        return counts

    def _estimate_total_videos(self, manifest: StagingManifest) -> int:
        catalog_counts = self._load_catalog_video_counts()
        exhausted_set = set(manifest.exhausted_roots)
        items_by_root: dict[str, int] = {}
        for it in manifest.items.values():
            items_by_root[it.root] = items_by_root.get(it.root, 0) + 1
        stage_errors_by_root: dict[str, int] = {}
        for video_str, reason in manifest.skipped_videos.items():
            if not (reason.startswith("stage_error:") or reason.startswith("failed_precondition")):
                continue
            for r in self.roots:
                r_str = str(r)
                if _path_belongs_to_root(video_str, r_str):
                    stage_errors_by_root[r_str] = stage_errors_by_root.get(r_str, 0) + 1
                    break

        total = 0
        for root in self.roots:
            root_str = str(root)
            known = items_by_root.get(root_str, 0) + stage_errors_by_root.get(root_str, 0)
            if root_str in exhausted_set:
                total += known
            else:
                cat_cnt = catalog_counts.get(root.name)
                total += max(cat_cnt, known) if cat_cnt is not None else known
        return total

    def _effective_asr_speed(self, manifest: StagingManifest) -> float:
        with self._lock:
            total_dur = 0.0
            total_asr = 0.0
            for item in manifest.items.values():
                if item.asr_seconds > 0 and item.duration_seconds > 0:
                    total_dur += float(item.duration_seconds)
                    total_asr += float(item.asr_seconds)
        if total_dur > 0 and total_asr > 0:
            return total_dur / total_asr
        return DEFAULT_FALLBACK_ASR_SPEED

    def _is_root_complete(self, manifest: StagingManifest, root_str: str) -> bool:
        if root_str not in manifest.exhausted_roots:
            return False
        root_items = [it for it in manifest.items.values() if it.root == root_str]
        return not any(it.status in _PENDING_ITEM_STATUSES for it in root_items)

    def _build_upcoming_actresses(
        self,
        manifest: StagingManifest,
        *,
        exclude_root: str,
        effective_speed: float,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        catalog = self._load_duration_catalog()
        now = self.now_fn()
        upcoming: list[dict[str, Any]] = []
        cumulative_remaining_hours = 0.0

        with self._lock:
            exhausted_set = set(manifest.exhausted_roots)
            items_by_root: dict[str, list[StagedItem]] = {}
            for item in manifest.items.values():
                items_by_root.setdefault(item.root, []).append(item)

            for root in self.roots:
                root_str = str(root)
                if root_str == exclude_root or self._is_root_complete(manifest, root_str):
                    continue

                actress_name = root.name
                root_items = items_by_root.get(root_str, [])
                staged_rem_sec = sum(
                    float(it.duration_seconds or 0.0)
                    for it in root_items
                    if it.status == "staged"
                )
                done_asr_sec = sum(
                    float(it.duration_seconds or 0.0)
                    for it in root_items
                    if it.status != "staged"
                )
                known_total_hours = (staged_rem_sec + done_asr_sec) / 3600.0
                done_asr_hours = done_asr_sec / 3600.0

                if root_str in exhausted_set:
                    total_hours: float | None = known_total_hours
                    remaining_hours: float | None = staged_rem_sec / 3600.0
                else:
                    cat_hours = catalog.get(actress_name)
                    if cat_hours is not None:
                        total_hours = max(cat_hours, known_total_hours)
                        remaining_hours = max(0.0, total_hours - done_asr_hours)
                    elif known_total_hours > 0:
                        total_hours = known_total_hours
                        remaining_hours = staged_rem_sec / 3600.0
                    else:
                        total_hours = None
                        remaining_hours = None

                eta_str: str | None = None
                eta_hours: float | None = None
                if remaining_hours is not None:
                    cumulative_remaining_hours += remaining_hours
                    if effective_speed > 0:
                        eta_hours = round(cumulative_remaining_hours / effective_speed, 2)
                        eta_dt = now + timedelta(hours=cumulative_remaining_hours / effective_speed)
                        eta_str = eta_dt.strftime("%Y-%m-%d %H:%M")

                upcoming.append(
                    {
                        "actress": actress_name,
                        "total_hours": round(total_hours, 2) if total_hours is not None else None,
                        "remaining_hours": (
                            round(remaining_hours, 2) if remaining_hours is not None else None
                        ),
                        "eta": eta_str,
                        "eta_hours": eta_hours,
                    }
                )
                if len(upcoming) >= limit:
                    break

        return upcoming

    def should_trigger_pull(self, manifest: StagingManifest) -> bool:
        if self._is_pull_blocked():
            return False
        with self._lock:
            if self._all_roots_exhausted(manifest):
                return False
            return self._buffered_hours(manifest) < self.lo_watermark_hours

    def _find_completed_unnotified_roots(self, manifest: StagingManifest) -> list[str]:
        with self._lock:
            exhausted = set(manifest.exhausted_roots)
            notified = set(manifest.notified_roots)
            ready: list[str] = []
            ordered_roots = [str(r) for r in self.roots]
            for extra in manifest.exhausted_roots:
                if extra not in ordered_roots:
                    ordered_roots.append(extra)
            for root_str in ordered_roots:
                if root_str not in exhausted or root_str in notified:
                    continue
                if self._hook_fail_counts.get(root_str, 0) >= _MAX_HOOK_RETRIES:
                    continue
                root_items = [it for it in manifest.items.values() if it.root == root_str]
                if any(it.status in _PENDING_ITEM_STATUSES for it in root_items):
                    continue
                ready.append(root_str)
            return ready

    def _aggregate_usage(self, items: Sequence[StagedItem]) -> dict[str, Any]:
        tracked_videos = 0
        prompt_tokens = 0
        cache_hit_tokens = 0
        cache_miss_tokens = 0
        output_tokens = 0
        total_tokens = 0
        total_cost_cny = 0.0
        for item in items:
            if item.usage_tracked:
                tracked_videos += 1
                prompt_tokens += int(item.prompt_tokens or 0)
                cache_hit_tokens += int(item.cache_hit_tokens or 0)
                cache_miss_tokens += int(item.cache_miss_tokens or 0)
                output_tokens += int(item.output_tokens or 0)
                total_tokens += int(item.total_tokens or 0)
                total_cost_cny += float(item.cost_cny or 0.0)
        cache_hit_rate = (cache_hit_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
        avg_tokens = (total_tokens / tracked_videos) if tracked_videos > 0 else 0.0
        avg_cost_cny = (total_cost_cny / tracked_videos) if tracked_videos > 0 else 0.0
        return {
            "tracked_videos": tracked_videos,
            "prompt_tokens": prompt_tokens,
            "cache_miss_tokens": cache_miss_tokens,
            "cache_hit_tokens": cache_hit_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cache_hit_rate": round(cache_hit_rate, 4),
            "total_cost_cny": round(total_cost_cny, 4),
            "avg_tokens_per_video": round(avg_tokens, 1),
            "avg_cost_cny_per_video": round(avg_cost_cny, 4),
        }

    def _build_common_heartbeat_fields(
        self,
        manifest: StagingManifest,
        *,
        exclude_root: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            now_str = self.now_fn().astimezone().strftime("%Y-%m-%d %H:%M:%S")
            effective_speed = self._effective_asr_speed(manifest)
            staged_hours = self._buffered_hours(manifest)
            all_items = list(manifest.items.values())
            staged_count = sum(1 for it in all_items if it.status == "staged")
            if self.asr_only:
                pending_translate_count = 0
                pending_writeback_count = sum(
                    1 for it in all_items if it.status in ("asr_done", "translated", "completed_no_subtitles")
                )
            else:
                pending_translate_count = sum(1 for it in all_items if it.status == "asr_done")
                pending_writeback_count = sum(
                    1 for it in all_items if it.status in ("translated", "completed_no_subtitles")
                )
            written_back_total = sum(1 for it in all_items if it.status == "written_back")
            asr_done_total = (
                pending_translate_count + pending_writeback_count + written_back_total
            )
            failed_items = sum(
                1 for it in all_items if it.status in ("failed_asr", "failed_translation")
            )
            stage_error_total = sum(
                1
                for reason in manifest.skipped_videos.values()
                if reason.startswith("stage_error:") or reason.startswith("failed_precondition")
            )
            failed_total = failed_items + stage_error_total
            known_total = (
                staged_count
                + pending_translate_count
                + pending_writeback_count
                + written_back_total
                + failed_total
            )
            total_videos = max(self._estimate_total_videos(manifest), known_total)
            pending_pull_count = max(0, total_videos - known_total)
            completed_actresses = sum(
                1 for r in self.roots if self._is_root_complete(manifest, str(r))
            )
            current_item = (
                manifest.items.get(self._in_flight_item_id)
                if self._in_flight_item_id is not None
                else None
            )
            upcoming = self._build_upcoming_actresses(
                manifest,
                exclude_root=exclude_root or "",
                effective_speed=effective_speed,
                limit=3,
            )
            overall_usage = {} if self.asr_only else self._aggregate_usage(all_items)

            return {
                "pipeline_role": "asr" if self.asr_only else "full",
                "timestamp": now_str,
                "overall_progress": {
                    "completed_actresses": completed_actresses,
                    "total_actresses": len(self.roots),
                    "total_videos": total_videos,
                    "pending_pull": pending_pull_count,
                    "staged": staged_count,
                    "pending_translate": pending_translate_count,
                    "pending_writeback": pending_writeback_count,
                    "written_back": written_back_total,
                    "asr_done_total": asr_done_total,
                    "failed_total": failed_total,
                    "current_video": current_item.video_stem if current_item else None,
                    "current_actress": Path(current_item.root).name if current_item else None,
                },
                "overall_usage": overall_usage,
                "pool_status": {
                    "staged_hours": round(staged_hours, 2),
                    "hi_watermark_hours": self.hi_watermark_hours,
                    "lo_watermark_hours": self.lo_watermark_hours,
                    "pending_translate_count": pending_translate_count,
                    "pending_writeback_count": pending_writeback_count,
                    "quiet_active": self._is_pull_blocked(),
                    "peak_active": False if self.asr_only else (not self._can_submit_translation()),
                },
                "effective_asr_speed": round(effective_speed, 2),
                "upcoming_actresses": upcoming,
            }

    def _build_actress_summary(self, manifest: StagingManifest, root_str: str) -> dict[str, Any]:
        with self._lock:
            root_items = [it for it in manifest.items.values() if it.root == root_str]
            written_back = 0
            completed_no_subtitles = 0
            failed_asr = 0
            failed_translation = 0
            total_video_seconds = 0.0
            total_asr_seconds = 0.0
            total_tx_seconds = 0.0
            errors: list[dict[str, str]] = []

            for item in root_items:
                total_asr_seconds += float(item.asr_seconds or 0.0)
                total_tx_seconds += float(item.translation_seconds or 0.0)
                if item.status == "written_back":
                    written_back += 1
                    total_video_seconds += float(item.duration_seconds or 0.0)
                    if item.no_subtitles:
                        completed_no_subtitles += 1
                elif item.status == "failed_asr":
                    failed_asr += 1
                    errors.append(
                        {
                            "video": Path(item.video_path).name,
                            "stage": "asr",
                            "error": item.error or "asr failed",
                        }
                    )
                elif item.status == "failed_translation":
                    failed_translation += 1
                    errors.append(
                        {
                            "video": Path(item.video_path).name,
                            "stage": "translation",
                            "error": item.error or "translation failed",
                        }
                    )

            skipped_existing = 0
            skipped_other = 0
            stage_errors = 0
            for video_str, reason in manifest.skipped_videos.items():
                if not _path_belongs_to_root(video_str, root_str):
                    continue
                if reason in _EXISTING_SUBTITLE_SKIP_REASONS:
                    skipped_existing += 1
                elif reason.startswith("stage_error:"):
                    stage_errors += 1
                    errors.append(
                        {
                            "video": Path(video_str).name,
                            "stage": "stage_audio",
                            "error": reason[len("stage_error:") :].strip(),
                        }
                    )
                elif reason.startswith("failed_precondition"):
                    stage_errors += 1
                    errors.append(
                        {
                            "video": Path(video_str).name,
                            "stage": "precondition",
                            "error": reason,
                        }
                    )
                else:
                    skipped_other += 1

            common = self._build_common_heartbeat_fields(manifest, exclude_root=root_str)
            written_items = [it for it in root_items if it.status == "written_back"]
            return {
                "event": "actress_complete",
                "actress": Path(root_str).name,
                "root": root_str,
                "completed_at": common["timestamp"],
                **common,
                "counts": {
                    "written_back": written_back,
                    "completed_no_subtitles": completed_no_subtitles,
                    "failed_asr": failed_asr,
                    "failed_translation": failed_translation,
                    "stage_errors": stage_errors,
                    "skipped_existing": skipped_existing,
                    "skipped_other": skipped_other,
                },
                "total_video_hours": round(total_video_seconds / 3600.0, 3),
                "total_asr_seconds": round(total_asr_seconds, 2),
                "total_translation_seconds": 0.0 if self.asr_only else round(total_tx_seconds, 2),
                "usage": {} if self.asr_only else self._aggregate_usage(written_items),
                "errors": errors,
            }

    def _build_heartbeat_payload(
        self,
        event: str,
        manifest: StagingManifest,
        *,
        root_str: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if event == "actress_complete" and root_str is not None:
            return self._build_actress_summary(manifest, root_str)
        common = self._build_common_heartbeat_fields(manifest)
        return {
            "event": event,
            **common,
            "detail": dict(detail or {}),
        }

    def _invoke_actress_hook(self, payload: dict[str, Any]) -> bool:
        event = str(payload.get("event") or "heartbeat")
        label = str(payload.get("actress") or event)
        ok = True
        with self._hook_lock:
            if self.on_heartbeat is not None:
                try:
                    self.on_heartbeat(payload)
                except Exception as exc:
                    self.log(f"[Hook] 心跳回调执行失败 ({label}): {exc}")
                    ok = False

            if event == "actress_complete" and self.on_actress_complete is not None:
                try:
                    self.on_actress_complete(payload)
                except Exception as exc:
                    self.log(f"[Hook] 回调执行失败 ({label}): {exc}")
                    ok = False

            if self.on_actress_complete_hook:
                encoded = json.dumps(payload, ensure_ascii=False)
                try:
                    proc = subprocess.run(
                        self.on_actress_complete_hook,
                        shell=True,
                        input=encoded,
                        text=True,
                        capture_output=True,
                        timeout=60,
                        check=False,
                    )
                    if proc.returncode != 0:
                        err_msg = (proc.stderr or proc.stdout or "").strip()
                        self.log(
                            f"[Hook] 通知脚本返回非零 ({proc.returncode}, {label}): {err_msg}"
                        )
                        ok = False
                    elif proc.stdout.strip():
                        self.log(f"[Hook] {proc.stdout.strip()}")
                except Exception as exc:
                    self.log(f"[Hook] 调用通知脚本异常 ({label}): {exc}")
                    ok = False

        return ok

    def _emit_heartbeat(
        self,
        event: str,
        manifest: StagingManifest,
        *,
        root_str: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> bool:
        payload = self._build_heartbeat_payload(event, manifest, root_str=root_str, detail=detail)
        ok = self._invoke_actress_hook(payload)
        if ok:
            with self._lock:
                if manifest.videos_since_last_heartbeat != 0:
                    manifest.videos_since_last_heartbeat = 0
                    manifest.save(self.manifest_path)
        return ok

    def _dispatch_completed_actress_hooks(self, manifest: StagingManifest) -> int:
        ready_roots = self._find_completed_unnotified_roots(manifest)
        dispatched = 0
        for root_str in ready_roots:
            payload = self._build_actress_summary(manifest, root_str)
            counts = payload["counts"]
            has_activity = counts["written_back"] > 0 or bool(payload["errors"])

            if not has_activity:
                with self._lock:
                    if root_str not in manifest.notified_roots:
                        manifest.notified_roots.append(root_str)
                        manifest.save(self.manifest_path)
                continue

            self.log(
                f"[Actress Done] 女优回写完成：{payload['actress']} "
                f"(回写 {counts['written_back']} 部, 报错 {len(payload['errors'])} 条)"
            )
            if self._invoke_actress_hook(payload):
                with self._lock:
                    if root_str not in manifest.notified_roots:
                        manifest.notified_roots.append(root_str)
                    manifest.videos_since_last_heartbeat = 0
                    manifest.save(self.manifest_path)
                dispatched += 1
            else:
                self._hook_fail_counts[root_str] = self._hook_fail_counts.get(root_str, 0) + 1
        return dispatched

    def _check_schedule_transitions(self, manifest: StagingManifest) -> None:
        """Detect quiet-window & DeepSeek peak/off-peak edge transitions and emit heartbeats."""
        now = self.now_fn()

        # 1. Night quiet-window pull pause transition
        if self.quiet_window is not None:
            now_quiet_blocked = self.quiet_window.is_nas_pull_blocked(now)
            fire_quiet = False
            with self._lock:
                if not self._in_quiet_pause_state and now_quiet_blocked:
                    self._in_quiet_pause_state = True
                    fire_quiet = True
                elif self._in_quiet_pause_state and not now_quiet_blocked:
                    self._in_quiet_pause_state = False
            if fire_quiet:
                wait_sec = self.quiet_window.seconds_until_pull_resume(now)
                resume_at = (now + timedelta(seconds=wait_sec)).strftime("%Y-%m-%d %H:%M")
                buffered_h = self._buffered_hours(manifest)
                eff_speed = self._effective_asr_speed(manifest)
                runway_h = round(buffered_h / eff_speed, 1) if eff_speed > 0 else None
                self.log(
                    f"[Quiet] 进入夜间静音期，暂停 NAS 拉取（预计 {resume_at} 恢复，当前缓存约可运行 {runway_h}h）。"
                )
                self._emit_heartbeat(
                    "quiet_pause",
                    manifest,
                    detail={
                        "resume_at": resume_at,
                        "wait_hours": round(wait_sec / 3600.0, 2),
                        "runway_hours": runway_h,
                    },
                )

        # 2. DeepSeek weekday peak pause / off-peak resume transitions (legacy coupled mode only)
        if self.offpeak_translate and not self.asr_only:
            now_peak = not self._can_submit_translation()
            fire_peak = False
            fire_offpeak = False
            with self._lock:
                if not self._in_peak_pause_state and now_peak:
                    self._in_peak_pause_state = True
                    fire_peak = True
                elif self._in_peak_pause_state and not now_peak:
                    self._in_peak_pause_state = False
                    fire_offpeak = True
            if fire_peak:
                wait_sec = seconds_until_deepseek_offpeak(
                    now, lead_minutes=self.offpeak_lead_minutes
                )
                resume_at = (now + timedelta(seconds=wait_sec)).strftime("%Y-%m-%d %H:%M")
                self.log(
                    f"[Translate] 进入 DeepSeek 高峰时段，暂停提交新翻译请求（预计 {resume_at} 闲时恢复）。"
                )
                self._emit_heartbeat(
                    "peak_pause",
                    manifest,
                    detail={
                        "resume_at": resume_at,
                        "wait_minutes": round(wait_sec / 60.0, 1),
                    },
                )
            elif fire_offpeak:
                dispatched = 0
                with self._lock:
                    tx_pool = self._tx_pool
                    pending = self._pending_translations
                    in_flight = self._in_flight_tx_ids
                    tx_closed = self._exec_done or self._no_more_tx_submissions
                if (
                    tx_pool is not None
                    and pending is not None
                    and in_flight is not None
                    and not tx_closed
                ):
                    dispatched = self._submit_eligible_translations(
                        tx_pool, pending, in_flight, manifest
                    )
                self.log(
                    f"[Translate] 进入 DeepSeek 闲时时段，恢复半价翻译请求（本次派发 {dispatched} 部）。"
                )
                self._emit_heartbeat(
                    "offpeak_resume",
                    manifest,
                    detail={"dispatched_count": dispatched},
                )

    def flush_writebacks(self, manifest: StagingManifest) -> int:
        """Write all completed local SRTs back to NAS (strictly skipped in quiet window)."""
        if self._is_quiet():
            return 0

        ready_statuses = self._writeback_ready_statuses()
        with self._lock:
            candidate_ids = [
                item_id
                for item_id, item in manifest.items.items()
                if item.status in ready_statuses
            ]

        written = 0
        for item_id in candidate_ids:
            if self._is_quiet():
                break

            with self._lock:
                item = manifest.items.get(item_id)
                if item is None or item.status not in ready_statuses:
                    continue
                status_snapshot = item.status
                video_path = Path(item.video_path)
                video_stem = item.video_stem
                local_ja = Path(item.local_ja_srt)
                local_zh = Path(item.local_zh_srt)
                archive_dual_asr = self._dual_asr_archive_path(item)
                work_dual_asr = Path(item.work_dir) / DEFAULT_DUAL_ASR_MARKER

            nas_ja = video_path.with_name(f"{video_stem}.ja.pass1.srt")
            nas_zh = video_path.with_name(f"{video_stem}.ja.pass1.chinese.srt")
            nas_dual_asr = video_path.with_name(f"{video_stem}{DEFAULT_DUAL_ASR_NAS_SUFFIX}")

            try:
                if status_snapshot == "completed_no_subtitles":
                    if local_ja.exists():
                        _atomic_copy_file(local_ja, nas_ja)
                    else:
                        nas_ja.parent.mkdir(parents=True, exist_ok=True)
                        nas_ja.write_text("", encoding="utf-8")
                elif status_snapshot == "asr_done":
                    if not local_ja.exists():
                        with self._lock:
                            item.status = "failed_asr"
                            item.error = "local Japanese SRT missing before ASR-only writeback"
                            manifest.save(self.manifest_path)
                        continue
                    _atomic_copy_file(local_ja, nas_ja)
                    if local_zh.exists():
                        _atomic_copy_file(local_zh, nas_zh)
                    dual_src = archive_dual_asr if archive_dual_asr.is_file() else (work_dual_asr if work_dual_asr.is_file() else None)
                    if dual_src is not None:
                        _atomic_copy_file(dual_src, nas_dual_asr)
                else:
                    if not local_ja.exists() or not local_zh.exists():
                        with self._lock:
                            item.status = "failed_translation"
                            item.error = "local translated SRT missing before writeback"
                            manifest.save(self.manifest_path)
                        continue
                    _atomic_copy_file(local_ja, nas_ja)
                    _atomic_copy_file(local_zh, nas_zh)
                    dual_src = archive_dual_asr if archive_dual_asr.is_file() else (work_dual_asr if work_dual_asr.is_file() else None)
                    if dual_src is not None:
                        _atomic_copy_file(dual_src, nas_dual_asr)
            except OSError as exc:
                self.log(f"[Writeback] NAS 回写暂失败（保留待下次重试）：{video_path.name} -> {exc}")
                continue

            with self._lock:
                item.status = "written_back"
                item.no_subtitles = status_snapshot == "completed_no_subtitles"
                self._cleanup_local_item(item)
                manifest.save(self.manifest_path)
            written += 1
            if status_snapshot == "completed_no_subtitles":
                self.log(f"[Writeback] 空字幕回写完成：{video_path.name}")
            elif status_snapshot == "asr_done":
                self.log(f"[Writeback] 日文双 Schema 已回写 NAS：{nas_ja.name} + {nas_dual_asr.name}")
            else:
                self.log(f"[Writeback] 字幕已回写 NAS：{nas_zh.name}")

        self._dispatch_completed_actress_hooks(manifest)
        return written

    def _cleanup_local_item(self, item: StagedItem) -> None:
        wav = Path(item.staged_wav)
        if wav.exists():
            wav.unlink(missing_ok=True)
            try:
                wav.parent.rmdir()
            except OSError:
                pass
        work = Path(item.work_dir)
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)

    def refill_staging(self, manifest: StagingManifest, *, force_topup: bool = False) -> int:
        """Sequentially pull 16kHz WAV audio from NAS into local NVMe until hi watermark met."""
        started = time.perf_counter()
        self._last_pull_stats = {
            "pulled_count": 0,
            "pulled_hours": 0.0,
            "pull_seconds": 0.0,
            "stopped_by_quiet": False,
        }
        if self._is_pull_blocked():
            self._last_pull_stats["stopped_by_quiet"] = True
            return 0

        buffered = self._buffered_hours(manifest)
        if not force_topup and buffered >= self.hi_watermark_hours:
            return 0

        pulled = 0
        pulled_seconds = 0.0
        stopped_by_quiet = False

        for root in self.roots:
            root_str = str(root)
            with self._lock:
                if self._abort_nas:
                    break
                if root_str in manifest.exhausted_roots:
                    continue
                if self._buffered_hours(manifest) >= self.hi_watermark_hours:
                    break
            if self._is_pull_blocked():
                self.log("[Pull Pool] 即将进入夜间静音窗口，暂停从 NAS 拉取音频。")
                stopped_by_quiet = True
                break

            if not root.exists():
                self.log(f"[Pull Pool] 目录不存在，跳过：{root}")
                with self._lock:
                    if root_str not in manifest.exhausted_roots:
                        manifest.exhausted_roots.append(root_str)
                        manifest.save(self.manifest_path)
                    self._cond.notify_all()
                continue

            self.log(
                f"[Pull Pool] 顺序扫描目录：{root.name}"
                f"（当前拉取池 {self._buffered_hours(manifest):.1f}h / 高水位 {self.hi_watermark_hours:.1f}h）"
            )
            media_files = discover_media_files(root, include_audio=self.options.include_audio)
            root_finished = True
            skipped_dirty = False

            for video_path in media_files:
                with self._lock:
                    if self._abort_nas:
                        root_finished = False
                        break
                    if self._buffered_hours(manifest) >= self.hi_watermark_hours:
                        root_finished = False
                        break
                if self._is_pull_blocked():
                    self.log("[Pull Pool] 即将进入夜间静音窗口，停止继续拉取 NAS 音频。")
                    stopped_by_quiet = True
                    root_finished = False
                    break

                item_id = _item_id_for(video_path)
                with self._lock:
                    already_known = (
                        item_id in manifest.items or str(video_path) in manifest.skipped_videos
                    )
                if already_known:
                    continue

                classified = classify_video(video_path, self.options)
                if classified.status != "transcribe_then_translate":
                    reason = classified.status
                    if classified.status == "failed_precondition" and classified.reason:
                        reason = f"failed_precondition:{classified.reason}"
                    with self._lock:
                        manifest.skipped_videos[str(video_path)] = reason
                    skipped_dirty = True
                    continue

                duration_sec = classified.duration_seconds
                if duration_sec is None:
                    try:
                        duration_sec = batch_discovery._probe_duration_seconds(video_path)
                    except RuntimeError:
                        duration_sec = 0.0
                duration_sec = float(duration_sec)
                audio_dir = self.staging_dir / "audio" / item_id
                work_dir = self.staging_dir / "work" / item_id
                staged_wav = audio_dir / f"{video_path.stem}.wav"
                local_ja = work_dir / f"{video_path.stem}.ja.pass1.srt"
                local_zh = work_dir / f"{video_path.stem}.ja.pass1.chinese.srt"

                actresses: list[str] = []
                movie_title: str | None = None
                movie_plot: str | None = None
                movie_tags: list[str] = []
                if not self.options.no_nfo:
                    lookup = find_nfo_for_video(video_path)
                    if lookup.path is not None:
                        nfo = extract_metadata_from_nfo(lookup.path)
                        actresses = list(nfo.actresses)
                        movie_title = nfo.movie_title
                        movie_plot = nfo.movie_plot
                        movie_tags = list(nfo.movie_tags)

                try:
                    elapsed = self.audio_extractor(video_path, staged_wav)
                except Exception as exc:
                    self.log(f"[Pull Pool] 抽取音频失败（跳过）：{video_path.name} -> {exc}")
                    with self._lock:
                        manifest.skipped_videos[str(video_path)] = f"stage_error:{exc}"
                        manifest.save(self.manifest_path)
                    skipped_dirty = False
                    continue

                new_item = StagedItem(
                    item_id=item_id,
                    root=root_str,
                    video_path=str(video_path),
                    video_stem=video_path.stem,
                    duration_seconds=duration_sec,
                    staged_wav=str(staged_wav),
                    work_dir=str(work_dir),
                    local_ja_srt=str(local_ja),
                    local_zh_srt=str(local_zh),
                    actresses=actresses,
                    movie_title=movie_title,
                    movie_plot=movie_plot,
                    movie_tags=movie_tags,
                    status="staged",
                )
                with self._lock:
                    manifest.items[item_id] = new_item
                    manifest.save(self.manifest_path)
                    buffered_now = self._buffered_hours(manifest)
                    self._cond.notify_all()
                skipped_dirty = False
                pulled += 1
                pulled_seconds += duration_sec
                self.log(
                    f"[Pull Pool] 已顺序拉取 {video_path.name} "
                    f"({duration_sec / 60:.1f} min, 耗时 {elapsed:.1f}s | 拉取池 {buffered_now:.1f}h / {self.hi_watermark_hours:.1f}h)"
                )

            if root_finished:
                with self._lock:
                    if root_str not in manifest.exhausted_roots:
                        manifest.exhausted_roots.append(root_str)
                    manifest.save(self.manifest_path)
                    self._cond.notify_all()
            elif skipped_dirty:
                with self._lock:
                    manifest.save(self.manifest_path)

        self._last_pull_stats = {
            "pulled_count": pulled,
            "pulled_hours": round(pulled_seconds / 3600.0, 2),
            "pull_seconds": round(time.perf_counter() - started, 1),
            "stopped_by_quiet": stopped_by_quiet,
        }
        return pulled

    def _next_unexhausted_root_name(self, manifest: StagingManifest) -> str | None:
        with self._lock:
            exhausted = set(manifest.exhausted_roots)
            for root in self.roots:
                if str(root) not in exhausted:
                    return root.name
        return None

    def _nas_io_loop(self, manifest: StagingManifest) -> None:
        quiet_logged = False
        try:
            while True:
                with self._lock:
                    if self._abort_nas:
                        break
                    exec_done = self._exec_done
                    all_exhausted = self._all_roots_exhausted(manifest)
                    has_writebacks = self._has_pending_writebacks(manifest)
                    unnotified = self._find_completed_unnotified_roots(manifest)
                    buffered = self._buffered_hours(manifest)

                self._check_schedule_transitions(manifest)

                if unnotified:
                    self._dispatch_completed_actress_hooks(manifest)

                if self.should_trigger_pull(manifest):
                    quiet_logged = False
                    start_actress = self._next_unexhausted_root_name(manifest)
                    self.log(
                        f"[NAS Pool] 拉取池 {buffered:.1f}h < 低水位 {self.lo_watermark_hours:.1f}h，"
                        f"唤醒 NAS 顺序拉取至高水位 {self.hi_watermark_hours:.1f}h..."
                    )
                    self._emit_heartbeat(
                        "pull_started",
                        manifest,
                        detail={
                            "buffered_before_hours": round(buffered, 2),
                            "target_hours": self.hi_watermark_hours,
                            "start_actress": start_actress,
                        },
                    )
                    self.refill_staging(manifest)
                    pull_stats = dict(self._last_pull_stats)

                    with self._lock:
                        aborted = self._abort_nas
                        pending_wb = self._has_pending_writebacks(manifest)

                    written_back = 0
                    if not aborted and not self._is_quiet():
                        if pending_wb:
                            self.log("[NAS Pool] 本轮拉取完成，顺带将结果池批量回写至 NAS...")
                            written_back = self.flush_writebacks(manifest)
                        else:
                            self._dispatch_completed_actress_hooks(manifest)

                    if not aborted:
                        self._emit_heartbeat(
                            "pull_completed",
                            manifest,
                            detail={
                                **pull_stats,
                                "written_back_count": written_back,
                            },
                        )
                    self._check_schedule_transitions(manifest)
                    continue

                if all_exhausted and exec_done:
                    if has_writebacks:
                        if not self._is_quiet():
                            self.log("[NAS Pool] 全部任务执行完毕，执行最终结果池回写...")
                            self.flush_writebacks(manifest)
                            continue
                        if not quiet_logged and self.quiet_window is not None:
                            wait_sec = self.quiet_window.seconds_until_end(self.now_fn())
                            self.log(
                                f"[Quiet] 全部任务已完成，当前处于静音窗口，等待 {wait_sec / 60:.1f} 分钟后回写 NAS..."
                            )
                            quiet_logged = True
                        with self._lock:
                            if not self._abort_nas:
                                self._cond.wait(timeout=self.nas_poll_interval)
                        continue
                    self._dispatch_completed_actress_hooks(manifest)
                    break

                with self._lock:
                    # Re-check under lock before sleeping to prevent lost wakeups
                    if self._abort_nas:
                        break
                    if self.should_trigger_pull(manifest):
                        continue
                    if self._all_roots_exhausted(manifest) and self._exec_done:
                        continue
                    self._cond.wait(timeout=self.nas_poll_interval)
        except BaseException as exc:
            with self._lock:
                self._nas_error = exc
                self._cond.notify_all()
            self.log(f"[NAS Pool] 后台拉取/回写线程异常终止：{exc}")

    def _next_staged_item(self, manifest: StagingManifest) -> StagedItem | None:
        root_order = {str(r): idx for idx, r in enumerate(self.roots)}
        with self._lock:
            candidates = [
                (root_order.get(it.root, len(root_order)), idx, it)
                for idx, it in enumerate(manifest.items.values())
                if it.status == "staged"
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda entry: (entry[0], entry[1]))
            return candidates[0][2]

    def _run_local_asr(self, item: StagedItem) -> tuple[ProcessResult, str | None]:
        work_dir = Path(item.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        wav_path = Path(item.staged_wav)
        expected_srt = Path(item.local_ja_srt)
        command = build_asr_command(wav_path, self.options, output_dir=work_dir)

        last_result: ProcessResult | None = None
        last_error: str | None = None
        for attempt in range(self.options.asr_retries + 1):
            retry_env = None
            if attempt > 0 and _is_fatal_gpu_asr_error(last_error):
                escalated = self.hardware_adapter.gpu_retry_env(os.environ)
                if escalated is not None:
                    retry_env, retry_tag = escalated
                    self.log(f"[ASR] 检测到 GPU 运行时错，启用 {retry_tag} 重试：{item.video_stem}")

            run_kwargs: dict[str, Any] = {}
            if retry_env is not None:
                run_kwargs["env"] = retry_env
            result = self.runner.run(command, **run_kwargs)
            last_result = result

            if result.return_code != 0:
                last_error = result.stderr_tail or "asr failed"
            elif expected_srt.exists() and is_valid_srt(expected_srt):
                return result, None
            elif _is_empty_srt(expected_srt):
                return result, NO_SUBTITLES_REASON
            else:
                last_error = f"expected Japanese SRT missing or invalid: {expected_srt}"

            if _is_interrupted_return_code(result.return_code):
                break

        assert last_result is not None
        return last_result, last_error or "asr failed"

    def _dual_asr_archive_path(self, item: StagedItem) -> Path:
        actress_dir = Path(item.root).name or "unknown"
        return self.asr_archive_dir / actress_dir / f"{item.video_stem}{DEFAULT_DUAL_ASR_NAS_SUFFIX}"

    def _archive_local_dual_asr(self, item: StagedItem) -> Path | None:
        """Persist raw anime-whisper + kotoba schema into local asr_archive/ (survives work_dir cleanup)."""
        work_marker = Path(item.work_dir) / DEFAULT_DUAL_ASR_MARKER
        local_ja = Path(item.local_ja_srt)
        try:
            return archive_dual_asr_artifact(
                work_marker if work_marker.is_file() else None,
                local_ja,
                self._dual_asr_archive_path(item),
                video_stem=item.video_stem,
                model_id=self.dual_asr_model,
            )
        except Exception as exc:
            self.log(f"[Dual-ASR Archive] {item.video_stem} 本地归档跳过（不影响主流程）：{exc}")
            return None

    def _run_local_dual_asr(self, item: StagedItem) -> float:
        """Stage 1B: run isolated GPU FP16 kotoba-whisper on non-moan dialogue windows (graceful fallback on error)."""
        work_dir = Path(item.work_dir)
        dual_marker = work_dir / DEFAULT_DUAL_ASR_MARKER
        if dual_marker.is_file():
            return 0.0
        wav_path = Path(item.staged_wav)
        local_ja = Path(item.local_ja_srt)
        if not wav_path.is_file() or not local_ja.is_file():
            return 0.0

        cmd = build_dual_asr_command(
            wav_path,
            local_ja,
            dual_marker,
            model_id=self.dual_asr_model,
            attn_implementation=self.hardware_adapter.dual_asr_attn_implementation(),
        )
        dual_env = self.hardware_adapter.dual_asr_env(os.environ)
        try:
            result = self.runner.run(cmd, env=dual_env)
            if result.return_code == 0 and dual_marker.is_file():
                try:
                    meta = json.loads(dual_marker.read_text(encoding="utf-8"))
                    self.log(
                        f"[Dual-ASR] {item.video_stem}: 补扫 {meta.get('windows', 0)} 个对话窗 "
                        f"（跳过 {meta.get('skipped_pct', 0.0):.1f}% 静音/喘息），"
                        f"耗时 {result.seconds:.1f}s，音节差异 {meta.get('diff_count', 0)}/{meta.get('total_cues', 0)} 句"
                    )
                except Exception:
                    self.log(f"[Dual-ASR] {item.video_stem}: 补扫完成（{result.seconds:.1f}s）")
                return result.seconds
            err_msg = result.stderr_tail or f"rc={result.return_code}"
            self.log(f"[Dual-ASR] {item.video_stem} 补扫跳过（回退单 ASR，不阻塞主流程）：{err_msg}")
            return result.seconds
        except Exception as exc:
            self.log(f"[Dual-ASR] {item.video_stem} 补扫异常（回退单 ASR，不阻塞主流程）：{exc}")
            return 0.0

    def _run_local_translation(self, item: StagedItem) -> tuple[bool, float, str | None]:
        local_ja = Path(item.local_ja_srt)
        local_zh = Path(item.local_zh_srt)
        env = build_translation_env(self.options, base_env=os.environ)
        api_key = env.get("DEEPSEEK_API_KEY", "").strip()

        dual_marker = Path(item.work_dir) / DEFAULT_DUAL_ASR_MARKER
        asr2_by_no, diff_nos = load_dual_asr_alignment(dual_marker)
        has_dual_asr = bool(asr2_by_no)

        name_glossary: str | None = None
        if self.enable_name_repair and item.actresses:
            marker = Path(item.work_dir) / ".ja_names_repaired.json"
            if api_key or self.name_repair_fn is not repair_and_build_glossary:
                try:
                    glossary_txt, applied, rep_usage = self.name_repair_fn(
                        local_ja,
                        item.actresses,
                        title=item.movie_title or "",
                        plot=item.movie_plot or "",
                        cache=self._profile_cache,
                        api_key=api_key,
                        marker_path=marker,
                        now_fn=self.now_fn,
                    )
                    if glossary_txt:
                        name_glossary = glossary_txt
                    if applied > 0:
                        self.log(
                            f"[Name Repair] {item.video_stem}: 修正 {applied} 处日文字幕人名 "
                            f"({rep_usage.total_tokens:,} tok / ¥{rep_usage.cost_cny:.4f})"
                        )
                except Exception as exc:
                    self.log(f"[Name Repair] {item.video_stem} 人名预精修跳过（不阻塞翻译）：{exc}")

        discovered_characters: list[dict[str, Any]] = []
        speaker_tags: dict[int, str] = {}
        doc_marker = Path(item.work_dir) / ".ja_doctor.json"
        # Zero-Arb Direct-Dual: when Dual-ASR alignment exists, skip standalone Stage 1.5 LLM call (¥0!)
        run_stage15_doctor = self.enable_story_polish and (
            not has_dual_asr or self.ja_doctor_fn is not run_ja_asr_phonetic_doctor
        )
        if run_stage15_doctor:
            if api_key or self.ja_doctor_fn is not run_ja_asr_phonetic_doctor:
                try:
                    cached_chars = [
                        c for a in item.actresses if (c := self._profile_cache.get(a)) is not None
                    ]
                    doctor_model = self.polish_model
                    discovered_characters, doc_fixes, doc_usage = self.ja_doctor_fn(
                        local_ja,
                        item.actresses,
                        title=item.movie_title or "",
                        plot=item.movie_plot or "",
                        tags=item.movie_tags,
                        actress_profile={"characters": cached_chars} if cached_chars else None,
                        api_key=api_key,
                        model=doctor_model,
                        marker_path=doc_marker,
                        now_fn=self.now_fn,
                    )
                    speaker_tags = load_speaker_tags_from_marker(doc_marker)
                    if doc_fixes > 0 or doc_usage.requests > 0:
                        self.log(
                            f"[JA Doctor/{doctor_model}] {item.video_stem}: 音近修复/分角色 {doc_fixes} 处 "
                            f"({doc_usage.total_tokens:,} tok / ¥{doc_usage.cost_cny:.4f})"
                        )
                except Exception as exc:
                    self.log(f"[JA Doctor] {item.video_stem} 日文剧本精修跳过（不阻塞翻译）：{exc}")

        story_guide: str | None = None
        if self.enable_story_polish and (item.movie_title or item.movie_plot):
            card_marker = Path(item.work_dir) / ".story_persona_card.json"
            if api_key or self.story_card_fn is not build_story_card_and_repair_roles:
                try:
                    card_kwargs: dict[str, Any] = {
                        "title": item.movie_title or "",
                        "plot": item.movie_plot or "",
                        "tags": item.movie_tags,
                        "name_glossary": name_glossary or "",
                        "discovered_characters": discovered_characters,
                        "api_key": api_key,
                        "model": self.edge_model,
                        "marker_path": card_marker,
                        "now_fn": self.now_fn,
                    }
                    if has_dual_asr and self.story_card_fn is build_story_card_and_repair_roles:
                        card_kwargs["asr2_by_no"] = asr2_by_no
                    guide_txt, role_fixes, card_usage = self.story_card_fn(
                        local_ja,
                        item.actresses,
                        **card_kwargs,
                    )
                    if guide_txt:
                        story_guide = guide_txt
                    if role_fixes > 0 or card_usage.requests > 0:
                        self.log(
                            f"[Story Card/{self.edge_model}] {item.video_stem}: 生成剧情人设卡，修正 {role_fixes} 处配角称谓 "
                            f"({card_usage.total_tokens:,} tok / ¥{card_usage.cost_cny:.4f})"
                        )
                except Exception as exc:
                    self.log(f"[Story Card] {item.video_stem} 剧情人设卡跳过（不阻塞翻译）：{exc}")

        # Keep local_ja pure Japanese for NAS writeback; pass Direct-Dual / speaker-tagged temp copy to PySubtrans
        temp_tx_ja = Path(item.work_dir) / f"{item.video_stem}.ja.tx_input.srt"
        if has_dual_asr:
            tx_input_ja = write_direct_dual_ja_srt(
                local_ja,
                temp_tx_ja,
                asr2_by_no=asr2_by_no,
                diff_nos=diff_nos,
                speaker_tags=speaker_tags,
            )
        elif speaker_tags:
            tx_input_ja = write_speaker_tagged_ja_srt(local_ja, temp_tx_ja, speaker_tags)
        else:
            tx_input_ja = local_ja

        command = build_translation_command(
            tx_input_ja,
            self.options,
            actresses=item.actresses,
            movie_title=item.movie_title,
            movie_plot=item.movie_plot,
            movie_tags=item.movie_tags,
            name_glossary=name_glossary,
            story_guide=story_guide,
            output_path=local_zh,
        )

        total_seconds = 0.0
        last_error: str | None = None
        for _attempt in range(self.options.translation_retries + 1):
            result = self.runner.run(command, env=env)
            total_seconds += result.seconds
            if result.return_code == 0 and local_zh.exists() and is_complete_translation_srt(local_zh, local_ja):
                clean_leaked_context_tags_in_srt(local_zh, wrap_long_lines=False)
                if self.enable_story_polish and (
                    api_key or self.whole_movie_polish_fn is not whole_movie_sparse_polish
                ):
                    polish_marker = Path(item.work_dir) / ".zh_polished.json"
                    try:
                        pol_kwargs: dict[str, Any] = {
                            "subtrans_path": tx_input_ja.with_suffix(".subtrans"),
                            "ja_srt_path": local_ja,
                            "name_glossary": name_glossary or "",
                            "story_guide": story_guide or "",
                            "discovered_characters": discovered_characters,
                            "speaker_tags": speaker_tags,
                            "api_key": api_key,
                            "model": self.polish_model,
                            "marker_path": polish_marker,
                            "now_fn": self.now_fn,
                        }
                        if has_dual_asr and self.whole_movie_polish_fn is whole_movie_sparse_polish:
                            pol_kwargs["asr2_by_no"] = asr2_by_no
                            pol_kwargs["diff_nos"] = diff_nos
                        polished_n, pol_usage = self.whole_movie_polish_fn(
                            local_zh,
                            **pol_kwargs,
                        )
                        if polished_n > 0 or pol_usage.requests > 0:
                            self.log(
                                f"[Whole Polish/{self.polish_model}] {item.video_stem}: P4 缓存双阶段总编打磨修正 {polished_n} 处 "
                                f"({pol_usage.total_tokens:,} tok / ¥{pol_usage.cost_cny:.4f})"
                            )
                    except Exception as exc:
                        self.log(f"[Whole Polish] {item.video_stem} 整片打磨跳过（保留已翻译字幕）：{exc}")
                clean_leaked_context_tags_in_srt(local_zh, wrap_long_lines=True)
                return True, total_seconds, None
            last_error = result.stderr_tail or f"translation failed (rc={result.return_code})"
            if _is_interrupted_return_code(result.return_code):
                break
        return False, total_seconds, last_error

    def _ingest_usage_sidecar(self, item: StagedItem) -> None:
        sidecar = usage_sidecar_path(item.local_zh_srt)
        loaded = UsageAccumulator.load(sidecar)
        marker_names = (
            ".ja_names_repaired.json",
            ".ja_doctor.json",
            ".story_persona_card.json",
            ".zh_polished.json",
        )
        extra_usages: list[dict[str, Any]] = []
        for fname in marker_names:
            marker = Path(item.work_dir) / fname
            if not marker.is_file():
                continue
            try:
                raw_marker = json.loads(marker.read_text(encoding="utf-8"))
                if isinstance(raw_marker.get("usage"), dict) and int(raw_marker["usage"].get("requests") or 0) > 0:
                    extra_usages.append(raw_marker["usage"])
            except Exception:
                continue

        if (loaded is None or loaded.requests <= 0) and not extra_usages:
            return

        prompt_tok = (loaded.prompt_tokens if loaded else 0) + sum(int(u.get("prompt_tokens") or 0) for u in extra_usages)
        hit_tok = (loaded.cache_hit_tokens if loaded else 0) + sum(int(u.get("cache_hit_tokens") or 0) for u in extra_usages)
        miss_tok = (loaded.cache_miss_tokens if loaded else 0) + sum(int(u.get("cache_miss_tokens") or 0) for u in extra_usages)
        out_tok = (loaded.output_tokens if loaded else 0) + sum(int(u.get("output_tokens") or 0) for u in extra_usages)
        tot_tok = (loaded.total_tokens if loaded else 0) + sum(int(u.get("total_tokens") or 0) for u in extra_usages)
        cost = (loaded.cost_cny if loaded else 0.0) + sum(float(u.get("cost_cny") or 0.0) for u in extra_usages)

        item.prompt_tokens = prompt_tok
        item.cache_hit_tokens = hit_tok
        item.cache_miss_tokens = miss_tok
        item.output_tokens = out_tok
        item.total_tokens = tot_tok
        item.cost_cny = round(cost, 6)
        item.usage_tracked = True

    def _submit_eligible_translations(
        self,
        tx_pool: ThreadPoolExecutor,
        pending: dict[Future[tuple[bool, float, str | None]], StagedItem],
        in_flight_tx_ids: set[str],
        manifest: StagingManifest,
    ) -> int:
        if not self._can_submit_translation():
            return 0
        root_order = {str(r): idx for idx, r in enumerate(self.roots)}
        submitted = 0
        with self._lock:
            eligible = [
                (root_order.get(it.root, len(root_order)), idx, it)
                for idx, it in enumerate(manifest.items.values())
                if it.status == "asr_done"
                and it.item_id not in in_flight_tx_ids
                and Path(it.local_ja_srt).exists()
            ]
            eligible.sort(key=lambda entry: (entry[0], entry[1]))
            for _r_idx, _idx, item in eligible:
                in_flight_tx_ids.add(item.item_id)
                pending[tx_pool.submit(self._run_local_translation, item)] = item
                submitted += 1
        if submitted:
            self.log(f"[Translate] 空闲时段已派发 {submitted} 部待翻译字幕至后台翻译池。")
        return submitted

    def _deferred_translation_count(
        self,
        manifest: StagingManifest,
        in_flight_tx_ids: set[str],
    ) -> int:
        if self.asr_only:
            return 0
        with self._lock:
            return sum(
                1
                for it in manifest.items.values()
                if it.status == "asr_done"
                and it.item_id not in in_flight_tx_ids
                and Path(it.local_ja_srt).exists()
            )

    def _drain_completed_translations(
        self,
        pending: dict[Future[tuple[bool, float, str | None]], StagedItem],
        manifest: StagingManifest,
        *,
        in_flight_tx_ids: set[str] | None = None,
        wait_all: bool = False,
    ) -> None:
        with self._lock:
            finished = [fut for fut in list(pending) if wait_all or fut.done()]
        for fut in finished:
            with self._lock:
                item = pending.pop(fut, None)
            if item is None:
                continue
            ok, secs, err = fut.result()
            with self._lock:
                if in_flight_tx_ids is not None:
                    in_flight_tx_ids.discard(item.item_id)
                item.translation_seconds = secs
                if ok:
                    item.status = "translated"
                    item.error = None
                    self._ingest_usage_sidecar(item)
                    # Free staged WAV immediately (idempotent if already removed after ASR)
                    wav = Path(item.staged_wav)
                    if wav.exists():
                        wav.unlink(missing_ok=True)
                    usage_note = (
                        f" | {item.total_tokens:,} tok / ¥{item.cost_cny:.4f}"
                        if item.usage_tracked
                        else ""
                    )
                    self.log(
                        f"[Result Pool] 翻译完成（入结果池待回写）：{item.video_stem} ({secs:.1f}s{usage_note})"
                    )
                else:
                    item.status = "failed_translation"
                    item.error = err
                    self.log(f"[Result Pool] 翻译失败：{item.video_stem} -> {err}")
                manifest.save(self.manifest_path)
                self._cond.notify_all()

    def run(self) -> int:
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        manifest = StagingManifest.load(self.manifest_path)
        manifest.roots = [str(r) for r in self.roots]
        manifest.save(self.manifest_path)

        run_deadline = (
            time.monotonic() + self.options.run_minutes * 60.0
            if self.options.run_minutes is not None
            else None
        )
        max_gpu_err = self.options.max_consecutive_gpu_errors

        self._exec_done = False
        self._no_more_tx_submissions = False
        self._abort_nas = False
        self._nas_error = None
        self._in_flight_item_id = None
        self._in_quiet_pause_state = self._is_pull_blocked()
        self._in_peak_pause_state = (not self._can_submit_translation()) if self.offpeak_translate else False

        offpeak_note = (
            f" | DeepSeek 空闲翻译=开启(提前{self.offpeak_lead_minutes}m)"
            if self.offpeak_translate
            else ""
        )
        hb_note = (
            f" | 每 {self.heartbeat_every_videos} 部心跳"
            if self.heartbeat_every_videos > 0
            else ""
        )
        self.log(
            f"[Pipeline] 启动双池流水线：拉取池 [低水位 {self.lo_watermark_hours:.1f}h / 高水位 {self.hi_watermark_hours:.1f}h] "
            f"| 队列共 {len(self.roots)} 个目录{offpeak_note}{hb_note} | 本地暂存 {self.staging_dir}"
        )

        pending_translations: dict[Future[tuple[bool, float, str | None]], StagedItem] = {}
        in_flight_tx_ids: set[str] = set()
        interrupted = False
        quiet_idle_logged = False
        offpeak_wait_logged = False

        with ThreadPoolExecutor(max_workers=max(1, self.options.translate_workers)) as tx_pool:
            with self._lock:
                self._tx_pool = tx_pool
                self._pending_translations = pending_translations
                self._in_flight_tx_ids = in_flight_tx_ids

            # Resume any local items that already finished ASR in an earlier run
            promoted = False
            with self._lock:
                for it in manifest.items.values():
                    if it.status != "asr_done":
                        continue
                    local_ja = Path(it.local_ja_srt)
                    local_zh = Path(it.local_zh_srt)
                    if local_ja.exists() and local_zh.exists() and is_complete_translation_srt(local_zh, local_ja):
                        it.status = "translated"
                        it.error = None
                        self._ingest_usage_sidecar(it)
                        wav = Path(it.staged_wav)
                        if wav.exists():
                            wav.unlink(missing_ok=True)
                        promoted = True
                if promoted:
                    manifest.save(self.manifest_path)
                    self._cond.notify_all()

            nas_thread = threading.Thread(
                target=self._nas_io_loop,
                args=(manifest,),
                name="whisperjav-nas-io",
                daemon=True,
            )
            nas_thread.start()

            try:
                while True:
                    self._check_schedule_transitions(manifest)
                    self._drain_completed_translations(
                        pending_translations,
                        manifest,
                        in_flight_tx_ids=in_flight_tx_ids,
                        wait_all=False,
                    )
                    if self._submit_eligible_translations(
                        tx_pool, pending_translations, in_flight_tx_ids, manifest
                    ):
                        offpeak_wait_logged = False

                    if run_deadline is not None and time.monotonic() >= run_deadline:
                        self.log("[Pipeline] 达到 run_minutes 上限，准备收尾。")
                        with self._lock:
                            self._abort_nas = True
                            self._cond.notify_all()
                        break

                    next_item = self._next_staged_item(manifest)
                    if next_item is None:
                        deferred_tx = self._deferred_translation_count(manifest, in_flight_tx_ids)
                        with self._lock:
                            nas_err = self._nas_error
                            all_exhausted = self._all_roots_exhausted(manifest)
                            nas_alive = nas_thread.is_alive()
                            has_pending_tx = bool(pending_translations)

                        if nas_err is not None:
                            break
                        if deferred_tx > 0:
                            if self._can_submit_translation():
                                self._submit_eligible_translations(
                                    tx_pool, pending_translations, in_flight_tx_ids, manifest
                                )
                                offpeak_wait_logged = False
                                continue
                            if not offpeak_wait_logged:
                                wait_sec = seconds_until_deepseek_offpeak(
                                    self.now_fn(), lead_minutes=self.offpeak_lead_minutes
                                )
                                self.log(
                                    f"[Translate] 当前为 DeepSeek 高峰时段，{deferred_tx} 部已转录字幕"
                                    f"将在空闲时段（约 {wait_sec / 60:.1f} 分钟后）自动半价翻译..."
                                )
                                offpeak_wait_logged = True
                            with self._lock:
                                self._cond.wait(timeout=min(5.0, self.nas_poll_interval))
                            continue

                        if all_exhausted:
                            if has_pending_tx:
                                self._drain_completed_translations(
                                    pending_translations,
                                    manifest,
                                    in_flight_tx_ids=in_flight_tx_ids,
                                    wait_all=True,
                                )
                                continue
                            break
                        if not nas_alive:
                            if has_pending_tx:
                                self._drain_completed_translations(
                                    pending_translations,
                                    manifest,
                                    in_flight_tx_ids=in_flight_tx_ids,
                                    wait_all=True,
                                )
                                continue
                            break

                        # Pull Pool is either actively extracting or sleeping in quiet window
                        if self._is_pull_blocked() and not quiet_idle_logged and self.quiet_window is not None:
                            wait_sec = self.quiet_window.seconds_until_pull_resume(self.now_fn())
                            self.log(
                                f"[Quiet] 拉取池已空，等待静音窗口结束（约 {wait_sec / 60:.1f} 分钟）后继续从 NAS 拉取..."
                            )
                            quiet_idle_logged = True

                        wait_timeout = (
                            min(1.0, self.nas_poll_interval)
                            if has_pending_tx
                            else min(5.0, self.nas_poll_interval)
                        )
                        with self._lock:
                            if self._next_staged_item(manifest) is None and not self._all_roots_exhausted(manifest):
                                self._cond.wait(timeout=wait_timeout)
                        continue

                    quiet_idle_logged = False

                    # Process next locally staged WAV (ZERO NAS I/O!)
                    with self._lock:
                        self._in_flight_item_id = next_item.item_id
                        remaining_h = self._buffered_hours(manifest)
                        self._cond.notify_all()

                    self.log(
                        f"[Exec Pool] 开始转录：{next_item.video_stem} "
                        f"({next_item.duration_seconds / 60:.1f} min | 拉取池剩余 {remaining_h:.1f}h)"
                    )
                    dual_asr_seconds = 0.0
                    try:
                        asr_result, asr_error = self._run_local_asr(next_item)
                        if asr_error is None:
                            if self.enable_dual_asr:
                                dual_asr_seconds = self._run_local_dual_asr(next_item)
                            self._archive_local_dual_asr(next_item)
                    finally:
                        with self._lock:
                            self._in_flight_item_id = None

                    milestone_count = 0
                    with self._lock:
                        next_item.asr_seconds = asr_result.seconds + dual_asr_seconds
                        if asr_error is None:
                            self._consecutive_gpu_errors = 0
                            next_item.status = "asr_done"
                            next_item.error = None
                            # Free staged WAV immediately after ASR succeeds (translation only reads local_ja_srt)
                            wav = Path(next_item.staged_wav)
                            if wav.exists():
                                wav.unlink(missing_ok=True)
                                try:
                                    wav.parent.rmdir()
                                except OSError:
                                    pass
                            manifest.videos_since_last_heartbeat += 1
                            milestone_count = manifest.videos_since_last_heartbeat
                            manifest.save(self.manifest_path)
                            self._cond.notify_all()
                            asr_outcome = "ok"
                        elif asr_error == NO_SUBTITLES_REASON and asr_result.return_code == 0:
                            self._consecutive_gpu_errors = 0
                            next_item.status = "completed_no_subtitles"
                            next_item.no_subtitles = True
                            next_item.error = None
                            wav = Path(next_item.staged_wav)
                            if wav.exists():
                                wav.unlink(missing_ok=True)
                            manifest.videos_since_last_heartbeat += 1
                            milestone_count = manifest.videos_since_last_heartbeat
                            manifest.save(self.manifest_path)
                            self._cond.notify_all()
                            asr_outcome = "no_subtitles"
                        else:
                            next_item.status = "failed_asr"
                            next_item.error = asr_error
                            manifest.save(self.manifest_path)
                            self._cond.notify_all()
                            asr_outcome = "failed"

                    if asr_outcome == "ok":
                        if self.asr_only:
                            self.log(
                                f"[Exec Pool] 双 ASR 完成（仅输出日文双 Schema，待回写）：{next_item.video_stem} "
                                f"({asr_result.seconds + dual_asr_seconds:.1f}s)"
                            )
                        elif self._can_submit_translation():
                            self.log(
                                f"[Exec Pool] ASR 完成：{next_item.video_stem} ({asr_result.seconds:.1f}s)，已提交后台翻译"
                            )
                            self._submit_eligible_translations(
                                tx_pool, pending_translations, in_flight_tx_ids, manifest
                            )
                        else:
                            pending_cnt = self._deferred_translation_count(manifest, in_flight_tx_ids)
                            wait_min = (
                                seconds_until_deepseek_offpeak(
                                    self.now_fn(), lead_minutes=self.offpeak_lead_minutes
                                )
                                / 60.0
                            )
                            self.log(
                                f"[Exec Pool] ASR 完成：{next_item.video_stem} ({asr_result.seconds:.1f}s)，"
                                f"当前为 DeepSeek 高峰时段，已暂存待翻译（队列 {pending_cnt} 部，约 {wait_min:.0f} 分钟后空闲提交）"
                            )
                    elif asr_outcome == "no_subtitles":
                        self.log(f"[Exec Pool] 完成但无字幕（入结果池待回写）：{next_item.video_stem}")
                    else:
                        self.log(f"[Exec Pool] ASR 失败：{next_item.video_stem} -> {asr_error}")
                        if _is_fatal_gpu_asr_error(asr_error):
                            self._consecutive_gpu_errors += 1
                            if max_gpu_err > 0 and self._consecutive_gpu_errors >= max_gpu_err:
                                self.log(f"[Exec Pool] 连续 GPU 错误达到 {max_gpu_err} 次，停止后续任务。")
                                with self._lock:
                                    self._abort_nas = True
                                    self._cond.notify_all()
                                break
                        else:
                            self._consecutive_gpu_errors = 0

                    if (
                        asr_outcome in ("ok", "no_subtitles")
                        and self.heartbeat_every_videos > 0
                        and milestone_count >= self.heartbeat_every_videos
                    ):
                        self._emit_heartbeat(
                            "progress_milestone",
                            manifest,
                            detail={
                                "completed_since_last": milestone_count,
                                "last_video": next_item.video_stem,
                                "last_actress": Path(next_item.root).name,
                            },
                        )

                    if _is_interrupted_return_code(asr_result.return_code):
                        interrupted = True
                        with self._lock:
                            self._abort_nas = True
                            self._cond.notify_all()
                        break
            except KeyboardInterrupt:
                interrupted = True
                with self._lock:
                    self._abort_nas = True
                    self._cond.notify_all()
            finally:
                with self._lock:
                    self._no_more_tx_submissions = True
                self._drain_completed_translations(
                    pending_translations,
                    manifest,
                    in_flight_tx_ids=in_flight_tx_ids,
                    wait_all=True,
                )
                with self._lock:
                    self._exec_done = True
                    self._cond.notify_all()
                nas_thread.join()
                with self._lock:
                    self._tx_pool = None
                    self._pending_translations = None
                    self._in_flight_tx_ids = None

                # On graceful deadline exit (non-interrupt, outside quiet window), flush completed results
                if (
                    self._abort_nas
                    and not interrupted
                    and not self._is_quiet()
                    and self._has_pending_writebacks(manifest)
                ):
                    self.flush_writebacks(manifest)

        if self._nas_error is not None:
            return 1
        with self._lock:
            has_failures = any(
                it.status in ("failed_asr", "failed_translation")
                for it in manifest.items.values()
            )
        return 1 if has_failures else 0
