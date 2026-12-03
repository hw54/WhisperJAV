from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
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
from .discovery import (
    classify_video,
    discover_media_files,
    is_complete_translation_srt,
    is_valid_srt,
)
from .models import BatchOptions, ProcessResult
from .nfo import extract_metadata_from_nfo, find_nfo_for_video
from .runners import SubprocessRunner
from .scheduler import (
    NO_SUBTITLES_REASON,
    _is_empty_srt,
    _is_fatal_gpu_asr_error,
    _is_interrupted_return_code,
)

DEFAULT_STAGING_SUBDIR = Path("whisperjav_staging")
DEFAULT_STAGE_TARGET_HOURS = 150.0
DEFAULT_QUIET_LEAD_MINUTES = 5
DEFAULT_PRE_QUIET_TOPUP_MINUTES = 60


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
        # Wraps past midnight (e.g., 23:55 -> 07:30)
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
    status: str = "staged"
    error: str | None = None
    asr_seconds: float = 0.0
    translation_seconds: float = 0.0


@dataclass
class StagingManifest:
    roots: list[str] = field(default_factory=list)
    items: dict[str, StagedItem] = field(default_factory=dict)
    exhausted_roots: list[str] = field(default_factory=list)
    skipped_videos: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> StagingManifest:
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = {
            item_id: StagedItem(**payload)
            for item_id, payload in (raw.get("items") or {}).items()
        }
        return cls(
            roots=list(raw.get("roots") or []),
            items=items,
            exhausted_roots=list(raw.get("exhausted_roots") or []),
            skipped_videos=dict(raw.get("skipped_videos") or {}),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "roots": self.roots,
            "exhausted_roots": self.exhausted_roots,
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


class StagedQuietBatchRunner:
    """Local NVMe audio staging + quiet-window NAS scheduler.

    Guarantees ZERO NAS I/O during the configured quiet window (e.g. 00:00-07:30):
      1. Daytime / pre-quiet burst pull: single-threaded sequential 16kHz WAV extraction
         into local NVMe up to ``stage_target_hours`` (also caching NFO context).
      2. 24/7 local NVMe crunch: ASR (ROCm GPU) + concurrent DeepSeek translation
         run strictly against local NVMe staging files.
      3. Daytime burst writeback: atomically copies completed ``.ja.pass1.srt`` and
         ``.ja.pass1.chinese.srt`` back to NAS and removes local staging artifacts.
    """

    def __init__(
        self,
        roots: Sequence[Path],
        options: BatchOptions,
        *,
        staging_dir: Path,
        quiet_window: QuietWindow | None = None,
        stage_target_hours: float = DEFAULT_STAGE_TARGET_HOURS,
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
        self.quiet_window = quiet_window
        self.stage_target_hours = max(0.5, float(stage_target_hours))
        self.runner = runner or SubprocessRunner(stream=options.stream)
        self.audio_extractor = audio_extractor
        self.now_fn = now_fn
        self.sleep_fn = sleep_fn
        self.log = log_fn
        self._consecutive_gpu_errors = 0

    def _is_quiet(self) -> bool:
        return self.quiet_window is not None and self.quiet_window.is_quiet(self.now_fn())

    def _is_pull_blocked(self) -> bool:
        return self.quiet_window is not None and self.quiet_window.is_nas_pull_blocked(self.now_fn())

    def _is_pre_quiet_topup(self) -> bool:
        return self.quiet_window is not None and self.quiet_window.is_pre_quiet_topup(self.now_fn())

    def _buffered_hours(self, manifest: StagingManifest) -> float:
        return (
            sum(
                item.duration_seconds
                for item in manifest.items.values()
                if item.status == "staged"
            )
            / 3600.0
        )

    def _has_pending_writebacks(self, manifest: StagingManifest) -> bool:
        return any(
            item.status in ("translated", "completed_no_subtitles")
            for item in manifest.items.values()
        )

    def _all_roots_exhausted(self, manifest: StagingManifest) -> bool:
        exhausted = set(manifest.exhausted_roots)
        return all(str(r) in exhausted for r in self.roots)

    def flush_writebacks(self, manifest: StagingManifest) -> int:
        """Write all completed local SRTs back to NAS (strictly skipped in quiet window)."""
        if self._is_quiet():
            return 0

        written = 0
        for item in manifest.items.values():
            if item.status not in ("translated", "completed_no_subtitles"):
                continue
            if self._is_quiet():
                break

            video_path = Path(item.video_path)
            nas_ja = video_path.with_name(f"{item.video_stem}.ja.pass1.srt")
            nas_zh = video_path.with_name(f"{item.video_stem}.ja.pass1.chinese.srt")
            local_ja = Path(item.local_ja_srt)
            local_zh = Path(item.local_zh_srt)

            if item.status == "completed_no_subtitles":
                if local_ja.exists():
                    _atomic_copy_file(local_ja, nas_ja)
                else:
                    nas_ja.write_text("", encoding="utf-8")
                item.status = "written_back"
                self._cleanup_local_item(item)
                written += 1
                self.log(f"[Writeback] 空字幕回写完成：{video_path.name}")
            else:
                if not local_ja.exists() or not local_zh.exists():
                    item.status = "failed_translation"
                    item.error = "local translated SRT missing before writeback"
                    continue
                _atomic_copy_file(local_ja, nas_ja)
                _atomic_copy_file(local_zh, nas_zh)
                item.status = "written_back"
                self._cleanup_local_item(item)
                written += 1
                self.log(f"[Writeback] 字幕已回写 NAS：{nas_zh.name}")

            manifest.save(self.manifest_path)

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
        """Sequentially pull 16kHz WAV audio from NAS into local NVMe until target hours met."""
        if self._is_pull_blocked():
            return 0

        buffered = self._buffered_hours(manifest)
        if not force_topup and buffered >= self.stage_target_hours:
            return 0

        pulled = 0
        exhausted = set(manifest.exhausted_roots)

        for root in self.roots:
            root_str = str(root)
            if root_str in exhausted:
                continue
            if self._is_pull_blocked():
                self.log("[Staging] 即将进入夜间静音窗口，暂停从 NAS 拉取音频。")
                break
            if self._buffered_hours(manifest) >= self.stage_target_hours:
                break

            if not root.exists():
                self.log(f"[Staging] 目录不存在，跳过：{root}")
                exhausted.add(root_str)
                manifest.exhausted_roots = sorted(exhausted)
                manifest.save(self.manifest_path)
                continue

            self.log(f"[Staging] 顺序扫描目录：{root.name}（当前本地缓存 {self._buffered_hours(manifest):.1f}h / 目标 {self.stage_target_hours:.1f}h）")
            media_files = discover_media_files(root, include_audio=self.options.include_audio)
            root_finished = True

            for video_path in media_files:
                if self._is_pull_blocked():
                    self.log("[Staging] 即将进入夜间静音窗口，停止继续拉取 NAS 音频。")
                    root_finished = False
                    break
                if self._buffered_hours(manifest) >= self.stage_target_hours:
                    root_finished = False
                    break

                item_id = _item_id_for(video_path)
                if item_id in manifest.items or str(video_path) in manifest.skipped_videos:
                    continue

                classified = classify_video(video_path, self.options)
                if classified.status != "transcribe_then_translate":
                    manifest.skipped_videos[str(video_path)] = classified.status
                    continue

                duration_sec = float(classified.duration_seconds or 0.0)
                audio_dir = self.staging_dir / "audio" / item_id
                work_dir = self.staging_dir / "work" / item_id
                staged_wav = audio_dir / f"{video_path.stem}.wav"
                local_ja = work_dir / f"{video_path.stem}.ja.pass1.srt"
                local_zh = work_dir / f"{video_path.stem}.ja.pass1.chinese.srt"

                actresses: list[str] = []
                movie_title: str | None = None
                movie_plot: str | None = None
                if not self.options.no_nfo:
                    lookup = find_nfo_for_video(video_path)
                    if lookup.path is not None:
                        nfo = extract_metadata_from_nfo(lookup.path)
                        actresses = list(nfo.actresses)
                        movie_title = nfo.movie_title
                        movie_plot = nfo.movie_plot

                try:
                    elapsed = self.audio_extractor(video_path, staged_wav)
                except Exception as exc:
                    self.log(f"[Staging] 抽取音频失败（跳过）：{video_path.name} -> {exc}")
                    manifest.skipped_videos[str(video_path)] = f"stage_error:{exc}"
                    manifest.save(self.manifest_path)
                    continue

                manifest.items[item_id] = StagedItem(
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
                    status="staged",
                )
                manifest.save(self.manifest_path)
                pulled += 1
                self.log(
                    f"[Staging] 已顺序拉取 {video_path.name} "
                    f"({duration_sec / 60:.1f} min, 耗时 {elapsed:.1f}s | 本地池 {self._buffered_hours(manifest):.1f}h)"
                )

            if root_finished:
                exhausted.add(root_str)
                manifest.exhausted_roots = sorted(exhausted)
                manifest.save(self.manifest_path)

        return pulled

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
                retry_env = dict(os.environ)
                retry_env["AMD_SERIALIZE_KERNEL"] = "3"
                self.log(f"[ASR] 检测到 GPU 运行时错，启用 AMD_SERIALIZE_KERNEL=3 重试：{item.video_stem}")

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

    def _run_local_translation(self, item: StagedItem) -> tuple[bool, float, str | None]:
        local_ja = Path(item.local_ja_srt)
        local_zh = Path(item.local_zh_srt)
        command = build_translation_command(
            local_ja,
            self.options,
            actresses=item.actresses,
            movie_title=item.movie_title,
            movie_plot=item.movie_plot,
            output_path=local_zh,
        )
        env = build_translation_env(self.options, base_env=os.environ)

        total_seconds = 0.0
        last_error: str | None = None
        for _attempt in range(self.options.translation_retries + 1):
            result = self.runner.run(command, env=env)
            total_seconds += result.seconds
            if result.return_code == 0 and local_zh.exists() and is_complete_translation_srt(local_zh, local_ja):
                return True, total_seconds, None
            last_error = result.stderr_tail or f"translation failed (rc={result.return_code})"
            if _is_interrupted_return_code(result.return_code):
                break
        return False, total_seconds, last_error

    def _drain_completed_translations(
        self,
        pending: dict[Future[tuple[bool, float, str | None]], StagedItem],
        manifest: StagingManifest,
        *,
        wait_all: bool = False,
    ) -> None:
        finished = [fut for fut in pending if wait_all or fut.done()]
        for fut in finished:
            item = pending.pop(fut)
            ok, secs, err = fut.result()
            item.translation_seconds = secs
            if ok:
                item.status = "translated"
                item.error = None
                # Free staged WAV immediately; keep only local SRTs until daytime writeback
                wav = Path(item.staged_wav)
                if wav.exists():
                    wav.unlink(missing_ok=True)
                self.log(f"[Translate] 完成（待回写）：{item.video_stem} ({secs:.1f}s)")
            else:
                item.status = "failed_translation"
                item.error = err
                self.log(f"[Translate] 失败：{item.video_stem} -> {err}")
            manifest.save(self.manifest_path)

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

        pending_translations: dict[Future[tuple[bool, float, str | None]], StagedItem] = {}

        with ThreadPoolExecutor(max_workers=max(1, self.options.translate_workers)) as tx_pool:
            # Resume any local items that already finished ASR in an earlier run
            for item in manifest.items.values():
                if item.status == "asr_done" and Path(item.local_ja_srt).exists():
                    pending_translations[tx_pool.submit(self._run_local_translation, item)] = item

            try:
                while True:
                    self._drain_completed_translations(pending_translations, manifest, wait_all=False)

                    if run_deadline is not None and time.monotonic() >= run_deadline:
                        self.log("[Staging] 达到 run_minutes 上限，准备收尾。")
                        break

                    # Daytime / pre-quiet NAS sync: flush completed writebacks & refill buffer
                    if not self._is_quiet() and self._has_pending_writebacks(manifest):
                        # Only touch NAS when buffer is empty, pre-quiet top-up, or all roots done
                        buffered = self._buffered_hours(manifest)
                        if (
                            buffered <= 0.01
                            or self._is_pre_quiet_topup()
                            or self._all_roots_exhausted(manifest)
                        ):
                            self.flush_writebacks(manifest)

                    buffered = self._buffered_hours(manifest)
                    if not self._is_pull_blocked() and not self._all_roots_exhausted(manifest):
                        if buffered <= 0.01:
                            self.refill_staging(manifest, force_topup=False)
                        elif self._is_pre_quiet_topup() and buffered < self.stage_target_hours:
                            self.log(
                                f"[Staging] 进入睡前补货窗口（当前本地池 {buffered:.1f}h < 目标 {self.stage_target_hours:.1f}h），"
                                "先顺序补满过夜音频..."
                            )
                            self.refill_staging(manifest, force_topup=True)

                    next_item = next(
                        (it for it in manifest.items.values() if it.status == "staged"),
                        None,
                    )
                    if next_item is None:
                        if pending_translations:
                            self._drain_completed_translations(pending_translations, manifest, wait_all=True)
                            continue
                        if self._all_roots_exhausted(manifest):
                            if self._has_pending_writebacks(manifest):
                                if self._is_quiet():
                                    wait_sec = self.quiet_window.seconds_until_end(self.now_fn())
                                    self.log(
                                        f"[Quiet] 本地缓冲已全部算完，当前处于静音窗口，等待 {wait_sec / 60:.1f} 分钟后回写 NAS..."
                                    )
                                    self.sleep_fn(min(wait_sec, 60.0))
                                    continue
                                self.flush_writebacks(manifest)
                            break

                        # Still have unstaged roots, but currently in quiet/pull-blocked window
                        if self._is_pull_blocked():
                            wait_sec = (
                                self.quiet_window.seconds_until_end(self.now_fn())
                                if self._is_quiet()
                                else 60.0
                            )
                            self.log(
                                f"[Quiet] 本地缓冲已算完，等待静音窗口结束（约 {wait_sec / 60:.1f} 分钟）后再访问 NAS..."
                            )
                            self.sleep_fn(min(wait_sec, 60.0))
                            continue
                        break

                    # Process next locally staged WAV (ZERO NAS I/O!)
                    self.log(
                        f"[Local ASR] 开始转录：{next_item.video_stem} "
                        f"({next_item.duration_seconds / 60:.1f} min | 本地剩余池 {self._buffered_hours(manifest):.1f}h)"
                    )
                    asr_result, asr_error = self._run_local_asr(next_item)
                    next_item.asr_seconds = asr_result.seconds

                    if asr_error is None:
                        self._consecutive_gpu_errors = 0
                        next_item.status = "asr_done"
                        next_item.error = None
                        manifest.save(self.manifest_path)
                        self.log(f"[Local ASR] 完成：{next_item.video_stem} ({asr_result.seconds:.1f}s)，已提交后台翻译")
                        pending_translations[tx_pool.submit(self._run_local_translation, next_item)] = next_item
                    elif asr_error == NO_SUBTITLES_REASON and asr_result.return_code == 0:
                        self._consecutive_gpu_errors = 0
                        next_item.status = "completed_no_subtitles"
                        next_item.error = None
                        wav = Path(next_item.staged_wav)
                        if wav.exists():
                            wav.unlink(missing_ok=True)
                        manifest.save(self.manifest_path)
                        self.log(f"[Local ASR] 完成但无字幕：{next_item.video_stem}")
                    else:
                        next_item.status = "failed_asr"
                        next_item.error = asr_error
                        manifest.save(self.manifest_path)
                        self.log(f"[Local ASR] 失败：{next_item.video_stem} -> {asr_error}")
                        if _is_fatal_gpu_asr_error(asr_error):
                            self._consecutive_gpu_errors += 1
                            if max_gpu_err > 0 and self._consecutive_gpu_errors >= max_gpu_err:
                                self.log(f"[Local ASR] 连续 GPU 错误达到 {max_gpu_err} 次，停止后续任务。")
                                break
                        else:
                            self._consecutive_gpu_errors = 0

                    if _is_interrupted_return_code(asr_result.return_code):
                        break
            finally:
                self._drain_completed_translations(pending_translations, manifest, wait_all=True)
                if not self._is_quiet() and self._has_pending_writebacks(manifest):
                    self.flush_writebacks(manifest)

        has_failures = any(
            it.status in ("failed_asr", "failed_translation")
            for it in manifest.items.values()
        )
        return 1 if has_failures else 0
