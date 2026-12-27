from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .dual_asr import DEFAULT_DUAL_ASR_NAS_SUFFIX
from .gemini_translate import (
    DEFAULT_GEMINI_THINKING_BUDGET,
    DEFAULT_TRANSLATION_PROFILE,
    GEMINI_META_SUFFIX,
    TRANSLATION_PROFILES,
    GeminiQuotaExhaustedError,
    MovieTranslationResult,
    TranslationTarget,
    find_external_chinese_subtitle,
    has_completed_tx_meta,
    inject_summary_into_nfo,
    is_grok_model,
    resolve_gemini_api_config,
    resolve_grok_api_config,
    resolve_translation_profile,
    translate_movie_with_gemini,
)
from .nfo import find_nfo_for_video
from .staging import QuietWindow, _atomic_copy_file

DEFAULT_TX_STAGING_SUBDIR = "whisperjav_staging_tx"
DEFAULT_TX_WORKERS = 12
DEFAULT_TX_HEARTBEAT_EVERY = 30
DEFAULT_TX_WRITEBACK_BATCH = 30
DEFAULT_TX_POLL_INTERVAL_SEC = 1800.0  # 30 min daytime NAS poll when idle
DEFAULT_QUOTA_RECHECK_SEC = 1800.0  # 30 min backoff when API balance/quota is exhausted
DEFAULT_PRE_QUIET_PULL_MINUTES = 15


def default_tx_staging_dir(env: Mapping[str, str] | None = None) -> Path:
    source = env if env is not None else os.environ
    xdg = source.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / DEFAULT_TX_STAGING_SUBDIR
    return Path.home() / ".cache" / DEFAULT_TX_STAGING_SUBDIR


def _tx_item_id(nas_dir: Path, video_stem: str) -> str:
    key = f"{nas_dir.resolve()}::{video_stem}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


_YEAR_DIR_RE = re.compile(r"^(?:19|20)\d{2}$")


def _resolve_actress_name(root: Path, parent: Path) -> str:
    """Resolve actress folder name whether `root` is an actress folder or a parent archive (e.g. `AV/`)."""
    try:
        rel = parent.relative_to(root).parts
    except ValueError:
        return root.name
    if len(rel) >= 3 and not _YEAR_DIR_RE.match(rel[0]):
        if rel[0] in ("A已引退", "已引退") and len(rel) >= 4 and not _YEAR_DIR_RE.match(rel[1]):
            return rel[1]
        return rel[0]
    return root.name


@dataclass
class StagedTxItem:
    item_id: str
    root: str
    actress: str
    video_stem: str
    source_kind: str  # "dual_asr" | "single_asr"
    is_deepseek_upgrade: bool
    nas_dir: str
    nas_zh_srt: str
    nas_meta_json: str
    local_dir: str
    local_dual_asr: str | None
    local_ja_srt: str | None
    local_nfo: str | None
    local_story_card: str | None
    local_zh_srt: str
    local_meta_json: str
    nas_nfo: str | None = None
    nas_summary_txt: str | None = None
    local_summary_txt: str | None = None
    local_ext_sub: str | None = None
    status: str = "staged"  # staged | translated | written_back | failed
    total_cues: int = 0
    elapsed_sec: float = 0.0
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    nominal_usd: float = 0.0
    nominal_cny: float = 0.0
    error: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StagedTxItem:
        return cls(
            item_id=str(data["item_id"]),
            root=str(data["root"]),
            actress=str(data["actress"]),
            video_stem=str(data["video_stem"]),
            source_kind=str(data.get("source_kind") or "dual_asr"),
            is_deepseek_upgrade=bool(data.get("is_deepseek_upgrade", False)),
            nas_dir=str(data["nas_dir"]),
            nas_zh_srt=str(data["nas_zh_srt"]),
            nas_meta_json=str(data["nas_meta_json"]),
            local_dir=str(data["local_dir"]),
            local_dual_asr=data.get("local_dual_asr"),
            local_ja_srt=data.get("local_ja_srt"),
            local_nfo=data.get("local_nfo"),
            local_story_card=data.get("local_story_card"),
            local_zh_srt=str(data["local_zh_srt"]),
            local_meta_json=str(data["local_meta_json"]),
            nas_nfo=data.get("nas_nfo"),
            nas_summary_txt=data.get("nas_summary_txt"),
            local_summary_txt=data.get("local_summary_txt"),
            local_ext_sub=data.get("local_ext_sub"),
            status=str(data.get("status") or "staged"),
            total_cues=int(data.get("total_cues") or 0),
            elapsed_sec=float(data.get("elapsed_sec") or 0.0),
            uncached_input_tokens=int(data.get("uncached_input_tokens") or 0),
            cache_read_tokens=int(data.get("cache_read_tokens") or 0),
            output_tokens=int(data.get("output_tokens") or 0),
            thinking_tokens=int(data.get("thinking_tokens") or 0),
            nominal_usd=float(data.get("nominal_usd") or 0.0),
            nominal_cny=float(data.get("nominal_cny") or 0.0),
            error=data.get("error"),
        )


@dataclass
class TxManifest:
    items: dict[str, StagedTxItem] = field(default_factory=dict)
    videos_since_last_heartbeat: int = 0
    pull_batches_total: int = 0
    writeback_batches_total: int = 0
    completed_actresses_notified: dict[str, int] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> TxManifest:
        if not path.is_file():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        items = {
            k: StagedTxItem.from_dict(v)
            for k, v in (raw.get("items") or {}).items()
            if isinstance(v, Mapping)
        }
        return cls(
            items=items,
            videos_since_last_heartbeat=int(raw.get("videos_since_last_heartbeat") or 0),
            pull_batches_total=int(raw.get("pull_batches_total") or 0),
            writeback_batches_total=int(raw.get("writeback_batches_total") or 0),
            completed_actresses_notified={
                str(k): int(v) for k, v in (raw.get("completed_actresses_notified") or {}).items()
            },
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "items": {k: asdict(v) for k, v in self.items.items()},
                    "videos_since_last_heartbeat": self.videos_since_last_heartbeat,
                    "pull_batches_total": self.pull_batches_total,
                    "writeback_batches_total": self.writeback_batches_total,
                    "completed_actresses_notified": self.completed_actresses_notified,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, path)


class StagedTranslationDaemon:
    """Decoupled NAS-aware translation batch daemon backed by direct Gemini Neon v1beta API.

    Features:
    - Pulls lightweight Dual-ASR (.dual_asr.json / .ja.pass1.srt + .nfo) batches from NAS into local staging.
    - Auto-upgrades existing DeepSeek subtitles when `.dual_asr.json` exists without a `.gemini_meta.json`
      (or legacy `.agy_meta.json`) marker, backing up old subtitles as `.deepseek.bak`.
    - Strict quiet-window isolation: sweeps NAS before sleep, ZERO NAS reads/writes during quiet window,
      translates locally overnight, and batch-flushes completed subtitles back to NAS upon waking.
    - API balance/quota pause & auto-resume from exact mid-movie `.gemini_state.json` checkpoints.
    - Feishu notifications via existing hook protocol: batch pull, batch writeback, 30-movie milestone,
      actress completion, quiet pause/resume, and quota pause/resume.
    """

    def __init__(
        self,
        roots: Sequence[Path],
        *,
        staging_dir: Path | None = None,
        quiet_window: QuietWindow | None = None,
        profile: str = DEFAULT_TRANSLATION_PROFILE,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        editor_model: str | None = None,
        summary_model: str | None = None,
        enable_polish: bool | None = None,
        thinking_budget: int = DEFAULT_GEMINI_THINKING_BUDGET,
        batch_size: int | None = None,
        upgrade_deepseek: bool = True,
        overwrite: bool = False,
        dual_asr_only: bool = False,
        workers: int = DEFAULT_TX_WORKERS,
        write_summary: bool = True,
        update_nfo: bool = True,
        deepseek_fallback: bool = True,
        drop_pure_moans: bool = True,
        ext_sub_ref: bool = True,
        writeback_batch_size: int = DEFAULT_TX_WRITEBACK_BATCH,
        heartbeat_every_videos: int = DEFAULT_TX_HEARTBEAT_EVERY,
        nas_poll_interval: float = DEFAULT_TX_POLL_INTERVAL_SEC,
        quota_recheck_sec: float = DEFAULT_QUOTA_RECHECK_SEC,
        pre_quiet_pull_minutes: int = DEFAULT_PRE_QUIET_PULL_MINUTES,
        once: bool = False,
        on_event_hook: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        translate_fn: Callable[..., MovieTranslationResult] = translate_movie_with_gemini,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        prof = resolve_translation_profile(
            profile,
            model=model,
            editor_model=editor_model,
            summary_model=summary_model,
            enable_polish=enable_polish,
            batch_size=batch_size,
        )
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        self.staging_dir = Path(staging_dir or default_tx_staging_dir()).expanduser().resolve()
        self.manifest_path = self.staging_dir / "tx_manifest.json"
        self.quiet_window = quiet_window
        self.profile = str(prof["profile"])
        self.api_base = api_base
        self.api_key = api_key
        self.model = str(prof["model"])
        self.editor_model: str | None = prof["editor_model"]
        self.summary_model = str(prof["summary_model"])
        self.enable_polish = bool(prof["enable_polish"])
        self.thinking_budget = int(thinking_budget)
        self.batch_size = max(1, int(prof["batch_size"]))
        self.upgrade_deepseek = bool(upgrade_deepseek)
        self.overwrite = bool(overwrite)
        self.dual_asr_only = bool(dual_asr_only)
        self.workers = max(1, int(workers))
        self.write_summary = bool(write_summary)
        self.update_nfo = bool(update_nfo)
        self.deepseek_fallback = bool(deepseek_fallback)
        self.drop_pure_moans = bool(drop_pure_moans)
        self.ext_sub_ref = bool(ext_sub_ref)
        self.writeback_batch_size = max(1, int(writeback_batch_size))
        self.heartbeat_every_videos = max(0, int(heartbeat_every_videos))
        self.nas_poll_interval = max(1.0, float(nas_poll_interval))
        self.quota_recheck_sec = max(5.0, float(quota_recheck_sec))
        self.pre_quiet_pull_minutes = max(0, int(pre_quiet_pull_minutes))
        self.once = bool(once)
        self.on_event_hook = on_event_hook
        self.on_event = on_event
        self.translate_fn = translate_fn
        self.now_fn = now_fn or (lambda: datetime.now().astimezone())
        self.sleep_fn = sleep_fn
        self.log = log_fn

        self._in_quiet_state = False
        self._did_pre_quiet_pull_date: str | None = None

    def _now(self) -> datetime:
        dt = self.now_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
        return dt

    def _is_quiet(self, now: datetime | None = None) -> bool:
        if self.quiet_window is None:
            return False
        t = now or self._now()
        return self.quiet_window.is_quiet(t)

    def _is_in_pre_quiet_window(self, now: datetime) -> bool:
        if self.quiet_window is None or self.pre_quiet_pull_minutes <= 0:
            return False
        if self.quiet_window.is_quiet(now):
            return False
        start_today = now.replace(
            hour=self.quiet_window.start_minute // 60,
            minute=self.quiet_window.start_minute % 60,
            second=0,
            microsecond=0,
        )
        if start_today < now:
            start_today += timedelta(days=1)
        secs_until = (start_today - now).total_seconds()
        return 0.0 < secs_until <= self.pre_quiet_pull_minutes * 60.0

    def _build_payload(
        self,
        event: str,
        manifest: TxManifest,
        *,
        detail: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        items = list(manifest.items.values())
        staged = sum(1 for it in items if it.status == "staged")
        translated = sum(1 for it in items if it.status == "translated")
        written_back = sum(1 for it in items if it.status == "written_back")
        failed = sum(1 for it in items if it.status == "failed")
        done_total = translated + written_back
        tot_in = sum(it.uncached_input_tokens for it in items if it.status in ("translated", "written_back"))
        tot_cached = sum(it.cache_read_tokens for it in items if it.status in ("translated", "written_back"))
        tot_out = sum(it.output_tokens for it in items if it.status in ("translated", "written_back"))
        tot_nom_cny = round(
            sum(it.nominal_cny for it in items if it.status in ("translated", "written_back")), 4
        )
        tot_nom_usd = round(
            sum(it.nominal_usd for it in items if it.status in ("translated", "written_back")), 5
        )
        hit_pct = round(100.0 * tot_cached / max(1, tot_in + tot_cached), 1)
        return {
            "pipeline_role": "translate",
            "event": event,
            "timestamp": self._now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model,
            "batch_size": self.batch_size,
            "tx_progress": {
                "staged": staged,
                "pending_writeback": translated,
                "written_back": written_back,
                "translated_total": done_total,
                "failed": failed,
                "pull_batches": manifest.pull_batches_total,
                "writeback_batches": manifest.writeback_batches_total,
                "quiet_active": self._is_quiet(),
            },
            "tx_accounting": {
                "tracked_videos": done_total,
                "uncached_input_tokens": tot_in,
                "cache_read_tokens": tot_cached,
                "output_tokens": tot_out,
                "cache_hit_pct": hit_pct,
                "nominal_usd": tot_nom_usd,
                "nominal_cny": tot_nom_cny,
            },
            "quota": {},
            "detail": dict(detail or {}),
        }

    def _emit_event(
        self,
        event: str,
        manifest: TxManifest,
        *,
        detail: Mapping[str, Any] | None = None,
    ) -> bool:
        payload = self._build_payload(event, manifest, detail=detail)
        ok = True
        if self.on_event is not None:
            try:
                self.on_event(payload)
            except Exception as exc:
                self.log(f"[Tx-Hook] 回调失败 ({event}): {exc}")
                ok = False
        if self.on_event_hook:
            encoded = json.dumps(payload, ensure_ascii=False)
            try:
                proc = subprocess.run(
                    self.on_event_hook,
                    shell=True,
                    input=encoded,
                    text=True,
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or "").strip()
                    self.log(f"[Tx-Hook] 飞书脚本返回非零 ({proc.returncode}, {event}): {err_msg}")
                    ok = False
            except Exception as exc:
                self.log(f"[Tx-Hook] 飞书脚本异常 ({event}): {exc}")
                ok = False
        return ok

    def pull_batch_from_nas(self, manifest: TxManifest, *, reason: str = "daytime_scan") -> int:
        """Copy all currently eligible NAS ASR outputs into local staging (strictly skipped in quiet window)."""
        if self._is_quiet():
            return 0

        pulled = 0
        upgrades = 0
        actresses_touched: list[str] = []
        stage_root = self.staging_dir / "items"
        stage_root.mkdir(parents=True, exist_ok=True)

        for root in self.roots:
            if self._is_quiet():
                break
            if not root.exists():
                continue

            by_key: dict[tuple[Path, str], dict[str, Path | None]] = {}
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if not d.startswith(".whisperjav") and d != "raw_subs"
                ]
                dp = Path(dirpath)
                for name in sorted(filenames):
                    if name.endswith(DEFAULT_DUAL_ASR_NAS_SUFFIX):
                        stem = name[: -len(DEFAULT_DUAL_ASR_NAS_SUFFIX)]
                        by_key.setdefault((dp, stem), {"dual": None, "ja": None})["dual"] = dp / name
                    elif name.endswith(".ja.pass1.srt"):
                        stem = name[: -len(".ja.pass1.srt")]
                        by_key.setdefault((dp, stem), {"dual": None, "ja": None})["ja"] = dp / name

            for (parent, stem), rec in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
                if self._is_quiet():
                    break
                dual_p = rec["dual"]
                ja_p = rec["ja"]
                if dual_p is None and (self.dual_asr_only or ja_p is None):
                    continue

                nas_zh = parent / f"{stem}.ja.pass1.chinese.srt"
                nas_meta = parent / f"{stem}.ja.pass1.chinese.srt{GEMINI_META_SUFFIX}"
                already_has_meta = has_completed_tx_meta(nas_zh)
                is_upgrade = False
                if nas_zh.is_file() and not self.overwrite:
                    can_upgrade = self.upgrade_deepseek and dual_p is not None and not already_has_meta
                    if not can_upgrade:
                        continue
                    is_upgrade = True

                item_id = _tx_item_id(parent, stem)
                existing = manifest.items.get(item_id)
                if existing is not None:
                    if existing.status in ("staged", "translated"):
                        continue
                    if existing.status == "written_back":
                        # Re-stage ONLY if previously done via single_asr and Dual-ASR just arrived
                        if not (existing.source_kind == "single_asr" and dual_p is not None and not already_has_meta):
                            continue
                        is_upgrade = nas_zh.is_file()

                local_dir = stage_root / item_id
                local_dir.mkdir(parents=True, exist_ok=True)
                local_dual: str | None = None
                local_ja: str | None = None
                local_nfo: str | None = None
                local_sc: str | None = None
                try:
                    if dual_p is not None:
                        dst_dual = local_dir / dual_p.name
                        _atomic_copy_file(dual_p, dst_dual)
                        local_dual = str(dst_dual)
                    if ja_p is not None:
                        dst_ja = local_dir / ja_p.name
                        _atomic_copy_file(ja_p, dst_ja)
                        local_ja = str(dst_ja)
                    direct_nfo = parent / f"{stem}.nfo"
                    nfo_src = direct_nfo if direct_nfo.is_file() else find_nfo_for_video(parent / f"{stem}.mp4").path
                    if nfo_src is not None and nfo_src.is_file():
                        dst_nfo = local_dir / f"{stem}.nfo"
                        _atomic_copy_file(nfo_src, dst_nfo)
                        local_nfo = str(dst_nfo)
                    sc_src = parent / ".story_persona_card.json"
                    if sc_src.is_file():
                        dst_sc = local_dir / ".story_persona_card.json"
                        _atomic_copy_file(sc_src, dst_sc)
                        local_sc = str(dst_sc)
                    local_ext_sub: str | None = None
                    if self.ext_sub_ref:
                        ext_src = find_external_chinese_subtitle(parent, stem)
                        if ext_src is not None and ext_src.is_file():
                            dst_ext = local_dir / ext_src.name
                            _atomic_copy_file(ext_src, dst_ext)
                            local_ext_sub = str(dst_ext)
                except OSError as exc:
                    self.log(f"[Tx-Pull] 拉取失败跳过 {stem}: {exc}")
                    continue

                actress_name = _resolve_actress_name(root, parent)
                local_zh = local_dir / f"{stem}.ja.pass1.chinese.srt"
                local_meta = local_dir / f"{stem}.ja.pass1.chinese.srt{GEMINI_META_SUFFIX}"
                nas_summary = parent / f"{stem}.summary.txt"
                local_summary = local_dir / f"{stem}.summary.txt"
                manifest.items[item_id] = StagedTxItem(
                    item_id=item_id,
                    root=str(root),
                    actress=actress_name,
                    video_stem=stem,
                    source_kind="dual_asr" if dual_p is not None else "single_asr",
                    is_deepseek_upgrade=is_upgrade,
                    nas_dir=str(parent),
                    nas_zh_srt=str(nas_zh),
                    nas_meta_json=str(nas_meta),
                    nas_nfo=str(nfo_src) if (nfo_src is not None and nfo_src.is_file()) else None,
                    nas_summary_txt=str(nas_summary),
                    local_dir=str(local_dir),
                    local_dual_asr=local_dual,
                    local_ja_srt=local_ja,
                    local_nfo=local_nfo,
                    local_story_card=local_sc,
                    local_zh_srt=str(local_zh),
                    local_meta_json=str(local_meta),
                    local_summary_txt=str(local_summary),
                    local_ext_sub=local_ext_sub,
                    status="staged",
                )
                pulled += 1
                if is_upgrade:
                    upgrades += 1
                if actress_name not in actresses_touched:
                    actresses_touched.append(actress_name)

        if pulled > 0:
            manifest.pull_batches_total += 1
            manifest.save(self.manifest_path)
            self.log(
                f"[Tx-Pull] 本批从 NAS 拉取 {pulled} 部待翻（其中升级旧 DeepSeek {upgrades} 部，"
                f"涉及 {len(actresses_touched)} 位女优，原因={reason}）"
            )
            self._emit_event(
                "tx_pull_completed",
                manifest,
                detail={
                    "pulled_count": pulled,
                    "upgrade_count": upgrades,
                    "actresses": actresses_touched[:8],
                    "reason": reason,
                },
            )
        return pulled

    def flush_writebacks_to_nas(self, manifest: TxManifest, *, reason: str = "batch_ready") -> int:
        """Write completed local translations back to NAS in a batch (strictly skipped in quiet window)."""
        if self._is_quiet():
            return 0

        ready = [it for it in manifest.items.values() if it.status == "translated"]
        if not ready:
            return 0

        written = 0
        upgrades_written = 0
        actresses_written: list[str] = []
        for it in ready:
            if self._is_quiet():
                break
            local_zh = Path(it.local_zh_srt)
            local_meta = Path(it.local_meta_json)
            nas_zh = Path(it.nas_zh_srt)
            nas_meta = Path(it.nas_meta_json)
            if not local_zh.is_file():
                it.status = "failed"
                it.error = "local translated SRT missing before NAS writeback"
                manifest.save(self.manifest_path)
                continue
            try:
                if nas_zh.is_file() and (it.is_deepseek_upgrade or not has_completed_tx_meta(nas_zh)):
                    bak = nas_zh.with_name(f"{nas_zh.name}.deepseek.bak")
                    if not bak.exists():
                        _atomic_copy_file(nas_zh, bak)
                _atomic_copy_file(local_zh, nas_zh)
                if local_meta.is_file():
                    _atomic_copy_file(local_meta, nas_meta)
                local_sum = Path(it.local_summary_txt) if it.local_summary_txt else (Path(it.local_dir) / f"{it.video_stem}.summary.txt")
                if local_sum.is_file():
                    nas_sum = Path(it.nas_summary_txt) if it.nas_summary_txt else (Path(it.nas_dir) / f"{it.video_stem}.summary.txt")
                    _atomic_copy_file(local_sum, nas_sum)
                    if self.update_nfo:
                        nas_nfo_path = Path(it.nas_nfo) if it.nas_nfo else (Path(it.nas_dir) / f"{it.video_stem}.nfo")
                        if nas_nfo_path.is_file():
                            try:
                                inject_summary_into_nfo(nas_nfo_path, local_sum.read_text(encoding="utf-8"))
                            except Exception as nfo_exc:
                                self.log(f"[Tx-Writeback] NFO 摘要写入跳过 ({it.video_stem}): {nfo_exc}")
            except OSError as exc:
                self.log(f"[Tx-Writeback] NAS 写回暂失败（留待下次重试）：{it.video_stem} -> {exc}")
                continue

            it.status = "written_back"
            shutil.rmtree(Path(it.local_dir), ignore_errors=True)
            manifest.save(self.manifest_path)
            written += 1
            if it.is_deepseek_upgrade:
                upgrades_written += 1
            if it.actress not in actresses_written:
                actresses_written.append(it.actress)

        if written > 0:
            manifest.writeback_batches_total += 1
            manifest.save(self.manifest_path)
            self.log(
                f"[Tx-Writeback] 批量写回 NAS 完成：{written} 部"
                f"（含覆盖升级 DeepSeek {upgrades_written} 部，原因={reason}）"
            )
            self._emit_event(
                "tx_writeback_completed",
                manifest,
                detail={
                    "written_count": written,
                    "upgrade_count": upgrades_written,
                    "actresses": actresses_written[:8],
                    "reason": reason,
                },
            )
            self._dispatch_actress_complete_events(manifest, actresses_written)
        return written

    def _dispatch_actress_complete_events(
        self,
        manifest: TxManifest,
        candidate_actresses: Sequence[str],
    ) -> None:
        for actress in candidate_actresses:
            act_items = [it for it in manifest.items.values() if it.actress == actress]
            if not act_items:
                continue
            if any(it.status in ("staged", "translated") for it in act_items):
                continue
            wb_items = [it for it in act_items if it.status == "written_back"]
            wb_count = len(wb_items)
            prev_notified = manifest.completed_actresses_notified.get(actress, 0)
            if wb_count <= prev_notified:
                continue
            failed_items = [it for it in act_items if it.status == "failed"]
            manifest.completed_actresses_notified[actress] = wb_count
            manifest.save(self.manifest_path)
            self._emit_event(
                "tx_actress_complete",
                manifest,
                detail={
                    "actress": actress,
                    "written_back": wb_count,
                    "new_written": wb_count - prev_notified,
                    "failed": len(failed_items),
                    "total_elapsed_sec": round(sum(it.elapsed_sec for it in wb_items), 1),
                    "nominal_cny": round(sum(it.nominal_cny for it in wb_items), 4),
                    "errors": [
                        {"video": it.video_stem, "error": it.error or "translation failed"}
                        for it in failed_items[:10]
                    ],
                },
            )

    def _should_flush_writeback_now(
        self,
        manifest: TxManifest,
        just_finished_actress: str,
        *,
        in_flight_ids: set[str] | None = None,
    ) -> str | None:
        if self._is_quiet():
            return None
        translated = [it for it in manifest.items.values() if it.status == "translated"]
        if not translated:
            return None
        if len(translated) >= self.writeback_batch_size:
            return f"batch_threshold_{self.writeback_batch_size}"
        in_flight = in_flight_ids or set()
        # Flush when an actress directory has no remaining staged or in-flight items
        act_remaining = sum(
            1
            for it in manifest.items.values()
            if it.actress == just_finished_actress and (it.status == "staged" or it.item_id in in_flight)
        )
        if act_remaining == 0:
            return f"actress_batch_{just_finished_actress}"
        # Flush if entire local staged queue is now empty and nothing in-flight
        if not in_flight and not any(it.status == "staged" for it in manifest.items.values()):
            return "queue_drained"
        return None

    def _handle_quiet_transitions(self, manifest: TxManifest) -> None:
        if self.quiet_window is None:
            return
        now = self._now()
        # Pre-quiet sweep: right before quiet window starts, flush finished items + pull everything waiting on NAS
        today_key = now.strftime("%Y-%m-%d")
        if self._is_in_pre_quiet_window(now) and self._did_pre_quiet_pull_date != today_key:
            self._did_pre_quiet_pull_date = today_key
            self.flush_writebacks_to_nas(manifest, reason="pre_quiet_flush")
            self.pull_batch_from_nas(manifest, reason="pre_quiet_sweep")

        now_quiet = self._is_quiet(now)
        if not self._in_quiet_state and now_quiet:
            self._in_quiet_state = True
            wait_sec = self.quiet_window.seconds_until_end(now)
            resume_at = (now + timedelta(seconds=wait_sec)).strftime("%Y-%m-%d %H:%M")
            staged_n = sum(1 for it in manifest.items.values() if it.status == "staged")
            self.log(
                f"[Tx-Quiet] 进入夜间静音期，停止读写 NAS（本地已备妥 {staged_n} 部继续离线翻译，预计 {resume_at} 恢复写回）"
            )
            self._emit_event(
                "tx_quiet_pause",
                manifest,
                detail={
                    "resume_at": resume_at,
                    "wait_hours": round(wait_sec / 3600.0, 2),
                    "staged_for_night": staged_n,
                },
            )
        elif self._in_quiet_state and not now_quiet:
            self._in_quiet_state = False
            pending_wb = sum(1 for it in manifest.items.values() if it.status == "translated")
            self.log(f"[Tx-Quiet] 夜间静音期结束，恢复 NAS 读写（待批量写回 {pending_wb} 部）")
            self._emit_event(
                "tx_quiet_resume",
                manifest,
                detail={"pending_writeback": pending_wb},
            )
            self.flush_writebacks_to_nas(manifest, reason="post_quiet_flush")
            self.pull_batch_from_nas(manifest, reason="post_quiet_pull")

    def _sleep_on_quota_exhausted(
        self,
        manifest: TxManifest,
        exc: GeminiQuotaExhaustedError,
    ) -> None:
        """Flush daytime completed translations, alert via Feishu, and sleep until next retry."""
        if not self._is_quiet():
            self.flush_writebacks_to_nas(manifest, reason="pre_quota_sleep")

        now = self._now()
        wait_sec = self.quota_recheck_sec
        wake_dt = now + timedelta(seconds=wait_sec)
        resume_at = wake_dt.strftime("%Y-%m-%d %H:%M")
        self.log(
            f"[Tx-Quota] ⛔ API 余额/配额不足：{exc} | 预计 {resume_at}（约 {wait_sec / 60:.0f} 分钟后）自动重试"
        )
        self._emit_event(
            "tx_quota_pause",
            manifest,
            detail={
                "reason": str(exc),
                "is_weekly": False,
                "resume_at": resume_at,
                "wait_minutes": round(wait_sec / 60.0, 1),
            },
        )
        while True:
            now_loop = self._now()
            self._handle_quiet_transitions(manifest)
            rem = (wake_dt - now_loop).total_seconds()
            if rem <= 0:
                break
            self.sleep_fn(min(rem, 300.0))

        self.log("[Tx-Quota] ▶️ 冷却结束，尝试恢复翻译任务")
        self._emit_event("tx_quota_resume", manifest)

    def _next_staged_items(
        self,
        manifest: TxManifest,
        *,
        limit: int = 1,
        exclude_ids: set[str] | None = None,
    ) -> list[StagedTxItem]:
        excl = exclude_ids or set()
        staged = [it for it in manifest.items.values() if it.status == "staged" and it.item_id not in excl]
        if not staged:
            return []
        # Respect root order first, then actress name, then video_stem
        root_rank = {str(r): i for i, r in enumerate(self.roots)}
        staged.sort(key=lambda it: (root_rank.get(it.root, 9999), it.actress, it.video_stem))
        return staged[: max(1, limit)]

    def _next_staged_item(self, manifest: TxManifest) -> StagedTxItem | None:
        items = self._next_staged_items(manifest, limit=1)
        return items[0] if items else None

    def _make_target(self, item: StagedTxItem) -> TranslationTarget:
        return TranslationTarget(
            video_stem=item.video_stem,
            source_kind=item.source_kind,
            dual_asr_path=Path(item.local_dual_asr) if item.local_dual_asr else None,
            ja_srt_path=Path(item.local_ja_srt) if item.local_ja_srt else None,
            nfo_path=Path(item.local_nfo) if item.local_nfo else None,
            output_zh_srt=Path(item.local_zh_srt),
            story_card_path=Path(item.local_story_card) if item.local_story_card else None,
            ext_sub_path=Path(item.local_ext_sub) if item.local_ext_sub else None,
        )

    def _invoke_single_item(self, item: StagedTxItem) -> MovieTranslationResult:
        tgt = self._make_target(item)
        self.log(
            f"[Tx-Daemon] 开始翻译：{item.actress} / {item.video_stem} "
            f"(source={item.source_kind}, upgrade={item.is_deepseek_upgrade})"
        )
        return self.translate_fn(
            tgt,
            profile=self.profile,
            api_base=self.api_base,
            api_key=self.api_key,
            model=self.model,
            editor_model=self.editor_model,
            summary_model=self.summary_model,
            enable_polish=self.enable_polish,
            thinking_budget=self.thinking_budget,
            batch_size=self.batch_size,
            write_summary=self.write_summary,
            update_nfo=False,
            deepseek_fallback=self.deepseek_fallback,
            drop_pure_moans=self.drop_pure_moans,
            ext_sub_ref=self.ext_sub_ref,
            log_fn=self.log,
        )

    def _record_item_result(
        self,
        manifest: TxManifest,
        item: StagedTxItem,
        res: MovieTranslationResult,
        *,
        in_flight_ids: set[str] | None = None,
    ) -> None:
        if res.status != "ok":
            item.status = "failed"
            item.error = res.error or f"status={res.status}"
            self.log(
                f"[STAGE-ERROR][Tx-Daemon] ❌ {item.actress} / {item.video_stem} 翻译中止：{item.error}"
                + (f" | stage_errors={res.stage_errors}" if getattr(res, "stage_errors", None) else "")
            )
            manifest.save(self.manifest_path)
            return

        if getattr(res, "stage_errors", None):
            self.log(
                f"[STAGE-ERROR][Tx-Daemon] ⚠️ {item.actress} / {item.video_stem} 已完成主输出但存在 "
                f"{len(res.stage_errors)} 项阶段错误（待排查）：{res.stage_errors}"
            )

        item.status = "translated"
        item.total_cues = res.total_cues
        item.elapsed_sec = res.elapsed_sec
        item.uncached_input_tokens = res.uncached_input_tokens
        item.cache_read_tokens = res.cache_read_tokens
        item.output_tokens = res.output_tokens
        item.thinking_tokens = res.thinking_tokens
        item.nominal_usd = res.nominal_usd
        item.nominal_cny = res.nominal_cny
        item.error = None
        manifest.videos_since_last_heartbeat += 1
        manifest.save(self.manifest_path)

        if self.heartbeat_every_videos > 0 and manifest.videos_since_last_heartbeat >= self.heartbeat_every_videos:
            done_n = manifest.videos_since_last_heartbeat
            if self._emit_event(
                "tx_progress_milestone",
                manifest,
                detail={
                    "completed_since_last": done_n,
                    "last_video": item.video_stem,
                    "last_actress": item.actress,
                },
            ):
                manifest.videos_since_last_heartbeat = 0
                manifest.save(self.manifest_path)

        flush_reason = self._should_flush_writeback_now(manifest, item.actress, in_flight_ids=in_flight_ids)
        if flush_reason:
            self.flush_writebacks_to_nas(manifest, reason=flush_reason)

    def _run_parallel_drain(self, manifest: TxManifest) -> GeminiQuotaExhaustedError | None:
        """Translate staged items using a bounded parallel pool; returns quota exception if hit."""
        active: dict[Future[MovieTranslationResult], StagedTxItem] = {}
        quota_exc: GeminiQuotaExhaustedError | None = None

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="gemini-tx") as pool:
            while True:
                self._handle_quiet_transitions(manifest)
                if quota_exc is None:
                    slots = self.workers - len(active)
                    if slots > 0:
                        in_flight_ids = {it.item_id for it in active.values()}
                        next_items = self._next_staged_items(manifest, limit=slots, exclude_ids=in_flight_ids)
                        for it in next_items:
                            fut = pool.submit(self._invoke_single_item, it)
                            active[fut] = it
                if not active:
                    break

                done_futs, _ = futures_wait(list(active.keys()), timeout=30.0, return_when=FIRST_COMPLETED)
                if not done_futs:
                    continue

                for fut in done_futs:
                    it = active.pop(fut)
                    in_flight_ids = {x.item_id for x in active.values()}
                    try:
                        res = fut.result()
                    except GeminiQuotaExhaustedError as qexc:
                        if quota_exc is None:
                            quota_exc = qexc
                        continue
                    except Exception as exc:
                        self.log(f"[Tx-Daemon] ❌ {it.video_stem} 翻译失败：{exc}")
                        it.status = "failed"
                        it.error = str(exc)
                        manifest.save(self.manifest_path)
                        continue
                    self._record_item_result(manifest, it, res, in_flight_ids=in_flight_ids)

        return quota_exc

    def run(self) -> int:
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        manifest = TxManifest.load(self.manifest_path)
        if is_grok_model(self.model):
            resolved_base, _ = resolve_grok_api_config(api_base=self.api_base, api_key=self.api_key)
        else:
            resolved_base, _ = resolve_gemini_api_config(api_base=self.api_base, api_key=self.api_key)

        self.log(
            f"[Tx-Daemon] 启动独立翻译批处理 | 档位={self.profile} (Stage1={self.model} bs={self.batch_size}, "
            f"Stage1.5={self.editor_model or 'off'}, Stage2={self.summary_model}, endpoint={resolved_base}, "
            f"thinking={self.thinking_budget}, workers={self.workers}) | "
            f"监控目录={len(self.roots)} | 仅DualASR={self.dual_asr_only} | 静音窗={self.quiet_window or '无'} | "
            f"写回批次={self.writeback_batch_size} | 心跳=每 {self.heartbeat_every_videos} 部 | "
            f"自动升级旧DeepSeek={self.upgrade_deepseek} | 摘要双写={self.write_summary}(NFO={self.update_nfo})"
        )

        # Initial daytime flush & pull (if local staged backlog already exists, resume immediately without waiting on SMB scan)
        self._handle_quiet_transitions(manifest)
        if not self._is_quiet():
            self.flush_writebacks_to_nas(manifest, reason="startup_flush")
            if not any(it.status == "staged" for it in manifest.items.values()):
                self.pull_batch_from_nas(manifest, reason="startup_pull")

        while True:
            self._handle_quiet_transitions(manifest)
            item = self._next_staged_item(manifest)

            if item is None:
                if not self._is_quiet():
                    self.flush_writebacks_to_nas(manifest, reason="idle_flush")
                if self.once:
                    self.log("[Tx-Daemon] 单轮清库完成，正常退出。")
                    return 0

                if self._is_quiet() and self.quiet_window is not None:
                    wait_sec = min(self.nas_poll_interval, max(5.0, self.quiet_window.seconds_until_end(self._now())))
                    self.sleep_fn(wait_sec)
                else:
                    self.sleep_fn(self.nas_poll_interval)
                    self._handle_quiet_transitions(manifest)
                    if not self._is_quiet():
                        self.pull_batch_from_nas(manifest, reason="periodic_poll")
                continue

            if self.workers > 1:
                qexc = self._run_parallel_drain(manifest)
                if qexc is not None:
                    if self.once:
                        self.log(f"[Tx-Daemon] ⛔ --once 模式下触及配额/余额不足，已保存断点退出：{qexc}")
                        self._emit_event(
                            "tx_quota_pause",
                            manifest,
                            detail={"reason": str(qexc), "once_exit": True},
                        )
                        return 0
                    self._sleep_on_quota_exhausted(manifest, qexc)
                continue

            try:
                res = self._invoke_single_item(item)
            except GeminiQuotaExhaustedError as qexc:
                if self.once:
                    self.log(f"[Tx-Daemon] ⛔ --once 模式下触及配额/余额不足，已保存断点退出：{qexc}")
                    self._emit_event(
                        "tx_quota_pause",
                        manifest,
                        detail={"reason": str(qexc), "once_exit": True},
                    )
                    return 0
                self._sleep_on_quota_exhausted(manifest, qexc)
                continue
            except Exception as exc:
                self.log(f"[Tx-Daemon] ❌ {item.video_stem} 翻译失败：{exc}")
                item.status = "failed"
                item.error = str(exc)
                manifest.save(self.manifest_path)
                continue

            self._record_item_result(manifest, item, res)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="whisperjav-translate-batch",
        description=(
            "Decoupled NAS-aware translation batch daemon backed by direct Gemini Neon v1beta API "
            "(consumes Dual-ASR .dual_asr.json / .ja.pass1.srt with quiet-window NAS isolation and Feishu heartbeats)."
        ),
    )
    parser.add_argument("roots", nargs="+", type=Path, help="NAS actress/media directories to watch & translate.")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Local translation staging directory.")
    parser.add_argument(
        "--quiet-window",
        type=str,
        default="23:00-09:00",
        help="HH:MM-HH:MM window with ZERO NAS reads/writes (pass empty string '' to disable; default: 23:00-09:00).",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_TRANSLATION_PROFILE,
        choices=tuple(sorted(TRANSLATION_PROFILES)),
        help="Hot-switchable quality/cost profile: grok (default: lean grok-4.5-nsfw full movie), hybrid (flash-3.5-lite draft + neon P4 polish & cached summary), neon (pure gemini-4-neon), fast (pure flash-3.5-lite).",
    )
    parser.add_argument("--api-base", default=None, help="API base URL (default: env or https://www.mnapi.com).")
    parser.add_argument("--api-key", default=None, help="API key (default: env or ~/.config/WhisperJAV/{grok,gemini}_site.env).")
    parser.add_argument("--model", default=None, help="Override Stage 1 draft model ID (default: from --profile).")
    parser.add_argument("--editor-model", default=None, help="Override Stage 1.5 P4 Chief Editor model ID (default: from --profile).")
    parser.add_argument("--summary-model", default=None, help="Override Stage 2 summary model ID (default: from --profile).")
    parser.add_argument(
        "--polish",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Stage 1.5 sparse P4 Chief Editor pass (default: from --profile).",
    )
    parser.add_argument(
        "--grok-polish",
        action="store_true",
        default=False,
        help="Convenience flag to enable 1-pass grok-4.5-nsfw Stage 1.5 P4 polish (equivalent to --polish on --profile grok).",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=DEFAULT_GEMINI_THINKING_BUDGET,
        help=f"Gemini thinkingBudget (default: {DEFAULT_GEMINI_THINKING_BUDGET}; -1 to omit).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override cues per Stage 1 batch (default: from --profile).")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_TX_WORKERS,
        help=f"Number of parallel Gemini API translation workers (default: {DEFAULT_TX_WORKERS}).",
    )
    parser.add_argument(
        "--dual-asr-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only pull and translate movies that have a .dual_asr.json file (skip legacy single-ASR .ja.pass1.srt).",
    )
    parser.add_argument(
        "--upgrade-deepseek",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-upgrade existing DeepSeek subtitles when .dual_asr.json exists without a completion meta sidecar (default: enabled).",
    )
    parser.add_argument(
        "--write-summary",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate RAG-ready plain-text <stem>.summary.txt in Stage 2 (default: enabled).",
    )
    parser.add_argument(
        "--update-nfo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Idempotently append/update the summary inside NAS <stem>.nfo <plot> during writeback (default: enabled).",
    )
    parser.add_argument(
        "--deepseek-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable DeepSeek Tier-4 fallback for safety-blocked shards/summaries (default: enabled).",
    )
    parser.add_argument(
        "--drop-pure-moans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop pure non-semantic moan-only cues before translation & on SRT writeback (default: enabled).",
    )
    parser.add_argument(
        "--ext-sub-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use gated low-trust sibling Chinese external subtitle hints on uncertain ASR diff cues (default: enabled).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-translate even if completion meta sidecar already exists.")
    parser.add_argument("--writeback-batch-size", type=int, default=DEFAULT_TX_WRITEBACK_BATCH)
    parser.add_argument("--heartbeat-every-videos", type=int, default=DEFAULT_TX_HEARTBEAT_EVERY)
    parser.add_argument("--nas-poll-interval", type=float, default=DEFAULT_TX_POLL_INTERVAL_SEC)
    parser.add_argument("--quota-recheck-sec", type=float, default=DEFAULT_QUOTA_RECHECK_SEC)
    parser.add_argument("--pre-quiet-pull-minutes", type=int, default=DEFAULT_PRE_QUIET_PULL_MINUTES)
    parser.add_argument("--on-event-hook", type=str, default=None, help="Feishu/event hook command receiving JSON on stdin.")
    parser.add_argument("--once", action="store_true", help="Single sweep: pull, translate, flush writebacks, then exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    qw = QuietWindow.parse(args.quiet_window) if (args.quiet_window or "").strip() else None
    daemon = StagedTranslationDaemon(
        args.roots,
        staging_dir=args.staging_dir,
        quiet_window=qw,
        profile=args.profile,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        editor_model=args.editor_model,
        summary_model=args.summary_model,
        enable_polish=(True if args.grok_polish else args.polish),
        thinking_budget=args.thinking_budget,
        batch_size=args.batch_size,
        upgrade_deepseek=args.upgrade_deepseek,
        overwrite=args.overwrite,
        dual_asr_only=args.dual_asr_only,
        workers=args.workers,
        write_summary=args.write_summary,
        update_nfo=args.update_nfo,
        deepseek_fallback=args.deepseek_fallback,
        drop_pure_moans=args.drop_pure_moans,
        ext_sub_ref=args.ext_sub_ref,
        writeback_batch_size=args.writeback_batch_size,
        heartbeat_every_videos=args.heartbeat_every_videos,
        nas_poll_interval=args.nas_poll_interval,
        quota_recheck_sec=args.quota_recheck_sec,
        pre_quiet_pull_minutes=args.pre_quiet_pull_minutes,
        once=args.once,
        on_event_hook=args.on_event_hook,
    )
    return daemon.run()


if __name__ == "__main__":
    raise SystemExit(main())
