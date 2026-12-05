from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..translate.instructions import get_instruction_content
from .dual_asr import (
    DEFAULT_DUAL_ASR_NAS_SUFFIX,
    select_dual_asr_diff_lines,
)
from .name_glossary import parse_srt_entries
from .nfo import extract_metadata_from_nfo, find_nfo_for_video
from .story_polish import (
    clean_leaked_context_tags_in_srt,
    compress_ja_moan_walls,
    format_story_persona_card,
)

DEFAULT_AGY_BIN = shutil.which("agy") or str(Path.home() / ".local/bin/agy")
DEFAULT_AGY_MODEL = "gemini-4-neon-low"
DEFAULT_AGY_EFFORT = "low"
DEFAULT_BATCH_SIZE = 60
DEFAULT_MIN_FIVE_HOUR_PCT = 5
DEFAULT_MIN_WEEKLY_PCT = 5

# Nominal reference API list prices (USD per 1M tokens, Gemini Pro-tier list rate)
# Used ONLY for nominal value estimation alongside official `agy usage` quota %.
NOMINAL_LIST_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-4-hydrogen": {"input": 1.25, "cache_read": 0.125, "output": 10.00},
    "gemini-4-neon": {"input": 1.25, "cache_read": 0.125, "output": 10.00},
    "gemini-4-carbon": {"input": 1.25, "cache_read": 0.125, "output": 10.00},
    "gemini-3.8-flash": {"input": 0.15, "cache_read": 0.015, "output": 0.60},
    "claude-sonnet": {"input": 3.00, "cache_read": 0.30, "output": 15.00},
    "claude-opus": {"input": 15.00, "cache_read": 1.50, "output": 75.00},
}
DEFAULT_USD_TO_CNY = 7.2

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]|\r")
_QUOTA_LINE_RE = re.compile(
    r"^(Gemini Models|Claude and GPT models)\s+"
    r"(Weekly Limit Remaining|Five Hour Limit Remaining)\s+"
    r"(\d+)%\s*(.*)$"
)
_QUOTA_ERROR_RE = re.compile(
    r"rate[\s_-]?limit|quota|limit\s+reached|exhausted|too\s+many\s+requests|429|capacity",
    re.IGNORECASE,
)

_PIPE_LINE_RE = re.compile(r"^\s*#?(\d+)\s*[|｜\t]\s*(.+?)\s*$")
_SPEAKER_SPLIT_RE = re.compile(r"\s*//\s*")

def _load_rich_jav_rules() -> str:
    """Load the battle-tested JAV craft rules from contextual.txt, stripped of PySubTrans XML format."""
    try:
        raw = get_instruction_content("contextual")
        # Keep lines 5..28 (all rich explicitness, ASR recovery, name-locking & cinema-craft rules),
        # stripping the PySubTrans `### prompt` header and conflicting `**Output Format:**` block.
        if "### instructions" in raw:
            raw = raw.split("### instructions", 1)[1]
        if "**Output Format:**" in raw:
            raw = raw.split("**Output Format:**", 1)[0]
        cleaned = raw.replace("{LANG}", "Chinese (Simplified)").strip()
        # Drop the PySubTrans-only `<summary> and <scene> tags` first sentence
        cleaned = re.sub(
            r"Translate into Chinese \(Simplified\)\.\s*Write every translated line, and the <summary> and <scene> tags,[^\n]*\n*",
            "",
            cleaned,
        ).strip()
        if cleaned:
            return cleaned
    except Exception:
        pass
    return (
        "You are a professional translator specializing in Japanese adult video (JAV) subtitles. "
        "Match the source explicitness arc faithfully (neutral stays neutral, explicit goes raw and natural without censorship)."
    )


DEFAULT_AGY_AGENT_NAME = "subtitle-translator"

HYDROGEN_OUTPUT_PROTOCOL = """STRICT EXECUTION & OUTPUT FORMAT (ALL TOOLS DISABLED, NO PROSE):
1. Translate strictly 1-to-1 into Simplified Chinese. Stay faithful to the source line — never invent extra adjectives, apologies, or actions not present in the source (or `【別聴】`).
2. NEVER copy `【別聴:...】`, `[...]` speaker tags, or parenthesized translator glosses into output.
3. EXPLICITNESS: Preserve raw explicitness faithfully in sex scenes using idiomatic spoken Chinese dirty talk (never soften to clinical/euphemistic wording).
4. SPEAKER TURNS (REQUIRED): Whenever a single subtitle cue contains 2 speakers talking back-and-forth (Q&A, refusal + command, ordering + reply), you MUST split it across two lines starting with `- ` (first line `no|- A`, immediately followed by `- B` on the next line):
12|- 要吃饭吗？
- 发短信说过不吃了。
5. OUTPUT ONLY `no|zh` entries (exact same line numbers, no markdown fences, no commentary, no `<summary>` or `<scene>` tags)."""

_BRIEF_REASONING_LINE = (
    "\n6. BRIEF REASONING: Keep internal reasoning ultra-brief — translate ordinary/clear lines directly "
    "without deliberating, spending thought ONLY on genuinely garbled Whisper ASR mishearings."
)


def _write_zero_tool_agent(workspace_dir: Path, system_prompt: str) -> str:
    """Create an ephemeral zero-tool agy custom agent inside the isolated temp workspace.

    Strips ~7,100 tokens/turn of built-in coding/browser/MCP tool schemas from agy's prompt.
    """
    agent_dir = workspace_dir / ".agents" / "agents" / DEFAULT_AGY_AGENT_NAME
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_md = (
        "---\n"
        f"name: {DEFAULT_AGY_AGENT_NAME}\n"
        "description: Pure Japanese-to-Simplified-Chinese subtitle translator with zero tools.\n"
        "tools: []\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "skills: []\n"
        "plugins: []\n"
        "mcpServers: []\n"
        "---\n"
        f"{system_prompt.strip()}\n"
    )
    (agent_dir / "agent.md").write_text(agent_md, encoding="utf-8")
    return DEFAULT_AGY_AGENT_NAME


def parse_agy_reset_time(reset_str: str, *, now: datetime | None = None) -> datetime | None:
    """Parse reset timestamp returned by `agy usage` (UTC ISO-8601 or `YYYY-MM-DD HH:MM TZ`)."""
    s = (reset_str or "").strip()
    if not s:
        return None
    ref_now = now or datetime.now().astimezone()
    local_tz = ref_now.tzinfo or datetime.now().astimezone().tzinfo

    # Format 1: ISO-8601 UTC (e.g. "2026-12-05T07:01:15Z" or "+08:00")
    iso_s = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(iso_s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=local_tz)
        if dt.year <= 1971:
            return None
        return dt.astimezone(local_tz)
    except ValueError:
        pass

    # Format 2: "2026-12-05 15:01 CST" (local wall time + short TZ label)
    m = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2})(?::(\d{2}))?", s)
    if m:
        sec = int(m.group(3) or 0)
        try:
            dt = datetime.strptime(f"{m.group(1)} {m.group(2)}:{sec:02d}", "%Y-%m-%d %H:%M:%S")
            if dt.year <= 1971:
                return None
            return dt.replace(tzinfo=local_tz)
        except ValueError:
            return None
    return None


_MODEL_EFFORT_SUFFIX_RE = re.compile(r"-(low|medium|high|xhigh|max)$", re.IGNORECASE)


def align_model_effort(model: str, effort: str) -> str:
    """Keep agy model ID suffix aligned with `--effort` (agy rejects mismatched model+effort pairs)."""
    eff = (effort or "").strip().lower()
    if not eff:
        return model
    if _MODEL_EFFORT_SUFFIX_RE.search(model or ""):
        return _MODEL_EFFORT_SUFFIX_RE.sub(f"-{eff}", model)
    return model


def parse_pipe_translations(text: str, valid_nos: set[int]) -> dict[int, str]:
    """Parse compact `no|zh` lines (with optional ` // ` two-speaker line break) from model text."""
    out: dict[int, str] = {}
    raw = (text or "").strip()
    if not raw:
        return out

    # Fallback if a model ever returns JSON anyway
    if raw.startswith("{") and '"translations"' in raw:
        try:
            obj = json.loads(raw)
            for row in obj.get("translations") or []:
                no = int(row["no"])
                zh = str(row["zh"]).strip()
                if no in valid_nos and zh:
                    out[no] = zh
            if out:
                return out
        except Exception:
            pass

    last_no: int | None = None
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("```"):
            last_no = None
            continue
        m = _PIPE_LINE_RE.match(s)
        if m:
            no = int(m.group(1))
            if no not in valid_nos:
                last_no = None
                continue
            zh = m.group(2).strip()
            if not zh:
                last_no = None
                continue
            if "//" in zh:
                segs = [p.strip() for p in _SPEAKER_SPLIT_RE.split(zh) if p.strip()]
                if len(segs) >= 2:
                    if segs[0].startswith("- ") or any(p.startswith("- ") for p in segs):
                        segs = [p if p.startswith("- ") else f"- {p}" for p in segs]
                    zh = "\n".join(segs)
            out[no] = zh
            last_no = no
        elif last_no is not None and s.startswith("- "):
            # Native multiline speaker-turn continuation: `12|- A\n- B`
            prev = out[last_no]
            if not prev.startswith("- "):
                prev = f"- {prev}"
            out[last_no] = f"{prev}\n{s}"
    return out


class AgyQuotaExhaustedError(RuntimeError):
    """Raised when official `agy usage` 5-hour or weekly quota is exhausted or rate-limited."""

    def __init__(self, message: str, *, quota: AgyQuota | None = None) -> None:
        super().__init__(message)
        self.quota = quota


@dataclass(frozen=True)
class AgyQuota:
    gemini_weekly_pct: int | None = None
    gemini_weekly_reset: str = ""
    gemini_five_hour_pct: int | None = None
    gemini_five_hour_reset: str = ""
    claude_weekly_pct: int | None = None
    claude_weekly_reset: str = ""
    claude_five_hour_pct: int | None = None
    claude_five_hour_reset: str = ""
    raw_text: str = ""

    def bucket_for_model(self, model: str) -> tuple[int | None, str, int | None, str]:
        if (model or "").lower().startswith("claude"):
            return (
                self.claude_five_hour_pct,
                self.claude_five_hour_reset,
                self.claude_weekly_pct,
                self.claude_weekly_reset,
            )
        return (
            self.gemini_five_hour_pct,
            self.gemini_five_hour_reset,
            self.gemini_weekly_pct,
            self.gemini_weekly_reset,
        )

    def check_limits(
        self,
        model: str,
        *,
        min_five_hour_pct: int = DEFAULT_MIN_FIVE_HOUR_PCT,
        min_weekly_pct: int = DEFAULT_MIN_WEEKLY_PCT,
    ) -> str | None:
        fh_pct, fh_reset, wk_pct, wk_reset = self.bucket_for_model(model)
        if fh_pct is not None and fh_pct <= min_five_hour_pct:
            return (
                f"5小时限额已触及保护阈值（剩余 {fh_pct}% <= {min_five_hour_pct}%，"
                f"预计重置：{fh_reset or '未知'}），自动停止翻译。"
            )
        if wk_pct is not None and wk_pct <= min_weekly_pct:
            return (
                f"周限额已触及保护阈值（剩余 {wk_pct}% <= {min_weekly_pct}%，"
                f"预计重置：{wk_reset or '未知'}），自动停止翻译。"
            )
        return None


def parse_agy_usage_output(raw: str) -> AgyQuota:
    cleaned = _ANSI_ESCAPE_RE.sub("\n", raw or "")
    vals: dict[tuple[str, str], tuple[int, str]] = {}
    for line in cleaned.splitlines():
        m = _QUOTA_LINE_RE.match(line.strip())
        if not m:
            continue
        group, metric, pct_s, reset = m.groups()
        vals[(group, metric)] = (int(pct_s), reset.strip())
    return AgyQuota(
        gemini_weekly_pct=vals.get(("Gemini Models", "Weekly Limit Remaining"), (None, ""))[0],
        gemini_weekly_reset=vals.get(("Gemini Models", "Weekly Limit Remaining"), (None, ""))[1],
        gemini_five_hour_pct=vals.get(("Gemini Models", "Five Hour Limit Remaining"), (None, ""))[0],
        gemini_five_hour_reset=vals.get(("Gemini Models", "Five Hour Limit Remaining"), (None, ""))[1],
        claude_weekly_pct=vals.get(("Claude and GPT models", "Weekly Limit Remaining"), (None, ""))[0],
        claude_weekly_reset=vals.get(("Claude and GPT models", "Weekly Limit Remaining"), (None, ""))[1],
        claude_five_hour_pct=vals.get(("Claude and GPT models", "Five Hour Limit Remaining"), (None, ""))[0],
        claude_five_hour_reset=vals.get(("Claude and GPT models", "Five Hour Limit Remaining"), (None, ""))[1],
        raw_text=cleaned.strip(),
    )


def fetch_agy_quota(
    agy_bin: str = DEFAULT_AGY_BIN,
    *,
    timeout: float = 30.0,
) -> AgyQuota | None:
    try:
        proc = subprocess.run(
            [agy_bin, "usage"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception:
        return None
    combined = f"{proc.stdout}\n{proc.stderr}"
    quota = parse_agy_usage_output(combined)
    if quota.gemini_five_hour_pct is None and quota.claude_five_hour_pct is None:
        return None
    return quota


def estimate_nominal_api_cost(
    model: str,
    *,
    uncached_input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    usd_to_cny: float = DEFAULT_USD_TO_CNY,
) -> dict[str, float]:
    """Compute nominal API list-price equivalent (USD & CNY) for reference accounting."""
    ml = (model or "").lower()
    rates = NOMINAL_LIST_PRICING_USD_PER_1M["gemini-4-hydrogen"]
    for prefix, r in NOMINAL_LIST_PRICING_USD_PER_1M.items():
        if ml.startswith(prefix):
            rates = r
            break
    usd = (
        max(0, uncached_input_tokens) * rates["input"]
        + max(0, cache_read_tokens) * rates["cache_read"]
        + max(0, output_tokens) * rates["output"]
    ) / 1_000_000.0
    return {
        "nominal_usd": round(usd, 5),
        "nominal_cny": round(usd * usd_to_cny, 4),
    }


@dataclass
class TranslationTarget:
    video_stem: str
    source_kind: str  # "dual_asr" | "single_asr"
    dual_asr_path: Path | None
    ja_srt_path: Path | None
    nfo_path: Path | None
    output_zh_srt: Path
    story_card_path: Path | None = None


def discover_translation_targets(
    inputs: Sequence[Path],
    *,
    out_dir: Path | None = None,
    overwrite: bool = False,
    upgrade_deepseek: bool = False,
) -> list[TranslationTarget]:
    """Discover `.dual_asr.json` (preferred) or `.ja.pass1.srt` targets from files or directories."""
    by_key: dict[tuple[Path, str], dict[str, Path | None]] = {}

    def _register(p: Path) -> None:
        name = p.name
        if name.endswith(DEFAULT_DUAL_ASR_NAS_SUFFIX):
            stem = name[: -len(DEFAULT_DUAL_ASR_NAS_SUFFIX)]
            rec = by_key.setdefault((p.parent, stem), {"dual": None, "ja": None})
            rec["dual"] = p
        elif name.endswith(".ja.pass1.srt"):
            stem = name[: -len(".ja.pass1.srt")]
            rec = by_key.setdefault((p.parent, stem), {"dual": None, "ja": None})
            rec["ja"] = p

    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            _register(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and (
                    child.name.endswith(DEFAULT_DUAL_ASR_NAS_SUFFIX)
                    or child.name.endswith(".ja.pass1.srt")
                ):
                    _register(child)

    targets: list[TranslationTarget] = []
    for (parent, stem), rec in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        dual_p = rec["dual"]
        ja_p = rec["ja"]
        if dual_p is None and ja_p is None:
            continue
        if out_dir is not None:
            out_zh = Path(out_dir).expanduser().resolve() / f"{stem}.ja.pass1.chinese.srt"
        else:
            out_zh = parent / f"{stem}.ja.pass1.chinese.srt"
        if out_zh.is_file() and not overwrite:
            agy_meta = out_zh.with_name(f"{out_zh.name}.agy_meta.json")
            can_upgrade = upgrade_deepseek and dual_p is not None and not agy_meta.is_file()
            if not can_upgrade:
                continue

        # Locate companion NFO & optional story_card
        nfo_p: Path | None = None
        direct_nfo = parent / f"{stem}.nfo"
        if direct_nfo.is_file():
            nfo_p = direct_nfo
        else:
            lookup = find_nfo_for_video(parent / f"{stem}.mp4")
            nfo_p = lookup.path

        sc_p = parent / ".story_persona_card.json"
        targets.append(
            TranslationTarget(
                video_stem=stem,
                source_kind="dual_asr" if dual_p is not None else "single_asr",
                dual_asr_path=dual_p,
                ja_srt_path=ja_p,
                nfo_path=nfo_p,
                output_zh_srt=out_zh,
                story_card_path=sc_p if sc_p.is_file() else None,
            )
        )
    return targets


def _load_target_cues(target: TranslationTarget) -> tuple[list[dict[str, Any]], int]:
    """Load normalized cues `[{no, ts, asr1, asr2, tx_src}]` and diff count."""
    if target.dual_asr_path is not None and target.dual_asr_path.is_file():
        payload = json.loads(target.dual_asr_path.read_text(encoding="utf-8"))
        items = payload.get("items") or []
        if items:
            diff_set = select_dual_asr_diff_lines(items)
            raw_entries = [(int(it["no"]), str(it["ts"]), str(it.get("asr1") or "")) for it in items]
            compressed, _ = compress_ja_moan_walls(raw_entries)
            a1_by_no = {n: t for n, _, t in compressed}
            cues = []
            for it in items:
                no = int(it["no"])
                a1 = a1_by_no.get(no, str(it.get("asr1") or ""))
                a2 = str(it.get("asr2") or "").strip()
                tx_src = f"{a1} 【別聴: {a2}】" if (no in diff_set and a2 and a2 != a1) else a1
                cues.append({"no": no, "ts": str(it["ts"]), "asr1": a1, "asr2": a2, "tx_src": tx_src})
            return cues, len(diff_set)

    if target.ja_srt_path is not None and target.ja_srt_path.is_file():
        raw_entries = parse_srt_entries(target.ja_srt_path.read_text(encoding="utf-8", errors="replace"))
        compressed, _ = compress_ja_moan_walls(raw_entries)
        cues = [
            {"no": no, "ts": ts, "asr1": txt, "asr2": "", "tx_src": txt}
            for no, ts, txt in compressed
        ]
        return cues, 0

    return [], 0


def _build_movie_context(target: TranslationTarget) -> str:
    parts: list[str] = []
    if target.nfo_path is not None and target.nfo_path.is_file():
        meta = extract_metadata_from_nfo(target.nfo_path)
        if meta.movie_title:
            parts.append(f"Movie title: {meta.movie_title}")
        if meta.actresses:
            parts.append(f"Actress: {', '.join(meta.actresses)}")
        if meta.movie_tags:
            parts.append(f"Genres/Tags: {', '.join(meta.movie_tags)}")
        if meta.movie_plot:
            parts.append(f"Plot: {meta.movie_plot}")
    else:
        parts.append(f"Movie code: {target.video_stem}")

    if target.story_card_path is not None and target.story_card_path.is_file():
        try:
            sc = json.loads(target.story_card_path.read_text(encoding="utf-8"))
            guide = str(sc.get("story_guide") or format_story_persona_card(sc.get("card") or "")).strip()
            if guide:
                parts.append(guide)
        except Exception:
            pass
    return "\n".join(parts)


@dataclass
class MovieTranslationResult:
    video_stem: str
    source_kind: str
    status: str  # "ok" | "quota_stopped" | "error"
    output_zh_srt: str
    total_cues: int = 0
    diff_cues: int = 0
    missing_cues: int = 0
    batches_done: int = 0
    batches_total: int = 0
    elapsed_sec: float = 0.0
    conversation_id: str | None = None
    model: str = DEFAULT_AGY_MODEL
    effort: str = DEFAULT_AGY_EFFORT
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_hit_pct: float = 0.0
    nominal_usd: float = 0.0
    nominal_cny: float = 0.0
    quota_before: dict[str, Any] = field(default_factory=dict)
    quota_after: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _default_agy_invoke(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout: float = 240.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def translate_movie_with_agy(
    target: TranslationTarget,
    *,
    agy_bin: str = DEFAULT_AGY_BIN,
    model: str = DEFAULT_AGY_MODEL,
    effort: str = DEFAULT_AGY_EFFORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_five_hour_pct: int = DEFAULT_MIN_FIVE_HOUR_PCT,
    min_weekly_pct: int = DEFAULT_MIN_WEEKLY_PCT,
    backup_existing: bool = False,
    check_quota: bool = True,
    quota_fn: Callable[[], AgyQuota | None] | None = None,
    invoke_fn: Callable[..., subprocess.CompletedProcess[str]] = _default_agy_invoke,
    log_fn: Callable[[str], None] = print,
) -> MovieTranslationResult:
    """Translate a single movie end-to-end using a single multi-turn cached `agy` conversation."""
    t0 = time.perf_counter()
    model = align_model_effort(model, effort)
    get_quota = quota_fn or (lambda: fetch_agy_quota(agy_bin))
    quota_before = get_quota() if check_quota else None
    if quota_before is not None:
        stop_reason = quota_before.check_limits(
            model, min_five_hour_pct=min_five_hour_pct, min_weekly_pct=min_weekly_pct
        )
        if stop_reason:
            raise AgyQuotaExhaustedError(stop_reason, quota=quota_before)

    cues, diff_cnt = _load_target_cues(target)
    if not cues:
        return MovieTranslationResult(
            video_stem=target.video_stem,
            source_kind=target.source_kind,
            status="error",
            output_zh_srt=str(target.output_zh_srt),
            model=model,
            effort=effort,
            error="no cues found in dual_asr.json or ja.pass1.srt",
        )

    ctx_block = _build_movie_context(target)
    batches = [cues[i : i + max(1, batch_size)] for i in range(0, len(cues), max(1, batch_size))]

    def _ts_to_sec(ts: str) -> float:
        m = re.match(r"(\d+):(\d+):(\d+)", ts or "")
        if not m:
            return 0.0
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))

    def _format_batch_lines(items: Sequence[dict[str, Any]]) -> str:
        lines_out: list[str] = []
        prev_sec: float | None = None
        for x in items:
            sec = _ts_to_sec(x["ts"])
            if prev_sec is None or (sec - prev_sec) >= 45.0:
                lines_out.append(f"--- [{x['ts'][:8]}] ---")
            lines_out.append(f"{x['no']}|{x['tx_src']}")
            prev_sec = sec
        return "\n".join(lines_out)

    # Resumable per-movie checkpoint sidecar (survives 5-hour quota stop!)
    state_path = target.output_zh_srt.with_suffix(".agy_state.json")
    zh_map: dict[int, str] = {}
    conv_id: str | None = None
    last_usage: dict[str, int] = {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    start_batch_idx = 0
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("model") == model and st.get("total_cues") == len(cues) and st.get("batch_size") == batch_size:
                zh_map = {int(k): str(v) for k, v in (st.get("zh_map") or {}).items() if v}
                conv_id = st.get("conversation_id")
                last_usage = dict(st.get("last_usage") or last_usage)
                start_batch_idx = int(st.get("next_batch_idx") or 0)
                if start_batch_idx > 0:
                    log_fn(f"[agy/{target.video_stem}] 断点续翻：从第 {start_batch_idx + 1}/{len(batches)} 批继续")
        except Exception:
            pass

    def _save_state(next_idx: int) -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "video_stem": target.video_stem,
                    "model": model,
                    "batch_size": batch_size,
                    "total_cues": len(cues),
                    "conversation_id": conv_id,
                    "next_batch_idx": next_idx,
                    "last_usage": last_usage,
                    "zh_map": {str(k): v for k, v in zh_map.items()},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, state_path)

    with tempfile.TemporaryDirectory(prefix="agy_empty_cwd_") as empty_dir_str:
        empty_cwd = Path(empty_dir_str)
        # Carbon stays faster & cleaner with thinking off (th=0); mentioning reasoning wakes its thinking mode.
        is_carbon = "carbon" in (model or "").lower()
        protocol_block = HYDROGEN_OUTPUT_PROTOCOL if is_carbon else (HYDROGEN_OUTPUT_PROTOCOL + _BRIEF_REASONING_LINE)
        system_prompt = f"{_load_rich_jav_rules()}\n\n{protocol_block}"
        agent_name = _write_zero_tool_agent(empty_cwd, system_prompt)

        def _call_agy_turn(prompt: str, *, retries: int = 2) -> dict[str, Any]:
            nonlocal conv_id, last_usage
            last_err = ""
            for attempt in range(retries + 1):
                cmd = [
                    agy_bin,
                    "-p",
                    prompt,
                    "--agent",
                    agent_name,
                    "--model",
                    model,
                    "--effort",
                    effort,
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                ]
                if conv_id:
                    cmd.extend(["--conversation", conv_id])
                proc = invoke_fn(cmd, cwd=empty_cwd, timeout=300.0)
                combined_err = f"{proc.stderr}\n{proc.stdout}"
                if proc.returncode != 0:
                    if _QUOTA_ERROR_RE.search(combined_err):
                        q_now = get_quota() if check_quota else None
                        raise AgyQuotaExhaustedError(
                            f"agy 触发限额/限流保护：{combined_err.strip()[:200]}", quota=q_now
                        )
                    last_err = f"rc={proc.returncode}: {combined_err.strip()[:240]}"
                    if attempt < retries:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise RuntimeError(last_err)

                try:
                    res = json.loads(proc.stdout)
                except Exception as exc:
                    last_err = f"invalid agy JSON stdout: {exc} ({proc.stdout[:180]})"
                    if attempt < retries:
                        time.sleep(2.0)
                        continue
                    raise RuntimeError(last_err) from exc

                status_str = str(res.get("status") or "").upper()
                if status_str != "SUCCESS":
                    err_txt = str(res.get("error") or res.get("response") or status_str)
                    if _QUOTA_ERROR_RE.search(err_txt):
                        q_now = get_quota() if check_quota else None
                        raise AgyQuotaExhaustedError(f"agy 限额耗尽：{err_txt[:200]}", quota=q_now)
                    last_err = f"agy status={status_str}: {err_txt[:200]}"
                    if attempt < retries:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise RuntimeError(last_err)

                if res.get("conversation_id"):
                    conv_id = str(res["conversation_id"])
                u = res.get("usage") or {}
                if u:
                    last_usage = {
                        "input_tokens": int(u.get("input_tokens") or 0),
                        "cache_read_tokens": int(u.get("cache_read_tokens") or 0),
                        "output_tokens": int(u.get("output_tokens") or 0),
                        "thinking_tokens": int(u.get("thinking_tokens") or 0),
                    }
                return res
            raise RuntimeError(last_err or "agy call failed")

        for b_idx in range(start_batch_idx, len(batches)):
            # When quota is already near the safety margin, re-check between batches
            if check_quota and b_idx > start_batch_idx and quota_before is not None:
                fh0, _, wk0, _ = quota_before.bucket_for_model(model)
                near_limit = (fh0 is not None and fh0 <= min_five_hour_pct + 10) or (
                    wk0 is not None and wk0 <= min_weekly_pct + 10
                )
                if near_limit:
                    q_mid = get_quota()
                    if q_mid is not None:
                        mid_reason = q_mid.check_limits(
                            model, min_five_hour_pct=min_five_hour_pct, min_weekly_pct=min_weekly_pct
                        )
                        if mid_reason:
                            _save_state(b_idx)
                            raise AgyQuotaExhaustedError(mid_reason, quota=q_mid)

            b = batches[b_idx]
            valid_nos = {x["no"] for x in b}
            prev_ctx = batches[b_idx - 1][-3:] if b_idx > 0 else []
            next_ctx = batches[b_idx + 1][:3] if b_idx + 1 < len(batches) else []
            prev_block = (
                "PRECEDING CONTEXT (already translated, do NOT repeat):\n"
                + "\n".join(f"{x['no']}|{x['asr1']}" for x in prev_ctx)
                + "\n\n"
                if prev_ctx
                else ""
            )
            next_block = (
                "FOLLOWING CONTEXT (for continuity only, do NOT translate):\n"
                + "\n".join(f"{x['no']}|{x['asr1']}" for x in next_ctx)
                + "\n\n"
                if next_ctx
                else ""
            )
            body = _format_batch_lines(b)

            def _build_batch_prompt(force_full: bool) -> str:
                if b_idx == 0 or not conv_id or force_full:
                    return (
                        f"=== MOVIE CONTEXT ===\n{ctx_block}\n\n"
                        f"{prev_block}{next_block}"
                        f"BATCH {b_idx + 1}/{len(batches)} — OUTPUT ONLY `no|zh` FOR ALL {len(b)} LINES ({b[0]['no']}..{b[-1]['no']}):\n"
                        f"{body}"
                    )
                brief_hint = "" if is_carbon else "Keep reasoning ultra-brief; "
                return (
                    "Continue translating with the EXACT same JAV explicitness, ASR phonetic recovery, locked character names/roles, and two-line `- A\\n- B` speaker-turn discipline. "
                    f"{brief_hint}output ONLY `no|zh` entries.\n"
                    f"{next_block}"
                    f"BATCH {b_idx + 1}/{len(batches)} — OUTPUT ONLY `no|zh` FOR ALL {len(b)} LINES ({b[0]['no']}..{b[-1]['no']}):\n"
                    f"{body}"
                )

            tb = time.perf_counter()
            min_expected = max(1, len(b) // 2)
            parsed: dict[int, str] = {}
            for fmt_attempt in range(3):
                prompt = _build_batch_prompt(force_full=(fmt_attempt > 0))
                try:
                    res = _call_agy_turn(prompt)
                except AgyQuotaExhaustedError:
                    _save_state(b_idx)
                    raise
                resp_text = str(res.get("response") or "")
                parsed = parse_pipe_translations(resp_text, valid_nos)
                if len(parsed) >= min_expected:
                    break
                preview = resp_text.replace("\n", " ").strip()[:140]
                log_fn(
                    f"  [agy/{target.video_stem}] Batch {b_idx + 1}/{len(batches)} 异常输出 "
                    f"({len(parsed)}/{len(b)} 句，尝试 {fmt_attempt + 1}/3，重置会话重试): {preview}"
                )
                # Drop poisoned/refused conversation so subsequent turns don't inherit refusal state
                conv_id = None

            zh_map.update(parsed)
            _save_state(b_idx + 1)
            dt_b = time.perf_counter() - tb
            log_fn(
                f"  [agy/{target.video_stem}] Batch {b_idx + 1}/{len(batches)} OK "
                f"({len(parsed)}/{len(b)} 句, {dt_b:.1f}s)"
            )

        # Single repair turn inside same conversation if any lines were skipped
        missing = [c for c in cues if not zh_map.get(c["no"])]
        if missing and len(missing) <= max(20, int(0.35 * len(cues))):
            missing_nos = {c["no"] for c in missing}
            body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in missing)
            try:
                res_m = _call_agy_turn(
                    f"Output ONLY `no|zh` for these {len(missing)} missing lines (same rules, no tools, no prose):\n{body}"
                )
                parsed_m = parse_pipe_translations(str(res_m.get("response") or ""), missing_nos)
                zh_map.update(parsed_m)
                log_fn(f"  [agy/{target.video_stem}] 补漏完成：{len(parsed_m)}/{len(missing)} 句")
            except AgyQuotaExhaustedError:
                _save_state(len(batches))
                raise
            except Exception as exc:
                log_fn(f"  [agy/{target.video_stem}] 补漏轮跳过：{exc}")

    missing_final = sum(1 for c in cues if not zh_map.get(c["no"]))
    max_allowed_missing = max(5, int(0.10 * len(cues)))
    if missing_final == len(cues) or missing_final > max_allowed_missing:
        return MovieTranslationResult(
            video_stem=target.video_stem,
            source_kind=target.source_kind,
            status="error",
            output_zh_srt=str(target.output_zh_srt),
            total_cues=len(cues),
            diff_cues=diff_cnt,
            missing_cues=missing_final,
            batches_done=len(batches),
            batches_total=len(batches),
            elapsed_sec=round(time.perf_counter() - t0, 1),
            conversation_id=conv_id,
            model=model,
            effort=effort,
            error=f"untranslated cues exceeded threshold ({missing_final}/{len(cues)}); aborted writeback",
        )

    # Atomic writeback (with optional backup of previous DeepSeek SRT)
    target.output_zh_srt.parent.mkdir(parents=True, exist_ok=True)
    if backup_existing and target.output_zh_srt.is_file():
        bak = target.output_zh_srt.with_name(f"{target.output_zh_srt.name}.deepseek.bak")
        if not bak.exists():
            shutil.copy2(target.output_zh_srt, bak)

    blocks = [f"{c['no']}\n{c['ts']}\n{zh_map.get(c['no']) or c['asr1']}" for c in cues]
    tmp_srt = target.output_zh_srt.with_suffix(".srt.tmp")
    tmp_srt.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    os.replace(tmp_srt, target.output_zh_srt)
    clean_leaked_context_tags_in_srt(target.output_zh_srt, wrap_long_lines=True)

    # Remove resumable checkpoint once output SRT is complete
    if state_path.exists():
        state_path.unlink(missing_ok=True)

    quota_after = get_quota() if check_quota else None
    uncached_in = int(last_usage.get("input_tokens") or 0)
    cached_in = int(last_usage.get("cache_read_tokens") or 0)
    out_tok = int(last_usage.get("output_tokens") or 0)
    th_tok = int(last_usage.get("thinking_tokens") or 0)
    hit_pct = round(100.0 * cached_in / max(1, uncached_in + cached_in), 1)
    nom = estimate_nominal_api_cost(
        model,
        uncached_input_tokens=uncached_in,
        cache_read_tokens=cached_in,
        output_tokens=out_tok,
    )
    missing_final = sum(1 for c in cues if not zh_map.get(c["no"]))
    result = MovieTranslationResult(
        video_stem=target.video_stem,
        source_kind=target.source_kind,
        status="ok",
        output_zh_srt=str(target.output_zh_srt),
        total_cues=len(cues),
        diff_cues=diff_cnt,
        missing_cues=missing_final,
        batches_done=len(batches),
        batches_total=len(batches),
        elapsed_sec=round(time.perf_counter() - t0, 1),
        conversation_id=conv_id,
        model=model,
        effort=effort,
        uncached_input_tokens=uncached_in,
        cache_read_tokens=cached_in,
        output_tokens=out_tok,
        thinking_tokens=th_tok,
        cache_hit_pct=hit_pct,
        nominal_usd=nom["nominal_usd"],
        nominal_cny=nom["nominal_cny"],
        quota_before=asdict(quota_before) if quota_before else {},
        quota_after=asdict(quota_after) if quota_after else {},
    )
    meta_sidecar = target.output_zh_srt.with_name(f"{target.output_zh_srt.name}.agy_meta.json")
    meta_sidecar.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_agy_batch(
    inputs: Sequence[Path],
    *,
    agy_bin: str = DEFAULT_AGY_BIN,
    model: str = DEFAULT_AGY_MODEL,
    effort: str = DEFAULT_AGY_EFFORT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    out_dir: Path | None = None,
    overwrite: bool = False,
    backup_existing: bool = False,
    min_five_hour_pct: int = DEFAULT_MIN_FIVE_HOUR_PCT,
    min_weekly_pct: int = DEFAULT_MIN_WEEKLY_PCT,
    max_movies: int = 0,
    quota_fn: Callable[[], AgyQuota | None] | None = None,
    invoke_fn: Callable[..., subprocess.CompletedProcess[str]] = _default_agy_invoke,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    model = align_model_effort(model, effort)
    targets = discover_translation_targets(inputs, out_dir=out_dir, overwrite=overwrite)
    if max_movies > 0:
        targets = targets[:max_movies]
    get_quota = quota_fn or (lambda: fetch_agy_quota(agy_bin))
    q_start = get_quota()
    if q_start is not None:
        fh, fh_r, wk, wk_r = q_start.bucket_for_model(model)
        log_fn(
            f"[agy-batch] 启动：共 {len(targets)} 部待翻译 | 模型={model} (effort={effort}) | "
            f"当前额度：5h剩余 {fh}% ({fh_r}), 周剩余 {wk}% ({wk_r})"
        )
    else:
        log_fn(f"[agy-batch] 启动：共 {len(targets)} 部待翻译 | 模型={model} (effort={effort})")

    results: list[MovieTranslationResult] = []
    stopped_by_quota = False
    quota_stop_reason = ""

    for idx, tgt in enumerate(targets, 1):
        log_fn(
            f"\n[agy-batch] ({idx}/{len(targets)}) 开始翻译：{tgt.video_stem} "
            f"(source={tgt.source_kind}) -> {tgt.output_zh_srt}"
        )
        try:
            res = translate_movie_with_agy(
                tgt,
                agy_bin=agy_bin,
                model=model,
                effort=effort,
                batch_size=batch_size,
                min_five_hour_pct=min_five_hour_pct,
                min_weekly_pct=min_weekly_pct,
                backup_existing=backup_existing,
                quota_fn=get_quota,
                invoke_fn=invoke_fn,
                log_fn=log_fn,
            )
            results.append(res)
            log_fn(
                f"[agy-batch] 完成 {res.video_stem}: {res.total_cues} 句 (漏 {res.missing_cues}) | "
                f"{res.elapsed_sec:.1f}s | cache={res.cache_hit_pct:.1f}% | "
                f"in={res.uncached_input_tokens:,} cached={res.cache_read_tokens:,} out={res.output_tokens:,}(th={res.thinking_tokens:,}) | "
                f"名义刊例价参考≈¥{res.nominal_cny:.4f}"
            )
        except AgyQuotaExhaustedError as qexc:
            stopped_by_quota = True
            quota_stop_reason = str(qexc)
            log_fn(f"[agy-batch] ⛔ {quota_stop_reason}（已保存断点，重置后重跑自动续翻）")
            results.append(
                MovieTranslationResult(
                    video_stem=tgt.video_stem,
                    source_kind=tgt.source_kind,
                    status="quota_stopped",
                    output_zh_srt=str(tgt.output_zh_srt),
                    model=model,
                    effort=effort,
                    error=quota_stop_reason,
                )
            )
            break
        except Exception as exc:
            log_fn(f"[agy-batch] ❌ {tgt.video_stem} 翻译失败（跳过继续下一部）：{exc}")
            results.append(
                MovieTranslationResult(
                    video_stem=tgt.video_stem,
                    source_kind=tgt.source_kind,
                    status="error",
                    output_zh_srt=str(tgt.output_zh_srt),
                    model=model,
                    effort=effort,
                    error=str(exc),
                )
            )

    q_end = get_quota()
    ok_res = [r for r in results if r.status == "ok"]
    tot_nom_cny = round(sum(r.nominal_cny for r in ok_res), 4)
    tot_nom_usd = round(sum(r.nominal_usd for r in ok_res), 5)
    summary = {
        "model": model,
        "effort": effort,
        "completed": len(ok_res),
        "failed": sum(1 for r in results if r.status == "error"),
        "stopped_by_quota": stopped_by_quota,
        "quota_stop_reason": quota_stop_reason,
        "total_nominal_usd": tot_nom_usd,
        "total_nominal_cny": tot_nom_cny,
        "quota_start": asdict(q_start) if q_start else {},
        "quota_end": asdict(q_end) if q_end else {},
        "movies": [asdict(r) for r in results],
    }
    if q_start and q_end:
        fh0, _, wk0, _ = q_start.bucket_for_model(model)
        fh1, fh_r1, wk1, wk_r1 = q_end.bucket_for_model(model)
        log_fn(
            f"\n[agy-batch] 汇总：完成 {len(ok_res)}/{len(targets)} 部 | "
            f"5h额度 {fh0}% -> {fh1}% (重置 {fh_r1}) | 周额度 {wk0}% -> {wk1}% | "
            f"合计名义刊例价参考≈¥{tot_nom_cny:.4f} (${tot_nom_usd:.4f})"
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch translate Dual-ASR (.dual_asr.json) or JA SRT subtitles via local `agy` CLI with automatic 5-hour quota guard."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Files or directories (.dual_asr.json / .ja.pass1.srt).")
    parser.add_argument("--agy-bin", default=DEFAULT_AGY_BIN, help="Path to agy CLI executable.")
    parser.add_argument("--model", default=DEFAULT_AGY_MODEL, help=f"agy model ID (default: {DEFAULT_AGY_MODEL}).")
    parser.add_argument("--effort", default=DEFAULT_AGY_EFFORT, choices=("low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (keeps original NAS SRT untouched).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .ja.pass1.chinese.srt.")
    parser.add_argument("--backup", action="store_true", help="Backup existing .chinese.srt as .deepseek.bak when overwriting.")
    parser.add_argument("--min-five-hour-pct", type=int, default=DEFAULT_MIN_FIVE_HOUR_PCT, help="Stop cleanly when 5h quota <= N%% (default: 5).")
    parser.add_argument("--min-weekly-pct", type=int, default=DEFAULT_MIN_WEEKLY_PCT, help="Stop cleanly when weekly quota <= N%% (default: 5).")
    parser.add_argument("--max-movies", type=int, default=0, help="Optional cap on number of movies to translate (0 = unlimited).")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional path to save JSON run summary.")
    args = parser.parse_args(argv)

    summary = run_agy_batch(
        args.inputs,
        agy_bin=args.agy_bin,
        model=args.model,
        effort=args.effort,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        backup_existing=args.backup,
        min_five_hour_pct=args.min_five_hour_pct,
        min_weekly_pct=args.min_weekly_pct,
        max_movies=args.max_movies,
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 2 if summary["stopped_by_quota"] else (1 if summary["failed"] > 0 and summary["completed"] == 0 else 0)


if __name__ == "__main__":
    raise SystemExit(main())
