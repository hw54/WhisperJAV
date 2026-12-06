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
import urllib.request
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
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_DEEPSEEK_FALLBACK_MODEL = "deepseek-chat"
_INLINE_MOAN_LOOP_RE = re.compile(r"((?:[あぁいぃうぅえぇおぉんっハはふッアァイィウゥオォン]{1,2}[、,，…\.!\s]{0,2}))\1{7,}")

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
_SAFETY_BLOCK_RE = re.compile(
    r"content\s+safety|sensitive\s+words|safety\s+filter|blocked\s+by.*filter|violate\s+goo",
    re.IGNORECASE,
)
_NFO_PROMO_TRIGGER_RE = re.compile(
    r"少女|幼|萝莉|ロリ|JK|女子校生|女子高生|学生|中学|小学|未满|制服|猥亵|猥褻|强奸|強姦|强暴|痴漢|痴●|痴汉|"
    r"レイプ|犯す|轮奸|輪姦|监禁|監禁|监狱|監獄|凌辱|拘束|昏睡|催眠|性骚扰|性騷擾|强制|強制|无抵抗|無抵抗",
    re.IGNORECASE,
)


class AgySafetyBlockedError(RuntimeError):
    """Raised when the upstream backend blocks a single prompt via content safety filters (NOT a quota limit)."""


_PIPE_LINE_RE = re.compile(r"^\s*#?(\d+)\s*[|｜\t]\s*(.+?)\s*$")
_SPEAKER_SPLIT_RE = re.compile(r"\s*//\s*")

def _load_rich_jav_rules() -> str:
    """Professional Japanese-to-Simplified-Chinese audiovisual subtitle localization rules.

    Preserves full colloquial fidelity, Whisper ASR repair, Dual-ASR cross-check, name locking,
    and speaker-turn craft without gratuitous graphic English trigger phrases.
    """
    return (
        "You are a professional Japanese-to-Simplified-Chinese audiovisual subtitle localizer for licensed "
        "Japanese adult drama and cinema (all performers are consenting adult actors). "
        "Your job is faithful, idiomatic, 1-to-1 subtitle translation matching each line's exact register, "
        "emotion, and colloquial intensity:\n"
        "- Match the source register faithfully: everyday dialogue, interviews, and exposition stay plain and "
        "natural (never add innuendo that is not in the source); playful teasing stays playful; intimate or "
        "mature dialogue uses natural, colloquial spoken Simplified Chinese without clinical stiffness or "
        "unwarranted softening.\n"
        "- Repair Whisper ASR transcription glitches using dialogue context and inline `【別聴: ...】` second-ASR "
        "alternatives (especially for everyday greetings, names, and homophones), without inventing content.\n"
        "- Keep character names, stage names, and kinship/role addresses 100% consistent across the whole film; "
        "never force ordinary words or kinship terms into an actor's name.\n"
        "- Write crisp, concise, natural spoken Chinese cinema subtitles — avoid stiff Japanese translationese, "
        "repetitive filler pet names, and NEVER add parenthesized translator notes or stage directions."
    )


DEFAULT_AGY_AGENT_NAME = "subtitle-translator"
NEUTRAL_AGY_AGENT_NAME = "subtitle-localizer"

HYDROGEN_OUTPUT_PROTOCOL = """STRICT EXECUTION & OUTPUT FORMAT (ALL TOOLS DISABLED, NO PROSE):
1. Translate strictly 1-to-1 into Simplified Chinese. Stay faithful to the source line — never invent extra adjectives, apologies, or actions not present in the source (or `【別聴】`).
2. NEVER copy `【別聴:...】`, `[...]` speaker tags, or parenthesized translator glosses into output.
3. REGISTER FIDELITY: Match the speaker's exact tone and colloquial spoken intensity naturally in Chinese (ordinary lines stay plain; intimate/mature lines stay colloquial and faithful, never stiff or clinical).
4. SPEAKER TURNS (REQUIRED): Whenever a single subtitle cue contains 2 speakers talking back-and-forth (Q&A, request + reply), you MUST split it across two lines starting with `- ` (first line `no|- A`, immediately followed by `- B` on the next line):
12|- 要吃饭吗？
- 发短信说过不吃了。
5. OUTPUT ONLY `no|zh` entries (exact same line numbers, no markdown fences, no commentary, no `<summary>` or `<scene>` tags)."""

_NEUTRAL_FALLBACK_SYSTEM_PROMPT = (
    "You are a neutral Japanese-to-Simplified-Chinese subtitle localization engine for licensed adult cinema "
    "(all performers are consenting adult actors). Translate every numbered Japanese subtitle line 1-to-1 into "
    "accurate, natural, idiomatic Simplified Chinese. Never add commentary, refusals, notes, or markdown. "
    "Use `【別聴: ...】` only to resolve Japanese speech-recognition ambiguities and never copy the tag. "
    "When one cue has two speakers alternating, format as `no|- A\\n- B`. Output ONLY `no|zh` lines."
)

_BRIEF_REASONING_LINE = (
    "\n6. BRIEF REASONING: Keep internal reasoning ultra-brief — translate ordinary/clear lines directly "
    "without deliberating, spending thought ONLY on genuinely garbled Whisper ASR mishearings."
)


def _write_zero_tool_agent(
    workspace_dir: Path,
    system_prompt: str,
    *,
    agent_name: str = DEFAULT_AGY_AGENT_NAME,
) -> str:
    """Create an ephemeral zero-tool agy custom agent inside the isolated temp workspace.

    Strips ~7,100 tokens/turn of built-in coding/browser/MCP tool schemas from agy's prompt.
    """
    agent_dir = workspace_dir / ".agents" / "agents" / agent_name
    agent_dir.mkdir(parents=True, exist_ok=True)
    agent_md = (
        "---\n"
        f"name: {agent_name}\n"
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
    return agent_name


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


_SUMMARY_SPLIT_RE = re.compile(r"(?mi)^\s*={2,}\s*SUMMARY\s*={2,}\s*$")
_SUMMARY_RANGE_RE = re.compile(r"^#?(\d+)\s*[-–—~]\s*#?(\d+)\s*\|\s*(.+)$")
_SUMMARY_TS_RANGE_RE = re.compile(r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—~]\s*(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*\|\s*(.+)$")
_REFUSAL_TEXT_RE = re.compile(
    r"(?:cannot\s+(?:assist|fulfill|help|translate|summarize|process|comply)"
    r"|unable\s+to\s+(?:translate|summarize|assist|fulfill|process|comply)"
    r"|violates?\s+(?:our\s+|google'?s?\s+)?(?:safety|content)?\s*polic"
    r"|无法(?:协助|翻译|总结|提供|处理|完成)"
    r"|抱歉[^。\n]{0,30}(?:成人|色情|敏感|政策|安全|内容))",
    re.IGNORECASE,
)
_SUMMARY_OVERVIEW_RE = re.compile(r"^(?:OVERVIEW|总览|概述|剧情总览)\s*[|：:]\s*(.+)$", re.IGNORECASE)
_SUMMARY_FACET_SPEC: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("题材关系", ("THEME", "题材关系", "题材")),
    ("氛围基调", ("MOOD", "氛围基调", "氛围")),
    ("女主状态", ("HEROINE", "女主状态", "女主态度")),
    ("主导互动", ("DYNAMICS", "主导互动", "互动主导")),
    ("角色亮点", ("CAST", "角色亮点", "角色对比")),
    ("场景服装", ("SETTING", "场景服装", "服装场景")),
    ("玩法台词", ("PLAY", "玩法台词", "玩法特色", "玩法情绪")),
    ("节奏对白", ("PACING", "节奏对白", "叙事风格")),
    ("尺度注意", ("CONTENT_NOTE", "CAUTION", "尺度注意", "口味注意")),
    ("独特亮点", ("HIGHLIGHT", "独特亮点", "亮点")),
)
_SUMMARY_FACET_ALIAS_MAP: dict[str, str] = {
    alias.upper(): label for label, aliases in _SUMMARY_FACET_SPEC for alias in aliases
}
_SUMMARY_KV_RE = re.compile(r"^([A-Za-z_\u4e00-\u9fff]{2,16})\s*[|：:]\s*(.+)$")
NFO_SUMMARY_BEGIN_MARKER = "--- 字幕分场摘要 ---"
NFO_SUMMARY_END_MARKER = "--- /字幕分场摘要 ---"


def _format_cue_ts(ts: str, *, end: bool = False) -> str:
    parts = [p.strip() for p in (ts or "").split("-->")]
    raw = parts[-1] if (end and len(parts) >= 2) else (parts[0] if parts else "")
    m = re.match(r"(\d{2}:\d{2}:\d{2})", raw)
    return m.group(1) if m else raw[:8]


def _ts_to_seconds_safe(ts: str, *, end: bool = False) -> float:
    hms = _format_cue_ts(ts, end=end)
    m = re.match(r"(\d+):(\d+):(\d+)", hms or "")
    if not m:
        return 0.0
    return float(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))


def _build_timeline_skeleton(
    cues: Sequence[dict[str, Any]],
    zh_map: dict[int, str],
    *,
    gap_threshold_sec: float = 55.0,
    max_anchors: int = 26,
) -> str:
    """Build a compact cue/timestamp/dialogue anchor skeleton so long films never forget early scenes."""
    if len(cues) < 60:
        return ""
    max_block_cues = max(55, len(cues) // 16)
    blocks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for c in cues:
        if not cur:
            cur = [c]
            continue
        prev_end = _ts_to_seconds_safe(cur[-1]["ts"], end=True)
        cur_start = _ts_to_seconds_safe(c["ts"], end=False)
        gap = max(0.0, cur_start - prev_end)
        if (gap >= gap_threshold_sec and len(cur) >= 4) or len(cur) >= max_block_cues:
            blocks.append(cur)
            cur = [c]
        else:
            cur.append(c)
    if cur:
        if blocks and len(cur) < 4:
            blocks[-1].extend(cur)
        else:
            blocks.append(cur)

    # Merge smallest-gap adjacent blocks if we exceeded max_anchors
    while len(blocks) > max_anchors:
        best_i = 0
        best_gap = float("inf")
        for i in range(len(blocks) - 1):
            g = max(
                0.0,
                _ts_to_seconds_safe(blocks[i + 1][0]["ts"], end=False)
                - _ts_to_seconds_safe(blocks[i][-1]["ts"], end=True),
            )
            if g < best_gap:
                best_gap = g
                best_i = i
        blocks[best_i].extend(blocks[best_i + 1])
        del blocks[best_i + 1]

    def _snippet(c: dict[str, Any]) -> str:
        txt = (zh_map.get(int(c["no"])) or str(c.get("asr1") or "")).replace("\n", " / ").strip()
        return txt[:24] + ("…" if len(txt) > 24 else "")

    lines: list[str] = []
    for blk in blocks:
        s_c, e_c = blk[0], blk[-1]
        ts_s = _format_cue_ts(s_c["ts"], end=False)
        ts_e = _format_cue_ts(e_c["ts"], end=True)
        mid_c = blk[len(blk) // 2] if len(blk) >= 12 else None
        mid_part = f" 中:「{_snippet(mid_c)}」" if mid_c is not None else ""
        lines.append(
            f"#{s_c['no']}-#{e_c['no']} ({ts_s}–{ts_e}, {len(blk)}句) "
            f"首:「{_snippet(s_c)}」{mid_part} 尾:「{_snippet(e_c)}」"
        )
    return "\n".join(lines)


def split_and_format_summary(
    resp_text: str,
    cues: Sequence[dict[str, Any]],
) -> tuple[str, str]:
    """Split optional trailing `===SUMMARY===` block from a translation turn and render RAG-ready plain text."""
    text = resp_text or ""
    m = _SUMMARY_SPLIT_RE.search(text)
    if not m:
        return text, ""
    trans_part = text[: m.start()].rstrip()
    summary_raw = text[m.end() :].strip()
    if not summary_raw:
        return trans_part, ""

    cue_nos = [int(c["no"]) for c in cues]
    cue_by_no = {int(c["no"]): c for c in cues}

    def _nearest_cue(no: int) -> dict[str, Any] | None:
        if no in cue_by_no:
            return cue_by_no[no]
        if not cue_nos:
            return None
        nearest = min(cue_nos, key=lambda x: abs(x - no))
        return cue_by_no[nearest]

    overview = ""
    facets: dict[str, str] = {}
    segments: list[str] = []
    for raw_line in summary_raw.splitlines():
        line = raw_line.strip().lstrip("-•* ").strip()
        if not line or line.startswith("```"):
            continue
        if line in ("【剧情总览】", "【检索要素】", "【分场时间轴】"):
            continue
        mo = _SUMMARY_OVERVIEW_RE.match(line)
        if mo:
            overview = mo.group(1).strip()
            continue
        mr = _SUMMARY_RANGE_RE.match(line)
        if mr:
            s_no, e_no, desc = int(mr.group(1)), int(mr.group(2)), mr.group(3).strip()
            if s_no > e_no:
                s_no, e_no = e_no, s_no
            c_s = _nearest_cue(s_no)
            c_e = _nearest_cue(e_no)
            if c_s and c_e:
                ts_s = _format_cue_ts(c_s["ts"], end=False)
                ts_e = _format_cue_ts(c_e["ts"], end=True)
                segments.append(f"{ts_s}–{ts_e}  {desc}")
            else:
                segments.append(f"#{s_no}-#{e_no}  {desc}")
            continue
        mt = _SUMMARY_TS_RANGE_RE.match(line)
        if mt:
            segments.append(f"{mt.group(1)}–{mt.group(2)}  {mt.group(3).strip()}")
            continue
        mk = _SUMMARY_KV_RE.match(line)
        if mk:
            canonical = _SUMMARY_FACET_ALIAS_MAP.get(mk.group(1).strip().upper())
            val = mk.group(2).strip()
            if canonical and val and val not in ("无", "N/A", "none", "None", "-"):
                facets[canonical] = val

    blocks: list[str] = []
    if overview:
        blocks.append(f"【剧情总览】\n{overview}")
    ordered_facet_lines = [
        f"{label}：{facets[label]}"
        for label, _ in _SUMMARY_FACET_SPEC
        if label in facets
    ]
    if ordered_facet_lines:
        blocks.append("【检索要素】\n" + "\n".join(ordered_facet_lines))
    if segments:
        blocks.append("【分场时间轴】\n" + "\n".join(segments))
    formatted = "\n\n".join(blocks).strip()
    if not formatted:
        cleaned_lines = [ln.strip() for ln in summary_raw.splitlines() if ln.strip() and not ln.strip().startswith("```")]
        formatted = "\n".join(cleaned_lines).strip()
    return trans_part, formatted


def inject_summary_into_nfo(nfo_path: Path, summary_text: str) -> bool:
    """Idempotently append/replace the AI subtitle summary block inside a Kodi/Emby `.nfo` `<plot>` element."""
    summary_clean = (summary_text or "").strip()
    if not summary_clean or not nfo_path.is_file():
        return False
    import xml.etree.ElementTree as ET

    raw_xml = nfo_path.read_text(encoding="utf-8")
    tree = ET.ElementTree(ET.fromstring(raw_xml))
    root = tree.getroot()
    plot_el = root.find("plot")
    if plot_el is None:
        plot_el = ET.SubElement(root, "plot")
        existing = ""
    else:
        existing = (plot_el.text or "").strip()

    # Strip any previous injected summary block so updates stay strictly idempotent
    marker_re = re.compile(
        r"\s*" + re.escape(NFO_SUMMARY_BEGIN_MARKER) + r".*?" + re.escape(NFO_SUMMARY_END_MARKER) + r"\s*",
        re.DOTALL,
    )
    base_plot = marker_re.sub("", existing).strip()
    injected_block = f"{NFO_SUMMARY_BEGIN_MARKER}\n{summary_clean}\n{NFO_SUMMARY_END_MARKER}"
    plot_el.text = f"{base_plot}\n\n{injected_block}" if base_plot else injected_block

    tmp = nfo_path.with_suffix(".nfo.tmp")
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, nfo_path)
    return True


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


def _cap_inline_moan_loop(text: str) -> str:
    """Collapse extreme Whisper stutter loops (e.g. 100x 'あ、' before real speech) that can stall LLM decoding."""
    if len(text) < 24:
        return text
    return _INLINE_MOAN_LOOP_RE.sub(lambda m: f"{m.group(1).strip()}、{m.group(1).strip()}……", text)


def _resolve_deepseek_api_key() -> str:
    direct = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if direct:
        return direct
    env_candidates = [
        Path(os.environ["DEEPSEEK_ENV_FILE"]).expanduser() if os.environ.get("DEEPSEEK_ENV_FILE") else None,
        Path.home() / ".config" / "slopemax" / "s3-daily.env",
    ]
    for p in env_candidates:
        if p is None or not p.is_file():
            continue
        try:
            for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = raw_line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == "DEEPSEEK_API_KEY":
                    val = v.strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            continue
    return ""


def _default_deepseek_post(
    payload: dict[str, Any],
    *,
    api_key: str,
    url: str = DEEPSEEK_API_URL,
    timeout: float = 120.0,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def translate_missing_cues_with_deepseek(
    missing_cues: Sequence[dict[str, Any]],
    *,
    all_cues: Sequence[dict[str, Any]],
    zh_map: dict[int, str],
    context_block: str,
    api_key: str | None = None,
    model: str = DEFAULT_DEEPSEEK_FALLBACK_MODEL,
    chunk_size: int = 30,
    timeout: float = 120.0,
    post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
) -> dict[int, str]:
    """Fallback translator via DeepSeek Chat API ONLY for cues blocked/missed by agy."""
    key = (api_key if api_key is not None else _resolve_deepseek_api_key()).strip()
    if not key or not missing_cues:
        return {}

    idx_by_no = {int(c["no"]): idx for idx, c in enumerate(all_cues)}
    system_prompt = f"{_load_rich_jav_rules()}\n\n{HYDROGEN_OUTPUT_PROTOCOL}"
    recovered: dict[int, str] = {}

    for off in range(0, len(missing_cues), max(1, chunk_size)):
        chunk = list(missing_cues[off : off + max(1, chunk_size)])
        valid_nos = {int(c["no"]) for c in chunk}
        first_idx = idx_by_no.get(int(chunk[0]["no"]), 0)
        last_idx = idx_by_no.get(int(chunk[-1]["no"]), len(all_cues) - 1)

        prev_lines = [
            f"{all_cues[i]['no']}|{zh_map.get(int(all_cues[i]['no'])) or all_cues[i]['asr1']}"
            for i in range(max(0, first_idx - 2), first_idx)
        ]
        next_lines = [
            f"{all_cues[i]['no']}|{zh_map.get(int(all_cues[i]['no'])) or all_cues[i]['asr1']}"
            for i in range(last_idx + 1, min(len(all_cues), last_idx + 3))
        ]
        prev_block = (
            "PRECEDING CONTEXT (already translated, do NOT repeat):\n" + "\n".join(prev_lines) + "\n\n"
            if prev_lines
            else ""
        )
        next_block = (
            "FOLLOWING CONTEXT (for continuity only, do NOT translate):\n" + "\n".join(next_lines) + "\n\n"
            if next_lines
            else ""
        )
        body = "\n".join(f"{c['no']}|{c['tx_src']}" for c in chunk)
        user_prompt = (
            f"=== MOVIE CONTEXT ===\n{context_block}\n\n"
            f"{prev_block}{next_block}"
            f"OUTPUT ONLY `no|zh` FOR ALL {len(chunk)} LINES:\n{body}"
        )
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = post_fn(payload, api_key=key, timeout=timeout)
        choices = data.get("choices") or []
        if not choices:
            continue
        content = str((choices[0].get("message") or {}).get("content") or "")
        recovered.update(parse_pipe_translations(content, valid_nos))
    return recovered


def _is_valid_summary(formatted: str) -> bool:
    txt = (formatted or "").strip()
    if not txt or _REFUSAL_TEXT_RE.search(txt):
        return False
    return ("【剧情总览】" in txt) or ("【分场时间轴】" in txt)


def _parse_standalone_summary(raw_text: str, cues: Sequence[dict[str, Any]]) -> str:
    """Parse a standalone summary response (with or without `===SUMMARY===` marker) and reject refusals."""
    txt = (raw_text or "").strip()
    if not txt or _REFUSAL_TEXT_RE.search(txt):
        return ""
    if not _SUMMARY_SPLIT_RE.search(txt):
        txt = f"===SUMMARY===\n{txt}"
    _, formatted = split_and_format_summary(txt, cues)
    return formatted if _is_valid_summary(formatted) else ""


def _format_translated_transcript(
    cues: Sequence[dict[str, Any]],
    zh_map: dict[int, str],
    *,
    max_lines: int = 2500,
) -> str:
    """Format finalized translated cues (merged agy + DeepSeek) with 45s timestamp pause markers."""
    if not cues:
        return ""
    if len(cues) <= max_lines:
        selected = list(cues)
    else:
        step = len(cues) / max_lines
        selected = [cues[int(i * step)] for i in range(max_lines)]
        if selected[-1]["no"] != cues[-1]["no"]:
            selected[-1] = cues[-1]

    transcript_lines: list[str] = []
    prev_sec: float | None = None
    for c in selected:
        m = re.match(r"(\d+):(\d+):(\d+)", str(c.get("ts") or ""))
        sec = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))) if m else 0.0
        if prev_sec is None or (sec - prev_sec) >= 45.0:
            transcript_lines.append(f"--- [{str(c.get('ts') or '')[:8]}] ---")
        text = (zh_map.get(int(c["no"])) or str(c.get("asr1") or "")).replace("\n", " ").strip()
        transcript_lines.append(f"{c['no']}|{text}")
        prev_sec = sec
    return "\n".join(transcript_lines)


def _record_stage_error(
    stage_errors: list[dict[str, Any]],
    log_fn: Callable[[str], None],
    *,
    video_stem: str,
    stage: str,
    unit: str,
    tiers_tried: Sequence[str],
    error: str,
    missing_nos: Sequence[int] | None = None,
) -> None:
    """Emit an explicit greppable `[STAGE-ERROR]` log line and append structured diagnostics."""
    entry: dict[str, Any] = {
        "stage": stage,
        "unit": unit,
        "tiers_tried": list(tiers_tried),
        "error": str(error)[:400],
    }
    missing_part = ""
    if missing_nos:
        nos_sorted = sorted(int(n) for n in missing_nos)
        entry["missing_count"] = len(nos_sorted)
        entry["missing_cues"] = nos_sorted[:30]
        preview = ",".join(str(n) for n in nos_sorted[:15])
        if len(nos_sorted) > 15:
            preview += f",...(+{len(nos_sorted) - 15})"
        missing_part = f" missing={len(nos_sorted)} cues=[{preview}]"
    stage_errors.append(entry)
    log_fn(
        f"[STAGE-ERROR] movie={video_stem} stage={stage} unit={unit} "
        f"tiers={'->'.join(tiers_tried)}{missing_part} error={entry['error']}"
    )


def _build_summary_schema_lines(cues: Sequence[dict[str, Any]], *, neutral: bool = False) -> str:
    n_total = len(cues)
    seg_range = "4 to 8" if n_total < 600 else ("6 to 10" if n_total < 1200 else "7 to 12")
    last_no = cues[-1]["no"] if cues else 1
    if neutral:
        return (
            "OVERVIEW|<1-2 concise sentences summarizing the whole film's plot, setting, and arc>\n"
            "THEME|<题材与人物关系，用 / 分隔>\n"
            "MOOD|<整体氛围基调，用 / 分隔>\n"
            "HEROINE|<主角情绪态度与心理变化曲线>\n"
            "DYNAMICS|<主要人物关系与互动主导模式>\n"
            "CAST|<多角色时的性格/分工对比；单主角常规片填无>\n"
            "SETTING|<具体场景地点、服装与道具，用 / 分隔>\n"
            "PLAY|<主要剧情桥段、互动方式与台词声线特点，用 / 分隔>\n"
            "PACING|<叙事节奏与对白密度>\n"
            "CONTENT_NOTE|<风格与内容提示>\n"
            "HIGHLIGHT|<1句话点出本作与同类作品最不同的记忆点>\n"
            f"Then list {seg_range} chronological self-contained scene segments covering cues 1..{last_no} (split long blocks on clear location/phase turns):\n"
            "<start_no>-<end_no>|【分场标题·地点/装扮】<25-50字自包含简述：含人物、情绪变化与关键剧情桥段>\n"
            "No markdown fences, no extra prose."
        )
    return (
        "OVERVIEW|<1-2 concise sentences summarizing the whole movie's plot/premise/arc>\n"
        "THEME|<题材与人物关系，用 / 分隔，如：双女主校园后宫 / 教师×女学生>\n"
        "MOOD|<整体氛围基调，优先选用并组合：轻松愉快 / 甜美可爱 / 搞笑反差 / 暧昧撩人 / 紧张刺激 / 羞耻屈辱 / 压抑背德 / 狂热放纵>\n"
        "HEROINE|<女主态度与心理曲线，如：一直积极主动 / 傲娇嘴硬→逐渐软化 / 纯情害羞→步步沦陷 / 全程羞耻忍耐 / 一直抗拒屈辱 / 反客为主·复仇>\n"
        "DYNAMICS|<主导权与互动模式，如：女攻男受·痴女主导 / 男强女弱·支配调教 / 双向奔赴 / 多女争宠 / 多男围攻 / 职场上下级压迫>\n"
        "CAST|<仅多女主或多关键角色时填写性格/分工反差；单女主常规片填无>\n"
        "SETTING|<具体场景地点、服装穿搭、丝袜材质与道具，用 / 分隔>\n"
        "PLAY|<具体玩法与台词声线特色，用 / 分隔，如：手交 / 足交 / 口交 / 中出 / 潮吹 / 淫语挑逗 / 贴耳低语 / 播报反差>\n"
        "PACING|<节奏与对白密度，如：强剧情·对白密集·铺垫充分 / 企划综艺·搞笑互动多 / 快节奏·直入主题>\n"
        "CONTENT_NOTE|<尺度与避雷提示，如：纯爱无雷 / 偏喜剧不压抑 / 含背德NTR（无暴力）/ 含多男羞耻心理刺激>\n"
        "HIGHLIGHT|<1句话点出本作与同类片最不同的独特亮点或记忆点>\n"
        f"Then list {seg_range} chronological self-contained scene segments covering cues 1..{last_no} (split 35+ min blocks if there is a clear phase/costume/location/plot turn; avoid generic filler):\n"
        "<start_no>-<end_no>|【分场标题·地点/装扮】<25-50字自包含简述：含人物、情绪/态度变化、具体玩法与标志性桥段或台词梗>\n"
        "No markdown fences, no extra prose."
    )


def generate_summary_with_deepseek(
    cues: Sequence[dict[str, Any]],
    zh_map: dict[int, str],
    *,
    context_block: str,
    api_key: str | None = None,
    model: str = DEFAULT_DEEPSEEK_FALLBACK_MODEL,
    timeout: float = 120.0,
    post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
) -> str:
    """Generate a RAG-ready summary via DeepSeek Chat API from the COMPLETE translated dialogue (agy + DeepSeek)."""
    key = (api_key if api_key is not None else _resolve_deepseek_api_key()).strip()
    if not key or not cues:
        return ""

    skeleton = _build_timeline_skeleton(cues, zh_map)
    skeleton_block = (
        f"FULL-MOVIE STRUCTURAL ANCHORS (exact cue/timestamp pauses for grounding):\n{skeleton}\n\n"
        if skeleton
        else ""
    )
    transcript = _format_translated_transcript(cues, zh_map)
    schema_lines = _build_summary_schema_lines(cues, neutral=False)
    user_prompt = (
        f"=== MOVIE CONTEXT ===\n{context_block}\n\n"
        f"{skeleton_block}"
        "Write a compact RAG-ready Simplified Chinese summary strictly grounded in the COMPLETE translated dialogue below "
        "(use MOVIE CONTEXT only for official performer names/movie code; never invent acts absent from dialogue; "
        "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations):\n"
        f"{schema_lines}\n\n"
        "=== COMPLETE TRANSLATED DIALOGUE ===\n"
        f"{transcript}"
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a professional adult-film archive metadata editor. "
                    "Produce accurate, objective, RAG-ready Simplified Chinese plot & scene-timeline metadata "
                    "strictly following the requested `KEY|value` and `<start_no>-<end_no>|...` format."
                ),
            },
            {"role": "user", "content": user_prompt},
        ],
    }
    data = post_fn(payload, api_key=key, timeout=timeout)
    choices = data.get("choices") or []
    if not choices:
        return ""
    raw_content = str((choices[0].get("message") or {}).get("content") or "").strip()
    return _parse_standalone_summary(raw_content, cues)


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
                a1 = _cap_inline_moan_loop(a1_by_no.get(no, str(it.get("asr1") or "")))
                a2 = _cap_inline_moan_loop(str(it.get("asr2") or "").strip())
                tx_src = f"{a1} 【別聴: {a2}】" if (no in diff_set and a2 and a2 != a1) else a1
                cues.append({"no": no, "ts": str(it["ts"]), "asr1": a1, "asr2": a2, "tx_src": tx_src})
            return cues, len(diff_set)

    if target.ja_srt_path is not None and target.ja_srt_path.is_file():
        raw_entries = parse_srt_entries(target.ja_srt_path.read_text(encoding="utf-8", errors="replace"))
        compressed, _ = compress_ja_moan_walls(raw_entries)
        cues = [
            {"no": no, "ts": ts, "asr1": _cap_inline_moan_loop(txt), "asr2": "", "tx_src": _cap_inline_moan_loop(txt)}
            for no, ts, txt in compressed
        ]
        return cues, 0

    return [], 0


def _build_movie_context(target: TranslationTarget, *, minimal: bool = False) -> str:
    parts: list[str] = [f"Movie code: {target.video_stem}"]
    if target.nfo_path is not None and target.nfo_path.is_file():
        meta = extract_metadata_from_nfo(target.nfo_path)
        if meta.actresses:
            parts.append(f"Adult performers (consenting adult cast): {', '.join(meta.actresses)}")
        # Do NOT inject raw NFO <title>/<plot>/<tag> promotional copy into LLM prompts:
        # commercial marketing blurbs frequently contain sensationalized wording that triggers
        # false-positive content filters, while the actual dialogue already provides full plot context.

    if not minimal and target.story_card_path is not None and target.story_card_path.is_file():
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
    deepseek_fallback_cues: int = 0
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
    summary_path: str | None = None
    stage_tiers: dict[str, Any] = field(default_factory=dict)
    stage_errors: list[dict[str, Any]] = field(default_factory=list)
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
    write_summary: bool = False,
    update_nfo: bool = False,
    deepseek_fallback: bool = True,
    deepseek_post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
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

    ctx_block = _build_movie_context(target, minimal=False)
    minimal_ctx_block = _build_movie_context(target, minimal=True)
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
    summary_text = ""
    summary_tier = "skipped"
    conv_id: str | None = None
    last_usage: dict[str, int] = {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    start_batch_idx = 0
    deepseek_rescued = 0
    had_safety_reset = False
    repair_added = 0
    translate_tiers: dict[str, int] = {
        "agy_primary": 0,
        "agy_neutral": 0,
        "agy_chunked": 0,
        "deepseek": 0,
        "failed": 0,
    }
    stage_errors: list[dict[str, Any]] = []
    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("model") == model and st.get("total_cues") == len(cues) and st.get("batch_size") == batch_size:
                zh_map = {int(k): str(v) for k, v in (st.get("zh_map") or {}).items() if v}
                conv_id = st.get("conversation_id")
                last_usage = dict(st.get("last_usage") or last_usage)
                start_batch_idx = int(st.get("next_batch_idx") or 0)
                deepseek_rescued = int(st.get("deepseek_rescued") or 0)
                had_safety_reset = bool(st.get("had_safety_reset") or False)
                repair_added = int(st.get("repair_added") or 0)
                if isinstance(st.get("translate_tiers"), dict):
                    for tk in translate_tiers:
                        translate_tiers[tk] = int(st["translate_tiers"].get(tk) or 0)
                if isinstance(st.get("stage_errors"), list):
                    stage_errors = list(st["stage_errors"])
                if start_batch_idx > 0:
                    if start_batch_idx >= len(batches):
                        log_fn(f"[agy/{target.video_stem}] 断点续跑：Stage 1 译文已完成，直接进入后续阶段")
                    else:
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
                    "deepseek_rescued": deepseek_rescued,
                    "had_safety_reset": had_safety_reset,
                    "repair_added": repair_added,
                    "translate_tiers": translate_tiers,
                    "stage_errors": stage_errors,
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
        agent_name = _write_zero_tool_agent(empty_cwd, system_prompt, agent_name=DEFAULT_AGY_AGENT_NAME)
        neutral_agent_name = _write_zero_tool_agent(
            empty_cwd, _NEUTRAL_FALLBACK_SYSTEM_PROMPT, agent_name=NEUTRAL_AGY_AGENT_NAME
        )

        def _call_agy_turn(
            prompt: str,
            *,
            retries: int = 2,
            use_agent: str | None = None,
            stateless: bool = False,
        ) -> dict[str, Any]:
            nonlocal conv_id, last_usage
            last_err = ""
            chosen_agent = use_agent or agent_name
            for attempt in range(retries + 1):
                cmd = [
                    agy_bin,
                    "-p",
                    prompt,
                    "--agent",
                    chosen_agent,
                    "--model",
                    model,
                    "--effort",
                    effort,
                    "--disable-slash-commands",
                    "--output-format",
                    "json",
                ]
                if conv_id and not stateless:
                    cmd.extend(["--conversation", conv_id])
                try:
                    proc = invoke_fn(cmd, cwd=empty_cwd, timeout=300.0)
                except subprocess.TimeoutExpired as texc:
                    last_err = f"agy subprocess timed out after {texc.timeout}s"
                    if not stateless:
                        conv_id = None
                    if attempt < retries:
                        log_fn(
                            f"  [agy/{target.video_stem}] 请求超时（尝试 {attempt + 1}/{retries + 1}），重置会话重试…"
                        )
                        time.sleep(3.0)
                        continue
                    raise RuntimeError(last_err) from texc
                combined_err = f"{proc.stderr}\n{proc.stdout}"
                if proc.returncode != 0:
                    if _SAFETY_BLOCK_RE.search(combined_err):
                        raise AgySafetyBlockedError(combined_err.strip()[:220])
                    if _QUOTA_ERROR_RE.search(combined_err):
                        q_now = get_quota() if check_quota else None
                        real_exhausted = q_now is None or (
                            q_now.check_limits(
                                model,
                                min_five_hour_pct=min_five_hour_pct,
                                min_weekly_pct=min_weekly_pct,
                            )
                            is not None
                        )
                        if not real_exhausted and attempt < retries:
                            time.sleep(8.0 * (attempt + 1))
                            continue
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
                    if _SAFETY_BLOCK_RE.search(err_txt):
                        raise AgySafetyBlockedError(err_txt[:220])
                    if _QUOTA_ERROR_RE.search(err_txt):
                        q_now = get_quota() if check_quota else None
                        real_exhausted = q_now is None or (
                            q_now.check_limits(
                                model,
                                min_five_hour_pct=min_five_hour_pct,
                                min_weekly_pct=min_weekly_pct,
                            )
                            is not None
                        )
                        if not real_exhausted and attempt < retries:
                            time.sleep(8.0 * (attempt + 1))
                            continue
                        raise AgyQuotaExhaustedError(f"agy 限额耗尽：{err_txt[:200]}", quota=q_now)
                    last_err = f"agy status={status_str}: {err_txt[:200]}"
                    if attempt < retries:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise RuntimeError(last_err)

                if res.get("conversation_id") and not stateless:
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
            prev_ctx = batches[b_idx - 1][-5:] if b_idx > 0 else []
            next_ctx = batches[b_idx + 1][:3] if b_idx + 1 < len(batches) else []
            prev_lines = [
                (
                    f"{x['no']}|{x['asr1']} => {zh_map[x['no']].replace(chr(10), ' // ')}"
                    if zh_map.get(x["no"])
                    else f"{x['no']}|{x['asr1']}"
                )
                for x in prev_ctx
            ]
            prev_block = (
                "PRECEDING CONTEXT (already translated, preserve established names/pronouns/tone, do NOT repeat):\n"
                + "\n".join(prev_lines)
                + "\n\n"
                if prev_lines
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

            def _build_batch_prompt(force_full: bool, *, neutral: bool = False) -> str:
                if neutral:
                    return (
                        f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                        f"Translate all {len(b)} Japanese film subtitle lines ({b[0]['no']}..{b[-1]['no']}) into natural Simplified Chinese. "
                        f"Output ONLY `no|zh` entries:\n"
                        f"{body}"
                    )
                if b_idx == 0 or not conv_id or force_full:
                    return (
                        f"=== MOVIE CONTEXT ===\n{ctx_block}\n\n"
                        f"{prev_block}{next_block}"
                        f"BATCH {b_idx + 1}/{len(batches)} — OUTPUT ONLY `no|zh` FOR ALL {len(b)} LINES ({b[0]['no']}..{b[-1]['no']}):\n"
                        f"{body}"
                    )
                brief_hint = "" if is_carbon else "Keep reasoning ultra-brief; "
                return (
                    "Continue localizing with the same colloquial register fidelity, ASR phonetic recovery, locked character names/roles, and two-line `- A\\n- B` speaker-turn format. "
                    f"{brief_hint}output ONLY `no|zh` entries.\n"
                    f"{next_block}"
                    f"BATCH {b_idx + 1}/{len(batches)} — OUTPUT ONLY `no|zh` FOR ALL {len(b)} LINES ({b[0]['no']}..{b[-1]['no']}):\n"
                    f"{body}"
                )

            tb = time.perf_counter()
            min_expected = max(1, len(b) // 2)
            parsed: dict[int, str] = {}
            batch_escalated = False
            tiers_tried: list[str] = []
            last_batch_err = ""

            # Stage 1 Tier 1 (agy_primary) -> Tier 2 (agy_neutral, up to 2 attempts)
            for fmt_attempt in range(3):
                use_neutral = fmt_attempt > 0
                tier_label = "agy_neutral" if use_neutral else "agy_primary"
                if tier_label not in tiers_tried:
                    tiers_tried.append(tier_label)
                prompt = _build_batch_prompt(force_full=use_neutral, neutral=use_neutral)
                try:
                    res = _call_agy_turn(
                        prompt,
                        use_agent=(neutral_agent_name if use_neutral else agent_name),
                    )
                except AgyQuotaExhaustedError:
                    _save_state(b_idx)
                    raise
                except AgySafetyBlockedError as sb_exc:
                    batch_escalated = True
                    had_safety_reset = True
                    last_batch_err = str(sb_exc)[:200]
                    log_fn(
                        f"  [agy/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [{tier_label}] 触发内容拦截 "
                        f"(尝试 {fmt_attempt + 1}/3，切中性上下文重试): {str(sb_exc)[:120]}"
                    )
                    conv_id = None
                    continue
                resp_text = str(res.get("response") or "")
                cand = parse_pipe_translations(resp_text, valid_nos)
                if len(cand) >= min_expected:
                    parsed = cand
                    translate_tiers[tier_label] += len(cand)
                    break
                batch_escalated = True
                had_safety_reset = True
                preview = resp_text.replace("\n", " ").strip()[:140]
                last_batch_err = f"anomaly ({len(cand)}/{len(b)}): {preview}"
                log_fn(
                    f"  [agy/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [{tier_label}] 异常输出 "
                    f"({len(cand)}/{len(b)} 句，尝试 {fmt_attempt + 1}/3，重置会话切中性重试): {preview}"
                )
                # Drop poisoned/refused conversation so subsequent turns don't inherit refusal state
                conv_id = None

            # Stage 1 Tier 3 (agy_chunked): 15-cue stateless neutral bisection
            if len(parsed) < min_expected and len(b) > 15:
                batch_escalated = True
                had_safety_reset = True
                tiers_tried.append("agy_chunked")
                sub_parsed: dict[int, str] = dict(parsed)
                sub_size = 15
                log_fn(
                    f"  [agy/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [agy_chunked] 启用 {sub_size} 句细粒度中性切块…"
                )
                for s_off in range(0, len(b), sub_size):
                    sub = [x for x in b[s_off : s_off + sub_size] if x["no"] not in sub_parsed]
                    if not sub:
                        continue
                    sub_nos = {x["no"] for x in sub}
                    sub_body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in sub)
                    sub_prompt = (
                        f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                        f"Translate all {len(sub)} Japanese film subtitle lines ({sub[0]['no']}..{sub[-1]['no']}) into natural Simplified Chinese. "
                        f"Output ONLY `no|zh` entries:\n{sub_body}"
                    )
                    try:
                        res_sub = _call_agy_turn(
                            sub_prompt, retries=1, use_agent=neutral_agent_name, stateless=True
                        )
                        chunk_got = parse_pipe_translations(str(res_sub.get("response") or ""), sub_nos)
                        sub_parsed.update(chunk_got)
                        translate_tiers["agy_chunked"] += len(chunk_got)
                    except AgyQuotaExhaustedError:
                        _save_state(b_idx)
                        raise
                    except Exception as sub_exc:
                        last_batch_err = str(sub_exc)[:200]
                        continue
                if len(sub_parsed) > len(parsed):
                    parsed = sub_parsed

            zh_map.update(parsed)

            # Stage 1 Tier 4 (deepseek): immediately rescue any remaining missing lines in an escalated batch
            # so subsequent batches' PRECEDING CONTEXT and Stage 2 automatically receive them.
            if batch_escalated:
                batch_missing = [c for c in b if not zh_map.get(c["no"])]
                if batch_missing:
                    ds_err = ""
                    if deepseek_fallback:
                        tiers_tried.append("deepseek")
                        ds_key = _resolve_deepseek_api_key()
                        if ds_key:
                            try:
                                ds_batch = translate_missing_cues_with_deepseek(
                                    batch_missing,
                                    all_cues=cues,
                                    zh_map=zh_map,
                                    context_block=minimal_ctx_block,
                                    api_key=ds_key,
                                    post_fn=deepseek_post_fn,
                                )
                                if ds_batch:
                                    parsed.update(ds_batch)
                                    zh_map.update(ds_batch)
                                    deepseek_rescued += len(ds_batch)
                                    translate_tiers["deepseek"] += len(ds_batch)
                                    log_fn(
                                        f"  [agy/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [deepseek] 兜底补全："
                                        f"{len(ds_batch)}/{len(batch_missing)} 句（已并入后续上下文）"
                                    )
                            except Exception as exc:
                                ds_err = str(exc)[:200]
                        else:
                            ds_err = "DEEPSEEK_API_KEY not configured"
                    else:
                        ds_err = "deepseek_fallback disabled"

                    # Stage 1 Tier 5 (error): explicitly log any cues that failed ALL tiers
                    still_batch_missing = [c["no"] for c in b if not zh_map.get(c["no"])]
                    if still_batch_missing:
                        _record_stage_error(
                            stage_errors,
                            log_fn,
                            video_stem=target.video_stem,
                            stage="translate",
                            unit=f"batch_{b_idx + 1}/{len(batches)}",
                            tiers_tried=tiers_tried,
                            missing_nos=still_batch_missing,
                            error=ds_err or last_batch_err or "all tiers failed or refused",
                        )

            _save_state(b_idx + 1)
            dt_b = time.perf_counter() - tb
            log_fn(
                f"  [agy/{target.video_stem}] Batch {b_idx + 1}/{len(batches)} OK "
                f"({len(parsed)}/{len(b)} 句, {dt_b:.1f}s)"
            )

        # Stage 1 Repair sub-stage (for occasional skipped cues from normal Tier-1 batches):
        # follows the same 5-tier ladder: agy_primary -> agy_neutral -> agy_chunked -> deepseek -> error.
        missing = [c for c in cues if not zh_map.get(c["no"])]
        if missing:
            repair_tiers_tried: list[str] = []
            repair_err = ""

            # Repair Tier 1: agy_primary (inside warm conv_id when reasonable count)
            if len(missing) <= max(20, int(0.35 * len(cues))):
                repair_tiers_tried.append("agy_primary")
                missing_nos = {c["no"] for c in missing}
                body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in missing)
                try:
                    res_m = _call_agy_turn(
                        f"Output ONLY `no|zh` for these {len(missing)} missing lines (same rules, no tools, no prose):\n{body}"
                    )
                    parsed_m = parse_pipe_translations(str(res_m.get("response") or ""), missing_nos)
                    if parsed_m:
                        zh_map.update(parsed_m)
                        repair_added += len(parsed_m)
                        translate_tiers["agy_primary"] += len(parsed_m)
                    log_fn(f"  [agy/{target.video_stem}] Stage 1 补漏 [agy_primary]：{len(parsed_m)}/{len(missing)} 句")
                except AgyQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception as exc:
                    repair_err = str(exc)[:200]
                    log_fn(f"  [agy/{target.video_stem}] Stage 1 补漏 [agy_primary] 失败：{exc}")

            # Repair Tier 2: agy_neutral (stateless)
            still_missing = [c for c in cues if not zh_map.get(c["no"])]
            if still_missing and len(still_missing) <= 60:
                repair_tiers_tried.append("agy_neutral")
                snos = {c["no"] for c in still_missing}
                sbody = "\n".join(f"{x['no']}|{x['tx_src']}" for x in still_missing)
                try:
                    res_rn = _call_agy_turn(
                        f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                        f"Translate all {len(still_missing)} Japanese film subtitle lines into natural Simplified Chinese. "
                        f"Output ONLY `no|zh` entries:\n{sbody}",
                        retries=1,
                        use_agent=neutral_agent_name,
                        stateless=True,
                    )
                    parsed_rn = parse_pipe_translations(str(res_rn.get("response") or ""), snos)
                    if parsed_rn:
                        zh_map.update(parsed_rn)
                        repair_added += len(parsed_rn)
                        translate_tiers["agy_neutral"] += len(parsed_rn)
                        log_fn(
                            f"  [agy/{target.video_stem}] Stage 1 补漏 [agy_neutral]：{len(parsed_rn)}/{len(still_missing)} 句"
                        )
                except AgyQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception as exc:
                    repair_err = str(exc)[:200]

            # Repair Tier 3: agy_chunked (15-cue stateless chunks if > 15 still missing)
            still_missing = [c for c in cues if not zh_map.get(c["no"])]
            if still_missing and len(still_missing) > 15:
                repair_tiers_tried.append("agy_chunked")
                for r_off in range(0, len(still_missing), 15):
                    r_sub = still_missing[r_off : r_off + 15]
                    r_nos = {x["no"] for x in r_sub}
                    r_body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in r_sub)
                    try:
                        res_rc = _call_agy_turn(
                            f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                            f"Translate all {len(r_sub)} Japanese film subtitle lines into natural Simplified Chinese. "
                            f"Output ONLY `no|zh` entries:\n{r_body}",
                            retries=1,
                            use_agent=neutral_agent_name,
                            stateless=True,
                        )
                        got_rc = parse_pipe_translations(str(res_rc.get("response") or ""), r_nos)
                        if got_rc:
                            zh_map.update(got_rc)
                            repair_added += len(got_rc)
                            translate_tiers["agy_chunked"] += len(got_rc)
                    except AgyQuotaExhaustedError:
                        _save_state(len(batches))
                        raise
                    except Exception as exc:
                        repair_err = str(exc)[:200]
                        continue

            # Repair Tier 4: DeepSeek API fallback
            still_missing = [c for c in cues if not zh_map.get(c["no"])]
            if still_missing and deepseek_fallback:
                repair_tiers_tried.append("deepseek")
                ds_key = _resolve_deepseek_api_key()
                if ds_key:
                    try:
                        ds_parsed = translate_missing_cues_with_deepseek(
                            still_missing,
                            all_cues=cues,
                            zh_map=zh_map,
                            context_block=minimal_ctx_block,
                            api_key=ds_key,
                            post_fn=deepseek_post_fn,
                        )
                        if ds_parsed:
                            zh_map.update(ds_parsed)
                            deepseek_rescued += len(ds_parsed)
                            repair_added += len(ds_parsed)
                            translate_tiers["deepseek"] += len(ds_parsed)
                            log_fn(
                                f"  [agy/{target.video_stem}] Stage 1 补漏 [deepseek]：{len(ds_parsed)}/{len(still_missing)} 句"
                            )
                    except Exception as exc:
                        repair_err = str(exc)[:200]
                        log_fn(f"  [agy/{target.video_stem}] Stage 1 补漏 [deepseek] 失败：{exc}")
                else:
                    repair_err = "DEEPSEEK_API_KEY not configured"

            # Repair Tier 5: explicit error log if ANY cues remain untranslated after all 4 tiers
            unresolved = [c["no"] for c in cues if not zh_map.get(c["no"])]
            if unresolved:
                _record_stage_error(
                    stage_errors,
                    log_fn,
                    video_stem=target.video_stem,
                    stage="translate_repair",
                    unit="unresolved_cues",
                    tiers_tried=repair_tiers_tried or ["agy_primary"],
                    missing_nos=unresolved,
                    error=repair_err or "cues remained untranslated after all fallback tiers",
                )

        # Persist completed Stage 1 before entering Stage 2 (protects Stage 1 work if Stage 2 hits quota)
        _save_state(len(batches))

        missing_final = sum(1 for c in cues if not zh_map.get(c["no"]))
        translate_tiers["failed"] = missing_final
        max_allowed_missing = max(5, int(0.10 * len(cues)))
        if missing_final == len(cues) or missing_final > max_allowed_missing:
            err_msg = f"untranslated cues exceeded threshold ({missing_final}/{len(cues)}); aborted writeback"
            _record_stage_error(
                stage_errors,
                log_fn,
                video_stem=target.video_stem,
                stage="translate",
                unit="stage_gate",
                tiers_tried=["agy_primary", "agy_neutral", "agy_chunked", "deepseek"],
                missing_nos=[c["no"] for c in cues if not zh_map.get(c["no"])],
                error=err_msg,
            )
            return MovieTranslationResult(
                video_stem=target.video_stem,
                source_kind=target.source_kind,
                status="error",
                output_zh_srt=str(target.output_zh_srt),
                total_cues=len(cues),
                diff_cues=diff_cnt,
                missing_cues=missing_final,
                deepseek_fallback_cues=deepseek_rescued,
                batches_done=len(batches),
                batches_total=len(batches),
                elapsed_sec=round(time.perf_counter() - t0, 1),
                conversation_id=conv_id,
                model=model,
                effort=effort,
                stage_tiers={"translate": translate_tiers, "summary": "skipped"},
                stage_errors=stage_errors,
                error=err_msg,
            )

        # =====================================================================
        # Stage 2: Summary generation (strictly decoupled from Stage 1!)
        # Consumes the 100% finalized zh_map (including any DeepSeek shards) and
        # runs its OWN 5-tier ladder: agy_primary -> agy_neutral -> agy_chunked -> deepseek -> error.
        # =====================================================================
        if write_summary:
            skeleton = _build_timeline_skeleton(cues, zh_map)
            skeleton_block = (
                f"FULL-MOVIE STRUCTURAL ANCHORS (exact cue/timestamp pauses for grounding):\n{skeleton}\n\n"
                if skeleton
                else ""
            )
            full_transcript = _format_translated_transcript(cues, zh_map)
            summary_tiers_tried: list[str] = []
            last_summary_err = ""

            # Stage 2 Tier 1: agy_primary
            # Reuse warm cached conv_id ONLY when Stage 1 kept an unbroken session with zero
            # resets/DeepSeek/repair deltas; otherwise feed the complete finalized zh_map to agy_primary!
            summary_tiers_tried.append("agy_primary")
            can_reuse_conv = bool(
                conv_id and not had_safety_reset and deepseek_rescued == 0 and repair_added == 0
            )
            if can_reuse_conv:
                s1_prompt = (
                    f"{skeleton_block}"
                    "All subtitle lines for this movie are now translated above. "
                    "Output ONLY the `===SUMMARY===` block (no `no|zh` lines) strictly grounded in the ACTUAL translated dialogue "
                    "(use MOVIE CONTEXT only for official performer names/movie code; never invent acts absent from dialogue; "
                    "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations):\n"
                    "===SUMMARY===\n"
                    f"{_build_summary_schema_lines(cues, neutral=False)}"
                )
            else:
                s1_prompt = (
                    f"=== MOVIE CONTEXT ===\n{ctx_block}\n\n"
                    f"{skeleton_block}"
                    "Write a compact RAG-ready Simplified Chinese summary strictly grounded in the COMPLETE translated dialogue below "
                    "(use MOVIE CONTEXT only for official performer names/movie code; never invent acts absent from dialogue; "
                    "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations). "
                    "Output ONLY the `===SUMMARY===` block:\n"
                    "===SUMMARY===\n"
                    f"{_build_summary_schema_lines(cues, neutral=False)}\n\n"
                    "=== COMPLETE TRANSLATED DIALOGUE ===\n"
                    f"{full_transcript}"
                )
            try:
                res_s1 = _call_agy_turn(
                    s1_prompt,
                    retries=1,
                    use_agent=agent_name,
                    stateless=(not can_reuse_conv),
                )
                cand_s1 = _parse_standalone_summary(str(res_s1.get("response") or ""), cues)
                if cand_s1:
                    summary_text = cand_s1
                    summary_tier = "agy_primary"
                    log_fn(
                        f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_primary] OK "
                        f"({len(summary_text)} 字, cached_conv={can_reuse_conv})"
                    )
                else:
                    preview = str(res_s1.get("response") or "").replace("\n", " ").strip()[:140]
                    last_summary_err = f"agy_primary invalid/refused: {preview}"
                    log_fn(
                        f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_primary] 异常/拒答，切中性重试: {preview}"
                    )
            except AgyQuotaExhaustedError:
                _save_state(len(batches))
                raise
            except Exception as exc:
                last_summary_err = f"agy_primary: {str(exc)[:180]}"
                log_fn(
                    f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_primary] 失败，切中性重试: {str(exc)[:120]}"
                )

            # Stage 2 Tier 2: agy_neutral (up to 2 stateless attempts with sanitized schema)
            if not summary_text:
                summary_tiers_tried.append("agy_neutral")
                s2_prompt = (
                    f"=== ARCHIVAL METADATA ===\n{minimal_ctx_block}\n\n"
                    f"{skeleton_block}"
                    "Write a compact Simplified Chinese archival plot and scene-timeline catalog strictly grounded in the translated film dialogue below. "
                    "Output ONLY the `===SUMMARY===` block:\n"
                    "===SUMMARY===\n"
                    f"{_build_summary_schema_lines(cues, neutral=True)}\n\n"
                    "=== COMPLETE TRANSLATED DIALOGUE ===\n"
                    f"{full_transcript}"
                )
                for n_try in range(2):
                    try:
                        res_s2 = _call_agy_turn(
                            s2_prompt,
                            retries=1,
                            use_agent=neutral_agent_name,
                            stateless=True,
                        )
                        cand_s2 = _parse_standalone_summary(str(res_s2.get("response") or ""), cues)
                        if cand_s2:
                            summary_text = cand_s2
                            summary_tier = "agy_neutral"
                            log_fn(
                                f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_neutral] OK ({len(summary_text)} 字)"
                            )
                            break
                        preview = str(res_s2.get("response") or "").replace("\n", " ").strip()[:140]
                        last_summary_err = f"agy_neutral({n_try + 1}/2) invalid/refused: {preview}"
                        log_fn(
                            f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_neutral] 尝试 {n_try + 1}/2 异常: {preview}"
                        )
                    except AgyQuotaExhaustedError:
                        _save_state(len(batches))
                        raise
                    except Exception as exc:
                        last_summary_err = f"agy_neutral({n_try + 1}/2): {str(exc)[:180]}"
                        log_fn(
                            f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_neutral] 尝试 {n_try + 1}/2 拦截: {str(exc)[:120]}"
                        )

            # Stage 2 Tier 3: agy_chunked (chronological chunk map-reduce purely on agy)
            if not summary_text and len(cues) >= 4:
                summary_tiers_tried.append("agy_chunked")
                log_fn(f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_chunked] 启用分段切粒摘要…")
                if len(cues) <= 120:
                    s_chunk_size = max(2, len(cues) // 2)
                else:
                    s_chunk_size = max(120, min(300, len(cues) // 4))

                def _summarize_chunk_agy(chunk_cues: Sequence[dict[str, Any]], depth: int = 0) -> list[str] | None:
                    c_trans = _format_translated_transcript(chunk_cues, zh_map, max_lines=400)
                    s_no, e_no = chunk_cues[0]["no"], chunk_cues[-1]["no"]
                    ts_s = _format_cue_ts(chunk_cues[0]["ts"], end=False)
                    ts_e = _format_cue_ts(chunk_cues[-1]["ts"], end=True)
                    c_prompt = (
                        f"=== ARCHIVAL METADATA ===\n{minimal_ctx_block}\n\n"
                        f"Summarize the plot progression, setting, characters, and emotional shift of cues #{s_no}-#{e_no} ({ts_s}–{ts_e}) "
                        f"in 2-3 concise, objective Simplified Chinese sentences (plain text, no refusal, no markdown):\n"
                        f"{c_trans}"
                    )
                    try:
                        res_c = _call_agy_turn(
                            c_prompt,
                            retries=1,
                            use_agent=neutral_agent_name,
                            stateless=True,
                        )
                        txt_c = str(res_c.get("response") or "").strip()
                        if txt_c and not _REFUSAL_TEXT_RE.search(txt_c):
                            one_line = " ".join(ln.strip() for ln in txt_c.splitlines() if ln.strip())
                            return [f"#{s_no}-#{e_no} ({ts_s}–{ts_e}): {one_line}"]
                    except AgyQuotaExhaustedError:
                        _save_state(len(batches))
                        raise
                    except Exception:
                        pass
                    if depth == 0 and len(chunk_cues) >= 40:
                        mid = len(chunk_cues) // 2
                        left = _summarize_chunk_agy(chunk_cues[:mid], depth=1)
                        right = _summarize_chunk_agy(chunk_cues[mid:], depth=1)
                        if left is not None and right is not None:
                            return left + right
                    return None

                chunk_notes: list[str] = []
                all_chunks_ok = True
                for c_off in range(0, len(cues), s_chunk_size):
                    part = _summarize_chunk_agy(cues[c_off : c_off + s_chunk_size])
                    if part is None:
                        all_chunks_ok = False
                        last_summary_err = f"agy_chunked blocked on cues {cues[c_off]['no']}..{cues[min(len(cues), c_off + s_chunk_size) - 1]['no']}"
                        break
                    chunk_notes.extend(part)

                if all_chunks_ok and chunk_notes:
                    reduce_prompt = (
                        f"=== ARCHIVAL METADATA ===\n{minimal_ctx_block}\n\n"
                        f"{skeleton_block}"
                        "Synthesize the chronological scene notes below into the final Simplified Chinese archival summary. "
                        "Output ONLY the `===SUMMARY===` block:\n"
                        "===SUMMARY===\n"
                        f"{_build_summary_schema_lines(cues, neutral=True)}\n\n"
                        "=== CHRONOLOGICAL SCENE NOTES ===\n"
                        + "\n".join(chunk_notes)
                    )
                    try:
                        res_red = _call_agy_turn(
                            reduce_prompt,
                            retries=1,
                            use_agent=neutral_agent_name,
                            stateless=True,
                        )
                        cand_s3 = _parse_standalone_summary(str(res_red.get("response") or ""), cues)
                        if cand_s3:
                            summary_text = cand_s3
                            summary_tier = "agy_chunked"
                            log_fn(
                                f"  [agy/{target.video_stem}] Stage 2 摘要 [agy_chunked] OK "
                                f"({len(summary_text)} 字, {len(chunk_notes)} 块合并)"
                            )
                        else:
                            preview = str(res_red.get("response") or "").replace("\n", " ").strip()[:140]
                            last_summary_err = f"agy_chunked reduce invalid/refused: {preview}"
                    except AgyQuotaExhaustedError:
                        _save_state(len(batches))
                        raise
                    except Exception as exc:
                        last_summary_err = f"agy_chunked reduce: {str(exc)[:180]}"

            # Stage 2 Tier 4: DeepSeek API fallback
            if not summary_text and deepseek_fallback:
                summary_tiers_tried.append("deepseek")
                ds_key = _resolve_deepseek_api_key()
                if ds_key:
                    try:
                        ds_summary = generate_summary_with_deepseek(
                            cues,
                            zh_map,
                            context_block=ctx_block,
                            api_key=ds_key,
                            post_fn=deepseek_post_fn,
                        )
                        if ds_summary:
                            summary_text = ds_summary
                            summary_tier = "deepseek"
                            log_fn(
                                f"  [agy/{target.video_stem}] Stage 2 摘要 [deepseek] 兜底 OK ({len(summary_text)} 字)"
                            )
                        else:
                            last_summary_err = "deepseek summary returned empty/unparseable"
                    except Exception as exc:
                        last_summary_err = f"deepseek: {str(exc)[:180]}"
                else:
                    last_summary_err = "DEEPSEEK_API_KEY not configured"

            # Stage 2 Tier 5: explicit error log if ALL 4 tiers failed/refused
            if not summary_text:
                summary_tier = "error"
                _record_stage_error(
                    stage_errors,
                    log_fn,
                    video_stem=target.video_stem,
                    stage="summary",
                    unit="full",
                    tiers_tried=summary_tiers_tried,
                    error=last_summary_err or "all summary tiers failed or refused",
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

    summary_out_path: str | None = None
    if write_summary and summary_text:
        sum_file = target.output_zh_srt.with_name(f"{target.video_stem}.summary.txt")
        tmp_sum = sum_file.with_suffix(".txt.tmp")
        tmp_sum.write_text(summary_text + "\n", encoding="utf-8")
        os.replace(tmp_sum, sum_file)
        summary_out_path = str(sum_file)
        if update_nfo and target.nfo_path is not None and target.nfo_path.is_file():
            try:
                inject_summary_into_nfo(target.nfo_path, summary_text)
            except Exception as exc:
                log_fn(f"  [agy/{target.video_stem}] NFO 摘要写入跳过：{exc}")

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
        deepseek_fallback_cues=deepseek_rescued,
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
        summary_path=summary_out_path,
        stage_tiers={"translate": translate_tiers, "summary": summary_tier},
        stage_errors=stage_errors,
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
    write_summary: bool = False,
    update_nfo: bool = False,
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
                write_summary=write_summary,
                update_nfo=update_nfo,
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
    parser.add_argument("--write-summary", action="store_true", help="Append a compact RAG-ready plain-text plot/timeline summary (<stem>.summary.txt) on the final translation turn.")
    parser.add_argument("--update-nfo", action="store_true", help="Also idempotently inject the summary into the movie's .nfo <plot> element (requires --write-summary).")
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
        write_summary=args.write_summary,
        update_nfo=args.update_nfo,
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
