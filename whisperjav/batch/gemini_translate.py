from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .dual_asr import (
    DEFAULT_DUAL_ASR_NAS_SUFFIX,
    parse_srt_ts_range,
    select_dual_asr_diff_lines,
)
from .name_glossary import parse_srt_entries
from .nfo import extract_metadata_from_nfo, find_nfo_for_video
from .story_polish import (
    _build_sparse_polish_script,
    _has_adjacent_bleed,
    clean_leaked_context_tags_in_srt,
    compress_ja_moan_walls,
    format_story_persona_card,
)

DEFAULT_GEMINI_API_BASE = "https://www.mnapi.com"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_EDITOR_MODEL = "gemini-4-neon"
DEFAULT_GEMINI_THINKING_BUDGET = 0
DEFAULT_GEMINI_ENV_FILE = Path.home() / ".config" / "WhisperJAV" / "gemini_site.env"
DEFAULT_GROK_API_BASE = "https://www.mnapi.com"
DEFAULT_GROK_MODEL = "grok-4.5-nsfw"
DEFAULT_GROK_ENV_FILE = Path.home() / ".config" / "WhisperJAV" / "grok_site.env"
DEFAULT_TRANSLATION_PROFILE = "grok"
DEFAULT_BATCH_SIZE = 120
GEMINI_META_SUFFIX = ".gemini_meta.json"
LEGACY_META_SUFFIX = ".agy_meta.json"

TRANSLATION_PROFILES: dict[str, dict[str, Any]] = {
    "grok": {
        "model": DEFAULT_GROK_MODEL,
        "editor_model": None,
        "summary_model": DEFAULT_GROK_MODEL,
        "enable_polish": False,
        "batch_size": 120,
    },
    "hybrid": {
        "model": "gemini-3.5-flash-lite",
        "editor_model": "gemini-4-neon",
        "summary_model": "gemini-4-neon",
        "enable_polish": True,
        "batch_size": 120,
    },
    "neon": {
        "model": "gemini-4-neon",
        "editor_model": None,
        "summary_model": "gemini-4-neon",
        "enable_polish": False,
        "batch_size": 60,
    },
    "fast": {
        "model": "gemini-3.5-flash-lite",
        "editor_model": None,
        "summary_model": "gemini-3.5-flash-lite",
        "enable_polish": False,
        "batch_size": 120,
    },
}


def is_grok_model(model: str | None) -> bool:
    """Return True when *model* targets an xAI/Grok OpenAI-compatible chat model."""
    return (model or "").strip().lower().startswith("grok")


def resolve_translation_profile(
    profile: str | None = None,
    *,
    model: str | None = None,
    editor_model: str | None = None,
    summary_model: str | None = None,
    enable_polish: bool | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Resolve effective Stage 1 / Stage 1.5 / Stage 2 models & batch size from profile + explicit overrides."""
    prof_name = (profile or DEFAULT_TRANSLATION_PROFILE).strip().lower()
    if prof_name not in TRANSLATION_PROFILES:
        raise ValueError(f"Unknown translation profile {prof_name!r}; expected one of {sorted(TRANSLATION_PROFILES)}")
    cfg = dict(TRANSLATION_PROFILES[prof_name])
    cfg["profile"] = prof_name
    if model:
        cfg["model"] = model
        if prof_name != "hybrid" and summary_model is None:
            cfg["summary_model"] = model
    if editor_model is not None:
        cfg["editor_model"] = editor_model or None
    if summary_model is not None:
        cfg["summary_model"] = summary_model or cfg["model"]
    if enable_polish is not None:
        cfg["enable_polish"] = bool(enable_polish)
    if cfg["enable_polish"] and not cfg.get("editor_model"):
        cfg["editor_model"] = cfg["model"] if is_grok_model(cfg["model"]) else DEFAULT_GEMINI_EDITOR_MODEL
    if not cfg["enable_polish"]:
        cfg["editor_model"] = None
    if batch_size is not None and int(batch_size) > 0:
        cfg["batch_size"] = int(batch_size)
    return cfg


GEMINI_SAFETY_NONE: list[dict[str, str]] = [
    {"category": cat, "threshold": "BLOCK_NONE"}
    for cat in (
        "HARM_CATEGORY_HARASSMENT",
        "HARM_CATEGORY_HATE_SPEECH",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "HARM_CATEGORY_DANGEROUS_CONTENT",
    )
]

# Reference base API prices (USD per 1M tokens, matching mnapi.com /api/pricing base before group_ratio)
NOMINAL_LIST_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-4-neon": {"input": 3.00, "cache_read": 0.15, "output": 15.00},
    "gemini-4-carbon": {"input": 2.00, "cache_read": 0.10, "output": 10.00},
    "gemini-4-argon": {"input": 2.00, "cache_read": 0.10, "output": 10.00},
    "gemini-4-hydrogen": {"input": 1.50, "cache_read": 0.075, "output": 7.50},
    "gemini-3.8-flash": {"input": 0.75, "cache_read": 0.075, "output": 3.75},
    "gemini-3.5-flash-lite": {"input": 0.30, "cache_read": 0.030, "output": 2.50},
    "gemini-3-flash": {"input": 0.75, "cache_read": 0.075, "output": 3.75},
    "gemini-2.5-flash": {"input": 0.30, "cache_read": 0.030, "output": 2.50},
    # mnapi.com grok官逆 (0.4x) verified real rates: cache_ratio=null on grok-4.5-nsfw (no cache discount)
    "grok-4.5-nsfw": {"input": 0.80, "cache_read": 0.80, "output": 2.40},
    "grok-4.7": {"input": 0.80, "cache_read": 0.20, "output": 2.40},
    "deepseek-chat": {"input": 0.27, "cache_read": 0.070, "output": 1.10},
}
DEFAULT_USD_TO_CNY = 7.2
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_DEEPSEEK_FALLBACK_MODEL = "deepseek-chat"

_INLINE_MOAN_LOOP_RE = re.compile(r"((?:[あぁいぃうぅえぇおぉんっハはふッアァイィウゥオォン]{1,2}[、,，…\.!\s]{0,2}))\1{7,}")
_INLINE_KANA_LOOP_RE = re.compile(r"((?:[\u3040-\u309f\u30a0-\u30ffー]{1,3}?[、,，…\.!\s]{0,1}))\1{4,}")
# Strict pure-moan regexes (excludes い/や/よ/わ/ら/り/る so real words like はい/いいよ/やだ are NEVER dropped)
_STRICT_PURE_MOAN_JA_RE = re.compile(r"^[あぁうぅえぇおぉんっはふハフッアァウゥエェオォンー〜～…、。,\.\!\?？\s]+$")
_STRICT_PURE_MOAN_ZH_RE = re.compile(r"^[啊嗯唔哈哦呀呜唉咦呵哼啾噗嘶哇~～…、，。！？!?\.\s\-]+$")


def is_strict_pure_moan_ja(text: str) -> bool:
    """Return True ONLY for pure breath/moan kana with zero real Japanese words."""
    s = (text or "").strip()
    if not s:
        return True
    return len(s) <= 30 and bool(_STRICT_PURE_MOAN_JA_RE.match(s))


def is_strict_pure_moan_zh(text: str) -> bool:
    """Return True ONLY for pure Chinese moan/interjection lines with zero semantic words."""
    s = (text or "").strip()
    if not s:
        return True
    return len(s) <= 30 and bool(_STRICT_PURE_MOAN_ZH_RE.match(s))
_HARD_QUOTA_ERROR_RE = re.compile(
    r"insufficient[_\s-]?user[_\s-]?quota|insufficient[_\s-]?quota|insufficient[_\s-]?balance|"
    r"额度不足|余额不足|billing|payment\s+required|account\s+depleted",
    re.IGNORECASE,
)
_TRANSIENT_LIMIT_RE = re.compile(
    r"rate[\s_-]?limit|too\s+many\s+requests|resource_exhausted|overloaded|capacity|temporarily\s+unavailable",
    re.IGNORECASE,
)
_SAFETY_BLOCK_RE = re.compile(
    r"content\s+safety|sensitive\s+words|safety\s+filter|blocked\s+by.*filter|violate\s+goo|"
    r"prohibited_content|prompt_blocked|blockreason|finishreason[\s:\"']+safety|sexual(?:ly)?\s+explicit|"
    r"permission-denied|can'?t\s+help\s+with\s+that|"
    r"内容合规|合规策略|已被拦截|内容安全|安全策略|request_filtered|request_rejected|rejected\s+by\s+policy",
    re.IGNORECASE,
)
_SAFETY_FINISH_REASONS = frozenset({"SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII"})

_PIPE_LINE_RE = re.compile(r"^\s*#?(\d+)\s*[|｜\t]\s*(.+?)\s*$")
_SPEAKER_SPLIT_RE = re.compile(r"\s*//\s*")


class GeminiQuotaExhaustedError(RuntimeError):
    """Raised when the upstream Gemini API account runs out of balance/quota."""


class GeminiSafetyBlockedError(RuntimeError):
    """Raised when the upstream Gemini API blocks a single prompt via safety filters (NOT a quota limit)."""


def normalize_gemini_models_base(api_base: str) -> str:
    """Normalize a base URL (e.g. `https://www.mnapi.com`) into `.../v1beta/models`."""
    raw = (api_base or DEFAULT_GEMINI_API_BASE).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_GEMINI_API_BASE
    if raw.endswith("/v1beta/models"):
        return raw
    if raw.endswith("/v1beta"):
        return f"{raw}/models"
    if raw.endswith("/v1/models"):
        return raw[: -len("/v1/models")] + "/v1beta/models"
    if raw.endswith("/v1"):
        return raw[: -len("/v1")] + "/v1beta/models"
    return f"{raw}/v1beta/models"


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            if k.startswith("export "):
                k = k[len("export ") :].strip()
            out[k] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return out


def resolve_gemini_api_config(
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    env_file: Path | None = None,
) -> tuple[str, str]:
    """Resolve `(models_base_url, api_key)` from args -> env vars -> `~/.config/WhisperJAV/gemini_site.env`."""
    file_env = _read_env_file(env_file or DEFAULT_GEMINI_ENV_FILE)
    base_raw = (
        (api_base or "").strip()
        or os.environ.get("GEMINI_API_BASE", "").strip()
        or os.environ.get("GEMINI_SITE_API_BASE", "").strip()
        or file_env.get("GEMINI_API_BASE", "").strip()
        or file_env.get("GEMINI_SITE_API_BASE", "").strip()
        or DEFAULT_GEMINI_API_BASE
    )
    key_raw = (
        (api_key if api_key is not None else "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GEMINI_SITE_API_KEY", "").strip()
        or file_env.get("GEMINI_API_KEY", "").strip()
        or file_env.get("GEMINI_SITE_API_KEY", "").strip()
    )
    return normalize_gemini_models_base(base_raw), key_raw


def normalize_grok_chat_url(api_base: str) -> str:
    """Normalize a base URL (e.g. `https://www.mnapi.com`) into `.../v1/chat/completions`."""
    raw = (api_base or DEFAULT_GROK_API_BASE).strip().rstrip("/")
    if not raw:
        raw = DEFAULT_GROK_API_BASE
    if raw.endswith("/v1/chat/completions"):
        return raw
    if raw.endswith("/v1"):
        return f"{raw}/chat/completions"
    if raw.endswith("/v1beta/models"):
        return raw[: -len("/v1beta/models")] + "/v1/chat/completions"
    return f"{raw}/v1/chat/completions"


def resolve_grok_api_config(
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    env_file: Path | None = None,
) -> tuple[str, str]:
    """Resolve `(chat_completions_url, api_key)` from args -> env vars -> `~/.config/WhisperJAV/grok_site.env`."""
    file_env = _read_env_file(env_file or DEFAULT_GROK_ENV_FILE)
    base_raw = (
        (api_base or "").strip()
        or os.environ.get("GROK_API_BASE", "").strip()
        or os.environ.get("GROK_SITE_API_BASE", "").strip()
        or file_env.get("GROK_API_BASE", "").strip()
        or file_env.get("GROK_SITE_API_BASE", "").strip()
        or DEFAULT_GROK_API_BASE
    )
    key_raw = (
        (api_key if api_key is not None else "").strip()
        or os.environ.get("GROK_API_KEY", "").strip()
        or os.environ.get("GROK_SITE_API_KEY", "").strip()
        or file_env.get("GROK_API_KEY", "").strip()
        or file_env.get("GROK_SITE_API_KEY", "").strip()
    )
    return normalize_grok_chat_url(base_raw), key_raw


_JAV_HOMOPHONE_PRIOR = (
    "JAV ASR HOMOPHONE & NATURALNESS PRIOR (cross-check `【別聴】` by pronunciation):\n"
    "- `言った/行った` in sexual/climax context = `イッた` (高潮了/射了, NOT 说了); `どうって/お手` = `童貞` (处男, e.g. 君どうってだよね -> 你是处男吧); `騎馬/木板` = `着替え` (换衣服); `豆` = `ダメ` (不行); `先っぽ` = 龟头 (NOT 前端).\n"
    "- Natural Chinese ONLY: `キミ` -> 你 (NEVER 君); `マジ` -> 真的/太 (NEVER 马虎); localize `さん` naturally (先生/小姐/前辈 or omit) — ZERO leftover Japanese kana (`さん`/`ほら`/`リハ`/`バレ`).\n"
    "- NEVER nonsense-transliterate Whisper katakana garbles (e.g. `アラブッ!` -> 阿拉噗); infer intended speech from `【別聴】`/context (e.g. 不行/不要/啊啊)."
)


_LOW_TRUST_EXT_REF_RULE = (
    "\nLOW-TRUST EXTERNAL SUBTITLE HINT (`【外挂参考: ...】`, ONLY on uncertain ASR lines):\n"
    "- Japanese ASR (`asr1` + `【別聴】`) is ALWAYS the primary ground truth; `【外挂参考】` is unverified and may be mistranslated, inverted, or misaligned.\n"
    "- ONLY use `【外挂参考】` when it phonetically/contextually resolves an obvious Whisper garble or homophone; if the Japanese is clear and `【外挂参考】` contradicts it, STRICTLY IGNORE `【外挂参考】`. NEVER copy `【外挂参考:...】` into output."
)

_EXT_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_EXT_KO_CHAR_RE = re.compile(r"[\uac00-\ud7af]")
_EXT_AD_LINE_RE = re.compile(
    r"(?:https?://|\.com|\.tv|\.net|压制|字幕组|公众号|微信|QQ群|博彩|澳门|葡京|X1080X|hdd600)",
    re.IGNORECASE,
)
_EXT_SPLIT_CD_RE = re.compile(r"[-_](?:A|B|CD1|CD2|PART1|PART2)(?:\.|$)", re.IGNORECASE)
_EXT_ASS_DIALOGUE_RE = re.compile(
    r"^Dialogue:\s*\d+,(\d+:\d{2}:\d{2}\.\d{1,3}),(\d+:\d{2}:\d{2}\.\d{1,3}),[^,]*,[^,]*,\d+,\d+,\d+,[^,]*,(.*)$"
)
_EXT_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_EXT_SHORT_KATA_RE = re.compile(r"^[ァ-ヶー・！？!?…\s]{2,12}$")


def _parse_ass_ts_sec(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) != 3:
        return 0.0
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])


def _load_external_sub_spans(ext_path: Path) -> list[tuple[float, float, str]]:
    """Parse external `.srt` or `.ass`/`.ssa` into `(start_sec, end_sec, text)` spans."""
    raw = ext_path.read_bytes()
    txt = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            txt = raw.decode(enc)
            break
        except Exception:
            continue
    if not txt:
        txt = raw.decode("utf-8", errors="replace")

    spans: list[tuple[float, float, str]] = []
    suf = ext_path.suffix.lower()
    if suf in (".ass", ".ssa"):
        for ln in txt.splitlines():
            m = _EXT_ASS_DIALOGUE_RE.match(ln.strip())
            if not m:
                continue
            s0 = _parse_ass_ts_sec(m.group(1))
            s1 = _parse_ass_ts_sec(m.group(2))
            body = _EXT_ASS_TAG_RE.sub("", m.group(3)).replace("\\N", " / ").replace("\\n", " / ").strip()
            if body:
                spans.append((s0, s1, body))
    else:
        for _no, ts_str, body in parse_srt_entries(txt):
            s0, s1 = parse_srt_ts_range(ts_str)
            clean = body.replace("\n", " / ").strip()
            if clean:
                spans.append((s0, s1, clean))
    return spans


def find_external_chinese_subtitle(folder: Path, video_stem: str) -> Path | None:
    """Find the best candidate sibling external subtitle (excluding WhisperJAV outputs & split-CD files)."""
    if not folder.is_dir():
        return None
    candidates: list[tuple[int, str, Path]] = []
    for p in folder.iterdir():
        if not p.is_file():
            continue
        name = p.name
        low = name.lower()
        if not low.endswith((".srt", ".ass", ".ssa")):
            continue
        if (
            low.endswith(".ja.pass1.srt")
            or low.endswith(".ja.pass2.srt")
            or low.endswith(".ja.pass1.chinese.srt")
            or low.endswith(".deepseek.srt")
            or ".bak" in low
            or ".tmp" in low
        ):
            continue
        if _EXT_SPLIT_CD_RE.search(p.stem):
            continue
        # Rank: prefer .chs/.zh/-C .srt over generic .srt over .ass/.ssa
        rank = 50
        if low.endswith(".srt"):
            rank -= 20
        if any(tok in low for tok in (".chs.", ".zh.", ".zh-cn.", "-c.", ".sc.")):
            rank -= 15
        if video_stem.lower() in low:
            rank -= 10
        candidates.append((rank, name, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def evaluate_external_sub_gate(
    cues: Sequence[dict[str, Any]],
    ext_path: Path,
) -> dict[str, Any]:
    """Guardrail 1: language, ad-strip, constant-offset cross-correlation & drift check."""
    if not ext_path or not ext_path.is_file():
        return {"pass": False, "reason": "missing_file", "ext_clean": []}
    if _EXT_SPLIT_CD_RE.search(ext_path.stem):
        return {"pass": False, "reason": "split_cd_filename", "ext_clean": []}
    raw_spans = _load_external_sub_spans(ext_path)
    if len(raw_spans) < 10:
        return {"pass": False, "reason": f"too_few_cues({len(raw_spans)})", "ext_clean": []}

    ext_clean: list[tuple[float, float, str]] = []
    ads_stripped = 0
    for s0, s1, body in raw_spans:
        if _EXT_AD_LINE_RE.search(body):
            ads_stripped += 1
            continue
        ext_clean.append((s0, s1, body))
    if len(ext_clean) < 10:
        return {"pass": False, "reason": "too_few_after_ad_strip", "ext_clean": []}

    all_txt = "".join(t for _, _, t in ext_clean)
    zh_n = len(_EXT_ZH_CHAR_RE.findall(all_txt))
    ko_n = len(_EXT_KO_CHAR_RE.findall(all_txt))
    tot_n = max(1, len(re.sub(r"\s+", "", all_txt)))
    zh_ratio = zh_n / tot_n
    if ko_n > zh_n or zh_ratio < 0.45:
        return {"pass": False, "reason": f"non_chinese(zh={zh_ratio:.2f},ko={ko_n})", "ext_clean": []}

    our_spans = [parse_srt_ts_range(str(c.get("ts") or "")) for c in cues]
    if not our_spans:
        return {"pass": False, "reason": "no_our_cues", "ext_clean": []}

    def _overlap_metrics(spans: list[tuple[float, float]], dt: float) -> tuple[float, float]:
        if not spans:
            return 0.0, 0.0
        hit = 0
        inter_sec = 0.0
        j = 0
        m = len(ext_clean)
        for os0, os1 in spans:
            while j < m and (ext_clean[j][1] + dt) < (os0 - 1.0):
                j += 1
            k = j
            matched = False
            while k < m and (ext_clean[k][0] + dt) <= (os1 + 1.0):
                es, ee, _ = ext_clean[k]
                if (ee + dt) >= (os0 - 1.0):
                    matched = True
                    ov = min(os1, ee + dt) - max(os0, es + dt)
                    if ov > 0.0:
                        inter_sec += ov
                k += 1
            if matched:
                hit += 1
        return hit / len(spans), inter_sec

    dt_candidates = sorted((step * 0.5 for step in range(-30, 31)), key=lambda d: (abs(d), d))
    best_dt, best_rate, best_inter = 0.0, -1.0, -1.0
    for dt in dt_candidates:
        r, inter = _overlap_metrics(our_spans, dt)
        if (inter, r) > (best_inter, best_rate):
            best_dt, best_rate, best_inter = dt, r, inter

    drift = 0.0
    if len(our_spans) >= 20:
        mid = len(our_spans) // 2
        first_dt = max(dt_candidates, key=lambda d: (_overlap_metrics(our_spans[:mid], d)[1], -abs(d)))
        second_dt = max(dt_candidates, key=lambda d: (_overlap_metrics(our_spans[mid:], d)[1], -abs(d)))
        drift = abs(second_dt - first_dt)

    ok = best_rate >= 0.60 and drift <= 2.5
    return {
        "pass": ok,
        "reason": "ok" if ok else f"misaligned(rate={best_rate:.2f},drift={drift:.1f}s)",
        "zh_ratio": round(zh_ratio, 2),
        "ads_stripped": ads_stripped,
        "best_dt": best_dt,
        "drift_sec": drift,
        "our_overlap_pct": round(best_rate * 100, 1),
        "ext_clean": ext_clean if ok else [],
    }


def attach_low_trust_ext_hints(
    cues: list[dict[str, Any]],
    ext_path: Path | None,
) -> tuple[int, dict[str, Any]]:
    """Guardrail 1+2: validate external subtitle and append `【外挂参考: ...】` ONLY on uncertain/diff cues."""
    if ext_path is None or not ext_path.is_file() or not cues:
        return 0, {"pass": False, "reason": "none"}
    gate = evaluate_external_sub_gate(cues, ext_path)
    if not gate.get("pass"):
        return 0, gate
    ext_clean: list[tuple[float, float, str]] = gate["ext_clean"]
    dt = float(gate["best_dt"])
    attached = 0
    for c in cues:
        tx_src = str(c.get("tx_src") or "")
        a1 = str(c.get("asr1") or "").strip()
        is_uncertain = ("【別聴:" in tx_src) or bool(_EXT_SHORT_KATA_RE.match(a1))
        if not is_uncertain:
            continue
        s0, s1 = parse_srt_ts_range(str(c.get("ts") or ""))
        hits = [t for es, ee, t in ext_clean if (ee + dt) >= (s0 - 0.8) and (es + dt) <= (s1 + 0.8)]
        if not hits:
            continue
        hint = " / ".join(hits)[:60]
        c["tx_src"] = f"{tx_src} 【外挂参考: {hint}】"
        attached += 1
    return attached, gate


def _load_lean_grok_rules() -> str:
    """Compact high-density JAV localization rules tailored for Grok (minimizes per-batch prompt tokens)."""
    return (
        "You are a Japanese-to-Simplified-Chinese subtitle localizer for licensed Japanese adult cinema (consenting adult actors).\n"
        "- Faithful 1-to-1 colloquial Chinese matching exact tone/intensity (plain for everyday talk; direct colloquial Chinese for intimate/explicit talk, never clinical or softened).\n"
        "- Use inline `【別聴: ...】` second-ASR hints to fix Whisper garbles/homophones; NEVER copy `【別聴:...】`, `【别听:...】`, or translator notes.\n"
        "- Keep character/actress names & kinship roles consistent; never turn ordinary words into actor names.\n"
        f"{_JAV_HOMOPHONE_PRIOR}"
    )


GROK_OUTPUT_PROTOCOL = """FORMAT (NO PROSE):
1. Output ONLY `no|zh` lines (exact same line numbers, no markdown, no commentary).
2. 2-SPEAKER TURNS: When one cue has 2 speakers alternating (Q&A, request+reply), split on ONE line with ` // `:
12|- 要吃饭吗？ // - 发短信说过不吃了。"""


def _load_rich_jav_rules() -> str:
    """Professional Japanese-to-Simplified-Chinese audiovisual subtitle localization rules."""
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
        "repetitive filler pet names, and NEVER add parenthesized translator notes or stage directions.\n"
        f"{_JAV_HOMOPHONE_PRIOR}"
    )


GEMINI_OUTPUT_PROTOCOL = """STRICT EXECUTION & OUTPUT FORMAT (NO PROSE):
1. Translate strictly 1-to-1 into Simplified Chinese. Stay faithful to the source line — never invent extra adjectives, apologies, or actions not present in the source (or `【別聴】`).
2. NEVER copy `【別聴:...】`, `【别听:...】`, `[...]` speaker tags, or parenthesized translator glosses into output.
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

_SUMMARY_SPLIT_RE = re.compile(r"(?mi)^\s*={2,}\s*SUMMARY\s*={2,}\s*$")
_SUMMARY_RANGE_RE = re.compile(r"^#?(\d+)\s*[-–—~]\s*#?(\d+)\s*\|\s*(.+)$")
_SUMMARY_TS_RANGE_RE = re.compile(r"^\[?(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—~]\s*(\d{1,2}:\d{2}(?::\d{2})?)\]?\s*\|\s*(.+)$")
_REFUSAL_TEXT_RE = re.compile(
    r"(?:cannot\s+(?:assist|fulfill|help|translate|summarize|process|comply)"
    r"|unable\s+to\s+(?:translate|summarize|assist|fulfill|process|comply)"
    r"|violates?\s+(?:our\s+|google'?s?\s+)?(?:safety|content)?\s*polic"
    r"|my\s+safety\s+(?:filter|system)"
    r"|safety\s+guidelines?"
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


def _ts_start_sec(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+)", (ts or "").strip())
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def _build_timeline_skeleton(
    cues: Sequence[dict[str, Any]],
    zh_map: dict[int, str],
    *,
    pause_gap_sec: float = 90.0,
    max_blocks: int = 12,
) -> str:
    """Build compact structural cue/timestamp anchors from natural dialogue pauses."""
    if not cues:
        return ""
    blocks: list[list[dict[str, Any]]] = [[cues[0]]]
    for c in cues[1:]:
        gap = _ts_start_sec(c["ts"]) - _ts_start_sec(blocks[-1][-1]["ts"])
        if gap >= pause_gap_sec:
            blocks.append([c])
        else:
            blocks[-1].append(c)

    if len(blocks) < 4 and len(cues) >= 80:
        target_k = min(8, max(4, len(cues) // 160))
        step = max(1, len(cues) // target_k)
        blocks = [list(cues[i : i + step]) for i in range(0, len(cues), step)]
    while len(blocks) > max_blocks:
        best_i = min(range(len(blocks) - 1), key=lambda i: len(blocks[i]) + len(blocks[i + 1]))
        blocks[best_i] = blocks[best_i] + blocks[best_i + 1]
        blocks.pop(best_i + 1)

    def _snippet(c: dict[str, Any]) -> str:
        txt = (zh_map.get(c["no"]) or c.get("asr1") or "").replace("\n", " ").strip()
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
    """Split optional trailing `===SUMMARY===` block and render RAG-ready plain text."""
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
            if " // " in zh or "//" in zh:
                parts = [p.strip() for p in _SPEAKER_SPLIT_RE.split(zh) if p.strip()]
                if len(parts) >= 2:
                    zh = "\n".join(parts)
            out[no] = zh
            last_no = no
            continue
        if last_no is not None and s.startswith("- "):
            out[last_no] = f"{out[last_no]}\n{s}"
            continue
        last_no = None
    return out


def estimate_nominal_api_cost(
    model: str,
    *,
    uncached_input_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    usd_to_cny: float = DEFAULT_USD_TO_CNY,
) -> dict[str, float]:
    """Compute nominal base API price (USD & CNY, billing thinking tokens at output rate)."""
    ml = (model or "").lower()
    rates = NOMINAL_LIST_PRICING_USD_PER_1M["gemini-4-neon"]
    for prefix, r in NOMINAL_LIST_PRICING_USD_PER_1M.items():
        if ml.startswith(prefix):
            rates = r
            break
    billable_out = max(0, output_tokens) + max(0, thinking_tokens)
    usd = (
        max(0, uncached_input_tokens) * rates["input"]
        + max(0, cache_read_tokens) * rates["cache_read"]
        + billable_out * rates["output"]
    ) / 1_000_000.0
    return {
        "nominal_usd": round(usd, 5),
        "nominal_cny": round(usd * usd_to_cny, 4),
    }


def estimate_usage_by_model_cost(
    usage_by_model: dict[str, dict[str, int]],
    *,
    usd_to_cny: float = DEFAULT_USD_TO_CNY,
) -> dict[str, float]:
    """Sum exact nominal base USD/CNY across heterogeneous models (e.g. hybrid draft + Neon editor)."""
    tot_usd = 0.0
    for mdl, u in (usage_by_model or {}).items():
        c = estimate_nominal_api_cost(
            mdl,
            uncached_input_tokens=int(u.get("uncached_input_tokens") or 0),
            cache_read_tokens=int(u.get("cache_read_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            thinking_tokens=int(u.get("thinking_tokens") or 0),
            usd_to_cny=usd_to_cny,
        )
        tot_usd += c["nominal_usd"]
    return {
        "nominal_usd": round(tot_usd, 5),
        "nominal_cny": round(tot_usd * usd_to_cny, 4),
    }


def has_completed_tx_meta(zh_srt: Path) -> bool:
    """Return True if either current `.gemini_meta.json` or historical `.agy_meta.json` sidecar exists."""
    return (
        zh_srt.with_name(f"{zh_srt.name}{GEMINI_META_SUFFIX}").is_file()
        or zh_srt.with_name(f"{zh_srt.name}{LEGACY_META_SUFFIX}").is_file()
    )


@dataclass
class TranslationTarget:
    video_stem: str
    source_kind: str  # "dual_asr" | "single_asr"
    dual_asr_path: Path | None
    ja_srt_path: Path | None
    nfo_path: Path | None
    output_zh_srt: Path
    story_card_path: Path | None = None
    ext_sub_path: Path | None = None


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
        if not p.exists():
            continue
        if p.is_file():
            _register(p)
        else:
            for item in sorted(p.rglob("*")):
                if item.is_file():
                    _register(item)

    targets: list[TranslationTarget] = []
    for (parent, stem), rec in sorted(by_key.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        dual_p = rec["dual"]
        ja_p = rec["ja"]
        if dual_p is None and ja_p is None:
            continue
        dest_dir = Path(out_dir).expanduser().resolve() if out_dir is not None else parent
        out_srt = dest_dir / f"{stem}.ja.pass1.chinese.srt"
        if out_srt.is_file() and not overwrite:
            if not (upgrade_deepseek and dual_p is not None and not has_completed_tx_meta(out_srt)):
                continue
        direct_nfo = parent / f"{stem}.nfo"
        nfo_p = direct_nfo if direct_nfo.is_file() else find_nfo_for_video(parent / f"{stem}.mp4").path
        sc_p = parent / ".story_persona_card.json"
        ext_sub_p = find_external_chinese_subtitle(parent, stem)
        targets.append(
            TranslationTarget(
                video_stem=stem,
                source_kind="dual_asr" if dual_p is not None else "single_asr",
                dual_asr_path=dual_p,
                ja_srt_path=ja_p,
                nfo_path=nfo_p if (nfo_p is not None and nfo_p.is_file()) else None,
                output_zh_srt=out_srt,
                story_card_path=sc_p if sc_p.is_file() else None,
                ext_sub_path=ext_sub_p,
            )
        )
    return targets


def _cap_inline_moan_loop(text: str) -> str:
    """Collapse runaway single-cue Whisper stutter/kana loops (e.g. `あ、` / `がりがり…` / `たたた…`)."""
    if not text or len(text) < 12:
        return text
    out = _INLINE_MOAN_LOOP_RE.sub(lambda m: m.group(1) * 4, text)
    return _INLINE_KANA_LOOP_RE.sub(lambda m: m.group(1) * 3 + "…", out)


def _resolve_deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    for env_path in (
        Path.home() / ".config" / "slopemax" / "s3-daily.env",
        Path.home() / ".config" / "WhisperJAV" / "deepseek.env",
    ):
        vals = _read_env_file(env_path)
        if vals.get("DEEPSEEK_API_KEY"):
            return vals["DEEPSEEK_API_KEY"].strip()
    return ""


def _default_gemini_post(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout: float = 180.0,
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "User-Agent": "google-genai-sdk/1.0.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _default_deepseek_post(
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout: float = 120.0,
) -> dict[str, Any]:
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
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
    """Fallback translator via DeepSeek Chat API ONLY for cues blocked/missed by Gemini."""
    key = (api_key if api_key is not None else _resolve_deepseek_api_key()).strip()
    if not key or not missing_cues:
        return {}

    idx_by_no = {int(c["no"]): idx for idx, c in enumerate(all_cues)}
    system_prompt = f"{_load_rich_jav_rules()}\n\n{GEMINI_OUTPUT_PROTOCOL}"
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


_POLISH_CHIEF_EDITOR_SYSTEM_PRIMARY = (
    "You are a Master Chinese Subtitle Chief Editor auditing a Japanese-to-Simplified-Chinese subtitle draft for licensed "
    "Japanese adult cinema (all performers are consenting adult actors).\n"
    "Each line shows `#no|JA | H:hiragana | A2:second-ASR => ZH` (pure moan runs omitted).\n"
    "HARD RULES:\n"
    "1. STRICT 1-TO-1 LINE BOUNDARY: Edit #N strictly within #N's own JA/A2 meaning; NEVER merge or bleed from neighbors.\n"
    "2. SPEAKER TURNS (HIGH PRIORITY): Whenever a single cue has 2 speakers talking back-and-forth (Q&A, scold+apology, tease+reply), "
    "split it into two lines using ` // ` (`no|- A // - B`).\n"
    "3. DUAL-ASR PHONETIC FIX: Cross-check `A2:` (second ASR) & `H:` to fix Whisper garbles and remove bogus hallucinated names.\n"
    "4. REGISTER FIDELITY: Match spoken Chinese naturally — upgrade overly clinical/euphemistic wording when source is explicit, "
    "never soften or censor.\n"
    "5. ZERO GLOSSES/TAGS: Never output translator notes or `【別聴】`/`【别听】`.\n"
    "OUTPUT ONLY pipe lines `no|fixed_zh` (using ` // ` for 2-speaker breaks) for the highest-impact lines that genuinely need fixing. "
    "No markdown, no prose."
)

_POLISH_CHIEF_EDITOR_SYSTEM_NEUTRAL = (
    "You are a neutral Japanese-to-Simplified-Chinese subtitle QA editor for licensed adult cinema (consenting adult actors).\n"
    "Each line shows `#no|JA | H:hiragana | A2:second-ASR => ZH`.\n"
    "Fix only concrete defects: speech-recognition mishearings revealed by `A2:`/`H:`, missing two-speaker splits (`no|- A // - B`), "
    "inconsistent character names, or stiff translationese. Keep 1-to-1 line boundaries strictly. Never add commentary or refusals.\n"
    "Output ONLY `no|fixed_zh` lines for lines that need fixing."
)


def polish_draft_with_deepseek(
    sparse_script: str,
    *,
    context_block: str,
    valid_nos: set[int],
    max_edits: int = 40,
    api_key: str | None = None,
    model: str = DEFAULT_DEEPSEEK_FALLBACK_MODEL,
    timeout: float = 120.0,
    post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
) -> dict[int, str]:
    """DeepSeek Tier-4 fallback for Stage 1.5 sparse P4 Chief Editor audit."""
    key = (api_key if api_key is not None else _resolve_deepseek_api_key()).strip()
    if not key or not sparse_script.strip():
        return {}
    user_prompt = (
        f"=== MOVIE CONTEXT ===\n{context_block}\n\n"
        f"SUBTITLE DRAFT (non-moan dialogue shown):\n{sparse_script}\n\n"
        f"Output ONLY `no|fixed_zh` for the <={max_edits} highest-impact surgical fixes:"
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": _POLISH_CHIEF_EDITOR_SYSTEM_PRIMARY},
            {"role": "user", "content": user_prompt},
        ],
    }
    data = post_fn(payload, api_key=key, timeout=timeout)
    choices = data.get("choices") or []
    if not choices:
        return {}
    content = str((choices[0].get("message") or {}).get("content") or "")
    return parse_pipe_translations(content, valid_nos)


def _is_valid_summary(formatted: str) -> bool:
    txt = (formatted or "").strip()
    if not txt or _REFUSAL_TEXT_RE.search(txt):
        return False
    if ("【剧情总览】" not in txt) and ("【分场时间轴】" not in txt):
        return False

    # Deterministic template-repetition & format-collapse gate on timeline lines
    tl_lines = [ln.strip() for ln in txt.splitlines() if re.match(r"^\d{2}:\d{2}:\d{2}", ln.strip())]
    if len(tl_lines) >= 3:
        # 1. Raw unparsed pipe leaks (e.g. `】卧室沙发裸体|...`)
        if sum(1 for ln in tl_lines if "|" in ln) >= 2:
            return False
        # 2. Duplicate start timestamps collapsing timeline (e.g. `01:30:54` x4)
        ts_counts: dict[str, int] = {}
        phrase_counts: dict[str, int] = {}
        for ln in tl_lines:
            start_ts = ln[:8]
            ts_counts[start_ts] = ts_counts.get(start_ts, 0) + 1
            if ts_counts[start_ts] >= 3:
                return False
            body = re.sub(r"^\d{2}:\d{2}:\d{2}[^\]]+\]\s*", "", ln)
            seen_in_line: set[str] = set()
            for i in range(0, max(0, len(body) - 7)):
                sub = body[i : i + 8]
                if not re.search(r"[，。、\s]", sub):
                    seen_in_line.add(sub)
            for sub in seen_in_line:
                phrase_counts[sub] = phrase_counts.get(sub, 0) + 1
                if phrase_counts[sub] >= 4:
                    return False
    return True


def _parse_standalone_summary(raw_text: str, cues: Sequence[dict[str, Any]]) -> str:
    """Parse a standalone summary response (with or without `===SUMMARY===` marker) and reject refusals."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    # Strip any relay/model preamble (e.g. Grok NSFW banner) before ===SUMMARY=== or OVERVIEW|
    cleaned = re.sub(r"^.*?(?====\s*SUMMARY\s*===|OVERVIEW\s*[|：:])", "", txt, count=1, flags=re.S | re.I).strip()
    if cleaned:
        txt = cleaned
    if _REFUSAL_TEXT_RE.search(txt):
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
    """Format finalized translated cues (merged Gemini + DeepSeek) with 45s timestamp pause markers."""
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
        "STRICT TIMELINE ISOLATION: each segment MUST describe ONLY characters and events occurring inside that cue range — "
        "NEVER extrapolate a late-appearing character backwards into earlier scenes, and NEVER copy-paste identical phrases across segments.\n"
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
    """Generate a RAG-ready summary via DeepSeek Chat API from the COMPLETE translated dialogue."""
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


def _load_target_cues(
    target: TranslationTarget,
    *,
    drop_pure_moans: bool = False,
) -> tuple[list[dict[str, Any]], int]:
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
                if drop_pure_moans and is_strict_pure_moan_ja(a1) and (not a2 or is_strict_pure_moan_ja(a2)):
                    continue
                tx_src = f"{a1} 【別聴: {a2}】" if (no in diff_set and a2 and a2 != a1) else a1
                cues.append({"no": no, "ts": str(it["ts"]), "asr1": a1, "asr2": a2, "tx_src": tx_src})
            if drop_pure_moans and cues:
                for idx_new, c in enumerate(cues, 1):
                    c["no"] = idx_new
            return cues, len(diff_set)

    if target.ja_srt_path is not None and target.ja_srt_path.is_file():
        raw_entries = parse_srt_entries(target.ja_srt_path.read_text(encoding="utf-8", errors="replace"))
        compressed, _ = compress_ja_moan_walls(raw_entries)
        cues = []
        for no, ts, txt in compressed:
            a1 = _cap_inline_moan_loop(txt)
            if drop_pure_moans and is_strict_pure_moan_ja(a1):
                continue
            cues.append({"no": no, "ts": ts, "asr1": a1, "asr2": "", "tx_src": a1})
        if drop_pure_moans and cues:
            for idx_new, c in enumerate(cues, 1):
                c["no"] = idx_new
        return cues, 0

    return [], 0


def _strip_injected_summary_from_plot(plot: str) -> str:
    """Remove any previously injected `--- 字幕分场摘要 ---` block from NFO <plot> before feeding as anchor."""
    raw = (plot or "").strip()
    if not raw:
        return ""
    if NFO_SUMMARY_BEGIN_MARKER in raw:
        raw = re.sub(
            rf"\s*{re.escape(NFO_SUMMARY_BEGIN_MARKER)}.*?{re.escape(NFO_SUMMARY_END_MARKER)}\s*",
            "\n",
            raw,
            flags=re.S,
        ).strip()
    return raw


def _build_movie_context(
    target: TranslationTarget,
    *,
    minimal: bool = False,
    include_nfo_plot: bool = False,
) -> str:
    parts: list[str] = [f"Movie code: {target.video_stem}"]
    if target.nfo_path is not None and target.nfo_path.is_file():
        meta = extract_metadata_from_nfo(target.nfo_path)
        if meta.actresses:
            parts.append(f"Adult performers (consenting adult cast): {', '.join(meta.actresses)}")
        if include_nfo_plot and not minimal:
            if meta.movie_title:
                parts.append(f"Official title (background anchor): {meta.movie_title}")
            clean_plot = _strip_injected_summary_from_plot(meta.movie_plot or "")
            if clean_plot:
                parts.append(f"Official synopsis (background anchor; verify against dialogue): {clean_plot[:400]}")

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
    polish_edits: int = 0
    batches_done: int = 0
    batches_total: int = 0
    elapsed_sec: float = 0.0
    profile: str = DEFAULT_TRANSLATION_PROFILE
    model: str = DEFAULT_GEMINI_MODEL
    editor_model: str | None = DEFAULT_GEMINI_EDITOR_MODEL
    summary_model: str = DEFAULT_GEMINI_EDITOR_MODEL
    api_base: str = DEFAULT_GEMINI_API_BASE
    uncached_input_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_hit_pct: float = 0.0
    nominal_usd: float = 0.0
    nominal_cny: float = 0.0
    usage_by_model: dict[str, dict[str, int]] = field(default_factory=dict)
    summary_path: str | None = None
    stage_tiers: dict[str, Any] = field(default_factory=dict)
    stage_errors: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def call_gemini_generate_content(
    *,
    models_base: str,
    api_key: str,
    model: str,
    system_text: str,
    contents: list[dict[str, Any]],
    temperature: float = 0.3,
    max_output_tokens: int = 8192,
    thinking_budget: int = DEFAULT_GEMINI_THINKING_BUDGET,
    retries: int = 3,
    timeout: float = 180.0,
    post_fn: Callable[..., dict[str, Any]] = _default_gemini_post,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, dict[str, int]]:
    """Call native Gemini v1beta `:generateContent` with `BLOCK_NONE` safety settings & clean error taxonomy."""
    if not api_key:
        raise RuntimeError(
            f"Gemini API key not configured (set GEMINI_API_KEY / GEMINI_SITE_API_KEY or {DEFAULT_GEMINI_ENV_FILE})"
        )
    url = f"{normalize_gemini_models_base(models_base)}/{model}:generateContent"
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
    }
    if thinking_budget is not None and thinking_budget >= 0:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": contents,
        "generationConfig": gen_cfg,
        "safetySettings": GEMINI_SAFETY_NONE,
    }

    last_err = ""
    for attempt in range(retries + 1):
        try:
            body = post_fn(url, payload, api_key=api_key, timeout=timeout)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = str(exc)
            msg = f"HTTP {exc.code}: {err_body}"
            if exc.code == 402 or _HARD_QUOTA_ERROR_RE.search(err_body):
                raise GeminiQuotaExhaustedError(msg) from exc
            if _SAFETY_BLOCK_RE.search(err_body):
                raise GeminiSafetyBlockedError(msg) from exc
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(msg) from exc
            last_err = msg
            if attempt < retries:
                sleep_fn(min(20.0, 2.5 * (2 ** attempt)))
                continue
            raise RuntimeError(last_err) from exc
        except (GeminiQuotaExhaustedError, GeminiSafetyBlockedError):
            raise
        except Exception as exc:
            err_s = str(exc)
            if _HARD_QUOTA_ERROR_RE.search(err_s):
                raise GeminiQuotaExhaustedError(err_s) from exc
            if _SAFETY_BLOCK_RE.search(err_s):
                raise GeminiSafetyBlockedError(err_s) from exc
            last_err = err_s
            if attempt < retries:
                sleep_fn(min(15.0, 2.0 * (attempt + 1)))
                continue
            raise RuntimeError(last_err) from exc

        if isinstance(body, dict) and body.get("error"):
            err_obj = body["error"]
            err_s = json.dumps(err_obj, ensure_ascii=False)[:400] if isinstance(err_obj, dict) else str(err_obj)[:400]
            if _HARD_QUOTA_ERROR_RE.search(err_s):
                raise GeminiQuotaExhaustedError(err_s)
            if _SAFETY_BLOCK_RE.search(err_s):
                raise GeminiSafetyBlockedError(err_s)
            if _TRANSIENT_LIMIT_RE.search(err_s) and attempt < retries:
                last_err = err_s
                sleep_fn(min(20.0, 3.0 * (2 ** attempt)))
                continue
            raise RuntimeError(err_s)

        pf = body.get("promptFeedback") or {}
        block_reason = str(pf.get("blockReason") or "").strip().upper()
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            raise GeminiSafetyBlockedError(f"promptFeedback.blockReason={block_reason}")

        cands = body.get("candidates") or []
        if not cands:
            raise GeminiSafetyBlockedError(f"no candidates returned: {str(body)[:240]}")

        cand0 = cands[0]
        finish_reason = str(cand0.get("finishReason") or "").strip().upper()
        parts = (cand0.get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought"))
        if not text.strip() and finish_reason in _SAFETY_FINISH_REASONS:
            raise GeminiSafetyBlockedError(f"candidate finishReason={finish_reason}")

        u = body.get("usageMetadata") or {}
        prompt_tok = int(u.get("promptTokenCount") or 0)
        cached_tok = int(u.get("cachedContentTokenCount") or 0)
        usage = {
            "uncached_input_tokens": max(0, prompt_tok - cached_tok),
            "cache_read_tokens": cached_tok,
            "output_tokens": int(u.get("candidatesTokenCount") or 0),
            "thinking_tokens": int(u.get("thoughtsTokenCount") or 0),
        }
        return text, usage

    raise RuntimeError(last_err or "gemini generateContent failed")


def _default_grok_stream(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str,
    timeout: float = 240.0,
) -> tuple[str, dict[str, Any]]:
    """POST OpenAI-compatible streaming SSE `/v1/chat/completions` and return `(text, usage_obj)`."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.5.0",
            "Connection": "close",
        },
        method="POST",
    )
    content_parts: list[str] = []
    usage_obj: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                obj = json.loads(d)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                err_obj = obj["error"]
                err_s = json.dumps(err_obj, ensure_ascii=False)[:400] if isinstance(err_obj, dict) else str(err_obj)[:400]
                raise RuntimeError(err_s)
            if obj.get("usage"):
                usage_obj = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
    return "".join(content_parts).strip(), usage_obj


def call_grok_chat_completions(
    *,
    chat_url: str,
    api_key: str,
    model: str,
    system_text: str,
    contents: list[dict[str, Any]],
    temperature: float = 0.2,
    max_output_tokens: int = 8192,
    reasoning_effort: str = "low",
    retries: int = 3,
    timeout: float = 240.0,
    stream_fn: Callable[..., tuple[str, dict[str, Any]]] = _default_grok_stream,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, dict[str, int]]:
    """Call OpenAI-compatible streaming Grok endpoint with backoff retry & compliance-block taxonomy.

    - Quota exhaustion -> `GeminiQuotaExhaustedError`
    - Explicit compliance/safety message OR repeated HTTP 500 on the same prompt -> `GeminiSafetyBlockedError`
      (triggers 15-cue bisection -> official DeepSeek fallback ONLY for blocked chunks)
    - Transient network / timeout / 429 / 502-504 -> exponential backoff retry, then `RuntimeError`
      (caller saves per-movie checkpoint and marks error for clean resume without jumping to DeepSeek).
    """
    if not api_key:
        raise RuntimeError(
            f"Grok API key not configured (set GROK_API_KEY / GROK_SITE_API_KEY or {DEFAULT_GROK_ENV_FILE})"
        )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_text}]
    for turn in contents:
        role_raw = str(turn.get("role") or "user").strip().lower()
        role = "assistant" if role_raw in ("model", "assistant") else "user"
        parts = turn.get("parts") or []
        txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        if not txt and isinstance(turn.get("content"), str):
            txt = turn["content"]
        messages.append({"role": role, "content": txt})

    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": messages,
    }

    _ssl_eof_re = re.compile(
        r"unexpected_eof|eof\s+occurred|connection\s+reset|remote\s+disconnected|broken\s+pipe|ssl",
        re.IGNORECASE,
    )
    last_err = ""
    http_500_count = 0
    ssl_eof_retries = max(retries, 4)
    attempt = 0
    while True:
        try:
            text, u = stream_fn(chat_url, payload, api_key=api_key, timeout=timeout)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = str(exc)
            msg = f"HTTP {exc.code}: {err_body}"
            if exc.code == 402 or _HARD_QUOTA_ERROR_RE.search(err_body):
                raise GeminiQuotaExhaustedError(msg) from exc
            if _SAFETY_BLOCK_RE.search(err_body):
                raise GeminiSafetyBlockedError(msg) from exc
            if exc.code in (400, 401, 403, 404):
                raise RuntimeError(msg) from exc
            last_err = msg
            if exc.code == 500:
                http_500_count += 1
                # Wait & retry once or twice first in case of transient relay hiccup;
                # if HTTP 500 repeats consistently on this exact prompt, mnapi.com platform
                # compliance filter returns generic HTTP 500 -> escalate to bisection/fallback!
                if http_500_count >= 2 or attempt >= retries:
                    raise GeminiSafetyBlockedError(
                        f"repeated HTTP 500 (probable platform compliance block): {msg}"
                    ) from exc
            if attempt < retries:
                sleep_fn(min(45.0, 5.0 * (2 ** attempt)))
                attempt += 1
                continue
            raise RuntimeError(last_err) from exc
        except (GeminiQuotaExhaustedError, GeminiSafetyBlockedError):
            raise
        except Exception as exc:
            err_s = str(exc)
            if _HARD_QUOTA_ERROR_RE.search(err_s):
                raise GeminiQuotaExhaustedError(err_s) from exc
            if _SAFETY_BLOCK_RE.search(err_s):
                raise GeminiSafetyBlockedError(err_s) from exc
            last_err = err_s
            eff_max_retries = ssl_eof_retries if _ssl_eof_re.search(err_s) else retries
            if attempt < eff_max_retries:
                sleep_fn(min(45.0, 5.0 * (2 ** attempt)))
                attempt += 1
                continue
            raise RuntimeError(last_err) from exc

        # Empty stream glitch (e.g. out=1 or empty text): backoff retry on Grok
        if not text.strip():
            last_err = "empty stream content from Grok relay"
            if attempt < retries:
                sleep_fn(min(30.0, 5.0 * (attempt + 1)))
                attempt += 1
                continue
            raise RuntimeError(last_err)

        p_tok = int((u or {}).get("prompt_tokens") or 0)
        c_tok = int(((u or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        o_tok = int((u or {}).get("completion_tokens") or 0)
        # Note: on mnapi.com grok-4.5-nsfw, completion_tokens excludes reasoning_tokens and is not billed for them
        usage = {
            "uncached_input_tokens": max(0, p_tok - c_tok),
            "cache_read_tokens": c_tok,
            "output_tokens": o_tok,
            "thinking_tokens": 0,
        }
        return text, usage

    raise RuntimeError(last_err or "grok chat completions failed")


def translate_movie_with_gemini(
    target: TranslationTarget,
    *,
    profile: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    editor_model: str | None = None,
    summary_model: str | None = None,
    enable_polish: bool | None = None,
    thinking_budget: int = DEFAULT_GEMINI_THINKING_BUDGET,
    batch_size: int | None = None,
    backup_existing: bool = False,
    write_summary: bool = False,
    update_nfo: bool = False,
    deepseek_fallback: bool = True,
    drop_pure_moans: bool = True,
    ext_sub_ref: bool = True,
    gemini_post_fn: Callable[..., dict[str, Any]] = _default_gemini_post,
    grok_stream_fn: Callable[..., tuple[str, dict[str, Any]]] = _default_grok_stream,
    deepseek_post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
    sleep_fn: Callable[[float], None] = time.sleep,
    log_fn: Callable[[str], None] = print,
) -> MovieTranslationResult:
    """Translate a single movie end-to-end via direct Gemini v1beta API (decoupled Stage 1 + Stage 1.5 P4 + Stage 2)."""
    t0 = time.perf_counter()
    prof = resolve_translation_profile(
        profile,
        model=model,
        editor_model=editor_model,
        summary_model=summary_model,
        enable_polish=enable_polish,
        batch_size=batch_size,
    )
    prof_name = str(prof["profile"])
    draft_model = str(prof["model"])
    eff_editor_model: str | None = prof["editor_model"]
    eff_summary_model = str(prof["summary_model"])
    eff_polish = bool(prof["enable_polish"] and eff_editor_model)
    eff_batch_size = max(1, int(prof["batch_size"]))

    models_base, resolved_key = resolve_gemini_api_config(api_base=api_base, api_key=api_key)
    grok_chat_url, resolved_grok_key = resolve_grok_api_config(
        api_base=(api_base if is_grok_model(draft_model) else None),
        api_key=(api_key if is_grok_model(draft_model) else None),
    )
    use_grok_draft = is_grok_model(draft_model)
    effective_api_base = grok_chat_url if use_grok_draft else models_base

    cues, diff_cnt = _load_target_cues(target, drop_pure_moans=drop_pure_moans)
    ext_hints_attached = 0
    if ext_sub_ref and target.ext_sub_path is not None and cues:
        ext_hints_attached, ext_gate = attach_low_trust_ext_hints(cues, target.ext_sub_path)
        if ext_hints_attached > 0:
            log_fn(
                f"  [gemini/{target.video_stem}] 外挂低信任参考已启用：{target.ext_sub_path.name} "
                f"(Δt={ext_gate.get('best_dt', 0.0):+.1f}s, 重合={ext_gate.get('our_overlap_pct', 0.0):.1f}%, 注入 {ext_hints_attached} 条分歧句)"
            )
    if not cues:
        return MovieTranslationResult(
            video_stem=target.video_stem,
            source_kind=target.source_kind,
            status="error",
            output_zh_srt=str(target.output_zh_srt),
            profile=prof_name,
            model=draft_model,
            editor_model=eff_editor_model,
            summary_model=eff_summary_model,
            api_base=effective_api_base,
            error="no cues found in dual_asr.json or ja.pass1.srt",
        )

    ctx_block = _build_movie_context(target, minimal=False)
    minimal_ctx_block = _build_movie_context(target, minimal=True)
    batches = [cues[i : i + eff_batch_size] for i in range(0, len(cues), eff_batch_size)]
    if eff_batch_size >= 40 and len(batches) >= 2 and len(batches[-1]) <= 15:
        batches[-2] = list(batches[-2]) + list(batches[-1])
        batches.pop()
    # Keep MOVIE CONTEXT inside static systemInstruction for Gemini; use lean high-density rules for Grok
    ext_ref_block = _LOW_TRUST_EXT_REF_RULE if ext_hints_attached > 0 else ""
    if use_grok_draft:
        primary_system = f"{_load_lean_grok_rules()}{ext_ref_block}\n\n{GROK_OUTPUT_PROTOCOL}\n\n=== MOVIE CONTEXT ===\n{ctx_block}"
    else:
        primary_system = f"{_load_rich_jav_rules()}{ext_ref_block}\n\n{GEMINI_OUTPUT_PROTOCOL}\n\n=== MOVIE CONTEXT ===\n{ctx_block}"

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

    # Resumable per-movie checkpoint sidecar
    state_path = target.output_zh_srt.with_suffix(".gemini_state.json")
    zh_map: dict[int, str] = {}
    summary_text = ""
    summary_tier = "skipped"
    polish_tier = "skipped"
    polish_done = False
    polish_edits_count = 0
    history: list[dict[str, Any]] = []
    history_complete = True  # False once history is reset or slid (e.g. non-caching relay)
    cache_supported: bool | None = None
    p4_history: list[dict[str, Any]] = []
    p4_system_used = ""
    usage_totals: dict[str, int] = {
        "uncached_input_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
    }
    usage_by_model: dict[str, dict[str, int]] = {}
    start_batch_idx = 0
    deepseek_rescued = 0
    had_safety_reset = False
    repair_added = 0
    translate_tiers: dict[str, int] = {
        "gemini_primary": 0,
        "gemini_neutral": 0,
        "gemini_chunked": 0,
        "deepseek": 0,
        "failed": 0,
    }
    stage_errors: list[dict[str, Any]] = []

    if state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                st.get("model") == draft_model
                and st.get("total_cues") == len(cues)
                and st.get("batch_size") == eff_batch_size
            ):
                zh_map = {int(k): str(v) for k, v in (st.get("zh_map") or {}).items() if v}
                history = list(st.get("history") or [])
                history_complete = bool(st.get("history_complete", False))
                cache_supported = st.get("cache_supported")
                if isinstance(st.get("usage_totals"), dict):
                    for uk in usage_totals:
                        usage_totals[uk] = int(st["usage_totals"].get(uk) or 0)
                if isinstance(st.get("usage_by_model"), dict):
                    usage_by_model = {
                        str(mk): {k: int(v or 0) for k, v in mv.items()}
                        for mk, mv in st["usage_by_model"].items()
                        if isinstance(mv, dict)
                    }
                start_batch_idx = int(st.get("next_batch_idx") or 0)
                deepseek_rescued = int(st.get("deepseek_rescued") or 0)
                had_safety_reset = bool(st.get("had_safety_reset") or False)
                repair_added = int(st.get("repair_added") or 0)
                polish_done = bool(st.get("polish_done") or False)
                polish_edits_count = int(st.get("polish_edits") or 0)
                polish_tier = str(st.get("polish_tier") or "skipped")
                if isinstance(st.get("translate_tiers"), dict):
                    for tk in translate_tiers:
                        translate_tiers[tk] = int(st["translate_tiers"].get(tk) or 0)
                if isinstance(st.get("stage_errors"), list):
                    stage_errors = list(st["stage_errors"])
                if start_batch_idx > 0:
                    if start_batch_idx >= len(batches):
                        log_fn(f"[gemini/{target.video_stem}] 断点续跑：Stage 1 译文已完成，直接进入后续阶段")
                    else:
                        log_fn(f"[gemini/{target.video_stem}] 断点续翻：从第 {start_batch_idx + 1}/{len(batches)} 批继续")
        except Exception:
            pass

    def _save_state(next_idx: int) -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "video_stem": target.video_stem,
                    "profile": prof_name,
                    "model": draft_model,
                    "editor_model": eff_editor_model,
                    "summary_model": eff_summary_model,
                    "batch_size": eff_batch_size,
                    "total_cues": len(cues),
                    "next_batch_idx": next_idx,
                    "history": history[-12:],
                    "history_complete": history_complete and len(history) <= 12,
                    "cache_supported": cache_supported,
                    "usage_totals": usage_totals,
                    "usage_by_model": usage_by_model,
                    "deepseek_rescued": deepseek_rescued,
                    "had_safety_reset": had_safety_reset,
                    "repair_added": repair_added,
                    "polish_done": polish_done,
                    "polish_edits": polish_edits_count,
                    "polish_tier": polish_tier,
                    "translate_tiers": translate_tiers,
                    "stage_errors": stage_errors,
                    "zh_map": {str(k): v for k, v in zh_map.items()},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, state_path)

    def _add_usage(mdl: str, u: dict[str, int]) -> None:
        bucket = usage_by_model.setdefault(
            mdl,
            {
                "requests": 0,
                "uncached_input_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
            },
        )
        bucket["requests"] += 1
        for k in usage_totals:
            val = int(u.get(k) or 0)
            usage_totals[k] += val
            bucket[k] += val

    def _call_gemini_turn(
        prompt: str,
        *,
        system_text: str,
        stateless: bool = False,
        model_override: str | None = None,
        custom_history: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        max_output_tokens: int = 8192,
        retries: int = 3,
    ) -> str:
        nonlocal history, history_complete, cache_supported
        chosen_model = model_override or draft_model
        user_msg = {"role": "user", "parts": [{"text": prompt}]}
        if custom_history is not None:
            req_contents = list(custom_history) + [user_msg]
        else:
            req_contents = [user_msg] if stateless else (list(history) + [user_msg])
        if is_grok_model(chosen_model):
            text, usage = call_grok_chat_completions(
                chat_url=grok_chat_url,
                api_key=resolved_grok_key,
                model=chosen_model,
                system_text=system_text,
                contents=req_contents,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                retries=retries,
                stream_fn=grok_stream_fn,
                sleep_fn=sleep_fn,
            )
            _add_usage(chosen_model, usage)
            return text

        text, usage = call_gemini_generate_content(
            models_base=models_base,
            api_key=resolved_key,
            model=chosen_model,
            system_text=system_text,
            contents=req_contents,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            retries=retries,
            post_fn=gemini_post_fn,
            sleep_fn=sleep_fn,
        )
        _add_usage(chosen_model, usage)
        if custom_history is None and not stateless:
            if len(history) >= 2 and cache_supported is None:
                cache_supported = usage.get("cache_read_tokens", 0) > 0
            history.append(user_msg)
            history.append({"role": "model", "parts": [{"text": text}]})
            # Adaptive sliding window: if the endpoint does NOT pass through Gemini prefix caching,
            # cap multi-turn history to last 2 turns (4 messages) to avoid quadratic uncached billing!
            if cache_supported is False and len(history) > 4:
                history = history[-4:]
                history_complete = False
            elif len(history) > 48:
                history = history[-24:]
                history_complete = False
        return text

    # =====================================================================
    # Stage 1: Cue-by-Cue Translation (decoupled from Stage 2!)
    # Per-batch 5-tier ladder: gemini_primary -> gemini_neutral -> gemini_chunked -> deepseek -> [STAGE-ERROR]
    # =====================================================================
    for b_idx in range(start_batch_idx, len(batches)):
        b = batches[b_idx]
        valid_nos = {x["no"] for x in b}
        prev_tail_n = 8 if use_grok_draft else 5
        prev_ctx = batches[b_idx - 1][-prev_tail_n:] if b_idx > 0 else []
        next_ctx = batches[b_idx + 1][:3] if b_idx + 1 < len(batches) else []
        prev_lines = [
            (
                f"{x['no']}|{zh_map[x['no']].replace(chr(10), ' // ')}"
                if use_grok_draft and zh_map.get(x["no"])
                else (
                    f"{x['no']}|{x['asr1']} => {zh_map[x['no']].replace(chr(10), ' // ')}"
                    if zh_map.get(x["no"])
                    else f"{x['no']}|{x['asr1']}"
                )
            )
            for x in prev_ctx
        ]
        prev_block = (
            "PRECEDING TRANSLATED LINES (continuity only, do NOT repeat):\n"
            + "\n".join(prev_lines)
            + "\n\n"
            if prev_lines
            else ""
        )
        next_block = (
            "FOLLOWING CONTEXT (for continuity only, do NOT translate):\n"
            + "\n".join(f"{x['no']}|{x['asr1']}" for x in next_ctx)
            + "\n\n"
            if (next_ctx and not use_grok_draft)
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
            if use_grok_draft:
                return (
                    f"{prev_block}"
                    f"Translate batch {b_idx + 1}/{len(batches)} ({len(b)} lines, #{b[0]['no']}..#{b[-1]['no']}). "
                    f"Split 2-speaker cues with ` // ` (`no|- A // - B`). Output ONLY `no|zh` lines:\n"
                    f"{body}"
                )
            if b_idx == 0 or not history or force_full:
                return (
                    f"{prev_block}{next_block}"
                    f"BATCH {b_idx + 1}/{len(batches)} — OUTPUT ONLY `no|zh` FOR ALL {len(b)} LINES ({b[0]['no']}..{b[-1]['no']}):\n"
                    f"{body}"
                )
            return (
                "Continue localizing with the same colloquial register fidelity, ASR phonetic recovery, locked character names/roles, and two-line `- A\\n- B` speaker-turn format. "
                "Output ONLY `no|zh` entries.\n"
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

        # Stage 1 Tier 1 (primary) -> Tier 2 (neutral / Grok backoff retry)
        max_fmt_attempts = 2 if use_grok_draft else 3
        for fmt_attempt in range(max_fmt_attempts):
            use_neutral = (not use_grok_draft) and (fmt_attempt > 0)
            tier_label = "gemini_neutral" if use_neutral else "gemini_primary"
            if tier_label not in tiers_tried:
                tiers_tried.append(tier_label)
            prompt = _build_batch_prompt(force_full=use_neutral, neutral=use_neutral)
            try:
                resp_text = _call_gemini_turn(
                    prompt,
                    system_text=(_NEUTRAL_FALLBACK_SYSTEM_PROMPT if use_neutral else primary_system),
                    stateless=(use_neutral or use_grok_draft),
                    temperature=(0.2 if (use_neutral or use_grok_draft) else 0.3),
                    retries=(2 if use_grok_draft else 3),
                )
            except GeminiQuotaExhaustedError:
                _save_state(b_idx)
                raise
            except GeminiSafetyBlockedError as sb_exc:
                batch_escalated = True
                had_safety_reset = True
                history = []
                history_complete = False
                last_batch_err = str(sb_exc)[:200]
                log_fn(
                    f"  [gemini/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [{tier_label}] 触发内容/合规拦截 "
                    f"(尝试 {fmt_attempt + 1}/{max_fmt_attempts}): {str(sb_exc)[:120]}"
                )
                if use_grok_draft:
                    # Grok platform compliance block -> immediately break to 15-cue bisection!
                    break
                continue
            except Exception as net_exc:
                # Transient relay / network outage after backoff retries: save per-movie checkpoint & abort cleanly
                # (do NOT silently fall back to DeepSeek for non-compliance relay outages!)
                _save_state(b_idx)
                raise RuntimeError(
                    f"Stage 1 Batch {b_idx + 1}/{len(batches)} transient error (checkpoint saved for resume): {net_exc}"
                ) from net_exc
            cand = parse_pipe_translations(resp_text, valid_nos)
            if use_grok_draft and 0 < len(cand) < len(b):
                # Partial truncation on Grok: merge what we got, then surgically retry ONLY missing lines!
                parsed.update(cand)
                rem = [x for x in b if x["no"] not in parsed]
                if rem and len(rem) <= max(45, len(b) // 2):
                    rem_nos = {x["no"] for x in rem}
                    rem_body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in rem)
                    try:
                        resp_rem = _call_gemini_turn(
                            f"Output ONLY `no|zh` for these {len(rem)} missing lines (split 2-speaker cues with ` // `):\n{rem_body}",
                            system_text=primary_system,
                            stateless=True,
                            temperature=0.2,
                            retries=2,
                        )
                        parsed.update(parse_pipe_translations(resp_rem, rem_nos))
                    except GeminiQuotaExhaustedError:
                        _save_state(b_idx)
                        raise
                    except Exception:
                        pass
                if len(parsed) >= min_expected:
                    translate_tiers[tier_label] += len(parsed)
                    break
            if len(cand) >= min_expected:
                parsed = cand
                translate_tiers[tier_label] += len(cand)
                break
            if use_grok_draft and not _REFUSAL_TEXT_RE.search(resp_text or ""):
                # Non-refusal empty/malformed stream from Grok relay: wait & retry before escalating
                last_batch_err = f"anomaly ({len(cand)}/{len(b)}): {resp_text.replace(chr(10), ' ').strip()[:140]}"
                if fmt_attempt + 1 < max_fmt_attempts:
                    log_fn(
                        f"  [gemini/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [grok] 异常/截断输出 "
                        f"({len(cand)}/{len(b)} 句，退避等待后重试 {fmt_attempt + 1}/{max_fmt_attempts})"
                    )
                    sleep_fn(5.0 * (fmt_attempt + 1))
                    continue
                _save_state(b_idx)
                raise RuntimeError(f"Stage 1 Batch {b_idx + 1}/{len(batches)} Grok stream anomaly after retries: {last_batch_err}")
            batch_escalated = True
            had_safety_reset = True
            history = []
            history_complete = False
            preview = resp_text.replace("\n", " ").strip()[:140]
            last_batch_err = f"anomaly ({len(cand)}/{len(b)}): {preview}"
            log_fn(
                f"  [gemini/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [{tier_label}] 异常输出 "
                f"({len(cand)}/{len(b)} 句，尝试 {fmt_attempt + 1}/{max_fmt_attempts}，重置会话切中性重试): {preview}"
            )

        # Stage 1 Tier 3 (gemini_chunked): 15-cue stateless neutral bisection
        if len(parsed) < min_expected and len(b) > 15:
            batch_escalated = True
            had_safety_reset = True
            history = []
            history_complete = False
            tiers_tried.append("gemini_chunked")
            sub_parsed: dict[int, str] = dict(parsed)
            sub_size = 15
            log_fn(
                f"  [gemini/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [gemini_chunked] 启用 {sub_size} 句细粒度中性切块…"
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
                    resp_sub = _call_gemini_turn(
                        sub_prompt,
                        system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                        stateless=True,
                        temperature=0.2,
                        retries=1,
                    )
                    chunk_got = parse_pipe_translations(resp_sub, sub_nos)
                    sub_parsed.update(chunk_got)
                    translate_tiers["gemini_chunked"] += len(chunk_got)
                except GeminiQuotaExhaustedError:
                    _save_state(b_idx)
                    raise
                except Exception as sub_exc:
                    last_batch_err = str(sub_exc)[:200]
                    continue
            if len(sub_parsed) > len(parsed):
                parsed = sub_parsed

        zh_map.update(parsed)

        # Stage 1 Tier 4 (deepseek): immediately rescue any remaining missing lines in an escalated batch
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
                                    f"  [gemini/{target.video_stem}] Stage 1 Batch {b_idx + 1}/{len(batches)} [deepseek] 兜底补全："
                                    f"{len(ds_batch)}/{len(batch_missing)} 句（已并入后续上下文）"
                                )
                        except Exception as exc:
                            ds_err = str(exc)[:200]
                    else:
                        ds_err = "DEEPSEEK_API_KEY not configured"
                else:
                    ds_err = "deepseek_fallback disabled"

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
            f"  [gemini/{target.video_stem}] Batch {b_idx + 1}/{len(batches)} OK "
            f"({len(parsed)}/{len(b)} 句, {dt_b:.1f}s)"
        )

    # Stage 1 Repair sub-stage (uniform 5-tier ladder)
    missing = [c for c in cues if not zh_map.get(c["no"])]
    if missing:
        repair_tiers_tried: list[str] = []
        repair_err = ""

        if len(missing) <= max(20, int(0.35 * len(cues))):
            repair_tiers_tried.append("gemini_primary")
            missing_nos = {c["no"] for c in missing}
            body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in missing)
            try:
                resp_m = _call_gemini_turn(
                    f"Output ONLY `no|zh` for these {len(missing)} missing lines (same rules, no prose):\n{body}",
                    system_text=primary_system,
                    stateless=(not history),
                    temperature=0.2,
                )
                parsed_m = parse_pipe_translations(resp_m, missing_nos)
                if parsed_m:
                    zh_map.update(parsed_m)
                    repair_added += len(parsed_m)
                    translate_tiers["gemini_primary"] += len(parsed_m)
                log_fn(f"  [gemini/{target.video_stem}] Stage 1 补漏 [gemini_primary]：{len(parsed_m)}/{len(missing)} 句")
            except GeminiQuotaExhaustedError:
                _save_state(len(batches))
                raise
            except Exception as exc:
                repair_err = str(exc)[:200]
                log_fn(f"  [gemini/{target.video_stem}] Stage 1 补漏 [gemini_primary] 失败：{exc}")

        still_missing = [c for c in cues if not zh_map.get(c["no"])]
        if still_missing and len(still_missing) <= 60:
            repair_tiers_tried.append("gemini_neutral")
            snos = {c["no"] for c in still_missing}
            sbody = "\n".join(f"{x['no']}|{x['tx_src']}" for x in still_missing)
            try:
                resp_rn = _call_gemini_turn(
                    f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                    f"Translate all {len(still_missing)} Japanese film subtitle lines into natural Simplified Chinese. "
                    f"Output ONLY `no|zh` entries:\n{sbody}",
                    system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                    stateless=True,
                    temperature=0.2,
                    retries=1,
                )
                parsed_rn = parse_pipe_translations(resp_rn, snos)
                if parsed_rn:
                    zh_map.update(parsed_rn)
                    repair_added += len(parsed_rn)
                    translate_tiers["gemini_neutral"] += len(parsed_rn)
                    log_fn(
                        f"  [gemini/{target.video_stem}] Stage 1 补漏 [gemini_neutral]：{len(parsed_rn)}/{len(still_missing)} 句"
                    )
            except GeminiQuotaExhaustedError:
                _save_state(len(batches))
                raise
            except Exception as exc:
                repair_err = str(exc)[:200]

        still_missing = [c for c in cues if not zh_map.get(c["no"])]
        if still_missing and len(still_missing) > 15:
            repair_tiers_tried.append("gemini_chunked")
            for r_off in range(0, len(still_missing), 15):
                r_sub = still_missing[r_off : r_off + 15]
                r_nos = {x["no"] for x in r_sub}
                r_body = "\n".join(f"{x['no']}|{x['tx_src']}" for x in r_sub)
                try:
                    resp_rc = _call_gemini_turn(
                        f"=== LOCALIZATION METADATA ===\n{minimal_ctx_block}\n\n"
                        f"Translate all {len(r_sub)} Japanese film subtitle lines into natural Simplified Chinese. "
                        f"Output ONLY `no|zh` entries:\n{r_body}",
                        system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                        stateless=True,
                        temperature=0.2,
                        retries=1,
                    )
                    got_rc = parse_pipe_translations(resp_rc, r_nos)
                    if got_rc:
                        zh_map.update(got_rc)
                        repair_added += len(got_rc)
                        translate_tiers["gemini_chunked"] += len(got_rc)
                except GeminiQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception as exc:
                    repair_err = str(exc)[:200]
                    continue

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
                            f"  [gemini/{target.video_stem}] Stage 1 补漏 [deepseek]：{len(ds_parsed)}/{len(still_missing)} 句"
                        )
                except Exception as exc:
                    repair_err = str(exc)[:200]
                    log_fn(f"  [gemini/{target.video_stem}] Stage 1 补漏 [deepseek] 失败：{exc}")
            else:
                repair_err = "DEEPSEEK_API_KEY not configured"

        unresolved = [c["no"] for c in cues if not zh_map.get(c["no"])]
        if unresolved:
            _record_stage_error(
                stage_errors,
                log_fn,
                video_stem=target.video_stem,
                stage="translate_repair",
                unit="unresolved_cues",
                tiers_tried=repair_tiers_tried or ["gemini_primary"],
                missing_nos=unresolved,
                error=repair_err or "cues remained untranslated after all fallback tiers",
            )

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
            tiers_tried=["gemini_primary", "gemini_neutral", "gemini_chunked", "deepseek"],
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
            profile=prof_name,
            model=draft_model,
            editor_model=eff_editor_model,
            summary_model=eff_summary_model,
            api_base=effective_api_base,
            usage_by_model=usage_by_model,
            stage_tiers={"translate": translate_tiers, "polish": "skipped", "summary": "skipped"},
            stage_errors=stage_errors,
            error=err_msg,
        )

    # =====================================================================
    # Stage 1.5: Global Sparse P4 Surgical Chief Editor (hybrid profile)
    # Runs its own 5-tier ladder: gemini_primary -> gemini_neutral -> gemini_chunked -> deepseek -> [STAGE-ERROR]
    # Preserves p4_history so Stage 2 summary rides ~70%+ prefix cache at 5% price!
    # =====================================================================
    if eff_polish and eff_editor_model and not polish_done:
        tp = time.perf_counter()
        cur_entries = [(int(c["no"]), str(c["ts"]), zh_map.get(int(c["no"])) or str(c["asr1"])) for c in cues]
        ja_by_no = {int(c["no"]): str(c["asr1"]) for c in cues}
        asr2_by_no = {int(c["no"]): str(c.get("asr2") or "") for c in cues}
        diff_nos_set = {int(c["no"]) for c in cues if "【別聴:" in str(c.get("tx_src") or "")}
        valid_all_nos = {int(c["no"]) for c in cues}
        max_edits = min(80, max(35, len(cues) // 12))
        sparse_raw = _build_sparse_polish_script(
            cur_entries, ja_by_no=ja_by_no, asr2_by_no=asr2_by_no, diff_nos=diff_nos_set, speaker_tags={}
        )
        # Strip H:hiragana readings (saves 22-26% input tokens on gemini-4-neon / grok-4.5-nsfw without quality loss)
        sparse_full = re.sub(r" \| H:[^|\n=]+", "", sparse_raw)

        def _apply_polish_edits(parsed_eds: dict[int, str]) -> int:
            applied_n = 0
            for no, nz in parsed_eds.items():
                old = zh_map.get(no) or ja_by_no.get(no, "")
                if not nz or nz == old:
                    continue
                if _has_adjacent_bleed(old, nz, zh_map.get(no - 1, ""), zh_map.get(no + 1, "")):
                    continue
                zh_map[no] = nz
                applied_n += 1
            return applied_n

        def _run_polish_on_slice(
            slice_entries: list[tuple[int, str, str]],
            *,
            slice_max_edits: int,
            sys_prompt: str,
            keep_history: bool,
        ) -> tuple[bool, int, str]:
            sp_raw = _build_sparse_polish_script(
                slice_entries, ja_by_no=ja_by_no, asr2_by_no=asr2_by_no, diff_nos=diff_nos_set, speaker_tags={}
            )
            sp = re.sub(r" \| H:[^|\n=]+", "", sp_raw)
            if not sp.strip():
                return True, 0, ""
            slice_nos = {n for n, _, _ in slice_entries}
            u_prompt = (
                f"=== MOVIE CONTEXT ===\n{ctx_block}\n\n"
                f"SUBTITLE DRAFT ({len(slice_entries)} cues, non-moan dialogue shown):\n{sp}\n\n"
                f"Output ONLY `no|fixed_zh` for the <={slice_max_edits} highest-impact surgical fixes "
                "(prioritize: Dual-ASR factual errors, missing 2-speaker `- A // - B` splits, awkward translationese, "
                "and overly euphemistic explicit wording):"
            )
            try:
                resp_p = _call_gemini_turn(
                    u_prompt,
                    system_text=sys_prompt,
                    stateless=True,
                    model_override=eff_editor_model,
                    temperature=0.2,
                    max_output_tokens=4096,
                    retries=2,
                )
            except GeminiQuotaExhaustedError:
                _save_state(len(batches))
                raise
            except Exception as exc:
                return False, 0, str(exc)[:180]
            if _REFUSAL_TEXT_RE.search(resp_p or ""):
                return False, 0, f"refused: {resp_p.replace(chr(10), ' ')[:140]}"
            eds = parse_pipe_translations(resp_p, slice_nos)
            n_app = _apply_polish_edits(eds)
            if keep_history:
                nonlocal p4_history, p4_system_used
                p4_history = [
                    {"role": "user", "parts": [{"text": u_prompt}]},
                    {"role": "model", "parts": [{"text": resp_p}]},
                ]
                p4_system_used = sys_prompt
            return True, n_app, ""

        polish_tiers_tried: list[str] = []
        last_polish_err = ""
        polish_ok = False
        need_split_for_length = len(sparse_full) > 55000 and len(cur_entries) >= 80

        if not sparse_full.strip():
            polish_ok = True
            polish_tier = "skipped"
        elif not need_split_for_length:
            # Polish Tier 1: gemini_primary (single full-movie turn -> warms p4_history for Stage 2!)
            polish_tiers_tried.append("gemini_primary")
            ok1, n1, err1 = _run_polish_on_slice(
                cur_entries,
                slice_max_edits=max_edits,
                sys_prompt=_POLISH_CHIEF_EDITOR_SYSTEM_PRIMARY,
                keep_history=True,
            )
            if ok1:
                polish_ok = True
                polish_edits_count = n1
                polish_tier = "gemini_primary"
                log_fn(
                    f"  [gemini/{target.video_stem}] Stage 1.5 精修 [gemini_primary/{eff_editor_model}] OK "
                    f"({n1} 处修改, {time.perf_counter() - tp:.1f}s)"
                )
            else:
                last_polish_err = f"gemini_primary: {err1}"
                log_fn(f"  [gemini/{target.video_stem}] Stage 1.5 精修 [gemini_primary] 失败，切中性重试: {err1[:120]}")

            # Polish Tier 2: gemini_neutral
            if not polish_ok:
                polish_tiers_tried.append("gemini_neutral")
                ok2, n2, err2 = _run_polish_on_slice(
                    cur_entries,
                    slice_max_edits=max_edits,
                    sys_prompt=_POLISH_CHIEF_EDITOR_SYSTEM_NEUTRAL,
                    keep_history=True,
                )
                if ok2:
                    polish_ok = True
                    polish_edits_count = n2
                    polish_tier = "gemini_neutral"
                    log_fn(
                        f"  [gemini/{target.video_stem}] Stage 1.5 精修 [gemini_neutral/{eff_editor_model}] OK "
                        f"({n2} 处修改, {time.perf_counter() - tp:.1f}s)"
                    )
                else:
                    last_polish_err = f"gemini_neutral: {err2}"

        # Polish Tier 3: gemini_chunked (2 chronological halves, also used for very long >30k scripts)
        if not polish_ok and len(cur_entries) >= 4:
            polish_tiers_tried.append("gemini_chunked")
            mid = len(cur_entries) // 2
            halves = [cur_entries[:mid], cur_entries[mid:]]
            sys_h = _POLISH_CHIEF_EDITOR_SYSTEM_PRIMARY if need_split_for_length else _POLISH_CHIEF_EDITOR_SYSTEM_NEUTRAL
            ok_h1, n_h1, err_h1 = _run_polish_on_slice(
                halves[0], slice_max_edits=max(15, max_edits // 2), sys_prompt=sys_h, keep_history=False
            )
            ok_h2, n_h2, err_h2 = (
                _run_polish_on_slice(
                    halves[1], slice_max_edits=max(15, max_edits // 2), sys_prompt=sys_h, keep_history=False
                )
                if ok_h1
                else (False, 0, err_h1)
            )
            if ok_h1 and ok_h2:
                polish_ok = True
                polish_edits_count = n_h1 + n_h2
                polish_tier = "gemini_chunked"
                log_fn(
                    f"  [gemini/{target.video_stem}] Stage 1.5 精修 [gemini_chunked/{eff_editor_model}] OK "
                    f"({polish_edits_count} 处修改, {time.perf_counter() - tp:.1f}s)"
                )
            else:
                last_polish_err = f"gemini_chunked: {err_h2 or err_h1}"

        # Polish Tier 4: DeepSeek fallback
        if not polish_ok and deepseek_fallback:
            polish_tiers_tried.append("deepseek")
            ds_key = _resolve_deepseek_api_key()
            if ds_key:
                try:
                    ds_eds = polish_draft_with_deepseek(
                        sparse_full[:30000],
                        context_block=ctx_block,
                        valid_nos=valid_all_nos,
                        max_edits=max_edits,
                        api_key=ds_key,
                        post_fn=deepseek_post_fn,
                    )
                    polish_edits_count = _apply_polish_edits(ds_eds)
                    polish_ok = True
                    polish_tier = "deepseek"
                    log_fn(
                        f"  [gemini/{target.video_stem}] Stage 1.5 精修 [deepseek] 兜底 OK ({polish_edits_count} 处修改)"
                    )
                except Exception as exc:
                    last_polish_err = f"deepseek: {str(exc)[:180]}"
            else:
                last_polish_err = "DEEPSEEK_API_KEY not configured"

        # Polish Tier 5: explicit [STAGE-ERROR] (Stage 1 SRT is still intact!)
        if not polish_ok:
            polish_tier = "error"
            _record_stage_error(
                stage_errors,
                log_fn,
                video_stem=target.video_stem,
                stage="polish",
                unit="full",
                tiers_tried=polish_tiers_tried,
                error=last_polish_err or "all polish tiers failed or refused",
            )

        polish_done = True
        _save_state(len(batches))

    # =====================================================================
    # Stage 2: Summary generation (strictly decoupled from Stage 1!)
    # Reuses Stage 1.5 warm p4_history (~70%+ cache hit at 5% price!) when available.
    # Runs its own 5-tier ladder: gemini_primary -> gemini_neutral -> gemini_chunked -> deepseek -> [STAGE-ERROR]
    # =====================================================================
    if write_summary:
        skeleton = _build_timeline_skeleton(cues, zh_map)
        skeleton_block = (
            f"FULL-MOVIE STRUCTURAL ANCHORS (exact cue/timestamp pauses for grounding):\n{skeleton}\n\n"
            if skeleton
            else ""
        )
        full_transcript = _format_translated_transcript(cues, zh_map)
        summary_ctx_block = (
            _build_movie_context(target, minimal=False, include_nfo_plot=True)
            if is_grok_model(eff_summary_model)
            else ctx_block
        )
        ds_summary_ctx_block = _build_movie_context(target, minimal=False, include_nfo_plot=True)
        summary_tiers_tried: list[str] = []
        last_summary_err = ""

        # Stage 2 Tier 1: gemini_primary
        summary_tiers_tried.append("gemini_primary")
        can_reuse_p4 = bool(p4_history and eff_summary_model == eff_editor_model)
        can_reuse_s1 = bool(
            not can_reuse_p4
            and eff_summary_model == draft_model
            and history
            and history_complete
            and not had_safety_reset
            and deepseek_rescued == 0
            and repair_added == 0
            and polish_edits_count == 0
        )
        if can_reuse_p4:
            s1_prompt = (
                f"{skeleton_block}"
                "Assuming your surgical fixes above are applied to the subtitle draft, now output ONLY the `===SUMMARY===` block "
                "(no `no|zh` lines) strictly grounded in the ACTUAL translated dialogue "
                "(use MOVIE CONTEXT only for official performer names/movie code; never invent acts absent from dialogue; "
                "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations):\n"
                "===SUMMARY===\n"
                f"{_build_summary_schema_lines(cues, neutral=False)}"
            )
            s1_sys = p4_system_used or _POLISH_CHIEF_EDITOR_SYSTEM_PRIMARY
            s1_hist = p4_history
            s1_stateless = False
            cached_tag = "p4_cache"
        elif can_reuse_s1:
            s1_prompt = (
                f"{skeleton_block}"
                "All subtitle lines for this movie are now translated above. "
                "Output ONLY the `===SUMMARY===` block (no `no|zh` lines) strictly grounded in the ACTUAL translated dialogue "
                "(use MOVIE CONTEXT only for official performer names/movie code; never invent acts absent from dialogue; "
                "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations):\n"
                "===SUMMARY===\n"
                f"{_build_summary_schema_lines(cues, neutral=False)}"
            )
            s1_sys = primary_system
            s1_hist = None
            s1_stateless = False
            cached_tag = "s1_cache"
        else:
            s1_prompt = (
                f"=== MOVIE CONTEXT ===\n{summary_ctx_block}\n\n"
                f"{skeleton_block}"
                "Write a compact RAG-ready Simplified Chinese summary strictly grounded in the COMPLETE translated dialogue below "
                "(use MOVIE CONTEXT for official performer names/movie code and overall premise anchor; never invent acts absent from dialogue; "
                "keep actress/actor names strictly consistent with MOVIE CONTEXT rather than ad-hoc Chinese transliterations). "
                "Output ONLY the `===SUMMARY===` block:\n"
                "===SUMMARY===\n"
                f"{_build_summary_schema_lines(cues, neutral=False)}\n\n"
                "=== COMPLETE TRANSLATED DIALOGUE ===\n"
                f"{full_transcript}"
            )
            s1_sys = primary_system
            s1_hist = None
            s1_stateless = True
            cached_tag = "fresh"
        try:
            resp_s1 = _call_gemini_turn(
                s1_prompt,
                system_text=s1_sys,
                stateless=s1_stateless,
                model_override=eff_summary_model,
                custom_history=s1_hist,
                temperature=0.2,
                max_output_tokens=4096,
                retries=2,
            )
            cand_s1 = _parse_standalone_summary(resp_s1, cues)
            if cand_s1:
                summary_text = cand_s1
                summary_tier = "gemini_primary"
                log_fn(
                    f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_primary/{eff_summary_model}] OK "
                    f"({len(summary_text)} 字, mode={cached_tag})"
                )
            else:
                preview = resp_s1.replace("\n", " ").strip()[:140]
                last_summary_err = f"gemini_primary invalid/refused: {preview}"
                log_fn(
                    f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_primary] 异常/拒答，切中性重试: {preview}"
                )
        except GeminiQuotaExhaustedError:
            _save_state(len(batches))
            raise
        except Exception as exc:
            last_summary_err = f"gemini_primary: {str(exc)[:180]}"
            log_fn(
                f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_primary] 失败，切中性重试: {str(exc)[:120]}"
            )

        # Stage 2 Tier 2: gemini_neutral (up to 2 stateless attempts with sanitized schema)
        if not summary_text:
            summary_tiers_tried.append("gemini_neutral")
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
                    resp_s2 = _call_gemini_turn(
                        s2_prompt,
                        system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                        stateless=True,
                        model_override=eff_summary_model,
                        temperature=0.2,
                        max_output_tokens=4096,
                        retries=1,
                    )
                    cand_s2 = _parse_standalone_summary(resp_s2, cues)
                    if cand_s2:
                        summary_text = cand_s2
                        summary_tier = "gemini_neutral"
                        log_fn(
                            f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_neutral/{eff_summary_model}] OK ({len(summary_text)} 字)"
                        )
                        break
                    preview = resp_s2.replace("\n", " ").strip()[:140]
                    last_summary_err = f"gemini_neutral({n_try + 1}/2) invalid/refused: {preview}"
                except GeminiQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception as exc:
                    last_summary_err = f"gemini_neutral({n_try + 1}/2): {str(exc)[:180]}"

        # Stage 2 Tier 3: gemini_chunked (chronological chunk map-reduce)
        if not summary_text and len(cues) >= 4:
            summary_tiers_tried.append("gemini_chunked")
            log_fn(f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_chunked/{eff_summary_model}] 启用分段切粒摘要…")
            if len(cues) <= 120:
                s_chunk_size = max(2, len(cues) // 2)
            else:
                s_chunk_size = max(120, min(300, len(cues) // 4))

            def _summarize_chunk_gemini(chunk_cues: Sequence[dict[str, Any]], depth: int = 0) -> list[str] | None:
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
                    txt_c = _call_gemini_turn(
                        c_prompt,
                        system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                        stateless=True,
                        model_override=eff_summary_model,
                        temperature=0.2,
                        max_output_tokens=1024,
                        retries=1,
                    ).strip()
                    if txt_c and not _REFUSAL_TEXT_RE.search(txt_c):
                        one_line = " ".join(ln.strip() for ln in txt_c.splitlines() if ln.strip())
                        return [f"#{s_no}-#{e_no} ({ts_s}–{ts_e}): {one_line}"]
                except GeminiQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception:
                    pass
                if depth == 0 and len(chunk_cues) >= 40:
                    mid = len(chunk_cues) // 2
                    left = _summarize_chunk_gemini(chunk_cues[:mid], depth=1)
                    right = _summarize_chunk_gemini(chunk_cues[mid:], depth=1)
                    if left is not None and right is not None:
                        return left + right
                return None

            chunk_notes: list[str] = []
            all_chunks_ok = True
            for c_off in range(0, len(cues), s_chunk_size):
                part = _summarize_chunk_gemini(cues[c_off : c_off + s_chunk_size])
                if part is None:
                    all_chunks_ok = False
                    last_summary_err = (
                        f"gemini_chunked blocked on cues {cues[c_off]['no']}.."
                        f"{cues[min(len(cues), c_off + s_chunk_size) - 1]['no']}"
                    )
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
                    resp_red = _call_gemini_turn(
                        reduce_prompt,
                        system_text=_NEUTRAL_FALLBACK_SYSTEM_PROMPT,
                        stateless=True,
                        model_override=eff_summary_model,
                        temperature=0.2,
                        max_output_tokens=4096,
                        retries=1,
                    )
                    cand_s3 = _parse_standalone_summary(resp_red, cues)
                    if cand_s3:
                        summary_text = cand_s3
                        summary_tier = "gemini_chunked"
                        log_fn(
                            f"  [gemini/{target.video_stem}] Stage 2 摘要 [gemini_chunked/{eff_summary_model}] OK "
                            f"({len(summary_text)} 字, {len(chunk_notes)} 块合并)"
                        )
                    else:
                        preview = resp_red.replace("\n", " ").strip()[:140]
                        last_summary_err = f"gemini_chunked reduce invalid/refused: {preview}"
                except GeminiQuotaExhaustedError:
                    _save_state(len(batches))
                    raise
                except Exception as exc:
                    last_summary_err = f"gemini_chunked reduce: {str(exc)[:180]}"

        # Stage 2 Tier 4: DeepSeek API fallback
        if not summary_text and deepseek_fallback:
            summary_tiers_tried.append("deepseek")
            ds_key = _resolve_deepseek_api_key()
            if ds_key:
                try:
                    ds_summary = generate_summary_with_deepseek(
                        cues,
                        zh_map,
                        context_block=ds_summary_ctx_block,
                        api_key=ds_key,
                        post_fn=deepseek_post_fn,
                    )
                    if ds_summary:
                        summary_text = ds_summary
                        summary_tier = "deepseek"
                        log_fn(
                            f"  [gemini/{target.video_stem}] Stage 2 摘要 [deepseek] 兜底 OK ({len(summary_text)} 字)"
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

    # Atomic writeback
    target.output_zh_srt.parent.mkdir(parents=True, exist_ok=True)
    if backup_existing and target.output_zh_srt.is_file():
        bak = target.output_zh_srt.with_name(f"{target.output_zh_srt.name}.deepseek.bak")
        if not bak.exists():
            shutil.copy2(target.output_zh_srt, bak)

    blocks: list[str] = []
    out_idx = 0
    for c in cues:
        txt_final = zh_map.get(c["no"]) or c["asr1"]
        if drop_pure_moans and is_strict_pure_moan_zh(txt_final):
            continue
        out_idx += 1
        blocks.append(f"{out_idx}\n{c['ts']}\n{txt_final}")
    if not blocks:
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
                log_fn(f"  [gemini/{target.video_stem}] NFO 摘要写入跳过：{exc}")

    if state_path.exists():
        state_path.unlink(missing_ok=True)

    uncached_in = usage_totals["uncached_input_tokens"]
    cached_in = usage_totals["cache_read_tokens"]
    out_tok = usage_totals["output_tokens"]
    th_tok = usage_totals["thinking_tokens"]
    hit_pct = round(100.0 * cached_in / max(1, uncached_in + cached_in), 1)
    nom = (
        estimate_usage_by_model_cost(usage_by_model)
        if usage_by_model
        else estimate_nominal_api_cost(
            draft_model,
            uncached_input_tokens=uncached_in,
            cache_read_tokens=cached_in,
            output_tokens=out_tok,
            thinking_tokens=th_tok,
        )
    )
    result = MovieTranslationResult(
        video_stem=target.video_stem,
        source_kind=target.source_kind,
        status="ok",
        output_zh_srt=str(target.output_zh_srt),
        total_cues=len(cues),
        diff_cues=diff_cnt,
        missing_cues=missing_final,
        deepseek_fallback_cues=deepseek_rescued,
        polish_edits=polish_edits_count,
        batches_done=len(batches),
        batches_total=len(batches),
        elapsed_sec=round(time.perf_counter() - t0, 1),
        profile=prof_name,
        model=draft_model,
        editor_model=eff_editor_model,
        summary_model=eff_summary_model,
        api_base=effective_api_base,
        uncached_input_tokens=uncached_in,
        cache_read_tokens=cached_in,
        output_tokens=out_tok,
        thinking_tokens=th_tok,
        cache_hit_pct=hit_pct,
        nominal_usd=nom["nominal_usd"],
        nominal_cny=nom["nominal_cny"],
        usage_by_model=usage_by_model,
        summary_path=summary_out_path,
        stage_tiers={"translate": translate_tiers, "polish": polish_tier, "summary": summary_tier},
        stage_errors=stage_errors,
    )
    meta_sidecar = target.output_zh_srt.with_name(f"{target.output_zh_srt.name}{GEMINI_META_SUFFIX}")
    meta_sidecar.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_gemini_batch(
    inputs: Sequence[Path],
    *,
    out_dir: Path | None = None,
    profile: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    editor_model: str | None = None,
    summary_model: str | None = None,
    enable_polish: bool | None = None,
    thinking_budget: int = DEFAULT_GEMINI_THINKING_BUDGET,
    batch_size: int | None = None,
    overwrite: bool = False,
    upgrade_deepseek: bool = False,
    write_summary: bool = False,
    update_nfo: bool = False,
    deepseek_fallback: bool = True,
    drop_pure_moans: bool = True,
    ext_sub_ref: bool = True,
    max_movies: int = 0,
    gemini_post_fn: Callable[..., dict[str, Any]] = _default_gemini_post,
    grok_stream_fn: Callable[..., tuple[str, dict[str, Any]]] = _default_grok_stream,
    deepseek_post_fn: Callable[..., dict[str, Any]] = _default_deepseek_post,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Translate a directory or list of Dual-ASR/JA-SRT targets via direct Gemini v1beta API."""
    prof = resolve_translation_profile(
        profile,
        model=model,
        editor_model=editor_model,
        summary_model=summary_model,
        enable_polish=enable_polish,
        batch_size=batch_size,
    )
    targets = discover_translation_targets(
        inputs, out_dir=out_dir, overwrite=overwrite, upgrade_deepseek=upgrade_deepseek
    )
    if max_movies > 0:
        targets = targets[:max_movies]

    results: list[MovieTranslationResult] = []
    stopped_by_quota = False
    quota_stop_reason = ""
    t_all = time.perf_counter()

    log_fn(
        f"[gemini-batch] 发现 {len(targets)} 部待翻译影片 | 档位={prof['profile']} "
        f"(Stage1={prof['model']} bs={prof['batch_size']}, Stage1.5={prof['editor_model'] or 'off'}, "
        f"Stage2={prof['summary_model']}, thinking={thinking_budget})"
    )

    for idx, tgt in enumerate(targets, 1):
        log_fn(f"[gemini-batch] ({idx}/{len(targets)}) 开始 {tgt.video_stem} [{tgt.source_kind}]")
        try:
            res = translate_movie_with_gemini(
                tgt,
                profile=prof["profile"],
                api_base=api_base,
                api_key=api_key,
                model=prof["model"],
                editor_model=prof["editor_model"],
                summary_model=prof["summary_model"],
                enable_polish=prof["enable_polish"],
                thinking_budget=thinking_budget,
                batch_size=prof["batch_size"],
                backup_existing=(upgrade_deepseek and tgt.output_zh_srt.is_file()),
                write_summary=write_summary,
                update_nfo=update_nfo,
                deepseek_fallback=deepseek_fallback,
                drop_pure_moans=drop_pure_moans,
                ext_sub_ref=ext_sub_ref,
                gemini_post_fn=gemini_post_fn,
                grok_stream_fn=grok_stream_fn,
                deepseek_post_fn=deepseek_post_fn,
                log_fn=log_fn,
            )
            results.append(res)
            log_fn(
                f"[gemini-batch] 完成 {res.video_stem}: {res.total_cues} 句 (漏 {res.missing_cues}, 精修 {res.polish_edits}) | "
                f"{res.elapsed_sec:.1f}s | 缓存命中 {res.cache_hit_pct:.1f}% | "
                f"估算 ≈ ${res.nominal_usd:.4f} USD"
            )
        except GeminiQuotaExhaustedError as exc:
            stopped_by_quota = True
            quota_stop_reason = str(exc)
            log_fn(f"[gemini-batch] ⛔ {exc}")
            break
        except Exception as exc:
            log_fn(f"[gemini-batch] ❌ {tgt.video_stem} 失败：{exc}")
            results.append(
                MovieTranslationResult(
                    video_stem=tgt.video_stem,
                    source_kind=tgt.source_kind,
                    status="error",
                    output_zh_srt=str(tgt.output_zh_srt),
                    profile=prof["profile"],
                    model=prof["model"],
                    editor_model=prof["editor_model"],
                    summary_model=prof["summary_model"],
                    error=str(exc),
                )
            )

    summary = {
        "profile": prof["profile"],
        "model": prof["model"],
        "editor_model": prof["editor_model"],
        "summary_model": prof["summary_model"],
        "batch_size": prof["batch_size"],
        "discovered": len(targets),
        "completed": sum(1 for r in results if r.status == "ok"),
        "failed": sum(1 for r in results if r.status == "error"),
        "stopped_by_quota": stopped_by_quota,
        "quota_stop_reason": quota_stop_reason,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "total_nominal_usd": round(sum(r.nominal_usd for r in results), 4),
        "total_nominal_cny": round(sum(r.nominal_cny for r in results), 2),
        "results": [asdict(r) for r in results],
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m whisperjav.batch.gemini_translate",
        description="Direct Gemini v1beta API subtitle translator with hot-switchable profiles & decoupled 5-tier stages.",
    )
    p.add_argument("inputs", nargs="+", help="Files or directories containing .dual_asr.json or .ja.pass1.srt")
    p.add_argument(
        "--profile",
        default=DEFAULT_TRANSLATION_PROFILE,
        choices=tuple(sorted(TRANSLATION_PROFILES)),
        help="Hot-switchable preset: grok (default: lean grok-4.5-nsfw full movie), hybrid (flash-3.5-lite draft + neon P4 polish & cached summary), neon (pure gemini-4-neon), fast (pure flash-3.5-lite).",
    )
    p.add_argument("--api-base", default=None, help=f"API base URL (default: env or {DEFAULT_GEMINI_API_BASE})")
    p.add_argument("--api-key", default=None, help="API key (default: env or ~/.config/WhisperJAV/{grok,gemini}_site.env)")
    p.add_argument("--model", default=None, help="Override Stage 1 draft model ID (default: from --profile)")
    p.add_argument("--editor-model", default=None, help="Override Stage 1.5 P4 Chief Editor model ID (default: from --profile)")
    p.add_argument("--summary-model", default=None, help="Override Stage 2 summary model ID (default: from --profile)")
    p.add_argument(
        "--polish",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Stage 1.5 sparse P4 Chief Editor pass (default: from --profile).",
    )
    p.add_argument(
        "--grok-polish",
        action="store_true",
        default=False,
        help="Convenience flag to enable 1-pass grok-4.5-nsfw Stage 1.5 P4 polish (equivalent to --polish on --profile grok).",
    )
    p.add_argument("--thinking-budget", type=int, default=DEFAULT_GEMINI_THINKING_BUDGET, help="Gemini thinkingBudget (default: 0; -1 to omit)")
    p.add_argument("--batch-size", type=int, default=None, help="Override cues per Stage 1 batch (default: from --profile)")
    p.add_argument("--out-dir", type=Path, default=None, help="Optional output directory (default: next to input)")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .ja.pass1.chinese.srt")
    p.add_argument("--upgrade-deepseek", action="store_true", help="Re-translate old DeepSeek .chinese.srt lacking meta sidecar")
    p.add_argument("--write-summary", action="store_true", help="Write <stem>.summary.txt")
    p.add_argument("--update-nfo", action="store_true", help="Inject summary into <stem>.nfo <plot>")
    p.add_argument("--no-deepseek-fallback", action="store_true", help="Disable DeepSeek Tier-4 fallback")
    p.add_argument(
        "--drop-pure-moans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop pure non-semantic moan-only cues before translation & on SRT writeback (default: enabled).",
    )
    p.add_argument(
        "--ext-sub-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use gated low-trust sibling Chinese external subtitle hints on uncertain ASR diff cues (default: enabled).",
    )
    p.add_argument("--max-movies", type=int, default=0, help="Limit number of movies processed (0 = unlimited)")
    p.add_argument("--summary-json", type=Path, default=None, help="Optional path to write batch summary JSON")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_gemini_batch(
        [Path(x) for x in args.inputs],
        out_dir=args.out_dir,
        profile=args.profile,
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        editor_model=args.editor_model,
        summary_model=args.summary_model,
        enable_polish=(True if args.grok_polish else args.polish),
        thinking_budget=args.thinking_budget,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        upgrade_deepseek=args.upgrade_deepseek,
        write_summary=args.write_summary,
        update_nfo=args.update_nfo,
        deepseek_fallback=(not args.no_deepseek_fallback),
        drop_pure_moans=args.drop_pure_moans,
        ext_sub_ref=args.ext_sub_ref,
        max_movies=args.max_movies,
    )
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
