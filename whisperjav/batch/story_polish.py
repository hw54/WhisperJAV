from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ..translate.usage import UsageAccumulator
from .name_glossary import (
    DEEPSEEK_API_URL,
    DEFAULT_NAME_MODEL,
    _levenshtein,
    kakasi_tokens_hira,
    parse_srt_entries,
    repair_japanese_srt_names,
    to_hiragana,
)

# Story Card V3 stays on deepseek-v4-pro (~¥0.01/movie); Stage 4 defaults to P4
# Sparse Shared-Prefix Cached 2-Pass Flash (~¥0.15/movie total, 97%+ cache hit).
DEFAULT_EDGE_MODEL = "deepseek-v4-pro"
DEFAULT_POLISH_MODEL = "deepseek-flash"

# Strip complete or unclosed leaked PySubtrans context blocks (<scene>, <summary>, <synopsis>)
_LEAKED_TAG_PAIR_RE = re.compile(
    r"\s*<(?:scene|summary|synopsis)>[\s\S]*?</(?:scene|summary|synopsis)>\s*",
    re.IGNORECASE,
)
_LEAKED_TAG_UNCLOSED_RE = re.compile(
    r"\s*<(?:scene|summary|synopsis)>[\s\S]*$",
    re.IGNORECASE,
)
# Strip accidental LLM translator notes, parenthesized glosses, and stage directions
_INLINE_GLOSS_RE = re.compile(
    r"\s*[（(](?:原意|注[:：]?|本句原音频|原文吐字|原文残缺|按上下文|听不清|抽泣|哽咽|喘息|娇喘|呻吟|高潮|轻笑|苦笑|叹气)[^）)]*[）)]\s*"
)
_LEAKED_SPEAKER_PREFIX_RE = re.compile(r"^\s*[\[【][^\]】]{1,12}[\]】]\s*")
_LEAKED_DUAL_ASR_HINT_RE = re.compile(r"\s*[【\[]\s*(?:別聴|别听|別听|别聴|外挂参考|外掛參考)\s*[:：][^】\]]*[】\]]\s*")
_CJK_STRAY_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff]) (?=[\u4e00-\u9fff])")
_CJK_PUNCT_STRAY_SPACE_RE = re.compile(r"(?<=[，。！？、；：…])[ \t]+(?=[\u4e00-\u9fff“「『（])")
_INLINE_SPEAKER_DASH_RE = re.compile(r"(?<=[。！？…?!])\s+-\s+")
_HAS_KANJI_RE = re.compile(r"[\u4e00-\u9fff々]")
_PURE_MOAN_JA_RE = re.compile(
    r"^[あいうえおぁぃぅぇぉんっはひふへほやゆよわをらりるれろちゅぱぴぷぺぽぐむふぁー〜～…、。,\.\!\?？\s]+$"
)
_PURE_MOAN_ZH_RE = re.compile(r"^[啊嗯唔哈哦呀呜唉咦呵哼啾噗嘶哇~～…、，。！？!?\.\s]+$")

_DAKUTEN_MAP = str.maketrans(
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ",
    "かきくけこさしすせそたちつてとはひふへほはひふへほ",
)


def _merge_usage(dst: UsageAccumulator, src: UsageAccumulator) -> None:
    dst.requests += src.requests
    dst.peak_requests += src.peak_requests
    dst.offpeak_requests += src.offpeak_requests
    dst.prompt_tokens += src.prompt_tokens
    dst.cache_hit_tokens += src.cache_hit_tokens
    dst.cache_miss_tokens += src.cache_miss_tokens
    dst.output_tokens += src.output_tokens
    dst.reasoning_tokens += src.reasoning_tokens
    dst.total_tokens += src.total_tokens
    dst.cost_cny += src.cost_cny


def _salvage_truncated_edits_json(raw: str) -> dict[str, Any]:
    """Best-effort salvage of complete edit objects if a long JSON response ever truncates."""
    edits: list[dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*\"(?:line|l)\"\s*:\s*\"?#?\d+\"?[^{}]*\}", raw):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and (
                ("line" in obj and ("zh" in obj or "ja" in obj))
                or ("l" in obj and "z" in obj)
            ):
                edits.append(obj)
        except Exception:
            continue
    return {"edits": edits}


def _resilient_deepseek_call(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    model: str = DEFAULT_EDGE_MODEL,
    temperature: float = 0.1,
    max_tokens: int = 8192,
    timeout: float = 180.0,
    retries: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """DeepSeek JSON call with retry on transient/malformed JSON and truncated-edit salvage."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_exc: Exception | None = None
    last_raw = ""
    last_usage: dict[str, Any] = {}

    for attempt in range(retries + 1):
        req = urllib.request.Request(
            DEEPSEEK_API_URL,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
            last_raw = str(parsed["choices"][0]["message"]["content"] or "")
            last_usage = parsed.get("usage") or {}
            return json.loads(last_raw), last_usage
        except json.JSONDecodeError as exc:
            last_exc = exc
            salvaged = _salvage_truncated_edits_json(last_raw)
            if salvaged["edits"]:
                return salvaged, last_usage
            if attempt < retries:
                time.sleep(1.0)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5)

    assert last_exc is not None
    raise RuntimeError(f"DeepSeek JSON call failed after retries: {last_exc}") from last_exc


def line_to_hira(text: str) -> str:
    """Convert Japanese text into compact hiragana reading via pykakasi for phonetic ASR decoding."""
    return "".join(h for _o, h in kakasi_tokens_hira(text) if h)


def compress_ja_moan_walls(entries: Sequence[tuple[int, str, str]]) -> tuple[list[tuple[int, str, str]], int]:
    """Deterministically trim bloated >28-char pure-moan Japanese lines into crisp natural beats."""
    out: list[tuple[int, str, str]] = []
    compressed = 0
    for no, ts, txt in entries:
        if len(txt) > 28 and _PURE_MOAN_JA_RE.match(txt):
            toks = [t.strip() for t in re.split(r"[、,…\s]+", txt) if t.strip()]
            compact = "…".join(toks[:3]) + "…" if toks else txt[:18]
            if len(compact) < len(txt):
                compressed += 1
                out.append((no, ts, compact))
                continue
        out.append((no, ts, txt))
    return out, compressed


def _is_phonetic_actress_homophone(candidate_ja: str, actress_readings: Sequence[str]) -> bool:
    """Return True if *candidate_ja* (stripped of honorifics) sounds like an actress name/surname.

    Normalizes Japanese dakuten/rendaku (e.g. 藍咲 あいさき ≈ 相沢 あいざわ -> あいさわ) while
    avoiding false positives on distinct 3-mora fictional names (e.g. 美雪 みゆき ≠ 岬 みさき).
    """
    if not candidate_ja or not actress_readings:
        return False
    stripped = re.sub(r"(?:先生|さん|ちゃん|くん|様|さま)$", "", candidate_ja.strip())
    if not stripped:
        return False
    toks = kakasi_tokens_hira(stripped)
    cand_hira = "".join(h for _o, h in toks if h).translate(_DAKUTEN_MAP)
    if len(cand_hira) < 2:
        return False
    for r in actress_readings:
        rh = to_hiragana(r.strip()).translate(_DAKUTEN_MAP)
        if len(rh) < 2:
            continue
        if cand_hira == rh:
            return True
        if len(rh) >= 4 and abs(len(cand_hira) - len(rh)) <= 1 and _levenshtein(cand_hira, rh) <= 1:
            return True
    return False


def _collect_actress_readings(actress_profile: Mapping[str, Any] | None) -> list[str]:
    readings: list[str] = []
    if not actress_profile:
        return readings
    for c in actress_profile.get("characters") or []:
        if not isinstance(c, Mapping):
            continue
        for r in c.get("readings_hiragana") or []:
            s = str(r).strip()
            if s:
                readings.append(s)
        for k in ("canonical_ja", "surname_ja", "given_ja"):
            v = str(c.get(k) or "").strip()
            if v:
                h = "".join(hh for _o, hh in kakasi_tokens_hira(v) if hh)
                if len(h) >= 2:
                    readings.append(h)
    return list(dict.fromkeys(readings))


def load_speaker_tags_from_marker(marker_path: Path | None) -> dict[int, str]:
    """Load per-line speaker tags persisted by ``run_ja_asr_phonetic_doctor``."""
    if marker_path is None or not marker_path.is_file():
        return {}
    try:
        saved = json.loads(marker_path.read_text(encoding="utf-8"))
        raw = saved.get("speaker_tags") or {}
        out: dict[int, str] = {}
        for k, v in raw.items():
            try:
                out[int(str(k).lstrip("#").strip())] = str(v).strip()
            except Exception:
                continue
        return out
    except Exception:
        return {}


def write_speaker_tagged_ja_srt(
    clean_ja_srt: Path,
    tagged_ja_srt: Path,
    speaker_tags: Mapping[int, str],
) -> Path:
    """Create a temporary speaker-tagged JA SRT for PySubtrans without mutating the clean JA SRT."""
    if not speaker_tags or not clean_ja_srt.is_file():
        return clean_ja_srt
    entries = parse_srt_entries(clean_ja_srt.read_text(encoding="utf-8", errors="replace"))
    blocks = []
    for no, ts, txt in entries:
        prefix = f"[{speaker_tags[no]}] " if no in speaker_tags and speaker_tags[no] else ""
        blocks.append(f"{no}\n{ts}\n{prefix}{txt}")
    tagged_ja_srt.parent.mkdir(parents=True, exist_ok=True)
    tagged_ja_srt.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return tagged_ja_srt


def run_ja_asr_phonetic_doctor(
    ja_srt_path: Path,
    actresses: Sequence[str],
    *,
    title: str = "",
    plot: str = "",
    tags: Sequence[str] = (),
    actress_profile: Mapping[str, Any] | None = None,
    api_key: str = "",
    model: str = DEFAULT_EDGE_MODEL,
    marker_path: Path | None = None,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _resilient_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[list[dict[str, Any]], int, UsageAccumulator]:
    """Stage 1.5 (Option B / Arm_B): Moan-wall compression + HIRA-annotated JA Phonetic Script Doctor.

    Provides BOTH raw Whisper Japanese AND ``pykakasi`` hiragana readings (``HIRA:``) to
    ``deepseek-v4-pro`` so Japanese phonetic homophone ASR errors are decoded reliably.
    Also discovers calm-dialogue fictional character names (filtering actress homophones)
    and optional speaker/mode tags persisted in *marker_path*.
    """
    acc = UsageAccumulator(model=model)
    if marker_path is not None and marker_path.is_file():
        try:
            saved = json.loads(marker_path.read_text(encoding="utf-8"))
            return list(saved.get("discovered_characters") or []), 0, acc
        except Exception:
            pass

    if not ja_srt_path.is_file():
        return [], 0, acc

    entries = parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace"))
    if not entries:
        return [], 0, acc

    entries, moan_compressed = compress_ja_moan_walls(entries)

    if not api_key:
        if moan_compressed > 0:
            tmp = ja_srt_path.with_suffix(".srt.tmp")
            tmp.write_text(
                "\n\n".join(f"{no}\n{ts}\n{txt}" for no, ts, txt in entries) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, ja_srt_path)
        return [], moan_compressed, acc

    actress_readings = _collect_actress_readings(actress_profile)
    actress_hint_lines = []
    for c in (actress_profile or {}).get("characters") or []:
        if isinstance(c, Mapping) and c.get("canonical_ja"):
            rds = ", ".join(str(x) for x in (c.get("readings_hiragana") or []))
            actress_hint_lines.append(f"- {c['canonical_ja']} (readings: {rds})")
    actress_hint = "\n".join(actress_hint_lines) if actress_hint_lines else ", ".join(actresses)

    sys_msg = (
        "You are an elite Japanese audiovisual Script Doctor repairing Whisper ASR errors in a Japanese JAV transcript BEFORE Chinese translation.\n"
        "For every line you are given BOTH raw Whisper Japanese AND its `pykakasi` hiragana reading (`HIRA:`).\n"
        "Reading `HIRA:` aloud in context makes Japanese phonetic homophone ASR errors unmistakable!\n\n"
        "FIX ONLY THESE 4 HIGH-VALUE DEFECTS (at most ~35 edits per chunk):\n"
        "1. [phonetic_garble] Clear Japanese homophone / katakana mishearings where `HIRA:` + surrounding lines unmistakably reveal the intended Japanese:\n"
        "   - Greetings/routines: ただいま -> 拭かれなさい [ふかれなさい] => おかえりなさい; じゃ、いってくれ…いらっしゃい => - じゃ、行ってくる。\\n- いってらっしゃい。\n"
        "   - Homophone kanji: 岐阜 [ぎふ] (father-in-law plot) => 義父; かぶれあてた => 株で当てた; 正常…/時期、憂鬱 => 正直、憂鬱; 口から話したら終わり (oral sex) => 口から離したら終わり; 部長にお世話送っ => 部長にお歳暮送っ; 目で乾いて => 喉乾いて; まだ変われた => まだ渇いてる\n"
        "   - Garbled katakana/slang: レノンスよ [れのんすよ] (bath) => 入れ直すよ; ウェイから (bath) => シャワーでいいから; オフェだしょ => 大声出しますよ; タンニンライザー => 担任の相沢; 少しねえ/くすねえ (doorway) => 靴ねえ; 沙幌 [さほろ] => さあ、ほら\n"
        "   - Actress surname/name phonetic mishearings (e.g. 藍咲先生/アザネ先生 for 相沢先生): restore to the EXACT NFO actress spelling!\n"
        "   STRICT: ONLY restore when Japanese pronunciation closely matches AND context forces it! NEVER invent dialogue.\n"
        "2. [speaker_turn] Whenever TWO speakers alternate inside ONE single line (e.g. 'ご飯、食べる?いらないってメールしとろ。' or '風呂入るわ…抜いちゃった…は?'), format cleanly with '- ' speaker dashes on separate lines.\n"
        "3. [vad_stutter] Smooth awkward cut-off fragment repetition across #N and #N+1 without losing plot facts.\n"
        "4. [character_name] Discover ONLY genuine, unambiguous fictional character names spoken in CALM, CLEAR DRAMA DIALOGUE (e.g. 美優樹->美雪, 琴羽, 篤志). NEVER add 1-off sex-moan hallucinations or phonetic homophones of the actress!\n"
        "5. Optional `speaker_tags`: For key multi-speaker drama/monologue lines where register matters, map line numbers to short Chinese role hints (e.g. {\"1\": \"妻\", \"5\": \"妻·独白\", \"8\": \"夫\"}).\n\n"
        "STRICT GUARDRAILS: NEVER touch pure moans or accurate sexual dialogue; keep `reason` <= 15 chars.\n"
        "Return ONLY valid JSON: {\"discovered_characters\": [...], \"speaker_tags\": {}, \"edits\": [{\"line\": 6, \"kind\": \"phonetic_garble\", \"ja\": \"おかえりなさい。\", \"reason\": \"误听\"}]}"
    )

    chunk_size = 320
    overlap = 15
    all_edits: dict[int, dict[str, Any]] = {}
    speaker_tags: dict[int, str] = {}
    discovered: list[dict[str, Any]] = []
    seen_disc: set[str] = set()

    n = len(entries)
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        chunk = entries[start:end]
        lines_txt = "\n".join(
            f"#{no} [{ts[:8]}] JA: {txt} | HIRA: {line_to_hira(txt)}" for no, ts, txt in chunk
        )
        tags_line = f"Genres/Tags: {', '.join(tags[:10])}\n" if tags else ""
        user_msg = (
            f"NFO Actress(es) & Readings:\n{actress_hint}\n\n"
            f"Title: {title[:180]}\n"
            f"{tags_line}"
            f"Plot: {plot[:1000]}\n\n"
            f"JAPANESE ASR + HIRAGANA (lines #{chunk[0][0]}–#{chunk[-1][0]}):\n{lines_txt}"
        )
        data, usage = llm_call(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            api_key=api_key,
            model=model,
            temperature=0.1,
            max_tokens=8192,
        )
        acc.record(usage, now_fn=now_fn)

        for dc in (data.get("discovered_characters") if isinstance(data, Mapping) else None) or []:
            if not isinstance(dc, Mapping) or not dc.get("ja_canonical"):
                continue
            ja_c = str(dc["ja_canonical"]).strip()
            if _is_phonetic_actress_homophone(ja_c, actress_readings):
                continue
            if ja_c not in seen_disc:
                seen_disc.add(ja_c)
                discovered.append(dict(dc))

        if isinstance(data, Mapping) and isinstance(data.get("speaker_tags"), Mapping):
            for k, v in data["speaker_tags"].items():
                try:
                    ln = int(str(k).lstrip("#").strip())
                    st = str(v).strip()
                    if st and ln not in speaker_tags:
                        speaker_tags[ln] = st
                except Exception:
                    continue

        for e in (data.get("edits") if isinstance(data, Mapping) else None) or []:
            if not isinstance(e, Mapping):
                continue
            try:
                no = int(str(e["line"]).lstrip("#").strip())
                new_ja = str(e["ja"]).strip()
                kind = str(e.get("kind") or "phonetic_garble")
                reason = str(e.get("reason") or "")
            except Exception:
                continue
            if new_ja and no not in all_edits:
                all_edits[no] = {"line": no, "kind": kind, "new_ja": new_ja, "reason": reason}

        if end >= n:
            break
        start = end - overlap

    applied_edits: list[dict[str, Any]] = []
    updated_entries: list[tuple[int, str, str]] = []
    for no, ts, txt in entries:
        if no in all_edits and all_edits[no]["new_ja"] != txt:
            ed = all_edits[no]
            applied_edits.append({**ed, "old_ja": txt})
            updated_entries.append((no, ts, ed["new_ja"]))
        else:
            updated_entries.append((no, ts, txt))

    if moan_compressed > 0 or applied_edits:
        tmp = ja_srt_path.with_suffix(".srt.tmp")
        tmp.write_text(
            "\n\n".join(f"{no}\n{ts}\n{txt}" for no, ts, txt in updated_entries) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, ja_srt_path)

    if marker_path is not None:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "moan_compressed": moan_compressed,
                    "applied_edits": len(applied_edits),
                    "discovered_characters": discovered,
                    "speaker_tags": {str(k): v for k, v in speaker_tags.items()},
                    "edits": applied_edits,
                    "usage": acc.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return discovered, moan_compressed + len(applied_edits), acc


def generate_story_persona_card(
    actresses: Sequence[str],
    *,
    title: str = "",
    plot: str = "",
    tags: Sequence[str] = (),
    name_glossary: str = "",
    discovered_characters: Sequence[Mapping[str, Any]] = (),
    opening_ja_lines: Sequence[tuple[int, str, str]] = (),
    api_key: str = "",
    model: str = DEFAULT_EDGE_MODEL,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _resilient_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[dict[str, Any], UsageAccumulator]:
    """Distill NFO title/plot/tags + Name Glossary + discovered cast into a Story & Persona Card (V3)."""
    acc = UsageAccumulator(model=model)
    if not api_key or (not title.strip() and not plot.strip()):
        return {}, acc

    sys_msg = (
        "You are a senior Chinese localization director for Japanese adult videos (JAV).\n"
        "Given the movie's NFO metadata (actress, title, tags, plot), the canonical Name Glossary, any confirmed fictional "
        "in-movie characters discovered from calm drama dialogue, and opening dialogue, produce a concise JSON Story & Persona Card:\n"
        "{\n"
        "  \"uses_fictional_heroine_name\": true/false,\n"
        "  \"heroine_zh_name\": \"SINGLE canonical Chinese name used for the heroine in THIS movie\",\n"
        "  \"setting\": \"1-sentence setting & premise in Chinese\",\n"
        "  \"plot_arc\": \"2-sentence beginning -> turning point -> climax emotional arc in Chinese\",\n"
        "  \"roles\": [\n"
        "    {\n"
        "      \"who\": \"character identity (e.g. 女主/专属女仆, 男主/主人, 顾问/大木老师, 男友/拓海)\",\n"
        "      \"canonical_zh_name\": \"SINGLE canonical Chinese name/title (never list conflicting Chinese variants!)\",\n"
        "      \"zh_address_rules\": \"exact Chinese address rules (who calls whom what, including formal titles like 太太/老师/公公/店主/主人)\",\n"
        "      \"persona_voice\": \"concrete Chinese speech style & emotional arc (e.g. 前期反抗期冷淡不耐烦 -> 药效后粘人撒娇)\"\n"
        "    }\n"
        "  ],\n"
        "  \"asr_trap_warnings\": [\n"
        "    \"ONLY traps for proper nouns, character names, kinship/role titles, or explicit NFO plot nouns.\"\n"
        "  ],\n"
        "  \"supporting_characters_for_ja_repair\": [\n"
        "    {\"canonical_ja\": \"メイドさん\", \"readings_hiragana\": [\"めいどさん\"], \"asr_homophones_ja\": [\"前田さん\", \"めずさん\"]}\n"
        "  ]\n"
        "}\n"
        "CRITICAL RULES:\n"
        "1. If the movie uses the actress's own stage name (or no distinct fictional heroine name is confirmed), set `uses_fictional_heroine_name`: false and strictly follow the provided Name Glossary! NEVER invent an alternative Chinese transliteration.\n"
        "2. ONLY set `uses_fictional_heroine_name`: true if calm drama dialogue unmistakably gives the heroine a completely different fictional name (like 美雪 or 琴羽 when actress is 岬ななみ) — never for phonetic homophones of the actress!\n"
        "3. In `asr_trap_warnings`, include ONLY proper names, role titles, and explicit NFO plot keywords. NEVER guess random everyday objects/words.\n"
        "4. In `supporting_characters_for_ja_repair`, list ONLY unambiguous proper character names or role titles grounded in the NFO (e.g. 大木先生, メイドさん, タクミ).\n"
        "Return ONLY valid JSON."
    )
    opening_txt = "\n".join(f"#{no}: {txt}" for no, _ts, txt in list(opening_ja_lines)[:20])
    user_parts = []
    if actresses:
        user_parts.append(f"NFO Actresses: {', '.join(actresses)}")
    if name_glossary:
        user_parts.append(f"Canonical Name Glossary:\n{name_glossary}")
    if discovered_characters:
        user_parts.append(
            f"Confirmed Calm-Dialogue Characters:\n{json.dumps(list(discovered_characters), ensure_ascii=False)}"
        )
    if title:
        user_parts.append(f"Title: {title}")
    if tags:
        user_parts.append(f"Genres/Tags: {', '.join(tags[:12])}")
    if plot:
        user_parts.append(f"Plot: {plot}")
    if opening_txt:
        user_parts.append(f"Opening JA lines:\n{opening_txt}")

    data, usage = llm_call(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": "\n\n".join(user_parts)}],
        api_key=api_key,
        model=model,
        temperature=0.1,
        max_tokens=1500,
    )
    acc.record(usage, now_fn=now_fn)
    return (data if isinstance(data, dict) else {}), acc


def format_story_persona_card(card: Mapping[str, Any]) -> str:
    """Format a Story & Persona Card into a concise translation context block."""
    if not card:
        return ""
    lines = [
        "Story & Persona Translation Guide (follow strictly for role tone, address, and plot coherence):"
    ]
    if card.get("uses_fictional_heroine_name") and card.get("heroine_zh_name"):
        lines.append(
            f"- Fictional Heroine Name: This movie calls the heroine '{card['heroine_zh_name']}' "
            "(use this consistently; do NOT overwrite with the actress's stage name)."
        )
    if card.get("setting"):
        lines.append(f"- Setting: {card['setting']}")
    if card.get("plot_arc"):
        lines.append(f"- Plot Arc: {card['plot_arc']}")
    for r in card.get("roles") or []:
        if not isinstance(r, Mapping):
            continue
        cname = f" ({r['canonical_zh_name']})" if r.get("canonical_zh_name") else ""
        lines.append(
            f"- Role [{r.get('who', '')}{cname}]: Address={r.get('zh_address_rules', '')} | "
            f"Voice={r.get('persona_voice', '')}"
        )
    traps = card.get("asr_trap_warnings") or []
    if traps:
        lines.append("- Context Role/Name ASR Traps: " + "; ".join(str(t) for t in traps[:5]))
    return "\n".join(lines) if len(lines) > 1 else ""


def build_story_card_and_repair_roles(
    ja_srt_path: Path,
    actresses: Sequence[str],
    *,
    title: str = "",
    plot: str = "",
    tags: Sequence[str] = (),
    name_glossary: str = "",
    discovered_characters: Sequence[Mapping[str, Any]] = (),
    asr2_by_no: Mapping[int, str] | None = None,
    api_key: str = "",
    model: str = DEFAULT_EDGE_MODEL,
    marker_path: Path | None = None,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _resilient_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[str, int, UsageAccumulator]:
    """Idempotently generate V3 Story & Persona Card and repair supporting role names in JA SRT."""
    combined = UsageAccumulator(model=model)
    if marker_path is not None and marker_path.is_file():
        try:
            saved = json.loads(marker_path.read_text(encoding="utf-8"))
            return str(saved.get("story_guide") or ""), 0, combined
        except Exception:
            pass

    if not api_key or (not title.strip() and not plot.strip()):
        return "", 0, combined

    opening_lines: list[tuple[int, str, str]] = []
    if ja_srt_path.is_file():
        raw_opening = parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace"))[:25]
        a2_map = asr2_by_no or {}
        for no, ts, txt in raw_opening:
            a2 = (a2_map.get(no) or "").strip()
            combined_txt = f"{txt} / {a2}" if (a2 and a2 != txt) else txt
            opening_lines.append((no, ts, combined_txt))

    card, card_usage = generate_story_persona_card(
        actresses,
        title=title,
        plot=plot,
        tags=tags,
        name_glossary=name_glossary,
        discovered_characters=discovered_characters,
        opening_ja_lines=opening_lines,
        api_key=api_key,
        model=model,
        llm_call=llm_call,
        now_fn=now_fn,
    )
    _merge_usage(combined, card_usage)

    actress_set = {a.strip() for a in actresses if a and a.strip()}
    sup_chars: list[dict[str, Any]] = []
    for sup in card.get("supporting_characters_for_ja_repair") or []:
        if not isinstance(sup, Mapping):
            continue
        c_ja = str(sup.get("canonical_ja") or "").strip()
        if not c_ja or c_ja in actress_set:
            continue
        sup_chars.append(
            {
                "canonical_ja": c_ja,
                "given_ja": c_ja,
                "readings_hiragana": list(sup.get("readings_hiragana") or []),
                "asr_homophones_ja": list(sup.get("asr_homophones_ja") or []),
                "nicknames_ja": [],
                "role": "plot_character",
            }
        )

    role_fixes = 0
    if sup_chars and ja_srt_path.is_file():
        role_fixes, rep_usage = repair_japanese_srt_names(
            ja_srt_path,
            {"characters": sup_chars},
            title=title,
            plot=plot,
            api_key=api_key,
            model=DEFAULT_NAME_MODEL,
            radius=1,
            llm_call=llm_call,
            now_fn=now_fn,
        )
        _merge_usage(combined, rep_usage)

    story_guide = format_story_persona_card(card)
    if marker_path is not None:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "story_guide": story_guide,
                    "card": card,
                    "applied_role_fixes": role_fixes,
                    "usage": combined.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return story_guide, role_fixes, combined


def smart_wrap_cinema_line(text: str, *, max_chars: int = 22) -> str:
    """Wrap overly long single-line Chinese subtitles (>max_chars) cleanly into 2 balanced lines.

    Splits at inline speaker-turn dashes (` - `) first, else at natural Chinese punctuation
    near the visual midpoint. Preserves existing multiline cues untouched.
    """
    if "\n" in text:
        return text
    # Convert inline two-speaker `- A - B` into crisp multiline `- A\n- B`
    if text.startswith("- ") and " - " in text[2:]:
        parts = [p.strip() for p in re.split(r"\s+-\s+", text[2:]) if p.strip()]
        if len(parts) >= 2:
            return "\n".join(f"- {p}" for p in parts)
    if len(text) <= max_chars:
        return text
    mid = len(text) // 2
    best_pos = -1
    best_dist = len(text)
    for m in re.finditer(r"[？！。，、；：]|……|——", text):
        pos = m.end()
        if 4 <= pos <= len(text) - 4:
            dist = abs(pos - mid)
            if dist < best_dist:
                best_dist = dist
                best_pos = pos
    if best_pos != -1:
        left = text[:best_pos].strip()
        right = text[best_pos:].strip()
        if left and right:
            return f"{left}\n{right}"
    return text


def clean_leaked_context_tags_in_srt(srt_path: Path, *, wrap_long_lines: bool = True) -> int:
    """Deterministically clean leaked context tags, inline glosses, bracket speaker prefixes, and long lines."""
    if not srt_path.is_file():
        return 0
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(\r?\n\r?\n)", raw)
    cleaned_count = 0
    out_parts: list[str] = []
    for part in parts:
        lines = part.splitlines()
        if len(lines) >= 3 and lines[0].strip().isdigit() and "-->" in lines[1]:
            body = "\n".join(lines[2:])
            new_body = _LEAKED_TAG_PAIR_RE.sub(" ", body)
            new_body = _LEAKED_TAG_UNCLOSED_RE.sub("", new_body)
            new_body = _LEAKED_DUAL_ASR_HINT_RE.sub("", new_body)
            new_body = _INLINE_GLOSS_RE.sub("", new_body)
            new_body = _LEAKED_SPEAKER_PREFIX_RE.sub("", new_body)
            new_body = _CJK_STRAY_SPACE_RE.sub("", new_body)
            new_body = _INLINE_SPEAKER_DASH_RE.sub("\n- ", new_body)
            new_body = _CJK_PUNCT_STRAY_SPACE_RE.sub("", new_body)
            new_body = re.sub(r"(?<=[\u4e00-\u9fff]),(?=[\u4e00-\u9fff])", "，", new_body)
            if "\n" not in new_body and new_body.endswith(" -"):
                new_body = new_body[:-2].rstrip() + "……"
            new_body = new_body.strip()
            if wrap_long_lines and new_body:
                new_body = smart_wrap_cinema_line(new_body)
            if new_body != body and new_body:
                cleaned_count += 1
                part = "\n".join([lines[0], lines[1], new_body])
        out_parts.append(part)
    if cleaned_count > 0:
        tmp = srt_path.with_suffix(".srt.tmp")
        tmp.write_text("".join(out_parts), encoding="utf-8")
        os.replace(tmp, srt_path)
    return cleaned_count


def _parse_srt_ts_range(ts: str) -> tuple[float, float]:
    m = re.match(r"(\d+):(\d+):(\d+),(\d+)\s+-->\s+(\d+):(\d+):(\d+),(\d+)", ts)
    if not m:
        return 0.0, 0.0
    v = [int(x) for x in m.groups()]
    return (
        v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000.0,
        v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000.0,
    )


def load_exact_subtrans_pairs(
    zh_entries: Sequence[tuple[int, str, str]],
    *,
    subtrans_path: Path | None = None,
    ja_srt_path: Path | None = None,
) -> list[tuple[int, str, str, str]]:
    """Build exact 1-to-1 ``(no, ts, original_ja, translated_zh)`` pairs."""
    orig_by_index: dict[int, str] = {}
    if subtrans_path is not None and subtrans_path.is_file():
        try:
            proj = json.loads(subtrans_path.read_text(encoding="utf-8"))
            for scene in proj.get("scenes") or []:
                for batch in scene.get("batches") or []:
                    batch_orig: dict[int, str] = {}
                    for oline in batch.get("originals") or []:
                        oidx = oline.get("index")
                        ocontent = (oline.get("content") or "").strip().replace("\n", " ")
                        if isinstance(oidx, int) and ocontent:
                            batch_orig[oidx] = ocontent
                    for tline in batch.get("translated") or []:
                        idx = tline.get("index")
                        orig = (tline.get("original") or "").strip().replace("\n", " ")
                        if not orig and isinstance(idx, int):
                            orig = batch_orig.get(idx, "")
                        if isinstance(idx, int):
                            orig_by_index[idx] = orig
        except Exception:
            orig_by_index = {}

    if orig_by_index:
        return [(no, ts, orig_by_index.get(no, ""), ztxt) for no, ts, ztxt in zh_entries]

    ja_timed: list[tuple[float, float, str]] = []
    if ja_srt_path is not None and ja_srt_path.is_file():
        for _no, jts, jtxt in parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace")):
            j0, j1 = _parse_srt_ts_range(jts)
            ja_timed.append((j0, j1, jtxt))

    aligned: list[tuple[int, str, str, str]] = []
    for no, ts, ztxt in zh_entries:
        z0, z1 = _parse_srt_ts_range(ts)
        z_mid = (z0 + z1) * 0.5
        matched_ja = ""
        for j0, j1, jtxt in ja_timed:
            if j0 <= z_mid <= j1:
                matched_ja = jtxt
                break
        aligned.append((no, ts, matched_ja, ztxt))
    return aligned


def _has_adjacent_bleed(old_zh: str, new_zh: str, prev_zh: str, next_zh: str) -> bool:
    """Deterministic guard: reject edits absorbing >=6 new chars from adjacent line #N-1 or #N+1."""
    strip_re = r"[\s…—\-，。！？、,.!?~～]+"
    clean_old = re.sub(strip_re, "", old_zh)
    clean_new = re.sub(strip_re, "", new_zh)
    for adj in (prev_zh, next_zh):
        clean_adj = re.sub(strip_re, "", adj)
        if len(clean_adj) < 6:
            continue
        for i in range(len(clean_adj) - 5):
            sub = clean_adj[i : i + 6]
            if sub in clean_new and sub not in clean_old:
                return True
    return False


def _build_sparse_polish_script(
    zh_entries: Sequence[tuple[int, str, str]],
    *,
    ja_by_no: Mapping[int, str],
    asr2_by_no: Mapping[int, str],
    diff_nos: set[int] | None,
    speaker_tags: Mapping[int, str],
) -> str:
    """Serialize full movie subtitles compactly: collapse pure-moan runs, attach H: only on kanji lines, A2: only on divergent lines."""
    lines: list[str] = []
    moan_run: list[int] = []

    def _flush_moans() -> None:
        if moan_run:
            if len(moan_run) == 1:
                lines.append(f"[#{moan_run[0]}: 1 moan line]")
            else:
                lines.append(f"[#{moan_run[0]}-#{moan_run[-1]}: {len(moan_run)} moan lines]")
            moan_run.clear()

    for no, _ts, ztxt in zh_entries:
        j1 = _LEAKED_DUAL_ASR_HINT_RE.sub("", ja_by_no.get(no, "")).strip()
        j1 = _LEAKED_SPEAKER_PREFIX_RE.sub("", j1).strip()
        a2 = (asr2_by_no.get(no) or "").strip()
        include_a2 = bool(a2 and a2 != j1 and (diff_nos is None or no in diff_nos))
        is_moan = bool(j1 and len(j1) <= 25 and _PURE_MOAN_JA_RE.match(j1)) and (
            not ztxt or len(ztxt) <= 20 and bool(_PURE_MOAN_ZH_RE.match(ztxt))
        )
        if is_moan and not include_a2:
            moan_run.append(no)
            continue
        _flush_moans()
        tag_part = f"[{speaker_tags[no]}]" if no in speaker_tags else ""
        h_part = f" | H:{line_to_hira(j1)}" if (j1 and _HAS_KANJI_RE.search(j1)) else ""
        a2_part = f" | A2:{a2}" if include_a2 else ""
        lines.append(f"#{no}{tag_part}|{j1}{h_part}{a2_part} => {ztxt}")
    _flush_moans()
    return "\n".join(lines)


def whole_movie_sparse_polish(
    zh_srt_path: Path,
    *,
    subtrans_path: Path | None = None,
    ja_srt_path: Path | None = None,
    asr2_by_no: Mapping[int, str] | None = None,
    diff_nos: set[int] | None = None,
    name_glossary: str = "",
    story_guide: str = "",
    discovered_characters: Sequence[Mapping[str, Any]] = (),
    speaker_tags: Mapping[int, str] | None = None,
    api_key: str = "",
    model: str = DEFAULT_POLISH_MODEL,
    two_pass: bool = True,
    marker_path: Path | None = None,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _resilient_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[int, UsageAccumulator]:
    """Stage 4 (P4 Verified Winner): Sparse Shared-Prefix Cached Two-Pass Chief-Editor Master Polish.

    - Sparse input: collapses pure-moan runs, attaches `H:` only on kanji lines, `A2:` only on divergent lines.
    - Pass 4A (`T=0.1`): Whole-movie phonetic homophone, Dual-ASR residual, phantom-cast & speaker-turn audit.
    - Pass 4B (`T=0.25`): Multi-turn appended to Pass 4A (~97% DeepSeek Prompt Cache Hit!) for cinema literary craft.
    - Compact JSON (`{"edits": [{"l": 12, "z": "..."}]}`) cuts output token cost ~45% (also accepts legacy `line`/`zh`).
    - Deterministic cleanup strips any leaked tags/glosses/markers, fixes CJK stray spaces & inline speaker turns, and wraps long lines.
    """
    acc = UsageAccumulator(model=model)
    if marker_path is not None and marker_path.is_file():
        return 0, acc

    if not zh_srt_path.is_file():
        return 0, acc

    tag_fixes = clean_leaked_context_tags_in_srt(zh_srt_path, wrap_long_lines=False)

    if not api_key:
        clean_leaked_context_tags_in_srt(zh_srt_path, wrap_long_lines=True)
        return tag_fixes, acc

    zh_entries = parse_srt_entries(zh_srt_path.read_text(encoding="utf-8", errors="replace"))
    if not zh_entries:
        return tag_fixes, acc

    aligned = load_exact_subtrans_pairs(zh_entries, subtrans_path=subtrans_path, ja_srt_path=ja_srt_path)
    ja_by_no = {no: jtxt for no, _ts, jtxt, _ztxt in aligned}
    stags = dict(speaker_tags or {})
    a2_map = dict(asr2_by_no or {})
    rejected_bleed = 0

    def _apply_pass_edits(
        cur_entries: list[tuple[int, str, str]],
        raw_edits: Sequence[Any],
    ) -> tuple[list[tuple[int, str, str]], list[dict[str, Any]]]:
        nonlocal rejected_bleed
        zh_by_no = {no: z for no, _ts, z in cur_entries}
        emap: dict[int, str] = {}
        valid: list[dict[str, Any]] = []
        for e in raw_edits:
            if not isinstance(e, Mapping):
                continue
            try:
                raw_no = e.get("l") if "l" in e else e.get("line")
                raw_zh = e.get("z") if "z" in e else e.get("zh")
                if raw_no is None or raw_zh is None:
                    continue
                no = int(str(raw_no).lstrip("#").strip())
                new_zh = str(raw_zh).strip()
            except Exception:
                continue
            if no not in zh_by_no or not new_zh or new_zh == zh_by_no[no]:
                continue
            if re.sub(r"[…\.]+", "…", new_zh) == re.sub(r"[…\.]+", "…", zh_by_no[no]):
                continue
            if _has_adjacent_bleed(zh_by_no[no], new_zh, zh_by_no.get(no - 1, ""), zh_by_no.get(no + 1, "")):
                rejected_bleed += 1
                continue
            emap[no] = new_zh
            valid.append({"l": no, "z": new_zh, "old_zh": zh_by_no[no]})
        updated = [(no, ts, emap.get(no, z)) for no, ts, z in cur_entries]
        return updated, valid

    # Shared system prompt + sparse movie block across Pass 4A and Pass 4B -> 95%+ DeepSeek Prompt Cache Hit!
    sys_shared = (
        "Master Chinese Subtitle Chief Editor performing a two-pass surgical audit on a translated JAV subtitle file.\n"
        "Each dialogue line shows 1-to-1 `#no|JA | H:hiragana | A2:second-ASR => ZH` (pure moan runs omitted).\n"
        "HARD GUARDRAILS:\n"
        "1. STRICT 1-TO-1 LINE BOUNDARY: Edit #N strictly within #N's own JA meaning; NEVER bleed from #N-1/#N+1!\n"
        "2. ZERO CENSORSHIP: Preserve full raw explicit sexual dialogue (`鸡巴`/`小穴`/`操`/`射`/`吞进去`/`口交`/`湿透了`); never touch pure moans.\n"
        "3. CAST INTEGRITY: Keep confirmed fictional character names (`美雪`/`琴羽`) and valid titles (`太太`/`老师`/`主人`); never overwrite them with the actress stage name.\n"
        "4. ZERO GLOSSES/MARKERS: Never output `（原意:...）`, `（注:...）`, `（高潮）`, or `【別聴】`.\n"
        "Return compact JSON ONLY (no reason field): {\"edits\": [{\"l\": 12, \"z\": \"...\"}]}"
    )

    ctx_parts = [p for p in (name_glossary.strip(), story_guide.strip()) if p]
    if discovered_characters:
        ctx_parts.append(
            "Confirmed In-Movie Cast (DO NOT overwrite with actress stage name!): "
            + json.dumps(list(discovered_characters), ensure_ascii=False)
        )
    header = ("\n\n".join(ctx_parts) + "\n\n") if ctx_parts else ""
    sparse_script = _build_sparse_polish_script(
        zh_entries,
        ja_by_no=ja_by_no,
        asr2_by_no=a2_map,
        diff_nos=diff_nos,
        speaker_tags=stags,
    )

    task_4a = (
        "[PASS 4A — FORENSIC AUDIT (<=25 edits)]:\n"
        "Fix ONLY concrete factual/phonetic/cast/structural defects:\n"
        "1. PHONETIC HOMOPHONES (read `H:` aloud!): catch errors shared by ASR via identical pronunciation "
        "(e.g. `お世話`→`お歳暮` 年终礼, `口から話したら`→`口から離したら` 敢松口就完了, `沙幌`→`さあほら` 来吧, `いらっしゃい`→`いってらっしゃい` 路上小心).\n"
        "2. DUAL-ASR ACOUSTIC TRUTH (check `A2:`!): whenever JA is garbled (`オフェだしょ`→`大声出しますよ` 我要喊人了, "
        "`レノンスよ`→`出直す?`, `やらけませてよ`→`やる気を見せてよ`, `美優樹`→`美雪`), enforce true spoken meaning.\n"
        "3. SPEAKER TURNS: format every 2-speaker alternating single cue cleanly with `- A\\n- B`.\n"
        "4. CAST & CLEANLINESS: fix phantom out-of-cast names, stray Japanese kana, or leaked markers."
    )
    user_4a = f"{header}SUBTITLES ({len(zh_entries)} total lines):\n{sparse_script}\n\n{task_4a}"

    data_4a, usage_4a = llm_call(
        [{"role": "system", "content": sys_shared}, {"role": "user", "content": user_4a}],
        api_key=api_key,
        model=model,
        temperature=0.1,
        max_tokens=4096,
        timeout=180.0,
    )
    acc.record(usage_4a, now_fn=now_fn)
    zh_entries, edits_4a = _apply_pass_edits(
        zh_entries, (data_4a.get("edits") if isinstance(data_4a, Mapping) else None) or []
    )

    # --- Pass 4B: Multi-turn appended to Pass 4A (~97% DeepSeek Prompt Cache Hit!) ---
    edits_4b: list[dict[str, Any]] = []
    p4b_cache_hit_pct = 0.0
    if two_pass:
        drama_count = sum(
            1
            for _no, _ts, z in zh_entries
            if len(z) >= 5 and not _PURE_MOAN_ZH_RE.match(z)
        )
        if drama_count >= 12:
            task_4b = (
                "[PASS 4B — CINEMA LITERARY & PERSONA RHYTHM MASTER (<=25 edits)]:\n"
                "Assuming your Pass 4A fixes are applied, elevate ONLY the stiffest drama, monologue, and character-tension lines "
                "into crisp, vivid, effortless Chinese cinema dialogue.\n"
                "- Eliminate Japanese translationese (`那个时候的我`, `因为...所以...`, `总有一天会有这么一天`, `和丈夫的夜生活已经没有了`).\n"
                "- Sharpen each character's persona voice per the Story Guide while keeping 100% of plot details, `- A\\n- B` turns, and full sexual explicitness."
            )
            assistant_4a = json.dumps(
                {"edits": [{"l": e["l"], "z": e["z"]} for e in edits_4a]},
                ensure_ascii=False,
            )
            data_4b, usage_4b = llm_call(
                [
                    {"role": "system", "content": sys_shared},
                    {"role": "user", "content": user_4a},
                    {"role": "assistant", "content": assistant_4a},
                    {"role": "user", "content": task_4b},
                ],
                api_key=api_key,
                model=model,
                temperature=0.25,
                max_tokens=4096,
                timeout=180.0,
            )
            acc.record(usage_4b, now_fn=now_fn)
            p4b_prompt = int(usage_4b.get("prompt_tokens") or 0)
            p4b_hit = int(usage_4b.get("prompt_cache_hit_tokens") or 0)
            if p4b_prompt > 0:
                p4b_cache_hit_pct = round(100.0 * p4b_hit / p4b_prompt, 1)
            zh_entries, edits_4b = _apply_pass_edits(
                zh_entries, (data_4b.get("edits") if isinstance(data_4b, Mapping) else None) or []
            )

    all_edits = edits_4a + edits_4b
    if all_edits:
        out_blocks = [f"{no}\n{ts}\n{z}" for no, ts, z in zh_entries]
        tmp = zh_srt_path.with_suffix(".srt.tmp")
        tmp.write_text("\n\n".join(out_blocks) + "\n", encoding="utf-8")
        os.replace(tmp, zh_srt_path)

    # Final deterministic cinema typography, stray-space & smart 2-line wrap cleanup
    typo_fixes = clean_leaked_context_tags_in_srt(zh_srt_path, wrap_long_lines=True)

    if marker_path is not None:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "model": model,
                    "tag_fixes": tag_fixes + typo_fixes,
                    "applied_edits_4a": len(edits_4a),
                    "applied_edits_4b": len(edits_4b),
                    "applied_edits": len(all_edits),
                    "p4b_cache_hit_pct": p4b_cache_hit_pct,
                    "rejected_bleed": rejected_bleed,
                    "edits": all_edits,
                    "usage": acc.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return tag_fixes + len(all_edits), acc
