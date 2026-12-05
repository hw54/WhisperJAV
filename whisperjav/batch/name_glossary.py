from __future__ import annotations

import json
import os
import re
import threading
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ..translate.usage import UsageAccumulator

DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEFAULT_NAME_MODEL = "deepseek-flash"
DEFAULT_PROFILE_CACHE_NAME = "actress_profiles.json"

_STOP_ORIGS = ("見送", "見落", "みんな", "何", "何か", "七つ", "七時", "見本", "見惚", "綺麗")
_HONORIFICS = ("ちゃん", "さん", "くん", "たん", "様", "さま")

_KKS_LOCK = threading.Lock()
_KKS_INSTANCE: Any = None
_KKS_CHECKED = False


def _get_kakasi() -> Any | None:
    global _KKS_INSTANCE, _KKS_CHECKED
    with _KKS_LOCK:
        if not _KKS_CHECKED:
            _KKS_CHECKED = True
            try:
                import pykakasi

                _KKS_INSTANCE = pykakasi.kakasi()
            except Exception:
                _KKS_INSTANCE = None
        return _KKS_INSTANCE


def to_hiragana(text: str) -> str:
    """Normalize NFKC and convert katakana to hiragana for phonetic comparison."""
    norm = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    for ch in norm:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def kakasi_tokens_hira(text: str) -> list[tuple[str, str]]:
    """Convert Japanese text to (orig, hiragana) tokens, expanding iteration mark '々'."""
    kks = _get_kakasi()
    if kks is None:
        return [(text, to_hiragana(text))]
    with _KKS_LOCK:
        raw = kks.convert(text)
    tokens: list[tuple[str, str]] = []
    for entry in raw:
        orig = str(entry.get("orig") or "")
        hira = to_hiragana(str(entry.get("hira") or ""))
        if orig == "々" and tokens:
            prev_o, prev_h = tokens[-1]
            tokens[-1] = (prev_o + "々", prev_h + prev_h)
        elif "々" in hira and len(hira) >= 2:
            fixed: list[str] = []
            for ch in hira:
                if ch == "々" and fixed:
                    fixed.append(fixed[-1])
                else:
                    fixed.append(ch)
            tokens.append((orig, "".join(fixed)))
        else:
            tokens.append((orig, hira))
    return tokens


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _default_deepseek_call(
    messages: list[dict[str, str]],
    *,
    api_key: str,
    model: str = DEFAULT_NAME_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 2500,
    timeout: float = 60.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
    }
    req = urllib.request.Request(
        DEEPSEEK_API_URL,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek HTTP {exc.code}: {err_body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"DeepSeek network error: {exc.reason}") from exc

    content = parsed["choices"][0]["message"]["content"]
    usage = parsed.get("usage") or {}
    return json.loads(content), usage


class ActressProfileCache:
    """Thread-safe local JSON cache of per-actress phonetic & localization profiles."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            self._data = {}

    def get(self, actress_name: str) -> dict[str, Any] | None:
        with self._lock:
            self._ensure_loaded()
            entry = self._data.get(actress_name)
            return dict(entry) if entry is not None else None

    def put(self, actress_name: str, entry: Mapping[str, Any]) -> None:
        with self._lock:
            self._ensure_loaded()
            self._data[actress_name] = dict(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)


def generate_or_get_profile(
    actresses: Sequence[str],
    *,
    title: str = "",
    cache: ActressProfileCache | None = None,
    api_key: str = "",
    model: str = DEFAULT_NAME_MODEL,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _default_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[dict[str, Any], UsageAccumulator]:
    """Build a combined character profile for *actresses*, reusing per-actress cached entries."""
    cleaned = [a.strip() for a in actresses if a and a.strip()]
    acc = UsageAccumulator(model=model)
    if not cleaned:
        return {"characters": []}, acc

    missing: list[str] = []
    by_name: dict[str, dict[str, Any]] = {}
    for name in cleaned:
        cached = cache.get(name) if cache is not None else None
        if cached is not None:
            by_name[name] = cached
        else:
            missing.append(name)

    if missing and api_key:
        sys_msg = (
            "You are an expert Japanese-Chinese JAV subtitle localization specialist.\n"
            "Given Japanese actress stage name(s), output strict JSON {\"characters\": [...]}.\n"
            "For EACH actress, provide:\n"
            "- canonical_ja: exact stage name from NFO (e.g. '石川澪', '未歩なな')\n"
            "- surname_ja: surname in Japanese (e.g. '石川', '未歩', or '' if single name)\n"
            "- given_ja: given name in Japanese, exact spelling from NFO (e.g. '澪', 'なな')\n"
            "- readings_hiragana: hiragana readings for full name, surname, given name "
            "(e.g. ['いしかわみお','いしかわ','みお'])\n"
            "- nicknames_ja: natural affectionate Japanese nicknames/endearments ONLY "
            "(e.g. ['みーちゃん','みおたん'] or ['なーちゃん','なっちゃん']; do NOT list plain katakana spellings here)\n"
            "- asr_homophones_ja: comprehensive list (15-25 items) of common Japanese nanori/given-name kanji "
            "homophones & Whisper ASR near-homophones (e.g. for みお: 美桜, 美央, 美緒, 実緒, 未央, 美音, 美代, 美也, 美羽, "
            "美花, 美亜, 美桜花, 三尾, ミオ, イチカンミオ; for みほ/なな: 美穂, 美保, 未帆, 美穂七, 美穂菜, 美穂奈, 美穂乃, "
            "美桜奈々, 菜々, 奈々, 七々, ナナ, なかちゃん, おなーちゃん)\n"
            "- canonical_zh_full: ONE standard Chinese full name (keep official kanji e.g. '石川澪'; "
            "for kana given names pick ONE standard Chinese form e.g. '未步奈奈')\n"
            "- canonical_zh_given: ONE consistent Chinese short name (e.g. '澪', '奈奈')\n"
            "- canonical_zh_nickname: ONE consistent Chinese affectionate nickname for ちゃん/なーちゃん/たん "
            "(MUST share the exact core character of canonical_zh_given, e.g. '小澪' or '澪'; '奈奈' or '小奈')\n"
            "Return ONLY valid JSON."
        )
        user_msg = f"NFO Actresses: {', '.join(missing)}\n"
        if title:
            user_msg += f"Sample Title: {title[:120]}\n"
        data, usage = llm_call(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            api_key=api_key,
            model=model,
            temperature=0.1,
            max_tokens=1800,
        )
        acc.record(usage, now_fn=now_fn)
        for char in data.get("characters") or []:
            if not isinstance(char, dict):
                continue
            c_ja = str(char.get("canonical_ja") or "").strip()
            if not c_ja:
                continue
            by_name[c_ja] = dict(char)
            if cache is not None:
                cache.put(c_ja, char)
        # Also map any requested name that matched slightly differently
        for req_name in missing:
            if req_name not in by_name:
                for c_ja, c_obj in list(by_name.items()):
                    if c_ja.replace(" ", "") == req_name.replace(" ", ""):
                        by_name[req_name] = dict(c_obj)
                        if cache is not None:
                            cache.put(req_name, c_obj)
                        break

    characters: list[dict[str, Any]] = []
    for idx, name in enumerate(cleaned):
        entry = by_name.get(name)
        if entry is None:
            continue
        item = dict(entry)
        item["role"] = "lead_actress" if idx == 0 else "co_star"
        characters.append(item)
    return {"characters": characters}, acc


def parse_srt_entries(srt_text: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for block in re.split(r"\r?\n\r?\n", srt_text.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) >= 3 and lines[0].isdigit() and "-->" in lines[1]:
            out.append((int(lines[0]), lines[1], " ".join(lines[2:])))
    return out


def retrieve_phonetic_candidates(
    srt_lines: Sequence[tuple[int, str, str]],
    profile: Mapping[str, Any],
    *,
    radius: int = 1,
) -> tuple[list[int], list[list[tuple[int, str]]]]:
    """Hybrid phonetic retriever: lexicon/homophone substring + pykakasi reading & 1-mora fuzzy match."""
    exact_terms: set[str] = set()
    target_readings: set[str] = set()
    for c in profile.get("characters") or []:
        for k in ("canonical_ja", "surname_ja", "given_ja"):
            v = to_hiragana(str(c.get(k) or "").strip())
            if v and not (len(v) == 1 and "\u3040" <= v <= "\u309f"):
                exact_terms.add(v)
        for k in ("nicknames_ja", "asr_homophones_ja"):
            for raw_v in c.get(k) or []:
                v = to_hiragana(str(raw_v).strip())
                if len(v) >= 2:
                    exact_terms.add(v)
                    for suf in ("ちゃん", "さん", "くん", "たん"):
                        if v.endswith(suf) and len(v) - len(suf) >= 2:
                            exact_terms.add(v[: -len(suf)])
        for r in c.get("readings_hiragana") or []:
            rh = to_hiragana(str(r).strip())
            if len(rh) >= 2:
                target_readings.add(rh)

    matched_nos: list[int] = []
    for no, _ts, txt in srt_lines:
        h_line = to_hiragana(txt)
        hit = any(term in h_line for term in exact_terms)

        if not hit and target_readings:
            toks = kakasi_tokens_hira(txt)
            n_toks = len(toks)
            for i, (orig, thira) in enumerate(toks):
                if not thira or any(orig.startswith(sw) for sw in _STOP_ORIGS):
                    continue
                is_kanji_or_kata = any(
                    ("\u4e00" <= ch <= "\u9fff") or ("\u30a0" <= ch <= "\u30ff") for ch in orig
                )
                next_orig = toks[i + 1][0] if i + 1 < n_toks else ""
                followed_by_hon = any(next_orig.startswith(h) for h in _HONORIFICS) or any(
                    orig.endswith(h) for h in _HONORIFICS
                )

                stem_hira = thira
                for h in _HONORIFICS:
                    if stem_hira.endswith(h) and len(stem_hira) > len(h):
                        stem_hira = stem_hira[: -len(h)]
                        break

                for r in target_readings:
                    if stem_hira == r or (
                        len(r) >= 2 and r in stem_hira and (is_kanji_or_kata or followed_by_hon)
                    ):
                        hit = True
                        break
                    if (
                        (is_kanji_or_kata or followed_by_hon)
                        and len(stem_hira) >= 2
                        and abs(len(stem_hira) - len(r)) <= 1
                    ):
                        if len(r) == 2 and _levenshtein(stem_hira, r) <= 1 and stem_hira[0] == r[0]:
                            hit = True
                            break
                        if len(r) >= 3 and _levenshtein(stem_hira, r) <= 1:
                            hit = True
                            break
                if hit:
                    break

        if hit:
            matched_nos.append(no)

    if not matched_nos:
        return [], []

    by_no = {no: txt for no, _ts, txt in srt_lines}
    all_nos = [no for no, _ts, _txt in srt_lines]
    pos_of = {no: i for i, no in enumerate(all_nos)}
    intervals: list[tuple[int, int]] = []
    for no in matched_nos:
        p = pos_of[no]
        lo = max(0, p - radius)
        hi = min(len(all_nos) - 1, p + radius)
        if intervals and lo <= intervals[-1][1] + 1:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
        else:
            intervals.append((lo, hi))

    windows = [[(all_nos[i], by_no[all_nos[i]]) for i in range(lo, hi + 1)] for lo, hi in intervals]
    return matched_nos, windows


def allowed_replacement_targets(profile: Mapping[str, Any]) -> set[str]:
    allowed: set[str] = set()
    for c in profile.get("characters") or []:
        for k in ("canonical_ja", "surname_ja", "given_ja"):
            v = str(c.get(k) or "").strip()
            if v:
                allowed.add(v)
                for suf in ("ちゃん", "さん", "くん", "たん", "様"):
                    allowed.add(v + suf)
        for v in c.get("nicknames_ja") or []:
            s = str(v).strip()
            if s:
                allowed.add(s)
    return allowed


def format_translation_name_glossary(profile: Mapping[str, Any]) -> str:
    """Concise, conservative T3-v4 glossary injected into translation context."""
    chars = profile.get("characters") or []
    if not chars:
        return ""
    lines = [
        "Character & Name Glossary (use for consistent naming ONLY when a character is actually named):"
    ]
    for c in chars:
        c_ja = str(c.get("canonical_ja") or "").strip()
        if not c_ja:
            continue
        given_ja = str(c.get("given_ja") or "").strip()
        zh_full = str(c.get("canonical_zh_full") or c_ja).strip()
        zh_given = str(c.get("canonical_zh_given") or given_ja or zh_full).strip()
        zh_nick = str(c.get("canonical_zh_nickname") or zh_given).strip()
        nicks = ", ".join(str(x).strip() for x in (c.get("nicknames_ja") or []) if str(x).strip())
        line = (
            f"- {c_ja} -> Chinese full='{zh_full}', given='{zh_given}', "
            f"affectionate nickname (ちゃん/なーちゃん)='{zh_nick}'"
        )
        if nicks:
            line += f" (JP nicknames: {nicks})"
        lines.append(line)
    return "\n".join(lines) if len(lines) > 1 else ""


def _format_profile_for_ja_repair(profile: Mapping[str, Any]) -> str:
    chars = profile.get("characters") or []
    if not chars:
        return ""
    lines = ["Character Glossary:"]
    for c in chars:
        c_ja = c.get("canonical_ja", "")
        given_ja = c.get("given_ja", "")
        readings = ", ".join(c.get("readings_hiragana") or [])
        nicks = ", ".join(c.get("nicknames_ja") or [])
        homophones = ", ".join(c.get("asr_homophones_ja") or [])
        lines.append(
            f"- {c_ja} (given='{given_ja}', readings={readings}; valid nicknames={nicks}; "
            f"common ASR mishearings={homophones})"
        )
    return "\n".join(lines)


def _apply_validated_edits_to_srt(
    srt_path: Path,
    edits_by_line: Mapping[int, Sequence[tuple[str, str]]],
) -> int:
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"(\r?\n\r?\n)", raw)
    applied = 0
    out_parts: list[str] = []
    for part in parts:
        lines = part.splitlines()
        if len(lines) >= 3 and lines[0].strip().isdigit() and "-->" in lines[1]:
            no = int(lines[0].strip())
            if no in edits_by_line:
                body = "\n".join(lines[2:])
                new_body = body
                for old, new in edits_by_line[no]:
                    if old in new_body:
                        new_body = new_body.replace(old, new)
                if new_body != body:
                    applied += 1
                    part = "\n".join([lines[0], lines[1], new_body])
        out_parts.append(part)
    if applied > 0:
        tmp = srt_path.with_suffix(".srt.tmp")
        tmp.write_text("".join(out_parts), encoding="utf-8")
        os.replace(tmp, srt_path)
    return applied


def repair_japanese_srt_names(
    srt_path: Path,
    profile: Mapping[str, Any],
    *,
    title: str = "",
    plot: str = "",
    api_key: str = "",
    model: str = DEFAULT_NAME_MODEL,
    radius: int = 1,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _default_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[int, UsageAccumulator]:
    """Repair Whisper ASR kanji/phonetic name errors directly in *srt_path* using surgical span edits."""
    acc = UsageAccumulator(model=model)
    if not api_key or not srt_path.is_file() or not (profile.get("characters") or []):
        return 0, acc

    srt_lines = parse_srt_entries(srt_path.read_text(encoding="utf-8", errors="replace"))
    if not srt_lines:
        return 0, acc

    _matched, windows = retrieve_phonetic_candidates(srt_lines, profile, radius=radius)
    if not windows:
        return 0, acc

    # Split into chunks if a movie has very many candidate windows so output tokens stay safe
    max_lines_per_call = 220
    batches: list[list[list[tuple[int, str]]]] = []
    cur_batch: list[list[tuple[int, str]]] = []
    cur_len = 0
    for win in windows:
        if cur_batch and cur_len + len(win) > max_lines_per_call:
            batches.append(cur_batch)
            cur_batch = []
            cur_len = 0
        cur_batch.append(win)
        cur_len += len(win)
    if cur_batch:
        batches.append(cur_batch)

    allowed = allowed_replacement_targets(profile)
    sys_msg = (
        "You are a surgical Japanese ASR subtitle proofreader fixing ONLY character/actress name errors.\n"
        "DOMAIN FACT: In JAV, the lead actress's character almost always uses her NFO stage name / given name / "
        "nickname unless the plot explicitly assigns a completely unrelated character name.\n"
        "RULES:\n"
        "1. Whenever a line uses a phonetic homophone or 1-mora ASR mishearing referring to a Glossary character, "
        "emit a surgical span replacement {\"line\": <int>, \"old\": \"<exact wrong name substring>\", \"new\": \"<exact canonical name from Glossary>\"}.\n"
        "2. Unify wrong kanji / katakana variants of the actress's given name to the exact NFO spelling "
        "(e.g. for 未歩なな: 菜々/奈々/ナナ -> なな; for 石川澪: 美桜/美代/美也/美羽/美花/美亜/美桜花/ミオ -> 澪).\n"
        "3. KEEP valid affectionate nicknames (e.g. 'なーちゃん', 'なっちゃん', 'みーちゃん') as-is.\n"
        "4. NEVER touch non-name words, verbs, adjectives, kinship terms (お兄ちゃん/おじちゃん/先生), moans, "
        "punctuation, or other distinct characters.\n"
        "5. 'old' MUST be ONLY the wrong name substring (NOT the full sentence) and 'new' MUST be ONLY the canonical name/nickname.\n"
        "Return ONLY JSON: {\"edits\": [{\"line\": 69, \"old\": \"美桜\", \"new\": \"澪\"}]}"
    )

    glossary_txt = _format_profile_for_ja_repair(profile)
    edits_by_line: dict[int, list[tuple[str, str]]] = {}

    for batch_wins in batches:
        chunks_txt = [
            f"--- Window {idx} ---\n" + "\n".join(f"#{no}: {txt}" for no, txt in win)
            for idx, win in enumerate(batch_wins, start=1)
        ]
        user_msg = (
            f"{glossary_txt}\n\nMovie Title: {title[:160]}\nMovie Plot: {plot[:300]}\n\n"
            + "\n\n".join(chunks_txt)
        )
        data, usage = llm_call(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            api_key=api_key,
            model=model,
            temperature=0.0,
            max_tokens=2500,
        )
        acc.record(usage, now_fn=now_fn)
        for edit in data.get("edits") or []:
            if not isinstance(edit, dict):
                continue
            try:
                line_no = int(str(edit["line"]).lstrip("#").strip())
                old = str(edit["old"])
                new = str(edit["new"])
            except Exception:
                continue
            if not old or not new or old == new:
                continue
            # Deterministic Python guardrail: 'new' MUST be in the NFO canonical/nickname whitelist
            if new not in allowed:
                continue
            if len(old) > len(new) + 6:
                continue
            edits_by_line.setdefault(line_no, []).append((old, new))

    applied = _apply_validated_edits_to_srt(srt_path, edits_by_line) if edits_by_line else 0
    return applied, acc


def repair_and_build_glossary(
    srt_path: Path,
    actresses: Sequence[str],
    *,
    title: str = "",
    plot: str = "",
    cache: ActressProfileCache | None = None,
    api_key: str = "",
    model: str = DEFAULT_NAME_MODEL,
    marker_path: Path | None = None,
    llm_call: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = _default_deepseek_call,
    now_fn: Callable[[], datetime] = datetime.now,
) -> tuple[str, int, UsageAccumulator]:
    """Idempotently repair JA SRT names and build the T3-v4 translation name glossary.

    Returns ``(glossary_text, applied_ja_fixes, combined_usage)``.
    If *marker_path* already exists (e.g. translation retry), returns cached glossary without re-running repair.
    """
    combined = UsageAccumulator(model=model)
    if marker_path is not None and marker_path.is_file():
        try:
            saved = json.loads(marker_path.read_text(encoding="utf-8"))
            return str(saved.get("glossary") or ""), 0, combined
        except Exception:
            pass

    if not actresses or not api_key:
        return "", 0, combined

    profile, prof_usage = generate_or_get_profile(
        actresses,
        title=title,
        cache=cache,
        api_key=api_key,
        model=model,
        llm_call=llm_call,
        now_fn=now_fn,
    )
    applied, rep_usage = repair_japanese_srt_names(
        srt_path,
        profile,
        title=title,
        plot=plot,
        api_key=api_key,
        model=model,
        radius=1,
        llm_call=llm_call,
        now_fn=now_fn,
    )

    for src in (prof_usage, rep_usage):
        combined.requests += src.requests
        combined.peak_requests += src.peak_requests
        combined.offpeak_requests += src.offpeak_requests
        combined.prompt_tokens += src.prompt_tokens
        combined.cache_hit_tokens += src.cache_hit_tokens
        combined.cache_miss_tokens += src.cache_miss_tokens
        combined.output_tokens += src.output_tokens
        combined.reasoning_tokens += src.reasoning_tokens
        combined.total_tokens += src.total_tokens
        combined.cost_cny += src.cost_cny

    glossary = format_translation_name_glossary(profile)
    if marker_path is not None:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(
            json.dumps(
                {
                    "glossary": glossary,
                    "applied_ja_fixes": applied,
                    "usage": combined.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return glossary, applied, combined
