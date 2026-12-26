from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .name_glossary import _levenshtein, parse_srt_entries
from .story_polish import compress_ja_moan_walls, line_to_hira

DEFAULT_DUAL_ASR_MODEL = "kotoba-tech/kotoba-whisper-v2.0"
DEFAULT_DUAL_ASR_MARKER = ".kotoba.aligned.json"
DEFAULT_DUAL_ASR_ARCHIVE_SUBDIR = "asr_archive"
DEFAULT_DUAL_ASR_NAS_SUFFIX = ".dual_asr.json"
DUAL_ASR_SCHEMA_VERSION = 1
DEFAULT_DUAL_ASR_CER_THRESHOLD = 0.10
DEFAULT_DUAL_ASR_MIN_EDIT_DIST = 2

_PURE_MOAN_JA_RE = re.compile(
    r"^[あいうえおぁぃぅぇぉんっはひふへほやゆよわをらりるれろちゅぱぴぷぺぽぐむふぁー〜～…、。,\.\!\?？\s]+$"
)
_HIRA_ALNUM_RE = re.compile(r"[ぁ-んー0-9a-zA-Z]")
_TS_PAIR_RE = re.compile(
    r"(\d+):(\d+):(\d+),(\d+)\s+-->\s+(\d+):(\d+):(\d+),(\d+)"
)
_WHISPER_TS_SPAN_RE = re.compile(r"<\|(\d+\.\d+)\|>([^<]+)<\|(\d+\.\d+)\|>")
_WHISPER_ANY_TOKEN_RE = re.compile(r"<\|[^|]+\|>")

_KAKASI_INSTANCE: Any = None


def _get_kakasi() -> Any:
    global _KAKASI_INSTANCE
    if _KAKASI_INSTANCE is None:
        try:
            import pykakasi  # type: ignore[import-not-found]

            _KAKASI_INSTANCE = pykakasi.kakasi()
        except Exception:
            _KAKASI_INSTANCE = False
    return _KAKASI_INSTANCE if _KAKASI_INSTANCE is not False else None


def is_pure_moan_ja(text: str) -> bool:
    """Return True if a short Japanese line consists solely of moan/breath kana & punctuation."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return len(cleaned) <= 25 and bool(_PURE_MOAN_JA_RE.match(cleaned))


def parse_srt_ts_range(ts: str) -> tuple[float, float]:
    m = _TS_PAIR_RE.match((ts or "").strip())
    if not m:
        return 0.0, 0.0
    v = [int(x) for x in m.groups()]
    return (
        v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000.0,
        v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000.0,
    )


def _format_srt_sec(sec: float) -> str:
    ms_tot = max(0, int(round(sec * 1000.0)))
    hh, rem = divmod(ms_tot, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？\?!…])\s*")


def split_long_cues_on_pauses(
    entries: Sequence[tuple[int, str, str]],
    *,
    max_dur_sec: float = 4.0,
    min_sub_dur_sec: float = 0.8,
) -> list[tuple[int, str, str]]:
    """Split over-long multi-sentence Japanese cues (>max_dur_sec) on clear punctuation boundaries."""
    out: list[tuple[int, str, str]] = []
    for _no, ts, txt in entries:
        s0, s1 = parse_srt_ts_range(ts)
        dur = s1 - s0
        clean = (txt or "").strip()
        if dur <= max_dur_sec or len(clean) < 10:
            out.append((len(out) + 1, ts, clean))
            continue
        raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p.strip()]
        # Merge tiny fragments (< 3 chars) into neighbor
        parts: list[str] = []
        for p in raw_parts:
            if parts and len(p) < 3:
                parts[-1] = parts[-1] + p
            elif parts and len(parts[-1]) < 3:
                parts[-1] = parts[-1] + p
            else:
                parts.append(p)
        if len(parts) < 2 or (dur / len(parts)) < min_sub_dur_sec:
            out.append((len(out) + 1, ts, clean))
            continue
        tot_chars = sum(len(p) for p in parts)
        cur = s0
        for idx, p in enumerate(parts):
            if idx == len(parts) - 1:
                nxt = s1
            else:
                share = max(min_sub_dur_sec, dur * (len(p) / max(1, tot_chars)))
                nxt = min(s1 - min_sub_dur_sec * (len(parts) - 1 - idx), cur + share)
            out.append((len(out) + 1, f"{_format_srt_sec(cur)} --> {_format_srt_sec(nxt)}", p))
            cur = nxt
    return out


def normalize_hira(text: str) -> str:
    h = line_to_hira(text or "")
    return "".join(_HIRA_ALNUM_RE.findall(h))


def phonetic_distance_and_cer(a: str, b: str) -> tuple[int, float]:
    ha, hb = normalize_hira(a), normalize_hira(b)
    if not ha and not hb:
        return 0, 0.0
    if not ha or not hb:
        n = max(len(ha), len(hb))
        return n, 1.0
    dist = _levenshtein(ha, hb)
    return dist, dist / max(len(ha), len(hb))


def text_to_hira_with_map(text: str) -> tuple[str, list[int]]:
    """Convert Japanese text to normalized hiragana while mapping each hira char back to source offset."""
    kks = _get_kakasi()
    hira_chars: list[str] = []
    idx_map: list[int] = []
    if kks is None:
        for i, ch in enumerate(text):
            if _HIRA_ALNUM_RE.match(ch):
                hira_chars.append(ch)
                idx_map.append(i)
        return "".join(hira_chars), idx_map

    cursor = 0
    for item in kks.convert(text):
        orig = item.get("orig") or ""
        h = item.get("hira") or orig
        pos = text.find(orig, cursor) if orig else cursor
        if pos < 0:
            pos = cursor
        for i, ch in enumerate(h):
            if _HIRA_ALNUM_RE.match(ch):
                hira_chars.append(ch)
                o_off = pos + min(len(orig) - 1, int(i * len(orig) / max(1, len(h)))) if orig else pos
                idx_map.append(o_off)
        cursor = pos + len(orig)
    return "".join(hira_chars), idx_map


def extract_dialogue_windows(
    ja_entries: Sequence[tuple[int, str, str]],
    *,
    total_duration_sec: float,
    pad_sec: float = 1.0,
    merge_gap_sec: float = 5.0,
) -> list[tuple[float, float]]:
    """Extract merged non-moan dialogue windows (skipping silence & pure-moan scenes)."""
    if not ja_entries or total_duration_sec <= 0.0:
        return []
    dialogue_spans = [
        parse_srt_ts_range(ts)
        for _no, ts, txt in ja_entries
        if not is_pure_moan_ja(txt)
    ]
    if len(dialogue_spans) < 3:
        dialogue_spans = [parse_srt_ts_range(ts) for _no, ts, _txt in ja_entries]

    padded = sorted(
        (max(0.0, s - pad_sec), min(total_duration_sec, e + pad_sec))
        for s, e in dialogue_spans
        if e > s
    )
    if not padded:
        return []

    merged: list[list[float]] = [list(padded[0])]
    for s, e in padded[1:]:
        if s <= merged[-1][1] + merge_gap_sec:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= 0.4]


def slice_dialogue_windows_into_chunks(
    audio: Any,
    sr: int,
    windows: Sequence[tuple[float, float]],
    *,
    chunk_sec: float = 15.0,
    step_sec: float = 14.0,
    rms_floor: float = 0.003,
) -> list[tuple[float, float, Any]]:
    """Slice contiguous natural-audio dialogue windows into <=15s overlapping chunks (zero artificial packing)."""
    total_samples = len(audio)
    chunks: list[tuple[float, float, Any]] = []
    min_samples = max(1, int(0.5 * sr))

    for w0, w1 in windows:
        s_idx = max(0, int(w0 * sr))
        e_idx = min(total_samples, int(w1 * sr))
        if e_idx - s_idx < min_samples:
            continue
        win_len = (e_idx - s_idx) / sr
        if win_len <= chunk_sec:
            seg = audio[s_idx:e_idx]
            rms = float((seg ** 2).mean() ** 0.5)
            if rms > rms_floor:
                chunks.append((s_idx / sr, e_idx / sr, seg))
            continue

        pos = s_idx
        chunk_samples = int(chunk_sec * sr)
        step_samples = int(step_sec * sr)
        while pos < e_idx:
            end = min(e_idx, pos + chunk_samples)
            seg = audio[pos:end]
            if len(seg) >= min_samples:
                rms = float((seg ** 2).mean() ** 0.5)
                if rms > rms_floor:
                    chunks.append((pos / sr, end / sr, seg))
            if end >= e_idx:
                break
            pos += step_samples
    return chunks


def dedup_concat_chunks(chunks: Sequence[str]) -> str:
    """Concatenate overlapping kotoba chunks, stripping exact 2..20 char boundary repeats."""
    out = ""
    for raw in chunks:
        c = (raw or "").strip()
        if not c:
            continue
        if not out:
            out = c
            continue
        max_k = min(20, len(out), len(c))
        ov = 0
        for k in range(max_k, 1, -1):
            if out[-k:] == c[:k]:
                ov = k
                break
        out = (out + c[ov:]) if ov else (out + " " + c)
    return out


def align_kotoba_chunks_to_asr1(
    asr1_entries: Sequence[tuple[int, str, str]],
    kotoba_chunks: Sequence[tuple[float, float, str]],
    *,
    block_gap_sec: float = 10.0,
    max_block_cues: int = 15,
) -> list[dict[str, Any]]:
    """Anchor-Pinned Phonetic Sequence Alignment mapping continuous kotoba chunks 1-to-1 onto ASR1 cues."""
    if not asr1_entries:
        return []

    timed_a1 = [(no, ts, parse_srt_ts_range(ts), txt) for no, ts, txt in asr1_entries]
    blocks: list[list[tuple[int, str, tuple[float, float], str]]] = []
    cur: list[tuple[int, str, tuple[float, float], str]] = []
    for item in timed_a1:
        if cur and (item[2][0] - cur[-1][2][1] > block_gap_sec or len(cur) >= max_block_cues):
            blocks.append(cur)
            cur = []
        cur.append(item)
    if cur:
        blocks.append(cur)

    aligned: list[dict[str, Any]] = []
    for blk in blocks:
        t0 = blk[0][2][0] - 1.5
        t1 = blk[-1][2][1] + 1.5
        ov_k = [txt for ks, ke, txt in kotoba_chunks if ke >= t0 and ks <= t1 and txt.strip()]
        k_text = dedup_concat_chunks(ov_k)

        a1_hira_full = ""
        cue_hira_spans: list[tuple[int, int]] = []
        for _no, _ts, _rng, txt in blk:
            h, _ = text_to_hira_with_map(txt)
            st = len(a1_hira_full)
            a1_hira_full += h
            cue_hira_spans.append((st, len(a1_hira_full)))

        k_hira, k_map = text_to_hira_with_map(k_text)
        if not k_hira or not a1_hira_full:
            for no, ts, _rng, txt in blk:
                span = k_text[:80] if (k_text and len(blk) == 1) else ""
                dist, cer = phonetic_distance_and_cer(txt, span)
                aligned.append(
                    {"no": no, "ts": ts, "asr1": txt, "asr2": span, "edit_dist": dist, "cer": round(cer, 4)}
                )
            continue

        sm = difflib.SequenceMatcher(None, a1_hira_full, k_hira, autojunk=False)
        anchors: list[tuple[int, int]] = [(0, 0)]
        for ai, bi, n in sm.get_matching_blocks():
            if n >= 2:
                anchors.append((ai, bi))
                anchors.append((ai + n, bi + n))
        anchors.append((len(a1_hira_full), len(k_hira)))

        def _project(a_pos: int) -> int:
            for idx in range(len(anchors) - 1):
                a0, b0 = anchors[idx]
                a1, b1 = anchors[idx + 1]
                if a0 <= a_pos <= a1:
                    if a1 == a0:
                        return b0
                    return b0 + round((b1 - b0) * (a_pos - a0) / (a1 - a0))
            return len(k_hira)

        prev_char_end = 0
        for idx_c, (no, ts, _rng, txt) in enumerate(blk):
            ah0, ah1 = cue_hira_spans[idx_c]
            kh0 = _project(ah0)
            kh1 = _project(ah1)
            c0 = prev_char_end if idx_c > 0 else (k_map[min(kh0, len(k_map) - 1)] if k_map else 0)
            c1 = k_map[min(kh1, len(k_map) - 1)] if (kh1 < len(k_map)) else len(k_text)
            c0 = max(prev_char_end, min(c0, len(k_text)))
            c1 = max(c0, min(c1, len(k_text)))
            span_txt = k_text[c0:c1].strip()
            prev_char_end = c1
            dist, cer = phonetic_distance_and_cer(txt, span_txt)
            aligned.append(
                {"no": no, "ts": ts, "asr1": txt, "asr2": span_txt, "edit_dist": dist, "cer": round(cer, 4)}
            )
    return aligned


def select_dual_asr_diff_lines(
    aligned_items: Sequence[Mapping[str, Any]],
    *,
    cer_threshold: float = DEFAULT_DUAL_ASR_CER_THRESHOLD,
    min_edit_dist: int = DEFAULT_DUAL_ASR_MIN_EDIT_DIST,
) -> set[int]:
    """Return 1-based cue numbers where ASR1 and ASR2 meaningfully diverge phonetically."""
    diff_nos: set[int] = set()
    for it in aligned_items:
        try:
            no = int(it["no"])
        except Exception:
            continue
        a1 = str(it.get("asr1") or "").strip()
        a2 = str(it.get("asr2") or "").strip()
        if not a2 or a2 == a1:
            continue
        if is_pure_moan_ja(a1) and is_pure_moan_ja(a2):
            continue
        dist, cer = phonetic_distance_and_cer(a1, a2)
        if cer > cer_threshold and dist >= min_edit_dist:
            diff_nos.add(no)
    return diff_nos


def load_dual_asr_alignment(
    marker_path: Path,
    *,
    cer_threshold: float = DEFAULT_DUAL_ASR_CER_THRESHOLD,
    min_edit_dist: int = DEFAULT_DUAL_ASR_MIN_EDIT_DIST,
) -> tuple[dict[int, str], set[int]]:
    """Load `.kotoba.aligned.json` into `(asr2_by_no, diff_nos)`."""
    if not marker_path.is_file():
        return {}, set()
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, set()
    items = payload.get("items") if isinstance(payload, Mapping) else None
    if not isinstance(items, list):
        return {}, set()
    asr2_by_no: dict[int, str] = {}
    for it in items:
        if not isinstance(it, Mapping):
            continue
        try:
            no = int(it["no"])
        except Exception:
            continue
        a2 = str(it.get("asr2") or "").strip()
        if a2:
            asr2_by_no[no] = a2
    diff_nos = select_dual_asr_diff_lines(
        items, cer_threshold=cer_threshold, min_edit_dist=min_edit_dist
    )
    return asr2_by_no, diff_nos


def write_direct_dual_ja_srt(
    ja_srt_path: Path,
    output_path: Path,
    *,
    asr2_by_no: Mapping[int, str],
    diff_nos: set[int],
    speaker_tags: Mapping[int, str] | None = None,
) -> Path:
    """Write temporary Direct-Dual JA SRT (`ASR1 【別聴: ASR2】` on divergent lines) without mutating source JA SRT."""
    entries = parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace"))
    entries, _ = compress_ja_moan_walls(entries)
    stags = speaker_tags or {}
    blocks: list[str] = []
    for no, ts, txt in entries:
        line_txt = txt
        if no in diff_nos:
            a2 = (asr2_by_no.get(no) or "").strip()
            if a2 and a2 != line_txt:
                line_txt = f"{line_txt} 【別聴: {a2}】"
        tag = (stags.get(no) or "").strip()
        if tag and not line_txt.startswith("["):
            line_txt = f"[{tag}] {line_txt}"
        blocks.append(f"{no}\n{ts}\n{line_txt}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".srt.tmp")
    tmp.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    os.replace(tmp, output_path)
    return output_path


def build_dual_asr_command(
    wav_path: Path,
    ja_srt_path: Path,
    out_json_path: Path,
    *,
    model_id: str = DEFAULT_DUAL_ASR_MODEL,
    batch_size: int = 2,
    attn_implementation: str = "eager",
    python_executable: str | None = None,
) -> list[str]:
    """Build isolated subprocess command for Stage 1B GPU FP16 kotoba-whisper dialogue-window pass."""
    return [
        python_executable or sys.executable,
        "-m",
        "whisperjav.batch.dual_asr",
        "--wav",
        str(wav_path),
        "--ja-srt",
        str(ja_srt_path),
        "--out",
        str(out_json_path),
        "--model",
        str(model_id),
        "--batch-size",
        str(max(1, int(batch_size))),
        "--attn-implementation",
        str(attn_implementation or "eager"),
    ]


def build_dual_asr_archive_payload(
    asr1_entries: Sequence[tuple[int, str, str]],
    kotoba_spans: Sequence[tuple[float, float, str]],
    *,
    video_stem: str = "",
    asr1_model: str = "litagin/anime-whisper",
    model_id: str = DEFAULT_DUAL_ASR_MODEL,
    total_sec: float = 0.0,
    speech_sec: float = 0.0,
    windows: Sequence[tuple[float, float]] = (),
    chunks: int = 0,
    elapsed_sec: float = 0.0,
) -> dict[str, Any]:
    """Build self-contained Dual-ASR raw + aligned schema preserving both models' untouched outputs."""
    anime_raw = []
    for no, ts, txt in asr1_entries:
        s0, s1 = parse_srt_ts_range(ts)
        anime_raw.append(
            {"no": no, "ts": ts, "start": round(s0, 3), "end": round(s1, 3), "text": txt}
        )
    kotoba_raw = [
        {"start": round(float(s), 3), "end": round(float(e), 3), "text": str(t)}
        for s, e, t in kotoba_spans
    ]
    aligned_items = align_kotoba_chunks_to_asr1(asr1_entries, kotoba_spans)
    diff_nos = select_dual_asr_diff_lines(aligned_items)
    return {
        "schema_version": DUAL_ASR_SCHEMA_VERSION,
        "video_stem": video_stem,
        "asr1_model": asr1_model,
        "asr2_model": model_id,
        "model": model_id,
        "total_sec": round(float(total_sec), 1),
        "speech_sec": round(float(speech_sec), 1),
        "skipped_pct": round(100.0 * max(0.0, total_sec - speech_sec) / max(1.0, total_sec), 1)
        if total_sec > 0
        else 0.0,
        "windows": len(windows),
        "window_spans": [[round(float(a), 3), round(float(b), 3)] for a, b in windows],
        "chunks": int(chunks),
        "elapsed_sec": round(float(elapsed_sec), 2),
        "diff_count": len(diff_nos),
        "total_cues": len(aligned_items),
        "anime_whisper_raw": anime_raw,
        "kotoba_raw_spans": kotoba_raw,
        "items": aligned_items,
    }


def archive_dual_asr_artifact(
    source_json_path: Path | None,
    ja_srt_path: Path,
    archive_path: Path,
    *,
    video_stem: str = "",
    model_id: str = DEFAULT_DUAL_ASR_MODEL,
) -> Path | None:
    """Persist full Dual-ASR (or untouched anime-whisper) raw schema atomically into archive_path."""
    if not ja_srt_path.is_file() and (source_json_path is None or not source_json_path.is_file()):
        return None
    asr1_entries = (
        parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace"))
        if ja_srt_path.is_file()
        else []
    )
    anime_raw = []
    for no, ts, txt in asr1_entries:
        s0, s1 = parse_srt_ts_range(ts)
        anime_raw.append({"no": no, "ts": ts, "start": round(s0, 3), "end": round(s1, 3), "text": txt})

    payload: dict[str, Any] = {}
    if source_json_path is not None and source_json_path.is_file():
        try:
            loaded = json.loads(source_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = dict(loaded)
        except Exception:
            payload = {}

    if not payload:
        payload = build_dual_asr_archive_payload(
            asr1_entries,
            [],
            video_stem=video_stem or ja_srt_path.stem,
            model_id="",
        )
    else:
        payload.setdefault("schema_version", DUAL_ASR_SCHEMA_VERSION)
        payload.setdefault("video_stem", video_stem or ja_srt_path.stem)
        payload.setdefault("asr1_model", "litagin/anime-whisper")
        payload.setdefault("asr2_model", payload.get("model") or model_id)
        if not payload.get("anime_whisper_raw") and anime_raw:
            payload["anime_whisper_raw"] = anime_raw
        payload.setdefault("kotoba_raw_spans", [])

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, archive_path)
    return archive_path


def run_kotoba_dual_asr_worker(
    wav_path: Path,
    ja_srt_path: Path,
    out_json_path: Path,
    *,
    model_id: str = DEFAULT_DUAL_ASR_MODEL,
    batch_size: int = 2,
    chunk_sec: float = 15.0,
    step_sec: float = 14.0,
    attn_implementation: str = "eager",
) -> dict[str, Any]:
    """Run GPU FP16 kotoba-whisper-v2.0 (eager attn) ONLY on non-moan dialogue windows and align 1-to-1."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"WAV not found: {wav_path}")
    if not ja_srt_path.is_file():
        raise FileNotFoundError(f"JA SRT not found: {ja_srt_path}")

    asr1_entries = split_long_cues_on_pauses(
        parse_srt_entries(ja_srt_path.read_text(encoding="utf-8", errors="replace"))
    )
    video_stem = ja_srt_path.name.removesuffix(".ja.pass1.srt").removesuffix(".srt")
    if not asr1_entries:
        payload = build_dual_asr_archive_payload(
            [], [], video_stem=video_stem, model_id=model_id
        )
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, out_json_path)
        return payload

    # Heavy GPU imports stay strictly isolated inside the Stage 1B worker subprocess
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]
    from whisperjav.utils.logger import hide_weight_loading_bar, quiet_library_loggers

    quiet_library_loggers(debug=False)
    hide_weight_loading_bar()

    t_start = time.perf_counter()
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    total_sec = len(audio) / float(sr)

    windows = extract_dialogue_windows(asr1_entries, total_duration_sec=total_sec)
    speech_sec = sum(b - a for a, b in windows)
    chunks = slice_dialogue_windows_into_chunks(
        audio, sr, windows, chunk_sec=chunk_sec, step_sec=step_sec
    )

    kotoba_spans: list[tuple[float, float, str]] = []
    if chunks:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        processor = AutoProcessor.from_pretrained(model_id)
        if getattr(processor, "tokenizer", None) is not None:
            processor.tokenizer.clean_up_tokenization_spaces = False
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation=attn_implementation or "eager",
        ).to(device)
        model.eval()
        # Avoid transformers WhisperGenerationMixin warning flood:
        # Whisper's generate() calls _prepare_generation_config() (which populates max_length=20
        # even when cleared) before calling super().generate(), triggering
        # "Both max_new_tokens and max_length seem to have been set" on every batch.
        # Using explicit max_length (with max_new_tokens=None) avoids both warnings cleanly.
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_new_tokens = None

        with torch.inference_mode():
            for i in range(0, len(chunks), max(1, batch_size)):
                batch = chunks[i : i + max(1, batch_size)]
                inputs = processor(
                    [b[2] for b in batch],
                    sampling_rate=sr,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                feats = inputs.input_features.to(device, dtype=dtype)
                gen_kwargs: dict[str, Any] = {
                    "language": "ja",
                    "task": "transcribe",
                    "return_timestamps": True,
                    "max_length": 260,
                    "condition_on_prev_tokens": False,
                    "no_repeat_ngram_size": 4,
                }
                attn_mask = getattr(inputs, "attention_mask", None)
                if attn_mask is not None:
                    gen_kwargs["attention_mask"] = attn_mask.to(device)
                gen_ids = model.generate(feats, **gen_kwargs)
                decoded = processor.batch_decode(
                    gen_ids,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for (t_base, t_lim, _seg), raw_txt in zip(batch, decoded):
                    pairs = _WHISPER_TS_SPAN_RE.findall(raw_txt)
                    if pairs:
                        for s_rel, txt, e_rel in pairs:
                            txt_c = _WHISPER_ANY_TOKEN_RE.sub("", txt).strip()
                            if not txt_c:
                                continue
                            t_s = t_base + float(s_rel)
                            t_e = min(t_lim, t_base + float(e_rel))
                            if t_e <= t_s:
                                t_e = min(t_lim, t_s + 1.0)
                            kotoba_spans.append((t_s, t_e, txt_c))
                    else:
                        txt_c = _WHISPER_ANY_TOKEN_RE.sub("", raw_txt).strip()
                        if txt_c:
                            kotoba_spans.append((t_base, t_lim, txt_c))

    elapsed = time.perf_counter() - t_start
    payload = build_dual_asr_archive_payload(
        asr1_entries,
        kotoba_spans,
        video_stem=video_stem,
        model_id=model_id,
        total_sec=total_sec,
        speech_sec=speech_sec,
        windows=windows,
        chunks=len(chunks),
        elapsed_sec=elapsed,
    )
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_json_path)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1B Dual-ASR worker: GPU FP16 kotoba-whisper on non-moan dialogue windows."
    )
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--ja-srt", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_DUAL_ASR_MODEL)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--attn-implementation", default="eager", choices=("eager", "sdpa"))
    args = parser.parse_args(argv)

    result = run_kotoba_dual_asr_worker(
        args.wav,
        args.ja_srt,
        args.out,
        model_id=args.model,
        batch_size=args.batch_size,
        attn_implementation=args.attn_implementation,
    )
    print(
        f"[Dual-ASR] {args.ja_srt.stem}: {result['windows']} 对话窗 "
        f"({result['speech_sec']:.0f}s/{result['total_sec']:.0f}s, 跳过 {result['skipped_pct']:.1f}% 静音/喘息) | "
        f"{result['chunks']} 块耗时 {result['elapsed_sec']:.1f}s | 音节差异 {result['diff_count']}/{result['total_cues']} 句"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
