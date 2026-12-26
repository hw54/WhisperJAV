from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from .models import BatchOptions

SECRET_FLAGS = {"--api-key", "--translate-api-key"}

QWEN_PARAMS = {
    "framer": "vad-grouped",
    "generator_backend": "anime-whisper",
    "timestamp_mode": "vad_only",
    "assembly_cleaner": "passthrough",
    "stepdown": False,
    "max_group_duration": 3.5,
    "chunk_threshold": 0.35,
    "max_speech_duration": 3.5,
    "regroup_mode": "sentence_only",
}


def build_asr_command(
    video_path: Path,
    options: BatchOptions,
    *,
    output_dir: Path | str | None = None,
) -> list[str]:
    resolved_output_dir = str(output_dir) if output_dir is not None else "source"
    command = [
        sys.executable,
        "-u",
        "-m",
        "whisperjav.main",
        str(video_path),
        "--ensemble",
        "--ensemble-serial",
        "--pass1-pipeline",
        "qwen",
        "--pass1-sensitivity",
        "aggressive",
        "--pass1-qwen-params",
        json.dumps(QWEN_PARAMS, separators=(",", ":")),
        "--pass1-scene-detector",
        "semantic",
        "--pass1-speech-segmenter",
        "whisperseg",
        "--pass1-model",
        "litagin/anime-whisper",
        "--merge-strategy",
        "pass1_primary",
        "--output-dir",
        resolved_output_dir,
        "--subs-language",
        "native",
        "--language",
        "japanese",
    ]
    if options.stream:
        command.append("--stream")
    if options.debug:
        command.append("--debug")
    if options.accept_cpu_mode:
        command.append("--accept-cpu-mode")
    return command


def build_translation_command(
    japanese_srt: Path,
    options: BatchOptions,
    *,
    actresses: list[str] | tuple[str, ...] = (),
    movie_title: str | None = None,
    movie_plot: str | None = None,
    movie_tags: list[str] | tuple[str, ...] = (),
    name_glossary: str | None = None,
    story_guide: str | None = None,
    output_path: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m",
        "whisperjav.translate.cli",
        "-i",
        str(japanese_srt),
        "--provider",
        "deepseek",
        "--source",
        "japanese",
        "--target",
        "chinese",
        "--tone",
        "contextual",
        "--model",
        "deepseek-flash",
        "--temperature",
        "0.4",
        "--no-preprocess",
    ]
    if output_path is not None:
        command.extend(["-o", str(output_path)])
    actress_context = options.actress or ", ".join(actresses)
    if actress_context:
        command.extend(["--actress", actress_context])
    if movie_title:
        command.extend(["--movie-title", movie_title])
    if movie_plot:
        command.extend(["--movie-plot", movie_plot])
    if movie_tags:
        command.extend(["--movie-tags", ", ".join(movie_tags)])
    if name_glossary:
        command.extend(["--name-glossary", name_glossary])
    if story_guide:
        command.extend(["--story-guide", story_guide])
    if options.stream:
        command.append("--stream")
    if options.debug:
        command.append("--debug")
    return command


def build_translation_env(
    options: BatchOptions,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(base_env or {})
    if options.translate_api_key:
        env["DEEPSEEK_API_KEY"] = options.translate_api_key
    return env


def expected_translation_path(japanese_srt: Path) -> Path:
    stem = japanese_srt.stem
    parts = stem.split(".")
    if len(parts) > 1 and parts[-1] in {"japanese", "english", "ja", "en", "jp"}:
        stem = ".".join(parts[:-1])
    return japanese_srt.with_name(f"{stem}.chinese.srt")


def redact_command(command: list[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for part in command:
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        flag, separator, _value = part.partition("=")
        if separator and flag in SECRET_FLAGS:
            redacted.append(f"{flag}=<redacted>")
            continue
        redacted.append(part)
        if part in SECRET_FLAGS:
            redact_next = True
    return redacted
