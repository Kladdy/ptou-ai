"""Serialise a :class:`~ptou_ai.transcribe.Transcript` to files on disk."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Final

from ptou_ai.transcribe import FORMATS, Segment, Transcript


def to_txt(transcript: Transcript) -> str:
    """Plain text with paragraph breaks on long pauses."""
    return transcript.text


def to_srt(transcript: Transcript) -> str:
    """SubRip subtitles."""
    blocks = []
    for index, segment in enumerate(transcript.segments, start=1):
        start = _timestamp(segment.start, separator=",")
        end = _timestamp(segment.end, separator=",")
        blocks.append(f"{index}\n{start} --> {end}\n{segment.text}\n")
    return "\n".join(blocks)


def to_vtt(transcript: Transcript) -> str:
    """WebVTT subtitles."""
    blocks = ["WEBVTT\n"]
    for segment in transcript.segments:
        start = _timestamp(segment.start, separator=".")
        end = _timestamp(segment.end, separator=".")
        blocks.append(f"{start} --> {end}\n{segment.text}\n")
    return "\n".join(blocks)


def to_json(transcript: Transcript) -> str:
    """Machine readable transcript: metadata, segments and full text."""
    payload = {
        "source": str(transcript.source),
        "language": transcript.language,
        "language_probability": transcript.language_probability,
        "duration": round(transcript.duration, 3),
        "model": transcript.model,
        "text": transcript.text,
        "segments": [asdict(segment) for segment in transcript.segments],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


FORMATTERS: Final[dict[str, Callable[[Transcript], str]]] = {
    "txt": to_txt,
    "srt": to_srt,
    "vtt": to_vtt,
    "json": to_json,
}


def render(transcript: Transcript, fmt: str) -> str:
    """Render ``transcript`` in ``fmt`` (one of :data:`ptou_ai.transcribe.FORMATS`)."""
    try:
        return FORMATTERS[fmt](transcript)
    except KeyError:
        raise ValueError(f"Unknown format {fmt!r}. Choose from: {', '.join(FORMATS)}") from None


def resolve_targets(output: str | Path, stem: str, formats: list[str]) -> dict[str, Path]:
    """Work out which file to write for each requested format.

    ``output`` is treated as a single file only when it has a recognised suffix and exactly one
    format was requested; otherwise it is treated as a directory.
    """
    path = Path(output).expanduser()
    if len(formats) == 1 and path.suffix.lstrip(".").lower() in FORMATS:
        return {formats[0]: path}
    return {fmt: path / f"{stem}.{fmt}" for fmt in formats}


def write_transcript(transcript: Transcript, output: str | Path, formats: list[str]) -> list[Path]:
    """Write ``transcript`` to ``output`` in every requested format and return the written paths."""
    stem = transcript.source.stem
    written: list[Path] = []
    for fmt, target in resolve_targets(output, stem, formats).items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(transcript, fmt), encoding="utf-8")
        written.append(target)
    return written


def _timestamp(seconds: float, *, separator: str = ",") -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{ms:03d}"


__all__ = [
    "FORMATTERS",
    "Segment",
    "render",
    "resolve_targets",
    "to_json",
    "to_srt",
    "to_txt",
    "to_vtt",
    "write_transcript",
]
