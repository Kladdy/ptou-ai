"""Tests that do not need a whisper model."""

from __future__ import annotations

from pathlib import Path

import pytest

from ptou_ai.export import render, resolve_targets, write_transcript
from ptou_ai.transcribe import Segment, Transcript, TranscriptionError, resolve_language


def make_transcript() -> Transcript:
    return Transcript(
        source=Path("avsnitt-42.mp3"),
        language="sv",
        language_probability=0.99,
        duration=12.5,
        model="small",
        segments=[
            Segment(start=0.0, end=2.0, text=" Välkomna till På tal om universum."),
            Segment(start=2.0, end=4.5, text=" Idag pratar vi om mörk materia."),
            Segment(start=9.0, end=11.0, text=" Det var allt för idag."),
        ],
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "sv"),
        ("sv", "sv"),
        ("Svenska", "sv"),
        ("swedish", "sv"),
        ("en", "en"),
        ("English", "en"),
        ("auto", None),
        ("de", "de"),
    ],
)
def test_resolve_language(value: str | None, expected: str | None) -> None:
    assert resolve_language(value) == expected


def test_resolve_language_rejects_garbage() -> None:
    with pytest.raises(TranscriptionError, match="Unknown language"):
        resolve_language("klingon please")


def test_text_groups_paragraphs_on_pauses() -> None:
    text = make_transcript().text
    assert text.count("\n\n") == 1
    assert "universum. Idag" in text
    assert text.endswith("\n")


def test_txt_output() -> None:
    assert render(make_transcript(), "txt").startswith("Välkomna till")


def test_srt_output() -> None:
    srt = render(make_transcript(), "srt")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:02,000\n")
    assert "\n3\n00:00:09,000 --> 00:00:11,000\n" in srt


def test_vtt_output() -> None:
    vtt = render(make_transcript(), "vtt")
    assert vtt.startswith("WEBVTT")
    assert "00:00:02.000 --> 00:00:04.500" in vtt


def test_json_output_roundtrip() -> None:
    import json

    payload = json.loads(render(make_transcript(), "json"))
    assert payload["language"] == "sv"
    assert payload["segments"][1]["text"] == "Idag pratar vi om mörk materia."
    assert payload["text"].startswith("Välkomna")


def test_render_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="Unknown format"):
        render(make_transcript(), "docx")


def test_single_file_output_uses_suffix(tmp_path: Path) -> None:
    target = tmp_path / "out" / "episod.srt"
    written = write_transcript(make_transcript(), target, ["srt"])
    assert written == [target]
    assert target.read_text(encoding="utf-8").startswith("1\n")


def test_directory_output_writes_one_file_per_format(tmp_path: Path) -> None:
    written = write_transcript(make_transcript(), tmp_path, ["txt", "json"])
    assert {p.name for p in written} == {"avsnitt-42.txt", "avsnitt-42.json"}
    assert all(p.is_file() for p in written)


def test_resolve_targets_prefers_directory_for_multiple_formats(tmp_path: Path) -> None:
    targets = resolve_targets(tmp_path / "ep.txt", "ep", ["txt", "srt"])
    assert targets["txt"] == tmp_path / "ep.txt" / "ep.txt"


def test_missing_file_is_reported(tmp_path: Path) -> None:
    from ptou_ai.transcribe import transcribe

    with pytest.raises(TranscriptionError, match="No such audio file"):
        transcribe(tmp_path / "nope.mp3")


def test_unsupported_extension_is_reported(tmp_path: Path) -> None:
    from ptou_ai.transcribe import transcribe

    bogus = tmp_path / "notes.md"
    bogus.write_text("hej", encoding="utf-8")
    with pytest.raises(TranscriptionError, match="Unsupported audio format"):
        transcribe(bogus)
