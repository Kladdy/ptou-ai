"""End-to-end test against examples/test.mp3 (needs the model, so marked slow)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ptou_ai.cli import main

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "test.mp3"


@pytest.mark.slow
@pytest.mark.skipif(not EXAMPLE.is_file(), reason="examples/test.mp3 is missing")
def test_cli_transcribes_example(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "transcribe",
            str(EXAMPLE),
            "--model",
            "tiny",
            "--language",
            "sv",
            "-o",
            str(tmp_path),
            "-q",
        ]
    )

    assert exit_code == 0
    written = tmp_path / "test.txt"
    assert written.is_file()
    assert len(written.read_text(encoding="utf-8").split()) > 20
    assert str(written) in capsys.readouterr().out
