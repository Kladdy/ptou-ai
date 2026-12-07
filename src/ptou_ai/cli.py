"""Command line interface for the På tal om universum tooling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ptou_ai import __version__
from ptou_ai.export import write_transcript
from ptou_ai.transcribe import (
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    FORMATS,
    Segment,
    Transcript,
    TranscriptionError,
    transcribe,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ptou",
        description="AI tooling for the podcast På tal om universum.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    t = subparsers.add_parser(
        "transcribe",
        help="Transcribe an episode audio file to text.",
        description=(
            "Transcribe an episode with whisper (running locally) and write the result to disk. "
            f"Defaults to language {DEFAULT_LANGUAGE!r} and the {DEFAULT_MODEL!r} model."
        ),
    )
    t.add_argument("audio", type=Path, help="Path to the episode audio file (mp3, m4a, wav, ...).")
    t.add_argument(
        "-l",
        "--language",
        default=DEFAULT_LANGUAGE,
        help="Spoken language: sv/svenska/swedish, en/engelska/english, auto, or any ISO-639 code. "
        f"Default: {DEFAULT_LANGUAGE}",
    )
    t.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("transcripts"),
        help="Output file (single format) or directory. Default: transcripts/",
    )
    t.add_argument(
        "-f",
        "--format",
        dest="formats",
        default="txt",
        help=f"Output formats, comma separated ({', '.join(FORMATS)}) or 'all'. Default: txt",
    )
    t.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Whisper model: tiny, base, small, medium, large-v3, large-v3-turbo. "
            f"Default: {DEFAULT_MODEL}"
        ),
    )
    t.add_argument("--device", default="auto", help="auto, cpu or cuda. Default: auto")
    t.add_argument(
        "--compute-type",
        default="default",
        help="default, int8, float16, int8_float16, ... Default: default",
    )
    t.add_argument("--beam-size", type=int, default=5, help="Beam width. Default: 5")
    t.add_argument(
        "--initial-prompt",
        default=None,
        help="Vocabulary hint (names, jargon) to improve spelling of recurring words.",
    )
    t.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable voice activity detection (keep silence and music).",
    )
    t.add_argument("-q", "--quiet", action="store_true", help="Only print the written file paths.")
    t.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print segments as they are transcribed and include the preview text.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "transcribe":
        return _cmd_transcribe(args)
    raise AssertionError(f"Unhandled command {args.command!r}")  # pragma: no cover


def _cmd_transcribe(args: argparse.Namespace) -> int:
    formats = _parse_formats(args.formats)
    reporter = _Reporter(quiet=args.quiet, verbose=args.verbose)
    try:
        transcript = transcribe(
            args.audio,
            language=args.language,
            model=args.model,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=not args.no_vad,
            initial_prompt=args.initial_prompt,
            on_segment=reporter.segment if args.verbose else None,
            on_progress=reporter.progress,
        )
        reporter.finish()
        written = write_transcript(transcript, args.output, formats)
    except TranscriptionError as exc:
        reporter.finish()
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(_summary(transcript), file=sys.stderr if not args.quiet else sys.stdout)
    for path in written:
        print(path)
    if args.verbose:
        print("\n--- preview ---", file=sys.stderr)
        print(_preview(transcript), file=sys.stderr)
    return 0


def _parse_formats(value: str) -> list[str]:
    requested = [f.strip().lower() for f in value.split(",") if f.strip()]
    if not requested:
        return ["txt"]
    if "all" in requested:
        return list(FORMATS)
    unknown = [f for f in requested if f not in FORMATS]
    if unknown:
        raise SystemExit(
            f"error: unknown format(s) {', '.join(unknown)}. Choose from: {', '.join(FORMATS)}"
        )
    return list(dict.fromkeys(requested))


def _summary(transcript: Transcript) -> str:
    language = transcript.language or "?"
    if transcript.language_probability is not None:
        language += f" ({transcript.language_probability:.0%})"
    words = len(transcript.text.split())
    return (
        f"\n{transcript.source.name}: {_clock(transcript.duration)} audio, "
        f"{words} words, language {language}, model {transcript.model}"
    )


def _preview(transcript: Transcript, limit: int = 500) -> str:
    text = " ".join(transcript.text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def _clock(seconds: float) -> str:
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class _Reporter:
    """Live progress on stderr for interactive runs."""

    def __init__(self, *, quiet: bool, verbose: bool) -> None:
        self.quiet = quiet
        self.verbose = verbose
        self._tty = sys.stderr.isatty()

    def progress(self, processed: float, total: float) -> None:
        if self.quiet or self.verbose or not self._tty or total <= 0:
            return
        share = min(processed / total, 1.0)
        bar = "█" * round(share * 24)
        sys.stderr.write(f"\r  {bar:<24} {share:5.1%}  {_clock(processed)} / {_clock(total)}")
        sys.stderr.flush()

    def segment(self, segment: Segment) -> None:
        if self.quiet:
            return
        print(f"[{_clock(segment.start)}] {segment.text}", file=sys.stderr)

    def finish(self) -> None:
        if not self.quiet and self._tty and not self.verbose:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
