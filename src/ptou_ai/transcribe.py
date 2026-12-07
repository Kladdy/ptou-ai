"""Speech-to-text transcription for podcast episodes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

DEFAULT_LANGUAGE: Final = "sv"
DEFAULT_MODEL: Final = "large-v3-turbo"
"""Whisper model used when none is given: close to `large-v3` quality, several times faster."""

SUPPORTED_SUFFIXES: Final = frozenset(
    {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus", ".aac", ".mp4", ".mka"}
)
"""Audio containers whisper/ffmpeg can decode. Checked for typos, not enforced by ffmpeg."""

#: Accepted spellings for the transcription language, mapped to ISO-639-1 codes.
#: ``None`` means "let whisper detect the language".
LANGUAGE_ALIASES: Final[dict[str, str | None]] = {
    "sv": "sv",
    "swe": "sv",
    "svenska": "sv",
    "swedish": "sv",
    "en": "en",
    "eng": "en",
    "engelska": "en",
    "english": "en",
    "auto": None,
    "detect": None,
}

FORMATS: Final = ("txt", "srt", "vtt", "json")


class TranscriptionError(RuntimeError):
    """Raised when an episode cannot be transcribed."""


@dataclass(frozen=True, slots=True)
class Segment:
    """A single transcribed chunk with timing information."""

    start: float
    end: float
    text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", self.text.strip())


@dataclass(slots=True)
class Transcript:
    """A finished transcription of one episode."""

    source: Path
    language: str | None
    language_probability: float | None
    duration: float
    model: str
    segments: list[Segment] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Plain text, one paragraph per pause longer than :data:`PARAGRAPH_GAP`."""
        paragraphs: list[str] = []
        current: list[str] = []
        previous_end = 0.0
        for segment in self.segments:
            if current and segment.start - previous_end >= PARAGRAPH_GAP:
                paragraphs.append(_join(current))
                current = []
            current.append(segment.text)
            previous_end = segment.end
        if current:
            paragraphs.append(_join(current))
        return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


PARAGRAPH_GAP: Final = 1.5
"""Seconds of silence that start a new paragraph in the plain text output."""


def resolve_language(value: str | None) -> str | None:
    """Normalise a user supplied language (``sv``, ``svenska``, ``english``, ...).

    Returns the ISO-639-1 code, or ``None`` for auto-detection.
    """
    if value is None:
        return DEFAULT_LANGUAGE
    key = value.strip().lower()
    if key in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[key]
    if 2 <= len(key) <= 3 and key.isalpha():
        # Any other ISO-639-1/2 code whisper knows about is passed through as-is.
        return key
    valid = ", ".join(sorted(k for k in LANGUAGE_ALIASES if k.isalpha()))
    raise TranscriptionError(
        f"Unknown language {value!r}. Use one of: {valid}, or a two letter code."
    )


def transcribe(
    audio_path: str | Path,
    *,
    language: str | None = DEFAULT_LANGUAGE,
    model: str = DEFAULT_MODEL,
    device: str = "auto",
    compute_type: str = "default",
    beam_size: int = 5,
    vad_filter: bool = True,
    initial_prompt: str | None = None,
    on_segment: Callable[[Segment], None] | None = None,
    on_progress: Callable[[float, float], None] | None = None,
) -> Transcript:
    """Transcribe an audio file.

    Args:
        audio_path: Path to the episode (mp3, m4a, wav, ...).
        language: Language code/alias, or ``"auto"`` to detect it.
        model: faster-whisper model name (``tiny`` .. ``large-v3``, ``large-v3-turbo``).
        device: ``auto``, ``cpu`` or ``cuda``.
        compute_type: ``default``, ``int8``, ``float16``, ``int8_float16``, ...
        beam_size: Beam width; higher is more accurate and slower.
        vad_filter: Drop silence/music-only spans (recommended for spoken word).
        initial_prompt: Optional vocabulary hint, e.g. host and guest names.
        on_segment: Called for every decoded segment as it becomes available.
        on_progress: Called with ``(processed_seconds, total_seconds)`` per segment.

    Raises:
        TranscriptionError: If the file is missing or the model cannot run.
    """
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise TranscriptionError(f"No such audio file: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise TranscriptionError(
            f"Unsupported audio format {path.suffix!r}. Supported: {supported}"
        )

    code = resolve_language(language)

    whisper_model = _load_model(model, device=device, compute_type=compute_type)
    try:
        segments_iter, info = whisper_model.transcribe(
            str(path),
            language=code,
            beam_size=beam_size,
            vad_filter=vad_filter,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        duration = float(info.duration)
        segments: list[Segment] = []
        for raw in segments_iter:
            segment = Segment(start=float(raw.start), end=float(raw.end), text=raw.text)
            if not segment.text:
                continue
            segments.append(segment)
            if on_segment is not None:
                on_segment(segment)
            if on_progress is not None:
                on_progress(min(segment.end, duration), duration)
    except TranscriptionError:
        raise
    except Exception as exc:
        # Surface any backend failure (missing ffmpeg, corrupt file, OOM, ...) as our own error.
        raise TranscriptionError(f"Transcription of {path.name} failed: {exc}") from exc

    if not segments:
        raise TranscriptionError(f"Whisper produced no speech for {path.name}.")

    return Transcript(
        source=path,
        language=info.language,
        language_probability=float(info.language_probability),
        duration=duration or max(s.end for s in segments),
        model=model,
        segments=segments,
    )


def _load_model(model: str, *, device: str, compute_type: str) -> WhisperModel:
    """Load (or download) a whisper model, turning backend errors into our own."""
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(model, device=device, compute_type=compute_type)
    except Exception as exc:
        raise TranscriptionError(
            f"Could not load whisper model {model!r} on {device} ({compute_type}): {exc}"
        ) from exc


def _join(parts: list[str]) -> str:
    """Glue whisper segments into readable text without stray spaces before punctuation."""
    text = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not text or part[0] in ",.!?;:%)":
            text += part
        else:
            text += " " + part
    return text
