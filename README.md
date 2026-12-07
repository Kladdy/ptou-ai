# På tal om universum — AI tooling

Tooling for the podcast **På tal om universum**: transcription, episode titles and
descriptions, and prompts for text-to-image models that generate episode artwork.

Everything runs locally; no audio leaves your machine.

## Requirements

- [uv](https://docs.astral.sh/uv/) (manages Python, dependencies and the virtualenv)
- `ffmpeg` on `PATH` (decodes mp3/m4a/…; `brew install ffmpeg`)

## Setup

```bash
uv sync              # create .venv and install dependencies
uv run ptou --help
```

## Transcribe an episode

```bash
# Swedish (default) -> transcripts/<episode>.txt
uv run ptou transcribe examples/test.mp3

# English, with subtitles and the machine readable JSON as well
uv run ptou transcribe avsnitt-42.mp3 --language en --format txt,srt,vtt,json

# Write to one specific file
uv run ptou transcribe avsnitt-42.mp3 -o out/avsnitt-42.txt

# Better spelling of recurring names/jargon
uv run ptou transcribe avsnitt-42.mp3 --initial-prompt "På tal om universum, Viktor, Anna, mörk materia"

# Let whisper detect the language
uv run ptou transcribe avsnitt-42.mp3 --language auto
```

Options worth knowing:

| Flag | Default | Meaning |
| --- | --- | --- |
| `-l, --language` | `sv` | `sv`/`svenska`/`swedish`, `en`/`engelska`/`english`, `auto`, or any ISO-639 code |
| `-o, --output` | `transcripts/` | directory, or a single file when combined with one `--format` |
| `-f, --format` | `txt` | `txt`, `srt`, `vtt`, `json`, comma separated, or `all` |
| `-m, --model` | `large-v3-turbo` | `tiny` … `large-v3`; bigger = better and slower |
| `--device` | `auto` | `cpu` or `cuda` |
| `--compute-type` | `default` | `int8` runs ~40% faster on CPU with a negligible accuracy trade-off; `float16` on CUDA |
| `--beam-size` | `5` | beam width |
| `--no-vad` | off | keep silence/music instead of filtering it |
| `-v, --verbose` | off | stream segments with timestamps |
| `-q, --quiet` | off | only print written paths |

The model is downloaded from Hugging Face on first use and cached in `~/.cache/huggingface`.
On Apple silicon `large-v3-turbo` transcribes roughly an hour of audio in a few minutes;
`--model small` is a good fast preview. For an hour-long episode on a laptop CPU, add
`--compute-type int8` and expect ~3–5x realtime.

### Output formats

- `txt` — readable transcript, one paragraph per pause longer than 1.5 s (best input for the
  title/description and image-prompt steps)
- `srt` / `vtt` — subtitles for video or web players
- `json` — metadata, full text and every timed segment

## Notes

- `--device mps` (Apple Metal) is experimental in CTranslate2; on this machine it was faster
  but intermittently crashed (`error: Transcription of … failed: vector`). Stick to the CPU
  default, which is stable.
- `av` is pinned to `<19` because `faster-whisper` passes `metadata_errors=` to `av.open()`,
  a keyword PyAV 19 removed.
- `condition_on_previous_text` is disabled so long episodes cannot get stuck in whisper's
  repetition loops.

## Development

```bash
uv run ruff format .        # format
uv run ruff check --fix .   # lint
uv run ty check             # type check
uv run pytest               # fast tests (no model needed)
uv run pytest -m slow       # end-to-end test on examples/test.mp3
```

## Layout

```
src/ptou_ai/
  cli.py         # argparse CLI: `ptou transcribe ...`
  transcribe.py  # whisper backend, language handling, Transcript/Segment models
  export.py      # txt / srt / vtt / json writers
tests/           # unit tests + slow end-to-end test
examples/        # sample audio
```

## Roadmap

- [x] Transcription to file
- [ ] Episode title + description generation
- [ ] Text-to-image prompt generation for episode artwork
