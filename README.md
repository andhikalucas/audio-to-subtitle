# audio-to-subtitle (`a2s`)

A general-purpose, local-first subtitle pipeline built for **both AI agents and humans**.

Turn any audio or video recording into clean, balanced, accurately timed `.srt` or `.vtt` subtitles—with confidence-based review, optional reference-script diffing, layered glossary memory across projects, forced alignment, and a timing QA report.

## Why Not Naive Whisper-to-SRT?

1. **Cached transcription + layered glossary prompting**: Injects canonical domain terms into Whisper's `initial_prompt` so proper nouns and acronyms are transcribed accurately on the first pass.
2. **Review only what's uncertain**: Automatically flags low-confidence word spans, known misrecognitions from your glossaries, and optional `--script` diffs into `review/uncertain.yaml`—with optional short WAV probe clips (`--probes`).
3. **Strict exact-count corrections**: Approved fixes fail loudly if they don't match the expected number of times, preventing silent errors.
4. **Glossary memory that compounds**: Mark recurring fixes `remember: true` and promote them to your project, domain profile, or global glossary.
5. **Cached forced alignment + QA report**: Aligns the approved transcript, patches collapsed/stretched words using first-pass timings, wraps balanced 2-line captions, inserts `[unclear]` cues on audio bursts, and writes `output/timing_report.txt`.

## Prerequisites

- **Python 3.10–3.12** (recommended for prebuilt `faster-whisper` / `torch` wheels)
- **`ffmpeg`** installed and on your `PATH` (e.g., `brew install ffmpeg` on macOS, `apt install ffmpeg` on Linux)

## Install

Using `uv` (recommended):

```bash
uv tool install git+https://github.com/<your-username>/audio-to-subtitle.git
```

Or from a local clone:

```bash
pip install -e ".[dev]"
```

This installs both `audio-to-subtitle` and the short alias `a2s`.

## Quickstart

### Agent-Driven Workflow
Point your AI coding agent at [`SKILL.md`](SKILL.md) (or copy it into your agent's skills directory) and ask:

> *"Generate subtitles for `demo.mp4` using my `tech` profile."*  
> *(Or with an optional script: "Generate Indonesian subtitles for `talk.wav` using my `medical` profile and `script.txt`.")*

The agent will transcribe, present a compact table of only the uncertain items, apply your approvals, update your glossary memory, align, export `.srt`/`.vtt`, and summarize `output/timing_report.txt`.

### Manual CLI Workflow (Fallback)

```bash
# 1. Transcribe and generate review queue (--script is optional)
a2s transcribe recording.mp4 --lang auto --profile tech --probes

# 2. Review generated files:
#    - review/draft_timestamped.txt  (readable [MM:SS] draft)
#    - review/review_table.md        (quick overview table)
#    - review/uncertain.yaml         (edit status: approved/rejected/unclear, fix:, remember: true)

# 3. Apply approved fixes and save learned terms to a glossary layer
a2s apply --learn --save-to profile --profile tech

# 4. Force-align and export subtitles + QA report
a2s align --preset standard --format srt
```

Run `a2s --help` or `a2s <command> --help` for all options.

## Layered Glossaries

Glossaries merge in order (later layers override earlier ones):

1. **Global**: `~/.config/audio-to-subtitle/glossary.yaml`
2. **Profile**: `~/.config/audio-to-subtitle/profiles/<name>.yaml` (selected with `--profile <name>`)
3. **Project**: `./glossary.yaml` (in `--workdir`)
4. **Extra**: any `--glossary path.yaml` flags

Override the config directory with `A2S_CONFIG_DIR`.

```yaml
terms:
  - FastAPI
  - PostgreSQL
replacements:
  - pattern: fast API
    replace: FastAPI
```

Manage glossaries from the CLI:

```bash
a2s glossary show --profile tech
a2s glossary profiles
a2s glossary add --term "Kubernetes" --replace "kubernetis=Kubernetes" --save-to profile --profile tech
```

See [`examples/glossary.yaml`](examples/glossary.yaml) and [`examples/uncertain.yaml`](examples/uncertain.yaml) for full schemas.

## Caption Presets

| Preset | Max Line | Max Cue Chars | Max Dur | Min Dur | CPS Limit |
|--------|----------|---------------|---------|---------|-----------|
| `standard` | 42 | 80 | 6.5s | 1.0s | 26 |
| `shorts` | 24 | 44 | 3.5s | 0.6s | 28 |
| `broadcast` | 37 | 74 | 6.0s | 1.0s | 20 |

Override with `--max-line` and `--max-cps`, and choose `--format srt|vtt|both`.

## Timing QA Report (`output/timing_report.txt`)

- `EARLY START`: Cue appears >0.3s before audio energy rises above `-33 dB`.
- `FAST READ`: Cue exceeds preset CPS limit.
- `LONG CUE` / `LONG GAP`: Cue >6s or silence gap >3s before cue.
- `LOW CONF`: Mean word probability <0.5.
- `ODD WORD`: Word duration <0.05s or >2.0s.
- `PATCHED`: Collapsed/stretched aligned word replaced with first-pass timing.
- `DRIFT`: Aligned word differs >0.5s from first-pass recognition.
- `PLACEHOLDER`: `[unclear]` cue inserted for unintelligible sound.

## Development

```bash
pytest -v
```

## License

[MIT](LICENSE)
