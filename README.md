# audio-to-subtitle

Simple workflow to convert audio into subtitles. Upload your audio file, a script that you used as a reference, and let your agent generate the subtitle or do it manually.

Includes glossaries for undetected or falsely recognized words, consolidation after the first run, and generates the subtitles in .srt format to use in your video projects (for you free users that can't get their agent inside the video editing software).

---

## Demo User Experience (UX)

### 1. Agent-Driven (Primary)

```bash
"Generate subtitles for demo.mp4 using my tech profile."

*agent runs a2s transcribe, checks layered glossaries, and flags low-confidence spans*

> Transcribed demo.mp4 (3 items need review; full draft in review/draft_timestamped.txt):
>
>   # | Time  | Match           | Suggested Fix | Why Flagged
>   1 | 00:14 | fast API        | FastAPI       | glossary (tech)
>   2 | 01:08 | open tele metry | OpenTelemetry | low_conf (0.43) · cache/probes/02_01m08s.wav
>   3 | 02:31 | ...             | [unclear]     | low_conf (0.21) · cache/probes/03_02m31s.wav
>
> Reply with approvals/edits and which items to remember in your glossary.

"Approve all, #2 is 'OpenTelemetry', remember #2 in my tech profile."

*agent updates review/uncertain.yaml, runs a2s apply --learn and a2s align*

> Done!
> - Subtitles: output/demo.en.srt (94 cues, covered to 00:04:12,400)
> - Glossary: saved OpenTelemetry to tech profile
> - Timing QA (output/timing_report.txt): median drift 0.00s, 2 fast-read cues, 1 [unclear] placeholder
```

### 2. Manual CLI Fallback

Use the exact same commands directly in any terminal—no AI agent required:

```bash
a2s transcribe demo.mp4 --lang auto --profile tech --probes
# Edit review/uncertain.yaml (set status: approved/rejected/unclear, fix:, remember: true)
a2s apply --learn --save-to profile --profile tech
a2s align --preset standard --format srt
```

---

## Dependencies

### System Requirements
- **Python 3.10–3.12** (recommended for prebuilt `faster-whisper` / `torch` wheels)
- **`ffmpeg`** on your `PATH`
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`

### Python Dependencies (installed automatically)
| Package | Version | Purpose |
|---------|---------|---------|
| `stable-ts` | `>=2.17` | Whisper transcription + word-level forced alignment |
| `faster-whisper` | `>=1.0` | Fast CTranslate2 Whisper backend (CPU `int8` / CUDA `float16`) |
| `numpy` | `>=1.24` | Audio frame energy analysis for `[unclear]` & early-start QA |
| `pyyaml` | `>=6.0` | Glossary and `review/uncertain.yaml` serialization |
| `pytest` *(dev)* | `>=8.0` | Unit & CLI test suite |

---

## Installation

Using `uv` (recommended):

```bash
uv tool install git+https://github.com/andhikalucas/audio-to-subtitle.git
```

Or from a local clone:

```bash
git clone https://github.com/andhikalucas/audio-to-subtitle.git
cd audio-to-subtitle
pip install -e ".[dev]"
```

Verify the install:

```bash
a2s --help
```

*(Installs both `audio-to-subtitle` and the short alias `a2s`.)*

---

## Usage

### Basic Workflow

```bash
# 1. Transcribe and generate review artifacts (--script is optional)
a2s transcribe recording.mp4 --lang auto --profile tech --probes
# Optional flags: --script script.txt --conf-threshold 0.65 --model large-v3 --device auto --workdir .

# 2. Review generated files:
#    review/draft_timestamped.txt   Readable [MM:SS] draft transcript
#    review/review_table.md         Quick summary table
#    review/uncertain.yaml          Edit status (approved|rejected|unclear), fix, remember

# 3. Apply approved fixes (strict exact-count check) & update glossary memory
a2s apply --learn --save-to profile --profile tech

# 4. Force-align approved text and export subtitles + QA report
a2s align --preset standard --format srt
```

### Glossary Commands

Glossaries merge in order (later layers override earlier ones):
1. **Global**: `~/.config/audio-to-subtitle/glossary.yaml`
2. **Profile**: `~/.config/audio-to-subtitle/profiles/<name>.yaml`
3. **Project**: `./glossary.yaml`
4. **Extra**: any `--glossary path.yaml` flag

Override the config directory with `A2S_CONFIG_DIR`.

```bash
a2s glossary show --profile tech
a2s glossary profiles
a2s glossary add --term "Kubernetes" --replace "kubernetis=Kubernetes" --save-to profile --profile tech
```

See [`examples/glossary.yaml`](examples/glossary.yaml) and [`examples/uncertain.yaml`](examples/uncertain.yaml) for schema templates.

### Using with an AI Agent

Copy or reference [`SKILL.md`](SKILL.md) in your agent's skills/instructions directory. It teaches the agent the full workflow, the rule that **the recording is the source of truth**, and how to present the review table, persist learned terms, and summarize QA flags.

### Caption Presets

| Preset | Max Line | Max Cue Chars | Max Dur | Min Dur | CPS Limit |
|--------|----------|---------------|---------|---------|-----------|
| `standard` | 42 | 80 | 6.5s | 1.0s | 26 |
| `shorts` | 24 | 44 | 3.5s | 0.6s | 28 |
| `broadcast` | 37 | 74 | 6.0s | 1.0s | 20 |

Override with `--max-line <int>` and `--max-cps <float>`, and choose `--format srt|vtt|both`.

---

## Architecture

### Pipeline Overview

```mermaid
flowchart LR
    A["Audio / Video"] --> B["transcribe.py\n(ffmpeg 16kHz + stable-ts)"]
    G["Layered Glossaries\n(global -> profile -> project)"] -->|"initial_prompt"| B
    B --> C["cache/transcript_*.json\n(SHA-256 cached)"]
    C --> D["review.py\n(low-conf, glossary, optional script diff)"]
    G -->|"known replacements"| D
    D --> E["review/uncertain.yaml\nreview/draft_timestamped.txt\ncache/probes/*.wav"]
    E -->|"Agent chat OR manual edit"| F["apply.py\n(exact-count validation)"]
    F -->|"remember: true"| G
    F --> H["review/corrected_transcript.txt"]
    H --> I["align_export.py\n(forced align + timing patch + cueing)"]
    C -->|"first-pass drift & patch"| I
    I --> J["output/*.srt / *.vtt\noutput/timing_report.txt"]
```

### Repository Structure

```text
audio-to-subtitle/
├── pyproject.toml                 # Package metadata, dependencies, `a2s` entrypoint
├── SKILL.md                       # Portable agent skill for AI coding assistants
├── README.md
├── LICENSE                        # MIT License
├── src/audio_to_subtitle/
│   ├── cli.py                     # Unified CLI (`transcribe`, `review`, `apply`, `align`, `glossary`)
│   ├── config.py                  # Config dir resolution, caption presets, workdir state.json
│   ├── glossary.py                # YAML glossary loader, layered merger, learning helper
│   ├── transcribe.py              # ffmpeg normalization + cached stable-ts transcription
│   ├── review.py                  # Timestamped draft, confidence/diff queue, WAV probe slicer
│   ├── apply.py                   # Language-agnostic joining + strict exact-count applier
│   └── align_export.py            # Forced alignment, word patching, 2-line cueing, SRT/VTT, QA report
├── examples/
│   ├── glossary.yaml              # Sample domain glossary
│   └── uncertain.yaml             # Sample review queue
└── tests/                         # Fast pytest suite (no Whisper weights required)
```

### Runtime Working Directory Layout

When you run `a2s` in any project folder (all gitignored by default):

```text
<your-project>/
├── glossary.yaml                  # Optional project-level glossary overrides
├── cache/
│   ├── state.json                 # Tracks latest audio, transcript, model, language, profile
│   ├── audio16k_<hash>.wav        # Normalized 16 kHz mono working copy
│   ├── transcript_<hash>.json     # Cached first-pass word-level transcript
│   ├── aligned_<hash>.json        # Cached forced-alignment result
│   └── probes/*.wav               # Optional short clips around flagged spans
├── review/
│   ├── draft_timestamped.txt      # Readable [MM:SS] draft
│   ├── review_table.md            # Markdown summary of flagged items
│   ├── uncertain.yaml             # Editable review queue
│   └── corrected_transcript.txt   # Approved prose ready for alignment
└── output/
    ├── <name>.<lang>.srt / .vtt   # Final exported subtitles
    └── timing_report.txt          # Timing QA summary & flags
```

### Timing QA Flags (`output/timing_report.txt`)

- `EARLY START` — Cue appears >0.3s before audio energy rises above `-33 dB`.
- `FAST READ` — Cue exceeds the preset CPS (characters/second) limit.
- `LONG CUE` / `LONG GAP` — Cue >6s or silence gap >3s before a cue.
- `LOW CONF` — Mean aligned word probability <0.5.
- `ODD WORD` — Word duration <0.05s or >2.0s.
- `PATCHED` — Collapsed/stretched aligned word replaced with first-pass timing.
- `DRIFT` — Aligned word differs >0.5s from first-pass recognition.
- `PLACEHOLDER` — `[unclear]` cue inserted for unintelligible sound.

---

## Development

```bash
pytest -v
```

`stable_whisper` is lazy-imported inside `transcribe.py` and `align_export.py`, so CLI help, glossary commands, review/apply, and the entire test suite run fast without loading PyTorch or Whisper weights.

---

## License

[MIT](LICENSE)

