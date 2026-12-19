---
name: audio-to-subtitle
description: Transcribe an audio or video recording locally, flag low-confidence words (and optional reference script diffs), review only uncertain items with the user, remember approved terms in layered glossaries, force-align, and export SRT/VTT with a timing QA report.
---

# Audio-to-Subtitle Agent Workflow

Use the `a2s` CLI (`audio-to-subtitle`) to turn any audio or video recording into accurate, well-timed `.srt` / `.vtt` subtitles while building reusable glossary memory across projects.

## Ground Rule

**The recording is the source of truth.** Only fix recognition errors, spelling, capitalization, and domain terminology. If the speaker's spoken wording differs from an optional reference script, keep the spoken wording unless the user explicitly asks otherwise. Never guess unclear audio — flag it for the user to listen (with `--probes`).

## Step-by-Step Workflow

### 1. Transcribe & Generate Review Queue
Run from the user's project directory (or pass `--workdir <dir>`):

```bash
a2s transcribe <audio_or_video> --lang <code|auto> [--profile <name>] [--script <script.txt>] [--probes]
```

- `--script` is completely optional. Without it, `a2s` still flags every low-confidence span (`probability < 0.65` by default) and any known recurring misrecognition from the layered glossaries (global → profile → project).
- Use `--probes` when the user may need to listen to unclear spots; it slices short WAV clips into `cache/probes/`.

### 2. Inspect Draft & Present Only Uncertain Items
Read `review/uncertain.yaml` and (for context) `review/draft_timestamped.txt`.
Propose fixes only when context or glossary clearly supports them; leave genuinely ambiguous spans marked *"needs listen"*.

Present a compact Markdown table to the user:

| # | Time | Match | Suggested Fix | Why Flagged | Remember? |
|---|------|-------|---------------|-------------|-----------|

Include the probe clip path for any item the user should listen to. Ask the user to reply with approvals, edits, and which items should be remembered (and in which layer: `project`, `profile`, or `global`).

### 3. Record Approvals & Apply with Glossary Learning
Update `review/uncertain.yaml` according to the user's reply:
- Set `status: approved`, `fix: "<final text>"` for items to apply.
- Set `status: rejected` (or leave `pending`) to keep the original text.
- Set `status: unclear` for unintelligible speech that should become an `[unclear]` cue.
- Set `remember: true` (and optionally `remember_term: "<canonical term>"`) for items to save to the glossary.

Then run:

```bash
a2s apply --learn --save-to <project|profile|global> [--profile <name>]
```

`a2s apply` enforces exact `expected_count` validation and writes nothing if any rule mismatches. Fix any mismatch in `review/uncertain.yaml` before retrying.

### 4. Force-Align & Export Subtitles
```bash
a2s align [--preset standard|shorts|broadcast] [--format srt|vtt|both]
```

### 5. Report Results & QA Flags
Read `output/timing_report.txt` and report:
- Output subtitle path(s), cue count, and covered duration.
- Glossary entries added (if any).
- Key QA summary: median/max drift vs. first pass, early starts, fast-read cues, `[unclear]` placeholders, and patched words.
- Offer to re-export with a different preset/format (re-export uses the alignment cache and is fast).

## Useful Commands
- `a2s glossary show [--profile <name>]` — inspect merged global → profile → project glossary.
- `a2s glossary profiles` — list named profiles.
- `a2s glossary add --term "Term" --replace "wrong=right" --save-to profile --profile <name>` — add entries directly.
- `a2s review --conf-threshold 0.70 --probes` — regenerate review queue from cached transcript with a stricter threshold.
