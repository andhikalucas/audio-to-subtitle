"""Generate timestamped draft transcripts, uncertain-item queues, and probe clips."""

from __future__ import annotations

import difflib
import re
import wave
from pathlib import Path
from typing import Any

import yaml

from audio_to_subtitle.apply import compile_item_pattern, join_segments
from audio_to_subtitle.glossary import Glossary


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _norm_word(word: str) -> str:
    return re.sub(r"\W+", "", word.lower())


def _safe_time_slug(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:02d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def generate_draft_script(transcript: dict[str, Any]) -> str:
    """Format a readable timestamped transcript draft ([MM:SS] text)."""
    lines: list[str] = []
    for seg in transcript.get("segments", []):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        ts = format_timestamp(float(seg.get("start", 0.0)))
        lines.append(f"[{ts}] {text}")
    return "\n".join(lines) + ("\n" if lines else "")


def extract_probe_clip(
    wav16_path: Path,
    out_wav: Path,
    start: float,
    end: float,
    pad: float = 1.5,
) -> Path:
    """Slice a short PCM WAV clip around [start, end] with padding."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav16_path), "rb") as src:
        params = src.getparams()
        sr = src.getframerate()
        nframes = src.getnframes()
        f_start = max(0, int((start - pad) * sr))
        f_end = min(nframes, int((end + pad) * sr))
        src.setpos(f_start)
        frames = src.readframes(max(0, f_end - f_start))
    with wave.open(str(out_wav), "wb") as dst:
        dst.setparams(params)
        dst.writeframes(frames)
    return out_wav


def _count_matches(text: str, match: str, is_regex: bool = False, case_sensitive: bool = True) -> int:
    if not match:
        return 0
    return len(compile_item_pattern(match, is_regex=is_regex, case_sensitive=case_sensitive).findall(text))


def _flag_glossary_matches(
    transcript: dict[str, Any],
    joined_text: str,
    glossary: Glossary,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_patterns: set[tuple[str, bool, bool]] = set()
    segments = transcript.get("segments", [])

    for repl in glossary.replacements:
        if repl.key() in seen_patterns:
            continue
        seen_patterns.add(repl.key())
        pat = compile_item_pattern(repl.pattern, is_regex=repl.is_regex, case_sensitive=repl.case_sensitive)
        count = len(pat.findall(joined_text))
        if count == 0:
            continue

        # Locate the first segment containing this match for timestamp/context.
        start, end, context = 0.0, 0.0, repl.pattern
        for seg in segments:
            seg_text = str(seg.get("text", "")).strip()
            if pat.search(seg_text):
                start = float(seg.get("start", 0.0))
                end = float(seg.get("end", start))
                context = seg_text
                break

        items.append(
            {
                "time": format_timestamp(start),
                "start": round(start, 2),
                "end": round(end, 2),
                "reason": "glossary",
                "confidence": None,
                "context": context,
                "match": repl.pattern,
                "expected_count": count,
                "fix": repl.replace,
                "status": "suggested",
                "case_sensitive": repl.case_sensitive,
                "is_regex": repl.is_regex,
                "remember": False,
                "remember_term": "",
                "probe_clip": "",
            }
        )
    return items


def _flag_low_confidence(
    transcript: dict[str, Any],
    joined_text: str,
    conf_threshold: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for seg in transcript.get("segments", []):
        seg_text = str(seg.get("text", "")).strip()
        words = seg.get("words") or []
        if not words:
            continue

        run: list[dict[str, Any]] = []

        def flush_run() -> None:
            nonlocal run
            if not run:
                return
            span_text = "".join(str(w.get("word", "")) for w in run).strip()
            if not span_text:
                run = []
                return
            start = float(run[0].get("start", seg.get("start", 0.0)))
            end = float(run[-1].get("end", seg.get("end", start)))
            probs = [float(w.get("probability", 1.0)) for w in run]
            mean_prob = sum(probs) / len(probs)
            count = _count_matches(joined_text, span_text, is_regex=False, case_sensitive=True)
            items.append(
                {
                    "time": format_timestamp(start),
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "reason": "low_conf",
                    "confidence": round(mean_prob, 2),
                    "context": seg_text,
                    "match": span_text,
                    "expected_count": max(count, 1) if count else 1,
                    "fix": "",
                    "status": "pending",
                    "case_sensitive": True,
                    "is_regex": False,
                    "remember": False,
                    "remember_term": "",
                    "probe_clip": "",
                }
            )
            run = []

        for w in words:
            prob = float(w.get("probability", 1.0))
            if prob < conf_threshold:
                run.append(w)
            else:
                flush_run()
        flush_run()
    return items


def _flag_script_diffs(
    transcript: dict[str, Any],
    joined_text: str,
    reference_script: str,
) -> list[dict[str, Any]]:
    """Diff normalized transcript words against an optional reference script."""
    asr_tokens: list[tuple[str, str, float, float, str]] = []
    for seg in transcript.get("segments", []):
        seg_text = str(seg.get("text", "")).strip()
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", seg_start))
        words = seg.get("words") or []
        if words:
            for w in words:
                raw = str(w.get("word", "")).strip()
                norm = _norm_word(raw)
                if norm:
                    asr_tokens.append(
                        (
                            norm,
                            raw,
                            float(w.get("start", seg_start)),
                            float(w.get("end", seg_end)),
                            seg_text,
                        )
                    )
        else:
            for raw in seg_text.split():
                norm = _norm_word(raw)
                if norm:
                    asr_tokens.append((norm, raw, seg_start, seg_end, seg_text))

    ref_raw = [tok for tok in reference_script.split() if _norm_word(tok)]
    ref_norm = [_norm_word(tok) for tok in ref_raw]

    sm = difflib.SequenceMatcher(None, [t[0] for t in asr_tokens], ref_norm, autojunk=False)
    items: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or i1 == i2:
            continue
        span_tokens = asr_tokens[i1:i2]
        match_text = " ".join(t[1] for t in span_tokens).strip()
        ref_text = " ".join(ref_raw[j1:j2]).strip()
        if not match_text:
            continue
        start = span_tokens[0][2]
        end = span_tokens[-1][3]
        context = span_tokens[0][4]
        count = _count_matches(joined_text, match_text, is_regex=False, case_sensitive=True)
        items.append(
            {
                "time": format_timestamp(start),
                "start": round(start, 2),
                "end": round(end, 2),
                "reason": "script_diff",
                "confidence": None,
                "context": context,
                "match": match_text,
                "expected_count": max(count, 1) if count else 1,
                "fix": ref_text,
                "status": "pending",
                "case_sensitive": True,
                "is_regex": False,
                "remember": False,
                "remember_term": "",
                "probe_clip": "",
            }
        )
    return items


def extract_uncertain_items(
    transcript: dict[str, Any],
    conf_threshold: float = 0.65,
    glossary: Glossary | None = None,
    reference_script: str | None = None,
    wav16_path: Path | None = None,
    probes_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect glossary suggestions, low-confidence spans, and optional script diffs."""
    joined_text = join_segments(transcript)
    items: list[dict[str, Any]] = []

    if glossary and glossary.replacements:
        items.extend(_flag_glossary_matches(transcript, joined_text, glossary))

    items.extend(_flag_low_confidence(transcript, joined_text, conf_threshold))

    if reference_script:
        items.extend(_flag_script_diffs(transcript, joined_text, reference_script))

    # Sort chronologically; put glossary suggestions before pending items at same start time.
    items.sort(key=lambda x: (float(x["start"]), 0 if x["reason"] == "glossary" else 1))

    # Assign sequential IDs and optionally extract probe WAV clips.
    for idx, item in enumerate(items, 1):
        item["id"] = idx
        if wav16_path and probes_dir and wav16_path.exists():
            clip_name = f"{idx:02d}_{_safe_time_slug(float(item['start']))}.wav"
            clip_path = probes_dir / clip_name
            extract_probe_clip(
                wav16_path,
                clip_path,
                float(item["start"]),
                float(item["end"]),
            )
            item["probe_clip"] = str(clip_path)

    return items


def render_review_markdown(items: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    """Render a compact Markdown review table summarizing flagged items."""
    audio_name = Path(str(meta.get("audio", "audio"))).name
    lang = meta.get("detected_lang") or meta.get("lang") or "auto"
    model = meta.get("model", "large-v3")
    seg_count = meta.get("segment_count", "?")

    lines = [
        f"# Subtitle Review — {audio_name}",
        "",
        f"Model: `{model}` · Language: `{lang}` · Segments: `{seg_count}` · Flagged items: `{len(items)}`",
        "",
        "Rule: **the recording is the source of truth.** Fix recognition errors, spelling, and terminology; keep spoken wording where the speaker differs from any reference script.",
        "",
    ]
    if not items:
        lines.append("No uncertain items flagged. Proceed directly to `a2s apply` and `a2s align`.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| # | Time | Match | Suggested Fix | Reason | Status | Remember? |",
            "|---|------|-------|---------------|--------|--------|-----------|",
        ]
    )
    for item in items:
        reason = item["reason"]
        if item.get("confidence") is not None:
            reason = f"{reason} ({item['confidence']:.2f})"
        fix = item.get("fix") or ""
        rem = "yes" if item.get("remember") else ""
        lines.append(
            f"| {item['id']} | `{item['time']}` | `{item['match']}` | `{fix}` | {reason} | {item['status']} | {rem} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_review_artifacts(
    workdir: Path,
    transcript: dict[str, Any],
    meta: dict[str, Any],
    conf_threshold: float = 0.65,
    glossary: Glossary | None = None,
    reference_script: str | None = None,
    make_probes: bool = False,
) -> dict[str, Any]:
    """Write draft_timestamped.txt, uncertain.yaml, and review_table.md under workdir/review/."""
    review_dir = workdir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)

    draft_path = review_dir / "draft_timestamped.txt"
    draft_path.write_text(generate_draft_script(transcript), encoding="utf-8")

    wav16_str = meta.get("wav16")
    wav16_path = Path(wav16_str) if wav16_str and make_probes else None
    probes_dir = workdir / "cache" / "probes" if make_probes else None

    items = extract_uncertain_items(
        transcript=transcript,
        conf_threshold=conf_threshold,
        glossary=glossary,
        reference_script=reference_script,
        wav16_path=wav16_path,
        probes_dir=probes_dir,
    )

    uncertain_payload = {
        "meta": {
            "audio": meta.get("audio", ""),
            "transcript_json": meta.get("transcript_json", ""),
            "lang": meta.get("detected_lang") or meta.get("lang") or "auto",
            "model": meta.get("model", "large-v3"),
            "conf_threshold": conf_threshold,
        },
        "items": items,
    }
    uncertain_path = review_dir / "uncertain.yaml"
    uncertain_path.write_text(
        yaml.safe_dump(uncertain_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    table_path = review_dir / "review_table.md"
    table_path.write_text(render_review_markdown(items, meta), encoding="utf-8")

    return {
        "draft_path": draft_path,
        "uncertain_path": uncertain_path,
        "table_path": table_path,
        "items": items,
    }
