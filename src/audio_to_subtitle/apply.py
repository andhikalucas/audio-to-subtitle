"""Apply approved review corrections with strict exact-count validation."""

from __future__ import annotations

import re
from typing import Any

from audio_to_subtitle.glossary import Replacement


def join_segments(transcript: dict[str, Any]) -> str:
    """Join segment texts into clean prose (language-agnostic punctuation cleanup).

    If a segment ends without terminal punctuation and the next segment starts
    with an uppercase letter, insert a period so sentence boundaries stay clear.
    """
    segs = [str(s.get("text", "")).strip() for s in transcript.get("segments", [])]
    segs = [s for s in segs if s]
    if not segs:
        return ""
    for i in range(len(segs) - 1):
        if segs[i][-1] not in ".,?!:;" and segs[i + 1][:1].isupper():
            segs[i] += "."
    if segs[-1][-1] not in ".?!":
        segs[-1] += "."
    return " ".join(segs)


def compile_item_pattern(match: str, is_regex: bool = False, case_sensitive: bool = True) -> re.Pattern[str]:
    """Compile a review item pattern into a regex object."""
    flags = 0 if case_sensitive else re.IGNORECASE
    if is_regex:
        return re.compile(match, flags)
    return re.compile(re.escape(match), flags)


def apply_review(
    transcript: dict[str, Any],
    uncertain_items: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], list[tuple[float, float]], list[str]]:
    """Apply approved corrections to the joined transcript.

    Returns:
        (corrected_text, learned_items, unclear_spans, applied_log)

    Raises:
        ValueError: if any approved rule does not match its expected_count.
    """
    text = join_segments(transcript)
    failures: list[str] = []
    applied_log: list[str] = []
    learned_items: list[dict[str, Any]] = []
    unclear_spans: list[tuple[float, float]] = []

    for item in uncertain_items:
        status = str(item.get("status", "pending")).strip().lower()
        item_id = item.get("id", "?")

        if status == "unclear":
            start = item.get("start")
            end = item.get("end")
            if start is not None and end is not None:
                unclear_spans.append((float(start), float(end)))
            continue

        if status != "approved":
            continue

        match = item.get("match")
        fix = item.get("fix")
        if match is None or match == "" or fix is None:
            continue

        is_regex = bool(item.get("is_regex", False))
        # Literal fixes default to case-sensitive unless explicitly disabled.
        case_sensitive = bool(item.get("case_sensitive", True))
        expected = item.get("expected_count", 1)

        pattern = compile_item_pattern(str(match), is_regex=is_regex, case_sensitive=case_sensitive)
        replacement = str(fix)
        if not is_regex:
            # Avoid interpreting backslashes in literal replacements as regex backrefs.
            new_text, count = pattern.subn(lambda _m, r=replacement: r, text)
        else:
            new_text, count = pattern.subn(replacement, text)

        if expected is not None and count != int(expected):
            failures.append(
                f"  id={item_id} {match!r} -> {replacement!r}: expected {expected}, matched {count}"
            )
            continue

        text = new_text
        applied_log.append(f"id={item_id}: {match!r} -> {replacement!r} ({count}x)")

        if bool(item.get("remember", False)):
            learned_items.append(item)

    if failures:
        raise ValueError("RULE MISMATCHES (nothing written):\n" + "\n".join(failures))

    return text, learned_items, unclear_spans, applied_log


def extract_learned_entries(learned_items: list[dict[str, Any]]) -> tuple[list[str], list[Replacement]]:
    """Convert approved items with remember=True into glossary terms and replacements."""
    terms: list[str] = []
    replacements: list[Replacement] = []
    for item in learned_items:
        remember_term = str(item.get("remember_term", "")).strip()
        fix = str(item.get("fix", "")).strip()
        match = str(item.get("match", "")).strip()
        if remember_term:
            terms.append(remember_term)
        elif fix:
            terms.append(fix)
        if match and fix and match != fix:
            replacements.append(
                Replacement(
                    pattern=match,
                    replace=fix,
                    case_sensitive=bool(item.get("case_sensitive", False)),
                    is_regex=bool(item.get("is_regex", False)),
                )
            )
    return terms, replacements
