"""Unit tests for review queue generation, probe clipping, and strict apply."""

import math
import struct
import wave
from pathlib import Path

import pytest

from audio_to_subtitle.apply import apply_review, extract_learned_entries, join_segments
from audio_to_subtitle.glossary import Glossary, Replacement
from audio_to_subtitle.review import (
    extract_probe_clip,
    extract_uncertain_items,
    format_timestamp,
    generate_draft_script,
    render_review_markdown,
)


def _sample_transcript() -> dict:
    return {
        "language": "en",
        "segments": [
            {
                "start": 0.0,
                "end": 3.0,
                "text": "Welcome to the demo of fast API",
                "words": [
                    {"word": "Welcome", "start": 0.0, "end": 0.5, "probability": 0.95},
                    {"word": " to", "start": 0.5, "end": 0.7, "probability": 0.96},
                    {"word": " the", "start": 0.7, "end": 0.8, "probability": 0.98},
                    {"word": " demo", "start": 0.8, "end": 1.2, "probability": 0.92},
                    {"word": " of", "start": 1.2, "end": 1.4, "probability": 0.91},
                    {"word": " fast", "start": 1.4, "end": 1.8, "probability": 0.50},
                    {"word": " API", "start": 1.8, "end": 2.3, "probability": 0.45},
                ],
            },
            {
                "start": 3.5,
                "end": 6.0,
                "text": "It connects to postgress smoothly",
                "words": [
                    {"word": "It", "start": 3.5, "end": 3.7, "probability": 0.95},
                    {"word": " connects", "start": 3.7, "end": 4.2, "probability": 0.93},
                    {"word": " to", "start": 4.2, "end": 4.4, "probability": 0.97},
                    {"word": " postgress", "start": 4.4, "end": 5.1, "probability": 0.40},
                    {"word": " smoothly", "start": 5.1, "end": 5.8, "probability": 0.90},
                ],
            },
        ],
    }


def _write_test_wav(path: Path, duration: float = 4.0, sr: int = 16000) -> Path:
    n = int(duration * sr)
    frames = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr))) for i in range(n))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(frames)
    return path


def test_format_timestamp_and_draft() -> None:
    assert format_timestamp(65.2) == "01:05"
    assert format_timestamp(3661.0) == "01:01:01"
    draft = generate_draft_script(_sample_transcript())
    assert "[00:00] Welcome to the demo of fast API" in draft
    assert "[00:04] It connects to postgress smoothly" in draft


def test_join_segments_adds_period_before_capital() -> None:
    joined = join_segments(_sample_transcript())
    assert joined == "Welcome to the demo of fast API. It connects to postgress smoothly."


def test_extract_uncertain_items_and_probes(tmp_path: Path) -> None:
    wav = _write_test_wav(tmp_path / "audio16k.wav", duration=7.0)
    probes_dir = tmp_path / "probes"
    glossary = Glossary(replacements=[Replacement("fast API", "FastAPI")])
    ref = "Welcome to the demo of FastAPI. It connects to PostgreSQL smoothly."

    items = extract_uncertain_items(
        transcript=_sample_transcript(),
        conf_threshold=0.65,
        glossary=glossary,
        reference_script=ref,
        wav16_path=wav,
        probes_dir=probes_dir,
    )
    reasons = {it["reason"] for it in items}
    assert {"glossary", "low_conf", "script_diff"}.issubset(reasons)
    assert all(Path(it["probe_clip"]).exists() for it in items)

    md = render_review_markdown(items, {"audio": "demo.wav", "lang": "en", "model": "large-v3", "segment_count": 2})
    assert "Subtitle Review — demo.wav" in md
    assert "glossary" in md


def test_apply_review_strict_count_and_learn() -> None:
    tr = _sample_transcript()
    items = [
        {
            "id": 1,
            "match": "fast API",
            "expected_count": 1,
            "fix": "FastAPI",
            "status": "approved",
            "case_sensitive": True,
            "is_regex": False,
            "remember": True,
            "remember_term": "FastAPI",
        },
        {
            "id": 2,
            "match": "postgress",
            "expected_count": 1,
            "fix": "PostgreSQL",
            "status": "approved",
            "case_sensitive": True,
            "is_regex": False,
            "remember": True,
            "remember_term": "",
        },
        {
            "id": 3,
            "start": 8.0,
            "end": 9.5,
            "status": "unclear",
        },
    ]
    corrected, learned, unclear_spans, log = apply_review(tr, items)
    assert corrected == "Welcome to the demo of FastAPI. It connects to PostgreSQL smoothly."
    assert len(log) == 2
    assert unclear_spans == [(8.0, 9.5)]
    terms, repls = extract_learned_entries(learned)
    assert terms == ["FastAPI", "PostgreSQL"]
    assert [(r.pattern, r.replace) for r in repls] == [
        ("fast API", "FastAPI"),
        ("postgress", "PostgreSQL"),
    ]


def test_apply_review_fails_on_count_mismatch() -> None:
    tr = _sample_transcript()
    items = [
        {
            "id": 1,
            "match": "nonexistent phrase",
            "expected_count": 1,
            "fix": "anything",
            "status": "approved",
        }
    ]
    with pytest.raises(ValueError, match="RULE MISMATCHES"):
        apply_review(tr, items)


def test_extract_probe_clip_length(tmp_path: Path) -> None:
    src = _write_test_wav(tmp_path / "src.wav", duration=5.0, sr=16000)
    out = extract_probe_clip(src, tmp_path / "clip.wav", start=2.0, end=2.5, pad=0.5)
    with wave.open(str(out), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    assert 1.4 <= dur <= 1.6
