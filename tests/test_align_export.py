"""Unit tests for cue building, orphan repair, timing patching, and SRT/VTT formatting."""

import math
import struct
import wave
from pathlib import Path

from audio_to_subtitle.align_export import (
    build_cues,
    burst_window,
    format_srt,
    format_vtt,
    patch_failed_words,
    repair_orphans,
    srt_time,
    two_lines,
    vtt_time,
)
from audio_to_subtitle.config import CAPTION_PRESETS


def test_time_formatting() -> None:
    assert srt_time(0.0) == "00:00:00,000"
    assert srt_time(3661.234) == "01:01:01,234"
    assert vtt_time(3661.234) == "01:01:01.234"


def test_two_lines_standard_and_shorts() -> None:
    assert two_lines("Short line", max_line=42) == ["Short line"]
    wrapped = two_lines("This is a slightly longer subtitle line, split cleanly.", max_line=35)
    assert wrapped is not None
    assert len(wrapped) == 2
    assert all(len(line) <= 35 for line in wrapped)
    assert two_lines("A" * 50, max_line=24) is None


def test_build_cues_and_repair_orphans() -> None:
    words = [
        {"word": "Hello", "start": 0.0, "end": 0.4, "prob": 0.9},
        {"word": " world,", "start": 0.4, "end": 0.8, "prob": 0.9},
        {"word": " welcome", "start": 0.9, "end": 1.4, "prob": 0.9},
        {"word": " everyone.", "start": 1.4, "end": 2.0, "prob": 0.9},
        {"word": " Next", "start": 3.2, "end": 3.6, "prob": 0.9},
        {"word": " cue.", "start": 3.6, "end": 4.0, "prob": 0.9},
    ]
    cues = repair_orphans(build_cues(words, cfg=CAPTION_PRESETS["standard"]))
    assert len(cues) == 2
    assert "".join(w["word"] for w in cues[0]).strip() == "Hello world, welcome everyone."
    assert "".join(w["word"] for w in cues[1]).strip() == "Next cue."


def test_patch_failed_words() -> None:
    words = [
        {"word": "hello", "start": 0.0, "end": 0.4},
        {"word": "world", "start": 0.5, "end": 0.51},  # collapsed (<0.05s)
    ]
    asr_w = [("hello", 0.0, 0.4), ("world", 0.5, 0.95)]
    patched = patch_failed_words(words, asr_w)
    assert len(patched) == 1
    assert words[1]["start"] == 0.5
    assert words[1]["end"] == 0.95


def test_burst_window_detects_loud_segment(tmp_path: Path) -> None:
    sr = 16000
    samples = []
    # 0.0-1.0s silence, 1.0-1.5s tone, 1.5-2.5s silence
    for i in range(int(2.5 * sr)):
        t = i / sr
        val = int(16000 * math.sin(2 * math.pi * 440 * t)) if 1.0 <= t <= 1.5 else 0
        samples.append(struct.pack("<h", val))
    wav_path = tmp_path / "burst.wav"
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(samples))

    win = burst_window(wav_path, 0.0, 2.5, burst_db=-32.0)
    assert win is not None
    assert 0.85 <= win[0] <= 1.05
    assert 1.45 <= win[1] <= 1.65


def test_format_srt_and_vtt() -> None:
    cues = [{"start": 1.0, "end": 3.5, "lines": ["Hello", "world."]}]
    srt = format_srt(cues)
    vtt = format_vtt(cues)
    assert "1\n00:00:01,000 --> 00:00:03,500\nHello\nworld.\n" in srt
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:01.000 --> 00:00:03.500\nHello\nworld.\n" in vtt
