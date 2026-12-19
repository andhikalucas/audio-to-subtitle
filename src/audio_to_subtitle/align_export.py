"""Forced alignment, balanced cue generation, SRT/VTT export, and timing QA report."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np

from audio_to_subtitle.config import CAPTION_PRESETS, CaptionConfig
from audio_to_subtitle.transcribe import resolve_device


def srt_time(t: float) -> str:
    ms = round(max(t, 0.0) * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def vtt_time(t: float) -> str:
    return srt_time(t).replace(",", ".")


def norm(s: str) -> str:
    return re.sub(r"\W+", "", s.lower())


def text_of(ws: list[dict[str, Any]]) -> str:
    return "".join(x["word"] for x in ws).strip()


def two_lines(text: str, max_line: int = 42) -> list[str] | None:
    """Return [line] or [line1, line2] with every line <= max_line, or None."""
    if len(text) <= max_line:
        return [text]
    best, best_score = None, None
    for m in re.finditer(r" ", text):
        a, b = text[: m.start()], text[m.end() :]
        if len(a) > max_line or len(b) > max_line:
            continue
        score = abs(len(a) - len(b))
        if a.endswith((",", ";", ":", ".", "?")):
            score -= 8
        if len(b.split()) == 1 or len(a.split()) == 1:
            score += 10
        if best_score is None or score < best_score:
            best, best_score = [a, b], score
    return best


def build_cues(words: list[dict[str, Any]], cfg: CaptionConfig | None = None) -> list[list[dict[str, Any]]]:
    """Group aligned words into subtitle cues respecting line, length, duration, and gap rules."""
    cfg = cfg or CAPTION_PRESETS["standard"]
    cues: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            cues.append(cur)
            cur = []

    for i, w in enumerate(words):
        trial = cur + [w]
        trial_text = "".join(x["word"] for x in trial).strip()
        too_long = (
            two_lines(trial_text, max_line=cfg.max_line) is None
            or len(trial_text) > cfg.max_cue_chars
            or (trial[-1]["end"] - trial[0]["start"]) > cfg.max_cue_sec
        )
        if too_long and cur:
            flush()
        cur.append(w)
        text = "".join(x["word"] for x in cur).strip()
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99.0
        tok = w["word"].strip()
        if (
            nxt is None
            or gap >= cfg.break_gap
            or (tok.endswith((".", "?", "!")) and len(text) >= 14)
            or (tok.endswith((",", ";")) and len(text) >= min(40, cfg.max_cue_chars // 2))
        ):
            flush()
    flush()
    return cues


def repair_orphans(cues: list[list[dict[str, Any]]], cfg: CaptionConfig | None = None) -> list[list[dict[str, Any]]]:
    """Merge a 1-2 word continuation cue back into the previous cue when it fits."""
    cfg = cfg or CAPTION_PRESETS["standard"]
    i = 1
    while i < len(cues):
        c, prev = cues[i], cues[i - 1]
        if (
            len(c) <= 2
            and not text_of(prev).endswith((".", "?", "!"))
            and c[0]["start"] - prev[-1]["end"] < 1.0
        ):
            merged = prev + c
            merged_text = text_of(merged)
            if (
                two_lines(merged_text, max_line=cfg.max_line)
                and len(merged_text) <= cfg.max_cue_chars
                and merged[-1]["end"] - merged[0]["start"] <= cfg.max_cue_sec + 0.5
            ):
                cues[i - 1] = merged
                del cues[i]
                continue
            moved = [prev[-1]] + c
            if len(prev) > 2 and two_lines(text_of(moved), max_line=cfg.max_line):
                prev.pop()
                cues[i] = moved
        i += 1
    return cues


def patch_failed_words(
    words: list[dict[str, Any]],
    asr_w: list[tuple[str, float, float]],
) -> list[tuple[str, float, float]]:
    """Replace words the aligner collapsed (<0.05s) or stretched (>2.0s) with first-pass timings."""
    al_i = [i for i, w in enumerate(words) if norm(w["word"])]
    sm = difflib.SequenceMatcher(
        None,
        [a[0] for a in asr_w],
        [norm(words[i]["word"]) for i in al_i],
        autojunk=False,
    )
    amap: dict[int, int] = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            amap[al_i[blk.b + k]] = blk.a + k

    bad = {
        i
        for i, w in enumerate(words)
        if (w["end"] - w["start"]) < 0.05 or (w["end"] - w["start"]) > 2.0
    }
    for i in sorted(bad):
        for j in (i - 1, i + 1):
            if 0 <= j < len(words) and j in amap and abs(words[j]["start"] - asr_w[amap[j]][1]) > 0.5:
                bad.add(j)

    patched: list[tuple[str, float, float]] = []
    for i in sorted(bad):
        if i in amap:
            _, a_s, a_e = asr_w[amap[i]]
            if a_e - a_s >= 0.05 or (words[i]["end"] - words[i]["start"]) < 0.05:
                patched.append((words[i]["word"].strip(), words[i]["start"], a_s))
                words[i]["start"], words[i]["end"] = a_s, max(a_e, a_s + 0.05)

    for i in range(1, len(words)):
        if words[i]["start"] < words[i - 1]["end"]:
            words[i - 1]["end"] = max(words[i - 1]["start"] + 0.02, words[i]["start"])
    return patched


def load_wav(path: str | Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        return sr, data


def level_db(x: np.ndarray, sr: int, t0: float, t1: float) -> float:
    f = x[max(int(t0 * sr), 0) : int(t1 * sr)]
    return float(20 * np.log10(np.sqrt(np.mean(f**2)) + 1e-9)) if len(f) else -99.0


def burst_window(
    wav_path: str | Path,
    lo: float,
    hi: float,
    burst_db: float = -32.0,
) -> tuple[float, float] | None:
    """Return sub-window of [lo, hi] whose 50 ms frames exceed burst_db, or None."""
    sr, x = load_wav(wav_path)
    hop = int(0.05 * sr)
    loud: list[float] = []
    t = lo
    while t + 0.05 <= hi:
        f = x[int(t * sr) : int(t * sr) + hop]
        if len(f) and 20 * np.log10(np.sqrt(np.mean(f**2)) + 1e-9) > burst_db:
            loud.append(t)
        t += 0.05
    if not loud:
        return None
    runs: list[list[float]] = []
    run = [loud[0]]
    for t in loud[1:]:
        if t - run[-1] <= 0.11:
            run.append(t)
        else:
            runs.append(run)
            run = [t]
    runs.append(run)
    best = max(runs, key=len)
    return best[0] - 0.05, best[-1] + 0.1


def format_srt(cues: list[dict[str, Any]]) -> str:
    blocks = []
    for n, c in enumerate(cues, 1):
        blocks.append(
            f"{n}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n" + "\n".join(c["lines"]) + "\n"
        )
    return "\n".join(blocks)


def format_vtt(cues: list[dict[str, Any]]) -> str:
    blocks = ["WEBVTT\n"]
    for c in cues:
        blocks.append(
            f"{vtt_time(c['start'])} --> {vtt_time(c['end'])}\n" + "\n".join(c["lines"]) + "\n"
        )
    return "\n".join(blocks)


def align_and_export(
    wav16_path: Path,
    corrected_path: Path,
    asr_json_path: Path,
    out_base: Path,
    out_report_path: Path,
    cache_dir: Path,
    lang: str = "auto",
    model_name: str = "large-v3",
    device: str = "auto",
    compute_type: str = "auto",
    cfg: CaptionConfig | None = None,
    fmt: str = "srt",
    unclear_spans: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Align corrected_path to wav16_path and export SRT/VTT plus timing_report.txt."""
    cfg = cfg or CAPTION_PRESETS["standard"]
    text = corrected_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Corrected transcript is empty: {corrected_path}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{text}\n{model_name}\n{lang}".encode("utf-8")).hexdigest()[:16]
    aligned_path = cache_dir / f"aligned_{cache_key}.json"

    import stable_whisper  # type: ignore

    if aligned_path.exists():
        result = stable_whisper.WhisperResult(str(aligned_path))
        cached = True
    else:
        resolved_device, resolved_compute = resolve_device(device, compute_type)
        model = stable_whisper.load_faster_whisper(
            model_name,
            device=resolved_device,
            compute_type=resolved_compute,
        )
        whisper_lang = None if lang in ("", "auto") else lang
        result = model.align(str(wav16_path), text, language=whisper_lang)
        result.save_as_json(str(aligned_path))
        cached = False

    words = [
        {
            "word": w.word,
            "start": float(w.start),
            "end": float(w.end),
            "prob": float(getattr(w, "probability", 1.0)),
        }
        for s in result.segments
        for w in s.words
    ]
    if not words:
        raise RuntimeError("Alignment returned no words.")

    asr = json.loads(asr_json_path.read_text(encoding="utf-8"))
    asr_w = [
        (norm(w["word"]), float(w["start"]), float(w["end"]))
        for s in asr.get("segments", [])
        for w in s.get("words", [])
        if norm(w.get("word", ""))
    ]
    patched = patch_failed_words(words, asr_w)

    cues_raw = repair_orphans(build_cues(words, cfg=cfg), cfg=cfg)
    out: list[dict[str, Any]] = [
        {
            "start": c[0]["start"],
            "end": c[-1]["end"],
            "text": "".join(x["word"] for x in c).strip(),
            "words": c,
        }
        for c in cues_raw
    ]

    # Insert [unclear] placeholder cues for requested spans.
    for lo, hi in unclear_spans or []:
        placeholder = None
        for a, b in zip(words, words[1:]):
            if a["end"] <= hi and b["start"] >= lo and b["start"] - a["end"] >= 1.0:
                win = burst_window(wav16_path, a["end"], b["start"], burst_db=cfg.burst_db)
                s0, e0 = win if win else (a["end"] + 0.1, b["start"] - 0.1)
                placeholder = {
                    "start": max(s0, a["end"] + 0.05),
                    "end": min(e0, b["start"] - 0.05),
                    "text": "[unclear]",
                    "words": [],
                }
                break
        if placeholder is None:
            win = burst_window(wav16_path, lo, hi, burst_db=cfg.burst_db)
            s0, e0 = win if win else (lo, max(lo + cfg.min_cue_sec, hi))
            placeholder = {"start": s0, "end": e0, "text": "[unclear]", "words": []}
        out.append(placeholder)
    out.sort(key=lambda c: c["start"])

    # Enforce minimum duration (into silence only) and prevent overlaps.
    for i, c in enumerate(out):
        nxt = out[i + 1]["start"] if i + 1 < len(out) else float("inf")
        if c["end"] - c["start"] < cfg.min_cue_sec:
            c["end"] = min(c["start"] + cfg.min_cue_sec, nxt - cfg.min_gap)
        if c["end"] > nxt - cfg.min_gap:
            c["end"] = max(c["start"] + 0.2, nxt - cfg.min_gap)

    for c in out:
        lines = two_lines(c["text"], max_line=cfg.max_line)
        if lines is None:
            # Fallback hard wrap if a single token exceeded max_line
            lines = [c["text"][: cfg.max_line], c["text"][cfg.max_line :]].copy()
            lines = [ln.strip() for ln in lines if ln.strip()]
        c["lines"] = lines

    exported: list[Path] = []
    out_base.parent.mkdir(parents=True, exist_ok=True)
    if fmt in ("srt", "both"):
        srt_path = out_base.with_suffix(".srt")
        srt_path.write_text(format_srt(out), encoding="utf-8", newline="\n")
        exported.append(srt_path)
    if fmt in ("vtt", "both"):
        vtt_path = out_base.with_suffix(".vtt")
        vtt_path.write_text(format_vtt(out), encoding="utf-8", newline="\n")
        exported.append(vtt_path)

    report = build_timing_report(out, words, asr_w, patched, wav16_path, cfg)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path.write_text(report + "\n", encoding="utf-8")

    return {
        "cues": len(out),
        "words": len(words),
        "exported": exported,
        "report_path": out_report_path,
        "aligned_path": aligned_path,
        "cached": cached,
        "summary": report.splitlines()[:3],
    }


def build_timing_report(
    cues: list[dict[str, Any]],
    words: list[dict[str, Any]],
    asr_w: list[tuple[str, float, float]],
    patched: list[tuple[str, float, float]],
    wav16_path: Path,
    cfg: CaptionConfig,
) -> str:
    """Build QA timing report comparing cues to audio energy and first-pass timings."""
    flags: list[str] = []
    fast_note = 0
    wsr, wx = load_wav(wav16_path)

    for n, c in enumerate(cues, 1):
        dur = max(c["end"] - c["start"], 1e-3)
        chars = len(c["text"])
        label = f'cue {n} @ {srt_time(c["start"])} "{c["text"][:50]}"'
        if c["text"] == "[unclear]":
            flags.append(f"PLACEHOLDER  {label}: unrecognised sound, edit by hand")
            continue
        if c["words"]:
            t = c["start"]
            while t < c["start"] + 1.5 and level_db(wx, wsr, t, t + 0.02) < cfg.early_start_db:
                t += 0.02
            if t - c["start"] > cfg.early_start_sec:
                flags.append(
                    f"EARLY START  {label}: first sound is {t - c['start']:.2f}s after the cue appears"
                )
        if chars / dur > cfg.cps_note:
            fast_note += 1
        if chars / dur > cfg.cps_limit:
            flags.append(f"FAST READ    {label}: {chars / dur:.1f} chars/s over {dur:.2f}s")
        if dur > 6.0:
            flags.append(f"LONG CUE     {label}: {dur:.2f}s")
        if n > 1 and c["start"] - cues[n - 2]["end"] > 3.0:
            flags.append(f"LONG GAP     {label}: {c['start'] - cues[n - 2]['end']:.2f}s of silence before")
        if c["words"]:
            probs = [w["prob"] for w in c["words"]]
            mean_p = sum(probs) / len(probs)
            if mean_p < cfg.low_conf_threshold:
                flags.append(f"LOW CONF     {label}: mean word probability {mean_p:.2f}")

    for w in words:
        d = w["end"] - w["start"]
        if d < 0.05 or d > 2.0:
            flags.append(f"ODD WORD     '{w['word'].strip()}' @ {srt_time(w['start'])}: duration {d:.2f}s")

    for wd, old, new in patched:
        flags.append(f"PATCHED      '{wd}': aligner gave {srt_time(old)}, replaced by first-pass time {srt_time(new)}")

    asr_words = [(a[0], a[1]) for a in asr_w]
    al_words = [(norm(w["word"]), w["start"]) for w in words]
    al_words = [x for x in al_words if x[0]]
    sm = difflib.SequenceMatcher(None, [x[0] for x in asr_words], [x[0] for x in al_words], autojunk=False)
    deltas = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            a, b = asr_words[blk.a + k], al_words[blk.b + k]
            deltas.append((b[1] - a[1], b[0], b[1]))
    drift = [d for d in deltas if abs(d[0]) > 0.5]
    for dl, wd, t in drift[:40]:
        flags.append(
            f"DRIFT        '{wd}' @ {srt_time(t)}: aligned time differs from first-pass recognition by {dl:+.2f}s"
        )

    matched = len(deltas)
    med = f"{sorted(abs(d[0]) for d in deltas)[matched // 2]:.2f}s" if matched else "n/a"
    mx = f"{max(abs(d[0]) for d in deltas):.2f}s" if matched else "n/a"
    end_ts = srt_time(cues[-1]["end"]) if cues else "00:00:00,000"
    summary = [
        f"cues: {len(cues)}   words aligned: {len(words)}   covered to {end_ts}",
        f"drift check: {matched} matched words vs first pass, median |delta| {med}, max |delta| {mx}, {len(drift)} words differ by more than 0.5s",
        f"flags: {len(flags)}   (cues above {cfg.cps_note:.0f} chars/s, not flagged individually: {fast_note})",
    ]
    return "\n".join(summary + ([""] + flags if flags else []))
