"""Local transcription with stable-ts (faster-whisper backend) and SHA-256 caching."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_wav16k(audio_path: Path, wav16_path: Path) -> Path:
    """Convert any audio/video file to a 16 kHz mono PCM WAV working copy."""
    if wav16_path.exists():
        return wav16_path
    wav16_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav16_path),
        ],
        check=True,
    )
    return wav16_path


def resolve_device(device: str = "auto", compute_type: str = "auto") -> tuple[str, str]:
    """Resolve 'auto' device and compute_type without failing if torch is absent."""
    dev = device
    if dev == "auto":
        try:
            import torch  # type: ignore

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
    ctype = compute_type
    if ctype == "auto":
        ctype = "float16" if dev == "cuda" else "int8"
    return dev, ctype


def transcribe_audio(
    audio_path: Path,
    cache_dir: Path,
    lang: str = "auto",
    model_name: str = "large-v3",
    device: str = "auto",
    compute_type: str = "auto",
    initial_prompt: str = "",
    force: bool = False,
) -> dict[str, Any]:
    """Transcribe audio_path and cache word-level JSON under cache_dir."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = sha256(audio_path)
    prompt_hash = hashlib.sha256(initial_prompt.encode("utf-8")).hexdigest()[:8]
    wav16_path = cache_dir / f"audio16k_{digest[:16]}.wav"
    out_json = cache_dir / f"transcript_{digest[:16]}_{model_name}_{lang}_{prompt_hash}.json"

    ensure_wav16k(audio_path, wav16_path)
    resolved_device, resolved_compute = resolve_device(device, compute_type)

    if out_json.exists() and not force:
        data = json.loads(out_json.read_text(encoding="utf-8"))
        detected_lang = data.get("language") or (None if lang == "auto" else lang)
        return {
            "audio": str(audio_path.resolve()),
            "audio_sha256": digest,
            "wav16": str(wav16_path.resolve()),
            "transcript_json": str(out_json.resolve()),
            "model": model_name,
            "lang": lang,
            "detected_lang": detected_lang,
            "device": resolved_device,
            "compute_type": resolved_compute,
            "segment_count": len(data.get("segments", [])),
            "cached": True,
        }

    # Lazy import so CLI help, review, apply, glossary, and tests stay fast.
    import stable_whisper  # type: ignore

    model = stable_whisper.load_faster_whisper(
        model_name,
        device=resolved_device,
        compute_type=resolved_compute,
    )
    whisper_lang = None if lang in ("", "auto") else lang
    result = model.transcribe(
        str(wav16_path),
        language=whisper_lang,
        word_timestamps=True,
        initial_prompt=initial_prompt or None,
        condition_on_previous_text=False,
        beam_size=5,
    )
    result.save_as_json(str(out_json))
    detected_lang = getattr(result, "language", None) or whisper_lang

    return {
        "audio": str(audio_path.resolve()),
        "audio_sha256": digest,
        "wav16": str(wav16_path.resolve()),
        "transcript_json": str(out_json.resolve()),
        "model": model_name,
        "lang": lang,
        "detected_lang": detected_lang,
        "device": resolved_device,
        "compute_type": resolved_compute,
        "segment_count": len(result.segments),
        "cached": False,
    }
