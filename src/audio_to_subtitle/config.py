"""Configuration paths, caption presets, and per-workdir state management."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CaptionConfig:
    """Formatting and QA thresholds for subtitle cue generation."""

    max_line: int = 42
    max_cue_chars: int = 80
    max_cue_sec: float = 6.5
    min_cue_sec: float = 1.0
    break_gap: float = 0.8
    min_gap: float = 0.04
    cps_limit: float = 26.0
    cps_note: float = 20.0
    burst_db: float = -32.0
    early_start_db: float = -33.0
    early_start_sec: float = 0.3
    low_conf_threshold: float = 0.5


CAPTION_PRESETS: dict[str, CaptionConfig] = {
    "standard": CaptionConfig(
        max_line=42,
        max_cue_chars=80,
        max_cue_sec=6.5,
        min_cue_sec=1.0,
        break_gap=0.8,
        min_gap=0.04,
        cps_limit=26.0,
        cps_note=20.0,
    ),
    "shorts": CaptionConfig(
        max_line=24,
        max_cue_chars=44,
        max_cue_sec=3.5,
        min_cue_sec=0.6,
        break_gap=0.5,
        min_gap=0.04,
        cps_limit=28.0,
        cps_note=22.0,
    ),
    "broadcast": CaptionConfig(
        max_line=37,
        max_cue_chars=74,
        max_cue_sec=6.0,
        min_cue_sec=1.0,
        break_gap=0.8,
        min_gap=0.08,
        cps_limit=20.0,
        cps_note=17.0,
    ),
}


def get_config_dir() -> Path:
    """Return user config directory (overridable via A2S_CONFIG_DIR)."""
    override = os.environ.get("A2S_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "audio-to-subtitle"


def state_path(workdir: Path) -> Path:
    return workdir / "cache" / "state.json"


def load_state(workdir: Path) -> dict[str, Any]:
    path = state_path(workdir)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(workdir: Path, data: dict[str, Any]) -> Path:
    path = state_path(workdir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
