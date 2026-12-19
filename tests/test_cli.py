"""End-to-end CLI tests (without downloading Whisper weights)."""

import json
from pathlib import Path

import pytest
import yaml

from audio_to_subtitle.cli import main


def test_cli_glossary_review_apply_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_dir = tmp_path / "cfg"
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.setenv("A2S_CONFIG_DIR", str(cfg_dir))

    # 1. Add a profile glossary entry
    rc = main(
        [
            "glossary",
            "add",
            "--workdir",
            str(workdir),
            "--save-to",
            "profile",
            "--profile",
            "tech",
            "--term",
            "FastAPI",
            "--replace",
            "fast api=FastAPI",
        ]
    )
    assert rc == 0
    assert main(["glossary", "profiles"]) == 0
    out = capsys.readouterr().out
    assert "tech" in out

    # 2. Seed a synthetic cached transcript
    tr_path = workdir / "cache" / "transcript.json"
    tr_path.parent.mkdir(parents=True, exist_ok=True)
    tr_data = {
        "language": "en",
        "segments": [
            {
                "start": 0.0,
                "end": 2.5,
                "text": "We built this with fast api and kubernetis",
                "words": [
                    {"word": "We", "start": 0.0, "end": 0.2, "probability": 0.99},
                    {"word": " built", "start": 0.2, "end": 0.5, "probability": 0.95},
                    {"word": " this", "start": 0.5, "end": 0.7, "probability": 0.95},
                    {"word": " with", "start": 0.7, "end": 0.9, "probability": 0.95},
                    {"word": " fast", "start": 0.9, "end": 1.2, "probability": 0.90},
                    {"word": " api", "start": 1.2, "end": 1.5, "probability": 0.90},
                    {"word": " and", "start": 1.5, "end": 1.7, "probability": 0.95},
                    {"word": " kubernetis", "start": 1.7, "end": 2.4, "probability": 0.42},
                ],
            }
        ],
    }
    tr_path.write_text(json.dumps(tr_data), encoding="utf-8")

    # 3. Generate review artifacts
    rc = main(
        [
            "review",
            "--workdir",
            str(workdir),
            "--transcript",
            str(tr_path),
            "--profile",
            "tech",
            "--conf-threshold",
            "0.65",
        ]
    )
    assert rc == 0
    uncertain_path = workdir / "review" / "uncertain.yaml"
    assert uncertain_path.exists()
    assert (workdir / "review" / "draft_timestamped.txt").exists()
    assert (workdir / "review" / "review_table.md").exists()

    # 4. Approve items and mark kubernetis -> Kubernetes to remember
    payload = yaml.safe_load(uncertain_path.read_text(encoding="utf-8"))
    assert len(payload["items"]) == 2
    for item in payload["items"]:
        item["status"] = "approved"
        if item["match"] == "kubernetis":
            item["fix"] = "Kubernetes"
            item["remember"] = True
            item["remember_term"] = "Kubernetes"
    uncertain_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    # 5. Apply with --learn to profile
    rc = main(
        [
            "apply",
            "--workdir",
            str(workdir),
            "--learn",
            "--save-to",
            "profile",
            "--profile",
            "tech",
        ]
    )
    assert rc == 0
    corrected = (workdir / "review" / "corrected_transcript.txt").read_text(encoding="utf-8").strip()
    assert corrected == "We built this with FastAPI and Kubernetes."

    # 6. Verify glossary show includes learned term
    capsys.readouterr()
    rc = main(["glossary", "show", "--workdir", str(workdir), "--profile", "tech"])
    assert rc == 0
    shown = yaml.safe_load(capsys.readouterr().out)
    assert "Kubernetes" in shown["terms"]
    assert any(r["pattern"] == "kubernetis" and r["replace"] == "Kubernetes" for r in shown["replacements"])
