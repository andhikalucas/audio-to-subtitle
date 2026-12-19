"""Unit tests for layered glossary loading, merging, prompting, and learning."""

from pathlib import Path

import pytest

from audio_to_subtitle.glossary import (
    Glossary,
    Replacement,
    learn_entries,
    list_profiles,
    load_glossary,
    load_layered_glossary,
    resolve_glossary_path,
    save_glossary,
)


def test_layered_merge_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / "cfg"
    workdir = tmp_path / "proj"
    workdir.mkdir()
    monkeypatch.setenv("A2S_CONFIG_DIR", str(cfg_dir))

    save_glossary(
        cfg_dir / "glossary.yaml",
        Glossary(
            terms=["fastapi", "docker"],
            replacements=[Replacement("fast api", "Fast Api")],
        ),
    )
    save_glossary(
        cfg_dir / "profiles" / "backend.yaml",
        Glossary(
            terms=["FastAPI", "PostgreSQL"],
            replacements=[Replacement("fast api", "FastAPI"), Replacement("postgress", "PostgreSQL")],
        ),
    )
    save_glossary(
        workdir / "glossary.yaml",
        Glossary(
            terms=["postgresql", "AcmeCorp"],
            replacements=[Replacement("acme corp", "AcmeCorp")],
        ),
    )

    merged = load_layered_glossary(workdir, profile="backend")
    assert merged.terms == ["FastAPI", "docker", "postgresql", "AcmeCorp"]
    repl_map = {r.pattern: r.replace for r in merged.replacements}
    assert repl_map == {
        "fast api": "FastAPI",
        "postgress": "PostgreSQL",
        "acme corp": "AcmeCorp",
    }
    assert list_profiles() == ["backend"]


def test_initial_prompt_cap() -> None:
    g = Glossary(terms=["Alpha", "Beta", "Gamma", "Delta"])
    assert g.to_initial_prompt() == "Alpha, Beta, Gamma, Delta."
    assert g.to_initial_prompt(max_chars=12) == "Alpha, Beta."
    assert Glossary().to_initial_prompt() == ""


def test_learn_entries_deduplicates_and_updates(tmp_path: Path) -> None:
    path = tmp_path / "glossary.yaml"
    t_add, r_add = learn_entries(
        path,
        terms=["Kubernetes", "CI/CD"],
        replacements=[Replacement("kubernetis", "Kubernetes")],
    )
    assert (t_add, r_add) == (2, 1)

    t_add2, r_add2 = learn_entries(
        path,
        terms=["kubernetes", "Terraform"],
        replacements=[Replacement("kubernetis", "Kubernetes"), Replacement("terafrom", "Terraform")],
    )
    assert (t_add2, r_add2) == (1, 1)

    loaded = load_glossary(path)
    assert "Terraform" in loaded.terms
    assert len(loaded.replacements) == 2


def test_resolve_profile_requires_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_glossary_path("profile", tmp_path, profile=None)
