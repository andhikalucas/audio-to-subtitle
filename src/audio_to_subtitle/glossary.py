"""Layered persistent glossary storage and merging."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml

from audio_to_subtitle.config import get_config_dir


@dataclass
class Replacement:
    """A recurring ASR misrecognition mapped to its canonical text."""

    pattern: str
    replace: str
    case_sensitive: bool = False
    is_regex: bool = False

    def key(self) -> tuple[str, bool, bool]:
        norm = self.pattern if self.case_sensitive or self.is_regex else self.pattern.lower()
        return (norm, self.case_sensitive, self.is_regex)

    def to_dict(self) -> dict:
        data: dict = {
            "pattern": self.pattern,
            "replace": self.replace,
        }
        if self.case_sensitive:
            data["case_sensitive"] = True
        if self.is_regex:
            data["is_regex"] = True
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> Replacement:
        return cls(
            pattern=str(raw["pattern"]),
            replace=str(raw["replace"]),
            case_sensitive=bool(raw.get("case_sensitive", False)),
            is_regex=bool(raw.get("is_regex", False)),
        )


@dataclass
class Glossary:
    """Canonical terms (for Whisper initial_prompt) and recurring replacements."""

    terms: list[str] = field(default_factory=list)
    replacements: list[Replacement] = field(default_factory=list)

    def to_initial_prompt(self, max_chars: int = 800) -> str:
        """Join canonical terms into a comma-separated Whisper initial_prompt."""
        if not self.terms:
            return ""
        parts: list[str] = []
        total = 0
        for term in self.terms:
            clean = term.strip()
            if not clean:
                continue
            sep_len = 2 if parts else 0
            if parts and total + sep_len + len(clean) + 1 > max_chars:
                break
            if not parts and len(clean) + 1 > max_chars:
                break
            parts.append(clean)
            total += sep_len + len(clean)
        if not parts:
            return ""
        return ", ".join(parts) + "."

    def to_dict(self) -> dict:
        return {
            "terms": list(self.terms),
            "replacements": [r.to_dict() for r in self.replacements],
        }


def load_glossary(path: Path) -> Glossary:
    """Load a YAML glossary file; return an empty glossary if the file does not exist."""
    if not path.exists():
        return Glossary()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Glossary file must be a YAML mapping: {path}")
    raw_terms = raw.get("terms") or []
    raw_repls = raw.get("replacements") or []
    terms = [str(t).strip() for t in raw_terms if str(t).strip()]
    replacements = [Replacement.from_dict(item) for item in raw_repls]
    return Glossary(terms=terms, replacements=replacements)


def save_glossary(path: Path, glossary: Glossary) -> Path:
    """Write a Glossary object to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        glossary.to_dict(),
        sort_keys=False,
        allow_unicode=True,
    )
    path.write_text(text, encoding="utf-8")
    return path


def resolve_glossary_path(layer: str, workdir: Path, profile: str | None = None) -> Path:
    """Resolve the filesystem path for a glossary layer (project, profile, global)."""
    cfg = get_config_dir()
    if layer == "global":
        return cfg / "glossary.yaml"
    if layer == "profile":
        if not profile:
            raise ValueError("A profile name is required for the 'profile' glossary layer.")
        return cfg / "profiles" / f"{profile}.yaml"
    if layer == "project":
        return workdir / "glossary.yaml"
    raise ValueError(f"Unknown glossary layer: {layer!r} (expected: project, profile, global)")


def list_profiles() -> list[str]:
    """Return sorted profile names available under <config_dir>/profiles/."""
    profiles_dir = get_config_dir() / "profiles"
    if not profiles_dir.exists():
        return []
    return sorted(p.stem for p in profiles_dir.glob("*.yaml") if p.is_file())


def merge_glossaries(glossaries: Iterable[Glossary]) -> Glossary:
    """Merge glossaries in order; later layers override casing and replacement rules."""
    terms_by_key: dict[str, str] = {}
    repls_by_key: dict[tuple[str, bool, bool], Replacement] = {}

    for g in glossaries:
        for term in g.terms:
            clean = term.strip()
            if clean:
                terms_by_key[clean.lower()] = clean
        for repl in g.replacements:
            # Match existing replacement by pattern+is_regex+case_sensitive.
            # If the same pattern appears with different casing/target, later wins.
            repls_by_key[repl.key()] = repl

    return Glossary(
        terms=list(terms_by_key.values()),
        replacements=list(repls_by_key.values()),
    )


def load_layered_glossary(
    workdir: Path,
    profile: str | None = None,
    extra_paths: list[Path] | None = None,
) -> Glossary:
    """Load and merge global -> profile -> project -> extra_paths glossaries."""
    paths: list[Path] = [resolve_glossary_path("global", workdir)]
    if profile:
        paths.append(resolve_glossary_path("profile", workdir, profile=profile))
    paths.append(resolve_glossary_path("project", workdir))
    if extra_paths:
        paths.extend(extra_paths)
    return merge_glossaries(load_glossary(p) for p in paths)


def learn_entries(
    target_path: Path,
    terms: list[str] | None = None,
    replacements: list[Replacement] | None = None,
) -> tuple[int, int]:
    """Merge new terms and replacements into target_path and save.

    Returns (terms_added, replacements_added).
    """
    existing = load_glossary(target_path)
    terms_by_key = {t.lower(): t for t in existing.terms}
    repls_by_key = {r.key(): r for r in existing.replacements}

    terms_added = 0
    for term in terms or []:
        clean = term.strip()
        if not clean:
            continue
        k = clean.lower()
        if k not in terms_by_key or terms_by_key[k] != clean:
            if k not in terms_by_key:
                terms_added += 1
            terms_by_key[k] = clean

    repls_added = 0
    for repl in replacements or []:
        k = repl.key()
        prev = repls_by_key.get(k)
        if prev is None:
            repls_added += 1
            repls_by_key[k] = repl
        elif prev.replace != repl.replace or prev.case_sensitive != repl.case_sensitive:
            repls_by_key[k] = repl

    merged = Glossary(
        terms=list(terms_by_key.values()),
        replacements=list(repls_by_key.values()),
    )
    save_glossary(target_path, merged)
    return terms_added, repls_added
