"""Command-line interface for audio-to-subtitle (a2s)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from audio_to_subtitle import __version__
from audio_to_subtitle.apply import apply_review, extract_learned_entries
from audio_to_subtitle.config import CAPTION_PRESETS, load_state, save_state
from audio_to_subtitle.glossary import (
    Replacement,
    learn_entries,
    list_profiles,
    load_layered_glossary,
    resolve_glossary_path,
)
from audio_to_subtitle.review import write_review_artifacts


def _cmd_transcribe(args: argparse.Namespace) -> int:
    from audio_to_subtitle.transcribe import transcribe_audio

    workdir = Path(args.workdir).resolve()
    audio_path = Path(args.audio).resolve()
    extra = [Path(p).resolve() for p in (args.glossary or [])]
    glossary = load_layered_glossary(workdir, profile=args.profile, extra_paths=extra)
    prompt = glossary.to_initial_prompt()

    meta = transcribe_audio(
        audio_path=audio_path,
        cache_dir=workdir / "cache",
        lang=args.lang,
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        initial_prompt=prompt,
        force=args.force,
    )
    meta["profile"] = args.profile
    meta["script"] = str(Path(args.script).resolve()) if args.script else ""
    save_state(workdir, meta)

    status = "CACHE HIT" if meta["cached"] else "DONE"
    print(f"{status}: {meta['transcript_json']} ({meta['segment_count']} segments, lang={meta['detected_lang'] or meta['lang']})")
    if glossary.terms:
        print(f"glossary prompt: {len(glossary.terms)} term(s) loaded")

    transcript = json.loads(Path(meta["transcript_json"]).read_text(encoding="utf-8"))
    ref_script = Path(args.script).read_text(encoding="utf-8") if args.script else None
    artifacts = write_review_artifacts(
        workdir=workdir,
        transcript=transcript,
        meta=meta,
        conf_threshold=args.conf_threshold,
        glossary=glossary,
        reference_script=ref_script,
        make_probes=args.probes,
    )
    print(f"draft:   {artifacts['draft_path']}")
    print(f"review:  {artifacts['uncertain_path']} ({len(artifacts['items'])} flagged)")
    print(f"table:   {artifacts['table_path']}")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    state = load_state(workdir)
    transcript_path = Path(args.transcript).resolve() if args.transcript else (
        Path(state["transcript_json"]) if state.get("transcript_json") else None
    )
    if transcript_path is None or not transcript_path.exists():
        print("ERROR: No transcript found. Run `a2s transcribe <audio>` or pass --transcript.", file=sys.stderr)
        return 1

    profile = args.profile if args.profile is not None else state.get("profile")
    extra = [Path(p).resolve() for p in (args.glossary or [])]
    glossary = load_layered_glossary(workdir, profile=profile, extra_paths=extra)

    script_path = Path(args.script) if args.script else (Path(state["script"]) if state.get("script") else None)
    ref_script = script_path.read_text(encoding="utf-8") if script_path and script_path.exists() else None

    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    meta = dict(state)
    meta.setdefault("transcript_json", str(transcript_path))
    meta.setdefault("segment_count", len(transcript.get("segments", [])))

    artifacts = write_review_artifacts(
        workdir=workdir,
        transcript=transcript,
        meta=meta,
        conf_threshold=args.conf_threshold,
        glossary=glossary,
        reference_script=ref_script,
        make_probes=args.probes,
    )
    print(f"draft:   {artifacts['draft_path']}")
    print(f"review:  {artifacts['uncertain_path']} ({len(artifacts['items'])} flagged)")
    print(f"table:   {artifacts['table_path']}")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    state = load_state(workdir)
    uncertain_path = Path(args.review) if args.review else workdir / "review" / "uncertain.yaml"
    if not uncertain_path.exists():
        print(f"ERROR: Review file not found: {uncertain_path}", file=sys.stderr)
        return 1

    payload: dict[str, Any] = yaml.safe_load(uncertain_path.read_text(encoding="utf-8")) or {}
    meta = payload.get("meta") or {}
    items = payload.get("items") or []

    transcript_str = args.transcript or meta.get("transcript_json") or state.get("transcript_json")
    if not transcript_str or not Path(transcript_str).exists():
        print("ERROR: No cached transcript found. Pass --transcript.", file=sys.stderr)
        return 1

    transcript = json.loads(Path(transcript_str).read_text(encoding="utf-8"))
    try:
        corrected_text, learned_items, unclear_spans, applied_log = apply_review(transcript, items)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    out_path = Path(args.out) if args.out else workdir / "review" / "corrected_transcript.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(corrected_text + "\n", encoding="utf-8")

    state["corrected_txt"] = str(out_path.resolve())
    state["unclear_spans"] = [[s, e] for s, e in unclear_spans]
    save_state(workdir, state)

    print(f"wrote {out_path} ({len(corrected_text)} chars, {len(applied_log)} correction(s))")
    for line in applied_log:
        print(f"  {line}")
    if unclear_spans:
        print(f"recorded {len(unclear_spans)} [unclear] span(s) for alignment")

    if args.learn and learned_items:
        profile = args.profile or state.get("profile")
        target_path = resolve_glossary_path(args.save_to, workdir, profile=profile)
        terms, replacements = extract_learned_entries(learned_items)
        t_added, r_added = learn_entries(target_path, terms=terms, replacements=replacements)
        print(f"glossary updated: {target_path} (+{t_added} term(s), +{r_added} replacement(s))")
    elif args.learn:
        print("glossary: no approved items marked remember: true")
    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    from audio_to_subtitle.align_export import align_and_export

    workdir = Path(args.workdir).resolve()
    state = load_state(workdir)

    wav16_str = args.audio or state.get("wav16")
    corrected_str = args.corrected or state.get("corrected_txt") or str(workdir / "review" / "corrected_transcript.txt")
    asr_str = args.transcript or state.get("transcript_json")

    if not wav16_str or not Path(wav16_str).exists():
        print("ERROR: 16kHz WAV not found. Run `a2s transcribe` or pass --audio.", file=sys.stderr)
        return 1
    if not Path(corrected_str).exists():
        print(f"ERROR: Corrected transcript not found: {corrected_str}. Run `a2s apply` first.", file=sys.stderr)
        return 1
    if not asr_str or not Path(asr_str).exists():
        print("ERROR: First-pass transcript JSON not found. Pass --transcript.", file=sys.stderr)
        return 1

    cfg = CAPTION_PRESETS[args.preset]
    overrides: dict[str, Any] = {}
    if args.max_line is not None:
        overrides["max_line"] = args.max_line
    if args.max_cps is not None:
        overrides["cps_limit"] = args.max_cps
    if overrides:
        cfg = replace(cfg, **overrides)

    lang = args.lang or state.get("detected_lang") or state.get("lang") or "auto"
    model_name = args.model or state.get("model") or "large-v3"

    audio_stem = Path(state["audio"]).stem if state.get("audio") else Path(wav16_str).stem
    lang_suffix = f".{lang}" if lang not in ("", "auto", None) else ""
    out_base = Path(args.out) if args.out else workdir / "output" / f"{audio_stem}{lang_suffix}"
    report_path = Path(args.report) if args.report else workdir / "output" / "timing_report.txt"

    unclear_spans: list[tuple[float, float]] = [
        (float(s), float(e)) for s, e in state.get("unclear_spans", [])
    ]
    for s, e in args.unclear or []:
        unclear_spans.append((float(s), float(e)))

    info = align_and_export(
        wav16_path=Path(wav16_str),
        corrected_path=Path(corrected_str),
        asr_json_path=Path(asr_str),
        out_base=out_base,
        out_report_path=report_path,
        cache_dir=workdir / "cache",
        lang=lang,
        model_name=model_name,
        device=args.device,
        compute_type=args.compute_type,
        cfg=cfg,
        fmt=args.format,
        unclear_spans=unclear_spans,
    )
    for line in info["summary"]:
        print(line)
    for path in info["exported"]:
        print(f"exported: {path}")
    print(f"report:   {info['report_path']}")
    return 0


def _cmd_glossary_show(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    glossary = load_layered_glossary(workdir, profile=args.profile)
    print(yaml.safe_dump(glossary.to_dict(), sort_keys=False, allow_unicode=True).strip())
    return 0


def _cmd_glossary_add(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir).resolve()
    target_path = resolve_glossary_path(args.save_to, workdir, profile=args.profile)
    terms = list(args.term or [])
    replacements = []
    for raw in args.replace or []:
        if "=" not in raw:
            print(f"ERROR: --replace must be 'wrong=right', got {raw!r}", file=sys.stderr)
            return 1
        pat, rep = raw.split("=", 1)
        replacements.append(Replacement(pattern=pat.strip(), replace=rep.strip()))
    if not terms and not replacements:
        print("ERROR: Provide at least one --term or --replace.", file=sys.stderr)
        return 1
    t_added, r_added = learn_entries(target_path, terms=terms, replacements=replacements)
    print(f"updated {target_path} (+{t_added} term(s), +{r_added} replacement(s))")
    return 0


def _cmd_glossary_profiles(_args: argparse.Namespace) -> int:
    profiles = list_profiles()
    if not profiles:
        print("No profiles found.")
        return 0
    for name in profiles:
        print(name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="a2s",
        description="Transcribe, review uncertain words with layered glossary memory, align, and export SRT/VTT.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # transcribe
    p_tr = sub.add_parser("transcribe", help="Transcribe audio/video and generate review artifacts.")
    p_tr.add_argument("audio", help="Input audio or video file.")
    p_tr.add_argument("--workdir", default=".", help="Working directory for cache/review/output.")
    p_tr.add_argument("--lang", default="auto", help="Language code (e.g. en, id, ja) or auto.")
    p_tr.add_argument("--model", default="large-v3", help="Whisper model size (default: large-v3).")
    p_tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_tr.add_argument("--compute-type", default="auto", help="CTranslate2 compute type (auto, int8, float16).")
    p_tr.add_argument("--profile", default=None, help="Named glossary profile.")
    p_tr.add_argument("--glossary", action="append", help="Extra glossary YAML path (repeatable).")
    p_tr.add_argument("--script", default=None, help="Optional reference script for diffing.")
    p_tr.add_argument("--conf-threshold", type=float, default=0.65, help="Flag words below this probability.")
    p_tr.add_argument("--probes", action="store_true", help="Slice short WAV probe clips around flagged spans.")
    p_tr.add_argument("--force", action="store_true", help="Re-run transcription even if cached.")
    p_tr.set_defaults(func=_cmd_transcribe)

    # review
    p_rv = sub.add_parser("review", help="Regenerate draft transcript and uncertain-item queue from cache.")
    p_rv.add_argument("--workdir", default=".")
    p_rv.add_argument("--transcript", default=None, help="Path to cached transcript JSON.")
    p_rv.add_argument("--profile", default=None, help="Named glossary profile.")
    p_rv.add_argument("--glossary", action="append", help="Extra glossary YAML path (repeatable).")
    p_rv.add_argument("--script", default=None, help="Optional reference script for diffing.")
    p_rv.add_argument("--conf-threshold", type=float, default=0.65)
    p_rv.add_argument("--probes", action="store_true")
    p_rv.set_defaults(func=_cmd_review)

    # apply
    p_ap = sub.add_parser("apply", help="Apply approved review fixes and optionally learn glossary entries.")
    p_ap.add_argument("--workdir", default=".")
    p_ap.add_argument("--review", default=None, help="Path to uncertain.yaml.")
    p_ap.add_argument("--transcript", default=None, help="Path to cached transcript JSON.")
    p_ap.add_argument("--out", default=None, help="Output path for corrected transcript text.")
    p_ap.add_argument("--learn", action="store_true", help="Promote remember: true items into glossary.")
    p_ap.add_argument("--save-to", default="project", choices=["project", "profile", "global"])
    p_ap.add_argument("--profile", default=None, help="Profile name when --save-to profile.")
    p_ap.set_defaults(func=_cmd_apply)

    # align
    p_al = sub.add_parser("align", help="Force-align corrected transcript and export SRT/VTT + QA report.")
    p_al.add_argument("--workdir", default=".")
    p_al.add_argument("--audio", default=None, help="16kHz WAV working copy path.")
    p_al.add_argument("--corrected", default=None, help="Corrected transcript text path.")
    p_al.add_argument("--transcript", default=None, help="First-pass transcript JSON for drift/patching.")
    p_al.add_argument("--out", default=None, help="Output base path (extension added per --format).")
    p_al.add_argument("--report", default=None, help="Timing QA report output path.")
    p_al.add_argument("--lang", default=None)
    p_al.add_argument("--model", default=None)
    p_al.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_al.add_argument("--compute-type", default="auto")
    p_al.add_argument("--preset", default="standard", choices=sorted(CAPTION_PRESETS))
    p_al.add_argument("--max-line", type=int, default=None, help="Override preset max characters per line.")
    p_al.add_argument("--max-cps", type=float, default=None, help="Override preset max chars/second.")
    p_al.add_argument("--format", default="srt", choices=["srt", "vtt", "both"])
    p_al.add_argument("--unclear", nargs=2, type=float, action="append", metavar=("START", "END"))
    p_al.set_defaults(func=_cmd_align)

    # glossary
    p_gl = sub.add_parser("glossary", help="Inspect and update layered glossaries.")
    gl_sub = p_gl.add_subparsers(dest="glossary_cmd", required=True)

    p_gs = gl_sub.add_parser("show", help="Show the merged effective glossary.")
    p_gs.add_argument("--workdir", default=".")
    p_gs.add_argument("--profile", default=None)
    p_gs.set_defaults(func=_cmd_glossary_show)

    p_ga = gl_sub.add_parser("add", help="Add terms or replacements to a glossary layer.")
    p_ga.add_argument("--workdir", default=".")
    p_ga.add_argument("--save-to", default="project", choices=["project", "profile", "global"])
    p_ga.add_argument("--profile", default=None)
    p_ga.add_argument("--term", action="append", help="Canonical term to add (repeatable).")
    p_ga.add_argument("--replace", action="append", help="Replacement mapping 'wrong=right' (repeatable).")
    p_ga.set_defaults(func=_cmd_glossary_add)

    p_gp = gl_sub.add_parser("profiles", help="List available glossary profiles.")
    p_gp.set_defaults(func=_cmd_glossary_profiles)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
