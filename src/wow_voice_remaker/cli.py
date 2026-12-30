"""Dependency-light stdlib argparse CLI entry point for WOW Voice Remaker."""

from __future__ import annotations

import argparse
import importlib
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from wow_voice_remaker import __version__
from wow_voice_remaker.config import (
    ProjectPaths,
    build_project_config,
    find_repo_root,
    load_project_config,
    parse_project_config,
    run_doctor,
    save_project_config,
)
from wow_voice_remaker.domain import (
    AccentStatus,
    ContentType,
    DynamicVarPolicy,
    GameFlavor,
    ModelTask,
    ModelTier,
    ProjectConfig,
    RemakerError,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.voices.accents import ACCENT_SOURCES


def _open_studio_service(project_dir: Path) -> Any:
    """Lazily import and open `StudioService` (keeps WP-0 foundation CLI tests DB-lazy)."""
    mod = importlib.import_module("wow_voice_remaker.services.studio_service")
    service_cls = mod.StudioService
    return service_cls.open(project_dir)


def _emit(payload: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(text)


# ---------------------------------------------------------------------------
# WP-0 Foundation commands (doctor, list-models, init-project, init-db)
# ---------------------------------------------------------------------------


def _format_doctor_text(report_dict: dict[str, Any]) -> str:
    lines = [
        f"WOW Voice Remaker v{__version__} — System Doctor",
        f"  Platform:       {report_dict['platform_name']}",
        (
            f"  Python:         {report_dict['python_version']} "
            f"({'ok' if report_dict['python_supported'] else 'UNSUPPORTED'})"
        ),
        f"  SQLite:         {report_dict['sqlite_version']}",
        f"  FFmpeg:         {report_dict['ffmpeg_path'] or 'not found'}",
        f"  FFprobe:        {report_dict['ffprobe_path'] or 'not found'}",
        "  Encoders:       " + (", ".join(report_dict["ffmpeg_encoders"]) or "none verified"),
        f"  GPU status:     {report_dict['gpu_status']}",
    ]
    if report_dict["gpu_name"]:
        lines.append(
            f"  GPU device:     {report_dict['gpu_name']} "
            f"({report_dict['vram_free_mb']} / {report_dict['vram_total_mb']} MiB free)"
        )
    lines.extend(
        [
            f"  Disk free:      {report_dict['disk_free_gb']:.2f} GB",
            f"  PySide6 GUI:    {'available' if report_dict['pyside6_available'] else 'missing'}",
            f"  OS Keyring:     {'available' if report_dict['keyring_available'] else 'missing'}",
        ]
    )
    wow_paths = report_dict["wow_install_candidates"]
    if wow_paths:
        lines.append("  WoW installs:")
        for candidate in wow_paths:
            lines.append(f"    - {candidate}")
    else:
        lines.append("  WoW installs:   none auto-detected")

    warnings = report_dict["warnings"]
    if warnings:
        lines.append("  Warnings:")
        for warning in warnings:
            lines.append(f"    ! {warning}")
    return "\n".join(lines)


def _format_models_table(recipes: Sequence[Any]) -> str:
    if not recipes:
        return "No model recipes matched the requested filters."

    headers = ("ID", "TASK", "TIER", "LICENSE", "VRAM_GB", "DTYPE", "SR_HZ", "DISCLOSURES")
    rows: list[tuple[str, ...]] = []
    for recipe in recipes:
        sr = (
            str(recipe.capabilities.native_sample_rate_hz)
            if recipe.capabilities.native_sample_rate_hz > 0
            else "-"
        )
        disclosures = (
            ",".join(recipe.disclosure_requirements) if recipe.disclosure_requirements else "-"
        )
        rows.append(
            (
                recipe.id,
                recipe.task.value,
                recipe.default_tier.value,
                recipe.license_id,
                f"{recipe.vram_estimate_gb:.1f}",
                recipe.recommended_dtype,
                sr,
                disclosures,
            )
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    lines = [
        fmt.format(*headers),
        "  ".join("-" * w for w in widths),
    ]
    lines.extend(fmt.format(*row) for row in rows)
    lines.append("")
    lines.append(
        f"Total: {len(rows)} recipe(s). Recipes are metadata only; confirm upstream license terms "
        "before downloading weights."
    )
    return "\n".join(lines)


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(project_root=args.project)
    payload = report.to_dict()
    _emit(payload, as_json=args.json, text=_format_doctor_text(payload))
    return 0 if report.python_supported else 1


def _cmd_list_models(args: argparse.Namespace) -> int:
    registry = (
        RecipeRegistry.load_from_file(args.recipes)
        if args.recipes
        else RecipeRegistry.load_default()
    )
    tier = None if args.tier in (None, "all") else args.tier
    recipes = registry.list_recipes(task=args.task, tier=tier)
    payload = {
        "count": len(recipes),
        "models": [recipe.to_dict() for recipe in recipes],
    }
    _emit(payload, as_json=args.json, text=_format_models_table(recipes))
    return 0


def _cmd_init_project(args: argparse.Namespace) -> int:
    paths = ProjectPaths.from_root(args.dir)
    paths.require_new_workspace()

    project_name = args.name or paths.root.name or "wow-voice-project"
    config = build_project_config(
        name=project_name,
        game_flavor=args.flavor,
        locale=args.locale,
        dynamic_var_policy=args.dynamic_var_policy,
    )
    config_path = save_project_config(paths, config, create_only=True)

    payload = {
        "project": config.to_dict(),
        "config_path": str(config_path),
        "paths": paths.to_dict(),
    }
    text = "\n".join(
        [
            f"Initialized project '{config.name}' ({config.project_id})",
            f"  Root:    {paths.root}",
            f"  Flavor:  {config.game_flavor.value} ({config.build_family}/{config.expansion})",
            f"  Locale:  {config.locale}",
            f"  Config:  {config_path}",
        ]
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _db_project_config(
    args: argparse.Namespace, paths: ProjectPaths, existing: ProjectConfig | None
) -> ProjectConfig:
    name = args.name or (existing.name if existing else paths.root.name or "wow-voice-project")
    flavor = GameFlavor(
        args.flavor or (existing.game_flavor if existing else GameFlavor.CLASSIC_ERA)
    )
    locale = args.locale or (existing.locale if existing else "enUS")
    if existing is None:
        return build_project_config(name=name, game_flavor=flavor, locale=locale)
    if flavor == existing.game_flavor:
        return parse_project_config(replace(existing, name=name, locale=locale).to_dict())
    return build_project_config(
        project_id=existing.project_id, name=name, game_flavor=flavor, locale=locale,
        dynamic_var_policy=existing.dynamic_var_policy,
        default_tts_provider=existing.default_tts_provider,
    )


def _cmd_init_db(args: argparse.Namespace) -> int:
    paths = ProjectPaths.from_root(args.project)
    supplied = load_project_config(paths) if paths.config_path.exists() else None

    try:
        db_module = importlib.import_module("wow_voice_remaker.database")
        project_db_cls = db_module.ProjectDatabase
    except (ImportError, AttributeError) as exc:
        print(
            "Error: SQLite database module (`wow_voice_remaker.database.ProjectDatabase`) "
            f"is not available yet: {exc}",
            file=sys.stderr,
        )
        return 2

    paths.ensure_directories()
    db = project_db_cls(paths.db_path)
    try:
        if callable(getattr(db, "migrate", None)):
            db.check_workspace_identity(supplied)
            db.migrate()
            with db.transaction():
                existing = db.resolve_workspace_config(supplied)
                config = _db_project_config(args, paths, existing)
                db.ensure_project(config, paths.root)
                if supplied != config:
                    save_project_config(paths, config, create_only=supplied is None)
        else:
            # Early database integrations expose the one-argument registration API.
            db.initialize()
            config = _db_project_config(args, paths, supplied)
            db.ensure_project(config)
            save_project_config(paths, config, create_only=supplied is None)
    finally:
        db.close()

    payload = {
        "project": config.to_dict(),
        "db_path": str(paths.db_path),
        "root": str(paths.root),
    }
    text = "\n".join(
        [
            f"Initialized project database at {paths.db_path}",
            f"  Project: {config.name} ({config.project_id})",
            f"  Flavor:  {config.game_flavor.value} / {config.locale}",
        ]
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


# ---------------------------------------------------------------------------
# Corpus commands
# ---------------------------------------------------------------------------


def _cmd_corpus_inspect(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.inspect_corpus(
            args.adapter,
            args.path,
            source_name=args.source_name,
            upstream_revision=args.revision,
            game_flavor=args.flavor,
            locale=args.locale,
            license_notes=args.license,
        )
    payload = report.to_dict()
    text = (
        f"Inspect [{report.adapter_id}] {report.source_path}\n"
        f"  NPCs:       {report.npc_total} (new={report.npc_new}, enriched={report.npc_enriched})\n"
        f"  Utterances: {report.utterance_total} (new={report.utterance_new})\n"
        f"  Conflicts:  {len(report.conflicts)}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _cmd_corpus_apply(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.apply_corpus(
            args.adapter,
            args.path,
            source_name=args.source_name,
            upstream_revision=args.revision,
            game_flavor=args.flavor,
            locale=args.locale,
            license_notes=args.license,
            copyright_notes=args.copyright,
        )
    payload = report.to_dict()
    text = (
        f"Applied corpus snapshot {report.source_id} ({report.adapter_id})\n"
        f"  NPCs inserted/enriched: {report.npcs_inserted}/{report.npcs_enriched}\n"
        f"  Utterances inserted:    {report.utterances_inserted} "
        f"(deduplicated={report.utterances_deduplicated})\n"
        f"  Conflicts recorded:     {report.conflicts_recorded}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _cmd_corpus_coverage(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.coverage_report(game_flavor=args.flavor, locale=args.locale)
    _emit(report.to_dict(), as_json=args.json, text=report.format_summary())
    return 0


def _shown(page: dict[str, Any], count: int, total: int) -> str:
    first = page["offset"] + 1 if count else 0
    return f"{first}-{page['offset'] + count} of {total}"


def _cmd_corpus_conflicts(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        page = svc.conflict_page(
            status=None if args.status == "all" else args.status,
            entity_kind=args.kind,
            game_flavor=args.flavor,
            locale=args.locale,
            limit=args.limit,
            offset=args.offset,
        )
    rows = page["conflicts"]
    lines = [f"Conflicts {_shown(page, len(rows), page['total'])}"]
    for row in rows:
        event = f" {row['content_type']} {row['source_identifier']}" if row["content_type"] else ""
        chosen = f" -> {row['winning_source_id']}" if row["winning_source_id"] else ""
        lines += [
            f"{row['id']} [{row['status']}{chosen}] {row['npc_name'] or 'Unnamed speaker'} "
            f"({row['speaker_key']}, {row['locale']}){event}: {row['field_name']}",
            f"  existing {row['existing_source_id']} ({row['existing_source_name']}): "
            f"{row['existing_value']}",
            f"  incoming {row['incoming_source_id']} ({row['incoming_source_name']}): "
            f"{row['incoming_value']}",
        ]
    _emit(page, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_corpus_resolve(args: argparse.Namespace) -> int:
    if bool(args.conflict_id) == bool(args.priority) or bool(args.conflict_id) != bool(args.source):
        raise RemakerError("Pass a conflict ID with --source, or --priority with source IDs")
    with _open_studio_service(args.project) as svc:
        if args.priority:
            resolved = svc.resolve_conflicts_by_priority(
                [s.strip() for s in args.priority.split(",") if s.strip()], args.reviewer,
                resolution_note=args.note,
            )
        else:
            resolved = [svc.resolve_conflict(
                args.conflict_id, args.source, args.reviewer, resolution_note=args.note
            )]
    text = f"Resolved {len(resolved)} conflict(s)."
    if any(c.entity_kind == "utterance" for c in resolved):
        text += " Prepare the text again for lines whose source changed."
    _emit([c.to_dict() for c in resolved], as_json=args.json, text=text)
    return 0


def _cmd_corpus_carry_over(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.carry_over(
            args.source_flavor, args.flavor, locale=args.locale, apply=args.apply
        )
    carried = report["carried"]
    lines = [
        f"{report['source_flavor']} -> {report['target_flavor']} ({report['locale']}): "
        f"{report['identical']} identical, {len(report['changed'])} changed, "
        f"{report['new']} new line(s)",
        f"  {'Carried over' if report['applied'] else 'Can be carried over'}: "
        f"scripts={carried['scripts']}, audio={carried['audio']}, "
        f"audio to encode again={carried['audio_to_master']}, "
        f"speakers completed={carried['npc_facts']}",
        f"  Not carried over: already reviewed={carried['kept']}, "
        f"source not approved={carried['source_not_approved']}, "
        f"audio of another voice={carried['audio_other_voice']}",
        *(
            f"  Changed: {line['content_type']} {line['source_identifier']} {line['speaker_key']}"
            for line in report["changed"][:20]
        ),
    ]
    _emit(report, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_corpus_gaps(args: argparse.Namespace) -> int:
    filters = {
        "game_flavor": args.flavor, "locale": args.locale, "missing": args.missing,
        "zone": args.zone, "speaker_key": args.speaker, "content_type": args.type,
        "source_id": args.source, "limit": args.limit, "offset": args.offset,
    }
    with _open_studio_service(args.project) as svc:
        if args.lines:
            page = svc.coverage_gap_lines(**filters)
        else:
            page = svc.coverage_gaps(group_by=args.by, **filters)
    if args.lines:
        rows = page["lines"]
        lines = [f"Incomplete lines {_shown(page, len(rows), page['total'])}"]
        lines += [
            f"{row['utterance_id']} {row['npc_name'] or row['speaker_key']} "
            f"{row['content_type']} {row['source_identifier']} missing {', '.join(row['missing'])}"
            for row in rows
        ]
    else:
        def describe(row: dict[str, Any]) -> str:
            missing = ", ".join(f"{kind}={n}" for kind, n in row["missing"].items())
            return (
                f"{row['lines']} lines, ready={row['ready']}, excluded={row['excluded']}, "
                f"missing {missing}"
            )

        rows = page["groups"]
        lines = [
            f"Total: {describe(page['totals'])}",
            f"By {args.by} {_shown(page, len(rows), page['group_count'])}",
        ]
        for row in rows:
            name = row["label"] if row["label"] == row["key"] else f"{row['label']} ({row['key']})"
            lines.append(f"  {name}: {describe(row)}")
    _emit(page, as_json=args.json, text="\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# Text & pronunciation commands
# ---------------------------------------------------------------------------


def _cmd_text_prepare(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        result = svc.prepare_text(
            policy=args.policy,
            use_llm=args.use_llm,
            dialect_wording=args.dialect_wording,
            llm_base_url=args.llm_base_url,
            auto_approve_deterministic=args.auto_approve,
            reviewed_by=args.reviewer,
            skip_approved=args.skip_approved,
        )
    text = (
        f"Prepared {result['prepared_count']} utterance revision(s) "
        f"(needs_review={result['needs_review_count']}, "
        f"excluded_dynamic={result['excluded_dynamic_count']}, "
        f"approved={result['approved_count']})"
    )
    if args.use_llm:
        text += f" Glimmer applied={result['llm_applied']}, fallback={result['fallback_count']}"
        if result["llm_error_code"]:
            text += f" ({result['llm_error_code']})"
    _emit(result, as_json=args.json, text=text)
    return 0


def _cmd_pronunciation_import(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        count = svc.import_pronunciations(args.json_path)
    payload = {"imported_count": count, "path": str(args.json_path)}
    _emit(payload, as_json=args.json, text=f"Imported {count} pronunciation entry(ies).")
    return 0


def _cmd_pronunciation_list(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        entries = svc.list_pronunciations(locale=args.locale)
    payload = {"count": len(entries), "entries": [e.to_dict() for e in entries]}
    lines = [f"Pronunciation entries ({len(entries)}):"]
    for entry in entries:
        lines.append(f"  [{entry.locale}] {entry.term} -> {entry.spoken_form}")
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# Voice commands
# ---------------------------------------------------------------------------


def _cmd_voices_seed_archetypes(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        profiles = svc.seed_archetypes(
            provider_id=args.provider,
            model_revision=args.model_revision,
            auto_approve=args.auto_approve,
            reviewed_by=args.reviewer,
        )
    payload = {"seeded_count": len(profiles), "profile_ids": [p["id"] for p in profiles]}
    _emit(
        payload,
        as_json=args.json,
        text=f"Seeded {len(profiles)} fantasy voice archetype profile(s).",
    )
    return 0


def _cmd_voices_assign(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        resolutions = svc.assign_voices()
    payload = {
        "resolved_count": len(resolutions),
        "assignments": [r.to_dict() for r in resolutions],
    }
    lines = [f"Resolved {len(resolutions)} NPC voice assignment(s):"]
    for res in resolutions:
        lines.append(
            f"  {res.speaker_key} -> {res.voice_profile_id} ({res.winning_scope.value})"
        )
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_voices_explain(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        res = svc.explain_voice_assignment(args.speaker)
    payload = res.to_dict()
    text = (
        f"Speaker: {res.speaker_key}\n"
        f"  Profile: {res.voice_profile_id}\n"
        f"  Tier:    {res.winning_scope.value}\n"
        f"  Detail:  {res.explanation}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _accent_support_text(support: dict[str, Any]) -> str:
    label = {
        "not_achievable": "ACCENT NOT ACHIEVABLE WITH THIS ENGINE: ",
        "recording_missing": "RECORDING MISSING: ",
    }.get(support["state"], "")
    return label + support["explanation"]


def _accent_check_text(check: dict[str, Any]) -> str:
    if check["status"] == AccentStatus.CONFIRMED_BY_EAR:
        return f"confirmed by ear by {check['checked_by']}"
    if check["status"] == AccentStatus.MEASURED:
        return (
            f"measured by {check['checked_by']}, "
            f"{'matches' if check['matches'] else 'does not match'}"
            + (f" ({check['note']})" if check["note"] else "")
        )
    return "unverified, nobody has checked it"


def _culture_change_text(report: dict[str, Any]) -> str:
    """Describe what adding or changing culture voices does, or would do."""
    lines = [
        "Preview, nothing was changed:" if report["preview"] else "Speech cultures updated:",
        f"  Voices: {len(report['created'])} new, {len(report['updated'])} updated. "
        "Every new version is a draft until somebody approves it.",
        f"  Speakers with another voice: {report['speakers_changed']} "
        f"({report['lines_changed']} lines, {report['jobs_cancelled']} render jobs cancelled)",
    ]
    if report["reworded"]:
        lines.append(
            f"  New form of description: {len(report['reworded'])} of the updated voices. It "
            "names the accent, then age and sex, then the character, and leaves out the rhythm."
        )
    if report["lines_waiting_for_approval"]:
        lines.append(
            f"  Lines waiting for the approval of a new voice: "
            f"{report['lines_waiting_for_approval']}"
        )
    if report["recordings_dropped"]:
        lines.append(
            "  Need a new reference recording: " + ", ".join(report["recordings_dropped"])
        )
    if report["kept_recordings"]:
        lines.append(
            "  Kept, their accent comes from a recording: " + ", ".join(report["kept_recordings"])
        )
    if report["kept_edited"]:
        lines.append("  Kept because you edited them: " + ", ".join(report["kept_edited"]))
    return "\n".join(lines)


def _cmd_voices_cultures(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        payload = svc.explain_culture(args.speaker) if args.speaker else svc.culture_overview()
    if args.speaker:
        voice = payload["voice"]
        culture = payload["culture"]
        lines = [
            f"Speaker: {payload['name']} ({payload['speaker_key']})",
            f"  Culture: {culture['name'] + ' (' + culture['id'] + ')' if culture else 'none'}",
            f"  Because: {payload['explanation']}",
        ]
        if culture:
            lines += [
                f"  Speaks:  {culture['accent']} {culture['rhythm']}",
                f"  Source:  {culture['evidence']}. {culture['evidence_note']}",
            ]
        lines.append(
            f"  Voice:   {voice['name']} ({voice['slug']}, "
            f"{'approved' if voice['approved'] else 'not approved'}) by {voice['scope']}"
            if voice else "  Voice:   none"
        )
        if voice and voice["accent_support"]:
            lines += [
                f"  Accent:  {_accent_check_text(voice['accent'])}",
                f"  Engine:  {_accent_support_text(voice['accent_support'])}",
            ]
        _emit(payload, as_json=args.json, text="\n".join(lines))
        return 0

    rows = [
        row for row in payload["cultures"]
        if args.all or row["npcs"] or row["voices_created"]
    ]
    lines = [f"{'Culture':<24} {'NPCs':>6} {'Lines':>7} {'Voices':>8} {'Approved':>9}  Evidence"]
    lines += [
        f"{row['id']:<24} {row['npcs']:>6} {row['lines']:>7} "
        f"{row['voices_created']:>4}/{len(row['voices']):<3} {row['voices_approved']:>9}  "
        f"{row['evidence']}"
        for row in rows
    ]
    lines.append(f"Accents with {payload['engine_id']}:")
    for row in rows:
        support = row["accent_support"]
        checks = ", ".join(
            f"{count} {status.replace('_', ' ')}"
            for status, count in sorted(row["accent_checks"].items())
        )
        lines.append(
            f"  {row['id']:<24} {_accent_support_text(support)}"
            + (f" [{checks}]" if checks else "")
            + (f" ({row['accent_mismatches']} measured as wrong)"
               if row["accent_mismatches"] else "")
        )
    waiting = [row for row in rows if row["lines_without_approved_voice"]]
    if waiting:
        lines.append("Lines without an approved voice:")
        lines += [f"  {row['id']:<24} {row['lines_without_approved_voice']}" for row in waiting]
    if payload["without_culture"]:
        lines.append("Speakers without a culture:")
        for group in payload["without_culture"]:
            lines.append(
                f"  {group['speakers']} speakers, {group['lines']} lines: {group['explanation']}"
            )
            lines += [
                f"    {example['speaker_key']} {example['name']}"
                for example in group["examples"][:5]
            ]
    if payload["newer_catalog_available"]:
        lines.append(
            "This project keeps its own catalog, which differs from the one in this version. "
            "seed-cultures --update replaces it, including your own accent sentences."
        )
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_voices_seed_cultures(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.seed_cultures(
            catalog_path=args.catalog,
            use_shipped=args.update,
            cultures=args.culture,
            used_only=args.used_only,
            provider_id=args.provider,
            model_revision=args.model_revision,
            reviewed_by=args.reviewer,
            preview=args.preview,
        )
    _emit(report, as_json=args.json, text=_culture_change_text(report))
    return 0


def _cmd_voices_set_accent(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.set_culture_speech(
            args.culture, accent=args.accent, rhythm=args.rhythm, source=args.source,
            preview=args.preview,
        )
    _emit(report, as_json=args.json, text=_culture_change_text(report))
    return 0


def _cmd_voices_check_accent(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        check = svc.review_voice_accent(
            args.voice, args.status, checked_by=args.reviewer, note=args.note,
            matches=None if args.matches is None else args.matches == "yes",
        )
    _emit(check, as_json=args.json, text=f"{args.voice}: {_accent_check_text(check)}")
    return 0


def _cmd_voices_attach_recording(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        profile = svc.attach_voice_recording(
            args.voice, args.audio, args.transcript,
            generated_with=args.generated_with, consent=args.consent,
        )
    _emit(
        profile, as_json=args.json,
        text=f"{profile['slug']} v{profile['version']} uses this recording. Listen to it, "
        f"then approve {profile['id']}.",
    )
    return 0


def _cmd_voices_approve(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        profile = svc.approve_voice_profile(args.voice_id, args.reviewer)
    _emit(profile, as_json=args.json, text=f"Approved {profile['slug']} v{profile['version']}.")
    return 0


# ---------------------------------------------------------------------------
# Queue commands
# ---------------------------------------------------------------------------


def _cmd_queue_build(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.build_render_queue(
            provider_id=args.provider,
            model_revision=args.model_revision,
            mastering_preset_id=args.preset,
            only_approved_revisions=args.only_approved_revisions,
            game_flavor=args.flavor,
            skip_progress=args.skip_progress,
        )
    payload = report.to_dict()
    text = (
        f"Queue build complete: created={report.created}, "
        f"cache_hits={report.cache_hits}, skipped_excluded={report.skipped_excluded}, "
        f"skipped_progress={report.skipped_progress}, "
        f"total_considered={report.total_considered}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _cmd_queue_run(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        if args.provider != "synthetic-inproc":
            engine = None if args.provider == "project" else "synthetic-tts-local"
            report = svc.run_render_queue_subprocess(
                engine_id=engine,
                max_workers=args.workers,
                batch_size=args.batch_size,
                max_jobs=args.max_jobs,
            )
        else:
            if args.workers not in (None, 1):
                raise ValueError("In-process synthesis requires --workers 1")
            from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider

            report = svc.run_render_queue(
                tts_provider=SyntheticTTSProvider(),
                batch_size=args.batch_size,
                max_jobs=args.max_jobs,
            )
    payload = report.to_dict()
    text = (
        f"Queue run complete: processed={report.processed}, succeeded={report.succeeded}, "
        f"cache_hits={report.cache_hits}, failed={report.failed}, "
        f"cancelled={report.cancelled}, reclaimed_stale={report.reclaimed_stale}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


def _cmd_queue_status(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        summary = svc.queue_status()
    payload = summary.to_dict()
    counts = ", ".join(f"{k}={v}" for k, v in sorted(summary.counts_by_state.items()))
    _emit(payload, as_json=args.json, text=f"Queue total={summary.total} ({counts})")
    return 0


def _cmd_queue_retry_failed(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        retried = svc.retry_failed_jobs()
    _emit(
        {"retried_count": retried},
        as_json=args.json,
        text=f"Reset {retried} failed job(s) back to pending.",
    )
    return 0


def _cmd_queue_cancel(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        cancelled = svc.cancel_job(args.job_id)
    _emit(
        {"job_id": args.job_id, "cancelled": cancelled},
        as_json=args.json,
        text=f"Job {args.job_id} {'cancelled' if cancelled else 'was not cancellable'}.",
    )
    return 0 if cancelled else 1


# ---------------------------------------------------------------------------
# Audio & QC commands
# ---------------------------------------------------------------------------


def _cmd_audio_master(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        result = svc.master_succeeded_jobs(
            preset_id=args.preset,
            force_remaster=args.force,
            keep_pace=args.keep_pace,
            max_workers=args.workers,
        )
    text = (
        f"Mastered {result['mastered_count']} job(s) "
        f"(failed={result['failed_count']}, slowed={result['slowed_count']})."
    )
    _emit(result, as_json=args.json, text=text)
    return 0 if result["failed_count"] == 0 else 1


def _cmd_qc_run(args: argparse.Namespace) -> int:
    asr_provider = None
    if args.asr_provider == "mock":
        mock_mod = importlib.import_module("wow_voice_remaker.providers.mock_asr")
        asr_provider = mock_mod.MockASRProvider()

    with _open_studio_service(args.project) as svc:
        result = svc.run_qc(
            asr_provider=asr_provider,
            use_local_asr=args.asr_provider == "faster-whisper",
            include_already_checked=args.recheck,
            max_workers=args.workers,
        )
    text = (
        f"QC evaluated {result['evaluated']} delivery artifact(s): "
        f"passed={result['passed']}, warning={result['warning']}, failed={result['failed']}"
    )
    _emit(result, as_json=args.json, text=text)
    return 0


def _cmd_qc_acoustics(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.acoustic_report(voice_profile_id=args.profile, max_workers=args.workers)
    if args.out is not None:
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    lines = [
        f"Acoustic review of {report['analyzed_clips']} master(s): "
        f"{report['finding_count']} advisory hint(s), {len(report['unreadable'])} unreadable. "
        "Uncalibrated estimates, QC and approval are unchanged."
    ]
    for profile in report["profiles"]:
        comparison = profile["consistency"]
        lines.append(
            f"  {profile['slug']} v{profile['version']}: {comparison['clips']} clip(s), "
            f"{comparison['status']}"
        )
        for hint in comparison["findings"]:
            lines.append(f"    {hint['code']} {hint['metric']}: {hint['message']}")
        for clip in profile["clips"]:
            own = clip["acoustics"]["findings"]
            for hint in (*own, *comparison["outliers"].get(clip["job_id"], ())):
                lines.append(
                    f"    {clip['job_id']} {hint['code']}: {hint['measured']} "
                    f"(reference {hint['reference']})"
                )
    for item in report["unreadable"]:
        lines.append(f"  {item['job_id']}: {item['error']}")
    _emit(report, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_qc_approve_passing(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        result = svc.approve_passing_artifacts(
            reviewed_by=args.reviewer,
            allow_warning=not args.strict,
        )
    text = (
        f"Approved {result['approved_count']} passing artifact(s) "
        f"(skipped_failed={result['skipped_failed_count']})."
    )
    _emit(result, as_json=args.json, text=text)
    return 0


# ---------------------------------------------------------------------------
# Export & install commands
# ---------------------------------------------------------------------------


def _cmd_export_build(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        result = svc.build_export(
            adapter_id=args.adapter,
            locale=args.locale,
            allow_partial=args.allow_partial,
            max_package_bytes=args.max_bytes,
            max_module_clips=args.split_clips,
            max_module_audio_bytes=args.split_audio_bytes,
        )
    text = (
        f"Built export {result['build_id']} ({', '.join(result['module_names'])}): "
        f"exported={result['exported_count']}, missing={result['missing_count']}, "
        f"unplayed_progress={result['unplayed_progress_count']}, "
        f"completeness={result['build_completeness']}\n"
        f"  Staging: {result['staging_dir']}"
    )
    _emit(result, as_json=args.json, text=text)
    return 0


def _cmd_export_validate(args: argparse.Namespace) -> int:
    val_mod = importlib.import_module("wow_voice_remaker.export.validator")
    validator_cls = val_mod.StagingValidator
    validator = validator_cls(max_package_bytes=args.max_bytes)
    report = validator.validate(args.staging, max_package_bytes=args.max_bytes)
    payload = report.to_dict()
    status = "PASSED" if report.passed else f"FAILED ({', '.join(report.error_codes)})"
    text = (
        f"Staging validation {status}: {report.staging_dir}\n"
        f"  Files: {report.checked_files} | Audio: {report.checked_audio_files} | "
        f"Bytes: {report.total_bytes}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0 if report.passed else 2


def _cmd_export_package(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        zip_path = svc.package_export(
            args.build_id,
            args.out,
            max_package_bytes=args.max_bytes,
        )
    payload = {"build_id": args.build_id, "zip_path": str(zip_path)}
    _emit(payload, as_json=args.json, text=f"Packaged export {args.build_id} -> {zip_path}")
    return 0


def _cmd_export_check_player(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        report = svc.check_export_with_player(args.build_id, args.player)
    unplayed = ", ".join(f"{n} {event}" for event, n in report["unplayed_events"].items())
    lines = [
        f"VoiceOver {report['player_version']} plays {report['played']} of "
        f"{report['checked']} line(s): {'PASSED' if report['passed'] else 'FAILED'}",
        *([f"  Never requested by this player: {unplayed}"] if unplayed else []),
        *(f"  {problem}" for problem in report["problems"][:20]),
    ]
    _emit(report, as_json=args.json, text="\n".join(lines))
    return 0 if report["passed"] else 2


def _cmd_export_bundle(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        result = svc.bundle_export(
            args.build_id, args.player, args.out,
            addons=args.addon, max_package_bytes=args.max_bytes,
        )
    text = (
        f"Bundled {', '.join(result['addons'])} -> {result['zip_path']}\n"
        f"  Bytes: {result['byte_size']} | SHA-256: {result['sha256']}"
    )
    _emit(result, as_json=args.json, text=text)
    return 0


def _cmd_export_install(args: argparse.Namespace) -> int:
    with _open_studio_service(args.project) as svc:
        receipt = svc.install_export(
            args.build_id,
            args.addons_dir,
            backup_dir=args.backup_dir,
            receipt_dir=args.receipt_dir,
            use_symlink=args.symlink,
            max_package_bytes=args.max_bytes,
        )
    payload = receipt.to_dict()
    text = (
        f"Installed {receipt.module_name} -> {', '.join(receipt.installed_paths)}\n"
        f"  Backup:  {', '.join(receipt.backup_paths) or 'none'}\n"
        f"  Receipt: {receipt.receipt_path}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 0


# ---------------------------------------------------------------------------
# Cookbook & Desktop API server commands
# ---------------------------------------------------------------------------


def _cmd_cookbook_list(args: argparse.Namespace) -> int:
    matcher_mod = importlib.import_module("wow_voice_remaker.cookbook.matcher")
    report = run_doctor(project_root=args.project)
    hw = matcher_mod.HardwareProfile.from_doctor_report(report)
    if args.vram_gb is not None:
        vram_mb = int(round(float(args.vram_gb) * 1024))
        hw = matcher_mod.HardwareProfile(
            gpu_name=hw.gpu_name or f"Simulated {args.vram_gb:g} GB GPU",
            vram_total_mb=vram_mb,
            vram_free_mb=vram_mb,
            disk_free_gb=hw.disk_free_gb,
            ffmpeg_available=hw.ffmpeg_available,
            cpu_only=vram_mb <= 0,
        )
    matches = matcher_mod.evaluate_presets_fit(hw)
    payload = {
        "hardware": hw.to_dict(),
        "presets": [m.to_dict() for m in matches],
    }
    lines = [
        f"Hardware: {hw.gpu_name or 'CPU-only'} "
        f"({hw.vram_total_gb:.1f} GB VRAM, {hw.disk_free_gb:.1f} GB disk free)"
    ]
    for m in matches:
        lines.append(
            f"  [{m.fit_status.value:17s}] {m.id:30s} {m.badge_text:24s} - {m.title}"
        )
    _emit(payload, as_json=args.json, text="\n".join(lines))
    return 0


def _cmd_serve_api(args: argparse.Namespace) -> int:
    server_mod = importlib.import_module("wow_voice_remaker.server.api")
    argv: list[str] = ["--host", args.host, "--port", str(args.port)]
    if args.project is not None:
        argv.extend(["--project", str(args.project)])
    if args.models_root is not None:
        argv.extend(["--models-root", str(args.models_root)])
    return int(server_mod.run_server(argv))


# ---------------------------------------------------------------------------
# Eval bake-off command
# ---------------------------------------------------------------------------


def _cmd_eval_run(args: argparse.Namespace) -> int:
    seeds = tuple(int(part.strip()) for part in args.seeds.split(",") if part.strip())
    asr_provider = None
    if args.asr_provider == "mock":
        mock_mod = importlib.import_module("wow_voice_remaker.providers.mock_asr")
        asr_provider = mock_mod.MockASRProvider()

    if args.project is not None:
        with _open_studio_service(args.project) as svc:
            report = svc.run_bakeoff(
                eval_corpus_path=args.corpus,
                watchlist_path=args.watchlist,
                seeds=seeds,
                output_dir=args.out,
                asr_provider=asr_provider,
                max_items=args.max_items,
                max_workers=args.workers,
            )
    else:
        bakeoff_mod = importlib.import_module("wow_voice_remaker.eval.bakeoff")
        synth_mod = importlib.import_module("wow_voice_remaker.providers.synthetic_tts")
        runner_cls = bakeoff_mod.BakeoffRunner
        synth_cls = synth_mod.SyntheticTTSProvider
        repo_root = find_repo_root()
        corpus_path = args.corpus or (repo_root / "fixtures" / "bakeoff_eval" / "eval_corpus.json")
        watchlist_path = args.watchlist or (
            repo_root / "fixtures" / "bakeoff_eval" / "entity_watchlist.json"
        )
        out_dir = args.out or (Path.cwd() / "bakeoff_output")
        engines = {
            "synthetic-44k": synth_cls(
                provider_id="synthetic-44k", model_revision="synthetic-v1-44k", sample_rate_hz=44100
            ),
            "synthetic-24k": synth_cls(
                provider_id="synthetic-24k", model_revision="synthetic-v1-24k", sample_rate_hz=24000
            ),
        }
        report = runner_cls(asr_provider=asr_provider).run(
            eval_corpus_path=corpus_path,
            engines=engines,
            output_dir=out_dir,
            watchlist_path=watchlist_path,
            seeds=seeds,
            max_items=args.max_items,
            max_workers=args.workers,
        )

    payload = report.to_dict()
    failures = sum(summary.failed_runs for summary in report.engine_summaries)
    text = (
        f"Bake-off complete ({report.item_count} items x {len(report.seeds)} seeds)\n"
        f"  Failed samples: {failures} of {len(report.samples)}\n"
        f"  ASR mode:       {report.asr_mode}\n"
        f"  Blind HTML:     {report.blind_html_path}\n"
        f"  Blind JSON:     {report.blind_json_path}\n"
        f"  Unblinding key: {report.unblinding_key_path}"
    )
    _emit(payload, as_json=args.json, text=text)
    return 1 if any(s.succeeded_runs == 0 for s in report.engine_summaries) else 0


# ---------------------------------------------------------------------------
# Parser assembly
# ---------------------------------------------------------------------------


def _add_project_and_json_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("."),
        help="Target project workspace directory (default: current directory).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )


def _add_workers_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workers",
        "--max-workers",
        type=int,
        help="Parallel CPU jobs (default: automatic, up to 8). Use 1 for serial execution.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with all studio workflow subcommands."""
    parser = argparse.ArgumentParser(
        prog="wow-voice-remaker",
        description="Local-first production studio for WoW Classic & TBC AI voice packs.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # doctor
    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Check Python, SQLite, FFmpeg, GPU/VRAM, disk space, and WoW installations.",
    )
    doctor_parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Optional project root directory to check free disk space against.",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Emit JSON diagnostics.")
    doctor_parser.set_defaults(handler=_cmd_doctor)

    # list-models
    models_parser = subparsers.add_parser(
        "list-models",
        help="List reviewed model recipes from recipes/models.json.",
    )
    models_parser.add_argument(
        "--task",
        choices=[t.value for t in ModelTask],
        default=None,
        help="Filter recipes by model task (tts, text, asr).",
    )
    models_parser.add_argument(
        "--tier",
        choices=[*[t.value for t in ModelTier], "all"],
        default=None,
        help="Filter recipes by recipe tier (or 'all').",
    )
    models_parser.add_argument(
        "--recipes",
        type=Path,
        default=None,
        help="Optional custom path to a models.json catalog file.",
    )
    models_parser.add_argument("--json", action="store_true", help="Emit JSON recipe metadata.")
    models_parser.set_defaults(handler=_cmd_list_models)

    # init-project
    init_project_parser = subparsers.add_parser(
        "init-project",
        help="Create a project workspace directory layout and project.json configuration.",
    )
    init_project_parser.add_argument("dir", type=Path, help="Target project workspace directory.")
    init_project_parser.add_argument("--name", default=None, help="Human-readable project name.")
    init_project_parser.add_argument(
        "--flavor",
        choices=[f.value for f in GameFlavor],
        default=GameFlavor.CLASSIC_ERA.value,
        help="Target WoW game flavor.",
    )
    init_project_parser.add_argument("--locale", default="enUS", help="Project locale code.")
    init_project_parser.add_argument(
        "--dynamic-var-policy",
        choices=[p.value for p in DynamicVarPolicy],
        default=DynamicVarPolicy.STRICT_NEUTRAL.value,
        help="Policy for dynamic WoW template tokens ($N, $C, $R, $G).",
    )
    init_project_parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    init_project_parser.set_defaults(handler=_cmd_init_project)

    # init-db
    init_db_parser = subparsers.add_parser(
        "init-db",
        help="Initialize or migrate the SQLite project database in a workspace.",
    )
    init_db_parser.add_argument(
        "--project",
        type=Path,
        default=Path("."),
        help="Target project workspace directory (default: current directory).",
    )
    init_db_parser.add_argument("--name", default=None, help="Optional project name override.")
    init_db_parser.add_argument(
        "--flavor",
        choices=[f.value for f in GameFlavor],
        default=None,
        help="Optional target WoW game flavor override.",
    )
    init_db_parser.add_argument("--locale", default=None, help="Optional locale code override.")
    init_db_parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    init_db_parser.set_defaults(handler=_cmd_init_db)

    # corpus {inspect, apply, coverage, conflicts, resolve, gaps}
    corpus_parser = subparsers.add_parser("corpus", help="Inspect, apply, and report on corpora.")
    corpus_sub = corpus_parser.add_subparsers(dest="corpus_cmd", metavar="<subcommand>")

    c_inspect = corpus_sub.add_parser("inspect", help="Dry-run inspect a corpus snapshot.")
    _add_project_and_json_args(c_inspect)
    c_inspect.add_argument("--adapter", required=True, help="Corpus importer adapter ID.")
    c_inspect.add_argument("--path", type=Path, required=True, help="Path to snapshot file.")
    c_inspect.add_argument("--flavor", choices=[f.value for f in GameFlavor], default=None)
    c_inspect.add_argument("--locale", default=None)
    c_inspect.add_argument("--source-name", default=None)
    c_inspect.add_argument("--revision", default="local")
    c_inspect.add_argument("--license", default="Local user-supplied corpus snapshot")
    c_inspect.set_defaults(handler=_cmd_corpus_inspect)

    c_apply = corpus_sub.add_parser("apply", help="Transactionally import a corpus snapshot.")
    _add_project_and_json_args(c_apply)
    c_apply.add_argument("--adapter", required=True, help="Corpus importer adapter ID.")
    c_apply.add_argument("--path", type=Path, required=True, help="Path to snapshot file.")
    c_apply.add_argument("--flavor", choices=[f.value for f in GameFlavor], default=None)
    c_apply.add_argument("--locale", default=None)
    c_apply.add_argument("--source-name", default=None)
    c_apply.add_argument("--revision", default="local")
    c_apply.add_argument("--license", default="Local user-supplied corpus snapshot")
    c_apply.add_argument("--copyright", default=None)
    c_apply.set_defaults(handler=_cmd_corpus_apply)

    c_cov = corpus_sub.add_parser("coverage", help="Generate a corpus coverage report.")
    _add_project_and_json_args(c_cov)
    c_cov.add_argument("--flavor", choices=[f.value for f in GameFlavor], default=None)
    c_cov.add_argument("--locale", default=None)
    c_cov.set_defaults(handler=_cmd_corpus_coverage)

    def add_page_args(command: argparse.ArgumentParser) -> None:
        _add_project_and_json_args(command)
        command.add_argument("--flavor", choices=[f.value for f in GameFlavor], default=None)
        command.add_argument("--locale", default=None)
        command.add_argument("--limit", type=int, default=100, help="Page size, up to 500.")
        command.add_argument("--offset", type=int, default=0)

    c_conf = corpus_sub.add_parser("conflicts", help="List differences between imported sources.")
    add_page_args(c_conf)
    c_conf.add_argument("--status", choices=["open", "resolved", "all"], default="open")
    c_conf.add_argument("--kind", choices=["npc", "utterance"], default=None)
    c_conf.set_defaults(handler=_cmd_corpus_conflicts)

    c_res = corpus_sub.add_parser("resolve", help="Choose which source a conflict should use.")
    _add_project_and_json_args(c_res)
    c_res.add_argument("conflict_id", nargs="?", default=None)
    c_res.add_argument("--source", default=None, help="Winning source ID for this conflict.")
    c_res.add_argument(
        "--priority", default=None,
        help="Comma-separated source IDs, best first. Resolves all conflicts between them.",
    )
    c_res.add_argument("--reviewer", default="studio-user")
    c_res.add_argument("--note", default=None)
    c_res.set_defaults(handler=_cmd_corpus_resolve)

    c_carry = corpus_sub.add_parser(
        "carry-over", help="Reuse reviewed lines of another game version. Preview by default."
    )
    _add_project_and_json_args(c_carry)
    c_carry.add_argument(
        "--from", dest="source_flavor", choices=[f.value for f in GameFlavor], required=True
    )
    c_carry.add_argument(
        "--flavor", choices=[f.value for f in GameFlavor], default=None,
        help="Game version that receives the lines. The project's own by default.",
    )
    c_carry.add_argument("--locale", default=None)
    c_carry.add_argument("--apply", action="store_true", help="Write the result.")
    c_carry.set_defaults(handler=_cmd_corpus_carry_over)

    c_gaps = corpus_sub.add_parser(
        "gaps", help="Count lines without a speaker, voice, approved script or approved audio."
    )
    add_page_args(c_gaps)
    c_gaps.add_argument("--by", choices=["zone", "npc", "type", "source"], default="zone")
    c_gaps.add_argument(
        "--missing", choices=["speaker", "voice", "script", "audio"], default=None
    )
    c_gaps.add_argument("--zone", default=None, help="Zone name, or - for none recorded.")
    c_gaps.add_argument("--speaker", default=None, help="Key such as tbc_anniversary:creature:1.")
    c_gaps.add_argument("--type", choices=[c.value for c in ContentType], default=None)
    c_gaps.add_argument("--source", default=None, help="Corpus source ID.")
    c_gaps.add_argument("--lines", action="store_true", help="List the incomplete lines.")
    c_gaps.set_defaults(handler=_cmd_corpus_gaps)

    # text {prepare}
    text_parser = subparsers.add_parser("text", help="Deterministic speech text preparation.")
    text_sub = text_parser.add_subparsers(dest="text_cmd", metavar="<subcommand>")

    t_prep = text_sub.add_parser("prepare", help="Run 6-stage deterministic text preparation.")
    _add_project_and_json_args(t_prep)
    t_prep.add_argument(
        "--policy",
        choices=[p.value for p in DynamicVarPolicy],
        default=None,
    )
    t_prep.add_argument(
        "--use-llm", action="store_true",
        help="Request draft revisions from the local glimmer-local service. No auto-approval.",
    )
    t_prep.add_argument(
        "--dialect-wording", action="store_true",
        help="With --use-llm: allow light dialect wording that differs from the text on screen. "
             "Every changed line waits for a script review.",
    )
    t_prep.add_argument(
        "--llm-base-url", default=None,
        help="Loopback base URL for --use-llm (default WOW_VR_GLIMMER_BASE_URL or localhost:8000).",
    )
    t_prep.add_argument("--auto-approve", action="store_true")
    t_prep.add_argument(
        "--skip-approved", action="store_true", help="Leave lines with an approved script alone."
    )
    t_prep.add_argument("--reviewer", default="cli")
    t_prep.set_defaults(handler=_cmd_text_prepare)

    # pronunciation {import, list}
    pron_parser = subparsers.add_parser(
        "pronunciation", help="Manage project pronunciation dictionary."
    )
    pron_sub = pron_parser.add_subparsers(dest="pron_cmd", metavar="<subcommand>")

    p_import = pron_sub.add_parser("import", help="Import pronunciation entries from JSON.")
    _add_project_and_json_args(p_import)
    p_import.add_argument("json_path", type=Path, help="Path to pronunciation JSON file.")
    p_import.set_defaults(handler=_cmd_pronunciation_import)

    p_list = pron_sub.add_parser("list", help="List pronunciation entries in this project.")
    _add_project_and_json_args(p_list)
    p_list.add_argument("--locale", default=None)
    p_list.set_defaults(handler=_cmd_pronunciation_list)

    # voices {seed-archetypes, assign, explain}
    voices_parser = subparsers.add_parser("voices", help="Manage voice profiles and assignments.")
    voices_sub = voices_parser.add_subparsers(dest="voices_cmd", metavar="<subcommand>")

    v_seed = voices_sub.add_parser("seed-archetypes", help="Seed original fantasy archetypes.")
    _add_project_and_json_args(v_seed)
    v_seed.add_argument("--provider", default=None)
    v_seed.add_argument("--model-revision", default=None)
    v_seed.add_argument("--auto-approve", action="store_true")
    v_seed.add_argument("--reviewer", default="cli")
    v_seed.set_defaults(handler=_cmd_voices_seed_archetypes)

    v_cultures = voices_sub.add_parser(
        "cultures", help="Show speech cultures with their speakers, voices and gaps.",
    )
    _add_project_and_json_args(v_cultures)
    v_cultures.add_argument(
        "--speaker", default=None,
        help="Explain one speaker instead, for example classic_era:creature:1234.",
    )
    v_cultures.add_argument(
        "--all", action="store_true", help="Also list cultures without speakers or voices.",
    )
    v_cultures.set_defaults(handler=_cmd_voices_cultures)

    v_seed_cultures = voices_sub.add_parser(
        "seed-cultures", help="Add or update the original voices of the speech cultures.",
    )
    _add_project_and_json_args(v_seed_cultures)
    v_seed_cultures.add_argument(
        "--preview", action="store_true", help="Report the changes without making them.",
    )
    v_seed_cultures.add_argument(
        "--used-only", action="store_true",
        help="Only create voices for cultures that occur in this project.",
    )
    v_seed_cultures.add_argument(
        "--culture", action="append", default=None, help="Only this culture ID. Repeatable.",
    )
    catalog_choice = v_seed_cultures.add_mutually_exclusive_group()
    catalog_choice.add_argument(
        "--catalog", default=None, help="Use this catalog file and keep a copy in the project.",
    )
    catalog_choice.add_argument(
        "--update", action="store_true",
        help="Replace the project's catalog with the one from this version.",
    )
    v_seed_cultures.add_argument("--provider", default=None)
    v_seed_cultures.add_argument("--model-revision", default=None)
    v_seed_cultures.add_argument("--reviewer", default="cli")
    v_seed_cultures.set_defaults(handler=_cmd_voices_seed_cultures)

    v_accent = voices_sub.add_parser(
        "set-accent", help="Change the accent sentence shared by all voices of a culture.",
    )
    _add_project_and_json_args(v_accent)
    v_accent.add_argument("--culture", required=True, help="Culture ID, for example dwarf.")
    v_accent.add_argument("--accent", default=None, help="New accent sentence.")
    v_accent.add_argument(
        "--rhythm", default=None,
        help="New rhythm sentence, a note for listeners. Engines do not receive it.",
    )
    v_accent.add_argument(
        "--source", choices=ACCENT_SOURCES, default=None,
        help="Where the accent comes from: the description, a short tag, or a recording.",
    )
    v_accent.add_argument("--preview", action="store_true")
    v_accent.set_defaults(handler=_cmd_voices_set_accent)

    v_check = voices_sub.add_parser(
        "check-accent", help="Record whether a voice really has the accent of its culture.",
    )
    _add_project_and_json_args(v_check)
    v_check.add_argument("--voice", required=True, help="Voice slug, e.g. culture.dwarf.male_1.")
    v_check.add_argument("--status", required=True, choices=[s.value for s in AccentStatus])
    v_check.add_argument(
        "--matches", choices=("yes", "no"), default=None, help="Result of a measurement.",
    )
    v_check.add_argument(
        "--reviewer", required=True, help="Your name, or the tool that measured the accent.",
    )
    v_check.add_argument("--note", default="")
    v_check.set_defaults(handler=_cmd_voices_check_accent)

    v_attach = voices_sub.add_parser(
        "attach-recording", help="Let a voice copy a recording, for example one with an accent.",
    )
    _add_project_and_json_args(v_attach)
    v_attach.add_argument("--voice", required=True, help="Voice slug, e.g. culture.dwarf.male_1.")
    v_attach.add_argument("--audio", required=True, type=Path, help="Clip of 3 to 30 seconds.")
    v_attach.add_argument("--transcript", required=True, help="The exact words of the clip.")
    v_origin = v_attach.add_mutually_exclusive_group(required=True)
    v_origin.add_argument(
        "--generated-with", default="", help="Models that generated the clip. Nobody recorded it.",
    )
    v_origin.add_argument(
        "--consent", default="", help="Who speaks and how this person agreed to the use.",
    )
    v_attach.set_defaults(handler=_cmd_voices_attach_recording)

    v_approve = voices_sub.add_parser("approve", help="Approve one voice after listening to it.")
    _add_project_and_json_args(v_approve)
    v_approve.add_argument("--voice-id", required=True, help="Profile ID (vp-...).")
    v_approve.add_argument("--reviewer", required=True)
    v_approve.set_defaults(handler=_cmd_voices_approve)

    v_assign = voices_sub.add_parser("assign", help="Resolve all NPC voice assignments.")
    _add_project_and_json_args(v_assign)
    v_assign.set_defaults(handler=_cmd_voices_assign)

    v_explain = voices_sub.add_parser("explain", help="Explain voice resolution for a speaker.")
    _add_project_and_json_args(v_explain)
    v_explain.add_argument("--speaker", required=True, help="Canonical speaker_key.")
    v_explain.set_defaults(handler=_cmd_voices_explain)

    # queue {build, run, status, retry-failed, cancel}
    queue_parser = subparsers.add_parser("queue", help="Manage persistent TTS render queue.")
    queue_sub = queue_parser.add_subparsers(dest="queue_cmd", metavar="<subcommand>")

    q_build = queue_sub.add_parser("build", help="Enqueue missing renders with cache dedup.")
    _add_project_and_json_args(q_build)
    q_build.add_argument("--provider", default=None)
    q_build.add_argument("--model-revision", default=None)
    q_build.add_argument("--preset", default=None)
    q_build.add_argument("--only-approved-revisions", action="store_true")
    q_build.add_argument(
        "--flavor", choices=[f.value for f in GameFlavor], default=None,
        help="Only this game version, if the project holds several.",
    )
    q_build.add_argument(
        "--skip-progress", action="store_true",
        help="Leave out quest progress lines. The player never plays them.",
    )
    q_build.set_defaults(handler=_cmd_queue_build)

    q_run = queue_sub.add_parser("run", help="Run pending render queue jobs.")
    _add_project_and_json_args(q_run)
    _add_workers_arg(q_run)
    q_run.add_argument(
        "--provider",
        choices=("project", "synthetic-worker", "synthetic-inproc"),
        default="project",
        help="Use the project provider by default, or select a synthetic test worker.",
    )
    q_run.add_argument("--batch-size", type=int, default=16)
    q_run.add_argument("--max-jobs", type=int, default=None)
    q_run.set_defaults(handler=_cmd_queue_run)

    q_status = queue_sub.add_parser("status", help="Show render queue status counts.")
    _add_project_and_json_args(q_status)
    q_status.set_defaults(handler=_cmd_queue_status)

    q_retry = queue_sub.add_parser("retry-failed", help="Retry all failed render jobs.")
    _add_project_and_json_args(q_retry)
    q_retry.set_defaults(handler=_cmd_queue_retry_failed)

    q_cancel = queue_sub.add_parser("cancel", help="Cancel a render job by ID.")
    _add_project_and_json_args(q_cancel)
    q_cancel.add_argument("job_id", help="Render job ID to cancel.")
    q_cancel.set_defaults(handler=_cmd_queue_cancel)

    # audio {master}
    audio_parser = subparsers.add_parser("audio", help="FFmpeg audio mastering commands.")
    audio_sub = audio_parser.add_subparsers(dest="audio_cmd", metavar="<subcommand>")

    a_master = audio_sub.add_parser("master", help="Master succeeded renders via FFmpeg.")
    _add_project_and_json_args(a_master)
    _add_workers_arg(a_master)
    a_master.add_argument("--preset", default=None)
    a_master.add_argument("--force", action="store_true")
    a_master.add_argument(
        "--keep-pace", action="store_true",
        help="Do not slow down clips that speak faster than the pace of their voice.",
    )
    a_master.set_defaults(handler=_cmd_audio_master)

    # qc {run, approve-passing}
    qc_parser = subparsers.add_parser("qc", help="Automated signal & ASR QC triage commands.")
    qc_sub = qc_parser.add_subparsers(dest="qc_cmd", metavar="<subcommand>")

    qc_run = qc_sub.add_parser("run", help="Run Signal + optional ASR QC on delivery artifacts.")
    _add_project_and_json_args(qc_run)
    _add_workers_arg(qc_run)
    qc_run.add_argument(
        "--asr-provider", choices=("none", "mock", "faster-whisper"), default="none",
        help="Signal only (default), simulate recognition, or use installed local Faster-Whisper.",
    )
    qc_run.add_argument("--recheck", action="store_true")
    qc_run.set_defaults(handler=_cmd_qc_run)

    qc_acoustics = qc_sub.add_parser(
        "acoustics", help="Advisory noise, reverb and voice consistency report on WAV masters."
    )
    _add_project_and_json_args(qc_acoustics)
    _add_workers_arg(qc_acoustics)
    qc_acoustics.add_argument("--profile", default=None, help="Only this voice profile ID.")
    qc_acoustics.add_argument("--out", type=Path, default=None, help="Also write a JSON report.")
    qc_acoustics.set_defaults(handler=_cmd_qc_acoustics)

    qc_approve = qc_sub.add_parser("approve-passing", help="Approve QC-passing delivery artifacts.")
    _add_project_and_json_args(qc_approve)
    qc_approve.add_argument("--reviewer", required=True, help="Reviewer identifier.")
    qc_approve.add_argument(
        "--strict",
        action="store_true",
        help="Approve only 'passed' artifacts (exclude 'warning').",
    )
    qc_approve.set_defaults(handler=_cmd_qc_approve_passing)

    # export {build, validate, package, install}
    export_parser = subparsers.add_parser(
        "export", help="Build, validate, package, and install VoiceOver addon modules."
    )
    export_sub = export_parser.add_subparsers(dest="export_cmd", metavar="<subcommand>")

    e_build = export_sub.add_parser("build", help="Stage and validate a pure-build export.")
    _add_project_and_json_args(e_build)
    e_build.add_argument("--adapter", default=None)
    e_build.add_argument("--locale", default=None)
    e_build.add_argument("--allow-partial", action="store_true")
    e_build.add_argument("--max-bytes", type=int, default=None)
    e_build.add_argument(
        "--split-clips", type=int, default=None,
        help="Recordings per module, 5000 at most and by default.",
    )
    e_build.add_argument(
        "--split-audio-bytes", type=int, default=None,
        help="Divide a larger pack into modules of at most this much audio.",
    )
    e_build.set_defaults(handler=_cmd_export_build)

    e_val = export_sub.add_parser("validate", help="Run strict staging validation checks.")
    e_val.add_argument("--staging", type=Path, required=True, help="Staged module or build folder.")
    e_val.add_argument("--max-bytes", type=int, default=None)
    e_val.add_argument("--json", action="store_true")
    e_val.set_defaults(handler=_cmd_export_validate)

    e_pkg = export_sub.add_parser("package", help="Package a validated build into a ZIP archive.")
    _add_project_and_json_args(e_pkg)
    e_pkg.add_argument("--build-id", required=True)
    e_pkg.add_argument("--out", type=Path, required=True)
    e_pkg.add_argument("--max-bytes", type=int, default=None)
    e_pkg.set_defaults(handler=_cmd_export_package)

    e_chk = export_sub.add_parser(
        "check-player", help="Ask a local copy of the VoiceOver player for every line of a build."
    )
    _add_project_and_json_args(e_chk)
    e_chk.add_argument("--build-id", required=True)
    e_chk.add_argument(
        "--player", type=Path, required=True, help="AI_VoiceOver folder, or the AddOns folder."
    )
    e_chk.set_defaults(handler=_cmd_export_check_player)

    e_bun = export_sub.add_parser(
        "bundle", help="Put the player and all modules of a build into one local ZIP."
    )
    _add_project_and_json_args(e_bun)
    e_bun.add_argument("--build-id", required=True)
    e_bun.add_argument(
        "--player", type=Path, required=True, help="AI_VoiceOver folder that you downloaded."
    )
    e_bun.add_argument("--out", type=Path, required=True)
    e_bun.add_argument(
        "--addon", type=Path, action="append", default=[], help="Further addon folder to include."
    )
    e_bun.add_argument("--max-bytes", type=int, default=None, help="Size limit of each module.")
    e_bun.set_defaults(handler=_cmd_export_bundle)

    e_inst = export_sub.add_parser(
        "install", help="Backup-safe atomic installation into Interface/AddOns."
    )
    _add_project_and_json_args(e_inst)
    e_inst.add_argument("--build-id", required=True)
    e_inst.add_argument("--addons-dir", type=Path, required=True)
    e_inst.add_argument("--backup-dir", type=Path, default=None)
    e_inst.add_argument("--receipt-dir", type=Path, default=None)
    e_inst.add_argument("--symlink", action="store_true")
    e_inst.add_argument("--max-bytes", type=int, default=None)
    e_inst.set_defaults(handler=_cmd_export_install)

    # cookbook {list}
    cb_parser = subparsers.add_parser(
        "cookbook", help="Hardware-aware model cookbook and one-click presets."
    )
    cb_sub = cb_parser.add_subparsers(dest="cookbook_cmd", metavar="<subcommand>")

    cb_list = cb_sub.add_parser(
        "list", help="List predefined cookbook recipes with hardware fit badges."
    )
    cb_list.add_argument("--project", type=Path, default=None)
    cb_list.add_argument(
        "--vram-gb",
        type=float,
        default=None,
        help="Optional simulated GPU VRAM (GB) for compatibility preview.",
    )
    cb_list.add_argument("--json", action="store_true")
    cb_list.set_defaults(handler=_cmd_cookbook_list)

    # serve-api (used by Electron desktop shell)
    srv_parser = subparsers.add_parser(
        "serve-api",
        help="Start the local-only authenticated JSON API for the Electron desktop app.",
    )
    srv_parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host.")
    srv_parser.add_argument("--port", type=int, default=0, help="Port (0 = ephemeral).")
    srv_parser.add_argument("--project", type=Path, default=None)
    srv_parser.add_argument("--models-root", type=Path, default=None)
    srv_parser.set_defaults(handler=_cmd_serve_api)

    # eval {run}
    eval_parser = subparsers.add_parser("eval", help="Multi-seed TTS bake-off harness.")
    eval_sub = eval_parser.add_subparsers(dest="eval_cmd", metavar="<subcommand>")

    ev_run = eval_sub.add_parser("run", help="Run bake-off evaluation & blind A/B packet export.")
    ev_run.add_argument("--project", type=Path, default=None)
    ev_run.add_argument("--corpus", type=Path, default=None)
    ev_run.add_argument("--watchlist", type=Path, default=None)
    ev_run.add_argument("--out", type=Path, default=None)
    ev_run.add_argument("--seeds", default="101,202,303")
    ev_run.add_argument("--max-items", type=int, default=None)
    _add_workers_arg(ev_run)
    ev_run.add_argument("--asr-provider", choices=("mock", "none"), default="mock")
    ev_run.add_argument("--json", action="store_true")
    ev_run.set_defaults(handler=_cmd_eval_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        return int(handler(args))
    except (RemakerError, ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
