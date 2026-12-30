"""Cross-check a pack's provenance and reported coverage against its audio entries."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from wow_voice_remaker.domain import CreationMethod, ModelTask
from wow_voice_remaker.export.split import manifest_part
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.voices.registry import verified_rights_status

LookupEntries = Sequence[tuple[str, str, dict[str, Any]]]


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _digest(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[a-fA-F0-9]{64}", value))


def _labels(value: object) -> bool:
    return isinstance(value, list) and all(_text(label) for label in value)


def _records(manifest: Mapping[str, Any], group: str, *fields: str) -> list[dict[str, Any]]:
    rows = manifest.get(group)
    if not isinstance(rows, list) or not rows or any(
        not isinstance(row, dict) or not all(_text(row.get(field)) for field in fields)
        for row in rows
    ):
        raise ValueError(f"Missing or incomplete manifest records in {group}")
    return rows


def check_provenance(
    manifest: Mapping[str, Any],
    registry: RecipeRegistry,
    entries: LookupEntries,
) -> None:
    """Require every published model, source and profile to be linked from a recording."""
    if (
        not _text(manifest.get("generator")) or not _text(manifest.get("built_at"))
        or not _digest(manifest.get("approvals_sha256"))
        or not _labels(manifest.get("known_limitations"))
    ):
        raise ValueError("Invalid generator, build time, approval digest or limitations")

    models = _records(manifest, "models", "provider_id", "model_revision", "license_id")
    for row in models:
        provider = row["provider_id"]
        requirements = row.get("disclosure_requirements")
        if not _labels(requirements) or row["license_id"].strip().lower() == "unspecified":
            raise ValueError("Incomplete model license or disclosure requirements")
        if provider in registry:
            recipe = registry.get(provider)
            required = set(recipe.disclosure_requirements) | set(recipe.capabilities.disclosures)
            if (
                recipe.task != ModelTask.TTS
                or row["license_id"] != recipe.license_id
                or row.get("license_url") != recipe.license_url
                or row.get("commercial_allowed") is not recipe.commercial_allowed
                or row.get("model_identifier") != recipe.model_identifier
                or not required.issubset(requirements)
            ):
                raise ValueError(f"Model metadata differs from the recipe for {provider}")

    sources = _records(
        manifest, "corpus_snapshots", "source_id", "source_name", "adapter_id",
        "upstream_revision", "license_notes", "game_flavor", "locale",
    )
    for row in sources:
        if not _digest(row.get("import_sha256")):
            raise ValueError("Invalid corpus snapshot digest")

    profiles = _records(
        manifest, "voice_profiles", "profile_id", "slug", "creation_method", "rights_status",
        "consent_notes", "provider_id", "model_revision", "approved_at",
    )
    for row in profiles:
        method = CreationMethod(row["creation_method"])
        reference = row.get("reference_audio_sha256")
        if (
            row.get("status") != "approved" or not verified_rights_status(row["rights_status"])
            or type(row.get("version")) is not int or row["version"] < 1
            or not _digest(row.get("profile_revision_hash"))
            or (reference is not None and not _digest(reference))
            or (method in (CreationMethod.CONTRIBUTOR_SELF, CreationMethod.LICENSED_DATASET)
                and reference is None)
            or (row["rights_status"].strip().lower() == "original_design"
                and method != CreationMethod.VOICE_DESIGN)
        ):
            raise ValueError("Invalid voice approval or provenance")

    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("Missing manifest file inventory")
    takes = []
    for _, _, entry in entries:
        path = entry.get("path")
        take = files.get(path) if isinstance(path, str) else None
        if not isinstance(take, Mapping):
            raise ValueError("Missing manifest audio entry")
        takes.append(take)

    for rows, keys in (
        (models, ("provider_id", "model_revision")),
        (sources, ("source_id",)),
        (profiles, ("profile_id",)),
    ):
        if any(not _text(take.get(key)) for take in takes for key in keys):
            raise ValueError(f"Missing audio link to {', '.join(keys)}")
        expected = {tuple(row[key] for key in keys) for row in rows}
        actual = {tuple(take[key] for key in keys) for take in takes}
        if len(expected) != len(rows) or expected != actual:
            raise ValueError(f"Ambiguous or unrelated manifest records for {', '.join(keys)}")


def check_coverage(manifest: Mapping[str, Any], entries: LookupEntries) -> None:
    """Reject fabricated completeness, including inconsistent partial-build counts."""
    coverage = manifest.get("coverage")
    missing = manifest.get("missing_utterance_ids")
    if not isinstance(coverage, Mapping) or not entries or not _labels(missing):
        raise ValueError("Missing coverage or invalid list of omitted lines")
    counts = (
        "total_utterances", "eligible_utterances", "excluded_dynamic_count",
        "exported_count", "missing_count",
    )
    # Older builds count progress lines without a recording as missing.
    unplayed = coverage.get("unplayed_progress_count", 0)
    if type(unplayed) is not int or unplayed < 0 or any(
        type(coverage.get(k)) is not int or coverage[k] < 0 for k in counts
    ):
        raise ValueError("Invalid coverage counts")
    part = manifest_part(manifest)
    built = part.exported_count if part else len(entries)
    eligible = built + len(missing)
    if (
        len(set(missing)) != len(missing)
        or len(entries) > built
        or type(manifest.get("missing_count")) is not int
        or manifest["missing_count"] != len(missing)
        or manifest.get("build_completeness") != ("partial" if missing else "complete")
        or coverage["missing_count"] != len(missing)
        or coverage["exported_count"] != len(entries)
        or coverage["eligible_utterances"] != eligible
        or coverage["total_utterances"] != eligible + coverage["excluded_dynamic_count"] + unplayed
        or type(coverage.get("completion_ratio")) not in (float, int)
        or coverage["completion_ratio"] != round(built / eligible, 4)
    ):
        raise ValueError("Manifest coverage is inconsistent with the staged recordings")
    for key, counts_by_key in (
        ("counts_by_category", Counter(category for category, _, _ in entries)),
        ("counts_by_content_type", Counter(str(e.get("content_type")) for _, _, e in entries)),
    ):
        values = coverage.get(key)
        if values != dict(counts_by_key) or any(type(n) is not int for n in values.values()):
            raise ValueError(f"Manifest {key} differs from the lookup table")
