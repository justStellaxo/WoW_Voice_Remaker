"""Divide one build into several data modules that the v1 player reads as one pack.

The player loads every module and asks them in order of priority, then name. A quest title
that maps to one ID ends its search, so quests sharing a title must stay in one module.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import (
    ExportValidationError,
    canonical_json,
    sha256_file,
    sha256_text,
)
from wow_voice_remaker.export.base import ExportAdapterSpec, ExportRecord, ValidationIssue
from wow_voice_remaker.export.player import QUEST_EVENTS, build_player_tables

MAX_MODULES = 99
# Larger tables exceed the safety limits of the Lua parser that checks each module.
MAX_MODULE_CLIPS = 5000
MANIFEST_PATH = "generated/manifest.json"
_PART_DIR = re.compile(r"(.+)_P\d{2}")


@dataclass(frozen=True, slots=True)
class ModulePart:
    """Position of a module in a divided build, and the clip count of the whole build."""

    part: int
    parts: int
    exported_count: int

    def to_dict(self) -> dict[str, int]:
        return {"part": self.part, "parts": self.parts, "exported_count": self.exported_count}


def part_spec(spec: ExportAdapterSpec, part: int, parts: int) -> ExportAdapterSpec:
    """Give one part its own addon folder, TOC and Lua globals."""
    name = f"{spec.module_name}_P{part:02d}"
    toc = f"{name}.toc"
    return replace(
        spec,
        display_name=f"{spec.display_name}, part {part} of {parts}",
        module_name=name,
        toc_filename=toc,
        lookup_table_global=f"{name}_Lookup",
        sound_length_table_global=f"{name}_SoundLengths",
        required_files=tuple(toc if f == spec.toc_filename else f for f in spec.required_files),
    )


def manifest_part(manifest: Mapping[str, Any]) -> ModulePart | None:
    """Read the optional part record. Builds with a single module do not have one."""
    if "module_set" not in manifest:
        return None
    raw = manifest["module_set"]
    keys = ("part", "parts", "exported_count")
    if (
        not isinstance(raw, Mapping) or set(raw) != set(keys)
        or any(type(raw[key]) is not int for key in keys)
        or not 1 <= raw["part"] <= raw["parts"] <= MAX_MODULES
        or raw["parts"] < 2 or raw["exported_count"] < raw["parts"]
    ):
        raise ValueError("Invalid record of the module's place in a divided build")
    return ModulePart(*(raw[key] for key in keys))


def _atoms(records: Iterable[ExportRecord]) -> list[list[ExportRecord]]:
    """Group quests by ID and shared title, and gossip by speaker, in a stable order."""
    parent: dict[Any, Any] = {}

    def find(node: Any) -> Any:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def key(record: ExportRecord) -> Any:
        if record.lookup_category == "quests":
            return "quest", record.quest_id
        return "speaker", record.entity_type, record.entity_id

    ordered = sorted(records, key=lambda r: (r.lookup_category, r.lookup_key, r.sound_id))
    for record in ordered:
        node = find(key(record))
        if record.lookup_category == "quests" and record.quest_title:
            # The player compares titles with straight single quotes.
            parent[find(("title", record.quest_title.replace('"', "'")))] = node
    groups: dict[Any, list[ExportRecord]] = {}
    for record in ordered:
        groups.setdefault(find(key(record)), []).append(record)

    def position(group: list[ExportRecord]) -> tuple:
        first = group[0]
        if first.lookup_category == "quests":
            return 0, "", min(int(r.quest_id or 0) for r in group)
        return 1, first.entity_type, first.entity_id

    return sorted(groups.values(), key=position)


def plan_modules(
    records: Sequence[ExportRecord],
    *,
    max_clips: int | None = None,
    max_audio_bytes: int | None = None,
) -> list[list[ExportRecord]]:
    """Fill modules in order of quest ID, then speaker, without exceeding either limit.

    A module never holds more than MAX_MODULE_CLIPS, even without a limit.
    """
    for limit in (max_clips, max_audio_bytes):
        if limit is not None and limit < 1:
            raise ValueError("A module limit must be at least 1")
    if max_clips is None and max_audio_bytes is None and len(records) <= MAX_MODULE_CLIPS:
        return [list(records)]
    max_clips = min(max_clips or MAX_MODULE_CLIPS, MAX_MODULE_CLIPS)
    # Collisions between modules would be hidden from the checks of each module.
    build_player_tables(records)

    modules: list[list[ExportRecord]] = []
    clips = size = 0
    for atom in _atoms(records):
        atom_size = (
            sum(r.artifact_abs_path.stat().st_size for r in atom) if max_audio_bytes else 0
        )
        if len(atom) > max_clips or (
            max_audio_bytes and atom_size > max_audio_bytes
        ):
            first = atom[0]
            label = (
                f"Quest {first.quest_id} and the quests sharing its title"
                if first.lookup_category == "quests" else f"Gossip of {first.speaker_key}"
            )
            size_note = f" and {atom_size} bytes of audio" if max_audio_bytes else ""
            raise ExportValidationError(
                f"{label} must stay in one module but need {len(atom)} clips{size_note}. "
                "Raise the module limit.",
                error_codes=("VAL_SIZE_LIMIT_EXCEEDED",),
            )
        if not modules or clips + len(atom) > max_clips or (
            max_audio_bytes and size + atom_size > max_audio_bytes
        ):
            modules.append([])
            clips = size = 0
        modules[-1].extend(atom)
        clips += len(atom)
        size += atom_size
    if len(modules) > MAX_MODULES:
        raise ExportValidationError(
            f"These limits need {len(modules)} modules. The maximum is {MAX_MODULES}.",
            error_codes=("VAL_SIZE_LIMIT_EXCEEDED",),
        )
    return modules


def module_dirs(path: Path) -> tuple[Path, ...]:
    """Return the modules of a divided build folder, or the folder itself if it is a module."""
    try:
        children = sorted(path.iterdir(), key=lambda p: p.name)
    except OSError:
        children = []
    if children and all(
        _PART_DIR.fullmatch(p.name) and p.is_dir() and not p.is_symlink() for p in children
    ):
        return tuple(children)
    return (path,)


def pack_module_name(name: str) -> str:
    """Remove the part suffix from an addon folder name."""
    match = _PART_DIR.fullmatch(name)
    return match[1] if match else name


def is_related_module(name: str, module_name: str) -> bool:
    """Whether an addon folder holds the whole pack or any part of the same pack.

    WoW runs on file systems that ignore case.
    """
    return pack_module_name(name.upper()) == pack_module_name(module_name.upper())


def staged_digest(path: Path) -> str:
    """Identify a build by its manifest, or by the manifests of all its modules."""
    modules = module_dirs(path)
    if modules == (path,):
        return sha256_file(path / MANIFEST_PATH)
    return sha256_text(canonical_json({m.name: sha256_file(m / MANIFEST_PATH) for m in modules}))


def check_module_set(modules: Sequence[Path]) -> list[ValidationIssue]:
    """Check that valid modules form one complete build without competing for an event."""
    issues: list[ValidationIssue] = []

    def problem(code: str, message: str, path: str = MANIFEST_PATH) -> None:
        issues.append(ValidationIssue(code, "error", message, path))

    manifests = [load_manifest(module) for module in modules]
    parts = [manifest_part(manifest) for manifest in manifests]
    shared = {
        canonical_json([
            manifest["adapter_id"], manifest["build_id"], manifest["locale"],
            manifest["build_completeness"], manifest["missing_utterance_ids"],
        ])
        for manifest in manifests
    }
    total = sum(manifest["coverage"]["exported_count"] for manifest in manifests)
    if len(shared) != 1 or [
        (p.part, p.parts, p.exported_count) if p else None for p in parts
    ] != [(i, len(modules), total) for i in range(1, len(modules) + 1)]:
        problem("VAL_MANIFEST_MISMATCH", "The modules are not one complete build")

    owners: dict[tuple, str] = {}
    for module in modules:
        path = "generated/lookup-data.lua"
        lookup = next(iter(
            parse_lua_assignments((module / path).read_text(encoding="utf-8")).values()
        ))
        player = lookup["player"]
        claims = {("quest", row["quest_id"]) for row in lookup["quests"].values()}
        claims |= {("title", e, t) for e in QUEST_EVENTS for t in player["QuestIDLookup"][e]}
        claims |= {
            (actor, speaker) for actor in ("NPC", "Object")
            for speaker in player[f"GossipLookupBy{actor}ID"]
        }
        if any(owners.setdefault(claim, module.name) != module.name for claim in claims):
            problem(
                "VAL_DUPLICATE_LOOKUP_KEY",
                "A quest, quest title or speaker appears in more than one module",
                f"{module.name}/{path}",
            )
    return issues


def load_manifest(module: Path) -> dict[str, Any]:
    """Read a module manifest that already passed validation."""
    return json.loads((module / MANIFEST_PATH).read_text(encoding="utf-8"))
