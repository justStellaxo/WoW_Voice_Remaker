"""Cross-check inert data and the fixed player loader without executing staged Lua."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import AudioProbeInfo
from wow_voice_remaker.audio.presets import get_preset
from wow_voice_remaker.export.base import ExportAdapterSpec, ValidationIssue
from wow_voice_remaker.export.player import (
    MODULE_FILE,
    PLAYER_METADATA,
    QUEST_EVENTS,
    GossipMatcher,
    render_player_module,
)

VAL_PLAYER_CONTRACT = "VAL_PLAYER_CONTRACT"
VAL_AUDIO_FORMAT_MISMATCH = "VAL_AUDIO_FORMAT_MISMATCH"
VAL_IMPLAUSIBLE_DURATION = "VAL_IMPLAUSIBLE_DURATION"

_LOOKUP = "generated/lookup-data.lua"
_LENGTHS = "generated/sound-length-data.lua"


def _table(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _title_ids(value: Any, depth: int = 0) -> set[int]:
    """The player can descend at most three levels from source to a quest ID."""
    if type(value) is int:
        return {value}
    found: set[int] = set()
    if depth < 3:
        for child in _table(value).values():
            found.update(_title_ids(child, depth + 1))
    return found


def _check_bootstrap(root: Path, spec: ExportAdapterSpec) -> list[ValidationIssue]:
    problems = []
    loader = root / MODULE_FILE
    expected = render_player_module(spec).encode("utf-8")
    try:
        matching = (
            loader.is_file()
            and not loader.is_symlink()
            and loader.stat().st_size == len(expected)
            and loader.read_bytes() == expected
        )
    except OSError:
        matching = False
    if not matching:
        problems.append(
            ValidationIssue(
                VAL_PLAYER_CONTRACT,
                "error",
                "Unexpected VoiceOver module loader",
                MODULE_FILE,
            )
        )
    toc = root / spec.toc_filename
    try:
        lines = (
            toc.read_text(encoding="utf-8").splitlines()
            if toc.is_file() and not toc.is_symlink()
            else []
        )
    except (OSError, UnicodeError):
        lines = []
    files = [s.strip().replace("\\", "/") for s in lines if s.strip() and not s.startswith("#")]
    required = (*PLAYER_METADATA, f"## Interface: {spec.interface_version}")
    if files != [_LOOKUP, _LENGTHS, MODULE_FILE] or any(
        [s for s in lines if s.lower().startswith(tag.split(":")[0].lower() + ":")] != [tag]
        for tag in required
    ):
        problems.append(
            ValidationIssue(
                VAL_PLAYER_CONTRACT,
                "error",
                "Invalid player metadata or file load order",
                toc.name,
            )
        )
    return problems


def validate_player_files(
    root: Path,
    spec: ExportAdapterSpec,
    locale: Any,
    lookup_globals: Mapping[str, Any],
    length_globals: Mapping[str, Any],
    probes: Mapping[str, AudioProbeInfo],
) -> list[ValidationIssue]:
    """Check that the registrations, event keys, files and durations agree."""
    issues = _check_bootstrap(root, spec)

    def problem(message: str, path: str = _LOOKUP, code: str = VAL_PLAYER_CONTRACT) -> None:
        issues.append(ValidationIssue(code, "error", message, path))

    lookup = _table(lookup_globals.get(spec.lookup_table_global))
    durations = _table(length_globals.get(spec.sound_length_table_global))
    if set(length_globals) != {spec.sound_length_table_global} or not durations:
        problem("Missing or unexpected global for player durations", _LENGTHS)
    if set(lookup_globals) != {spec.lookup_table_global} or lookup.get("meta") != {
        "module": spec.module_name,
        "flavor": spec.game_flavor.value,
        "locale": locale,
        "adapter_id": spec.adapter_id,
        "schema_version": "1.0",
    }:
        problem("Unexpected VoiceOver data table or module metadata")
    player = _table(lookup.get("player"))
    titles = _table(player.get("QuestIDLookup"))
    if not all(isinstance(titles.get(event), dict) for event in QUEST_EVENTS):
        problem("Missing VoiceOver quest lookup tables")
    legacy_ids = {event: _title_ids(titles.get(event)) for event in QUEST_EVENTS}
    aliases: set[str] = set()
    sound_ids: set[str] = set()
    paths: set[str] = set()
    actors = {"creature": "NPC", "gameobject": "Object", "item": "Item"}

    for bucket in ("quests", "gossip"):
        rows = lookup.get(bucket)
        if not isinstance(rows, dict):
            problem("Missing player event table")
            continue
        for raw in rows.values():
            row = _table(raw)
            sid = row.get("sound_id")
            actor = actors.get(str(row.get("entity_type")))
            npc = row.get("entity_id")
            if (
                not isinstance(sid, str)
                or not re.fullmatch(r"[a-z0-9_]+", sid)
                or sid in sound_ids
                or actor is None
                or type(npc) is not int
            ):
                problem("Duplicate or invalid sound or speaker ID")
                continue
            sound_ids.add(sid)
            path = f"generated/sounds/{bucket}/{sid}.{spec.audio_format}"
            if row.get("path") != path:
                problem("Sound ID and staged path disagree")
            paths.add(path)
            name = _table(player.get(f"{actor}NameLookupBy{actor}ID")).get(npc)
            if name is None and (bucket == "quests" or not spec.legacy_mode):
                pass  # The player can address this line by quest or speaker ID.
            elif not isinstance(name, str) or not name:
                problem("Missing speaker name")
                continue
            event = row.get("content_type")
            if bucket == "quests":
                qid = row.get("quest_id")
                if (
                    type(qid) is not int
                    or not 0 < qid <= 2_147_483_647
                    or event not in QUEST_EVENTS
                ):
                    problem("Invalid VoiceOver quest event")
                    continue
                alias = f"{qid}-{event}"
                if spec.legacy_mode and qid not in legacy_ids[event]:
                    problem("Missing legacy quest title lookup")
                if (
                    event == "accept"
                    and _table(player.get(f"{actor}IDLookupByQuestID")).get(qid) != npc
                ):
                    problem("Missing or incorrect quest giver")
            else:
                alias = sid
                by_id = _table(player.get(f"GossipLookupBy{actor}ID"))
                by_name = _table(player.get(f"GossipLookupBy{actor}Name"))
                if (
                    event != "gossip"
                    or actor == "Item"
                    or sid not in _table(by_id.get(npc)).values()
                    or (
                        spec.legacy_mode
                        and sid not in _table(by_name.get(name.replace('"', "'"))).values()
                    )
                ):
                    problem("Missing player gossip lookup")
            if alias in aliases:
                problem("Ambiguous player event")
            aliases.add(alias)
            info = probes.get(path)
            duration = durations.get(sid)
            if (
                info
                and type(duration) in (float, int)
                and (abs(duration * 1000 - info.duration_ms) > 1)
            ):
                problem("Player duration differs from MP3", path, VAL_IMPLAUSIBLE_DURATION)
    speakers = ["NPCID", "ObjectID"] + (["NPCName", "ObjectName"] if spec.legacy_mode else [])
    for index in speakers:
        for speaker, texts in _table(player.get(f"GossipLookupBy{index}")).items():
            matcher = GossipMatcher()
            if not all([matcher.add(str(text)) for text in _table(texts)]):
                problem(f"The player cannot tell the gossip of {index} {speaker} apart")
    if sound_ids != set(durations) or set(probes) - paths:
        problem("Player sound IDs, measured durations and staged audio inventory disagree")

    preset = get_preset(spec.required_preset_id)
    for path, info in probes.items():
        valid = (
            info.codec_name == spec.audio_format
            and spec.audio_format in info.format_name.split(",")
            and info.sample_rate_hz == preset.sample_rate_hz
            and info.channels == preset.channels
            and (not preset.bitrate_kbps or info.bit_rate == preset.bitrate_kbps * 1000)
        )
        if valid and preset.cbr_strict:
            try:
                with (root / path).open("rb") as stream:
                    valid = stream.read(3) != b"ID3"
            except OSError:
                valid = False
        if not valid:
            problem("Audio does not match the client preset", path, VAL_AUDIO_FORMAT_MISMATCH)
    return issues
