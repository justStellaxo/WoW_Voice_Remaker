"""Generate the v1 VoiceOver data module from approved export records only."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from wow_voice_remaker.domain import ExportValidationError
from wow_voice_remaker.export.base import ExportAdapterSpec, ExportRecord

MODULE_FILE = "Module.lua"
PLAYER_METADATA = (
    "## LoadOnDemand: 1",
    "## RequiredDeps: AI_VoiceOver",
    "## X-VoiceOver-DataModule-Version: 1",
    "## X-VoiceOver-DataModule-Priority: 101",
)
QUEST_EVENTS = ("accept", "progress", "complete")
_ACTORS = {"creature": "NPC", "gameobject": "Object", "item": "Item"}


def _assign(target: dict, key: Any, value: Any) -> None:
    if key in target and target[key] != value:
        raise ExportValidationError(
            "Two records match the same VoiceOver player event",
            error_codes=("VAL_DUPLICATE_LOOKUP_KEY",),
        )
    target[key] = value


def _match_name(text: str) -> str:
    return text.replace('"', "'")


def _quest_matches(records: list[ExportRecord]) -> int | dict:
    """Resolve ambiguous legacy titles first by speaker, then by text fragments."""
    ids = {r.quest_id for r in records}
    if len(ids) == 1:
        return int(records[0].quest_id)
    grouped: dict[str, list[ExportRecord]] = defaultdict(list)
    for record in records:
        grouped[_match_name(record.npc_name)].append(record)
    by_name: dict[str, Any] = {}
    for name, candidates in grouped.items():
        if len({r.quest_id for r in candidates}) == 1:
            by_name[name] = candidates[0].quest_id
            continue
        by_text: dict[str, int] = {}
        for record in candidates:
            words = record.source_text.split()
            key = _match_name(" ".join(words[:15] + words[-15:]))
            _assign(by_text, key, record.quest_id)
        by_name[name] = by_text
    return by_name


def build_player_tables(records: Sequence[ExportRecord]) -> dict[str, Any]:
    """Build the player indices without including internal project identifiers."""
    result: dict[str, Any] = {"QuestIDLookup": {source: {} for source in QUEST_EVENTS}}
    for actor in _ACTORS.values():
        result[f"{actor}NameLookupBy{actor}ID"] = {}
        result[f"{actor}IDLookupByQuestID"] = {}
        if actor != "Item":
            result[f"GossipLookupBy{actor}ID"] = {}
            result[f"GossipLookupBy{actor}Name"] = {}

    titles: dict[tuple[str, str], list[ExportRecord]] = defaultdict(list)
    quest_events: dict[tuple[int, str], str] = {}
    for record in records:
        actor = _ACTORS.get(record.entity_type)
        if actor is None:
            raise ExportValidationError("Unsupported VoiceOver event speaker")
        # Without a name the player falls back to its own label for the speaker.
        if record.npc_name:
            names = result[f"{actor}NameLookupBy{actor}ID"]
            _assign(names, record.entity_id, record.npc_name)
        if record.lookup_category == "quests":
            if record.content_type not in QUEST_EVENTS or not record.quest_id:
                raise ExportValidationError("VoiceOver quest events require a quest ID")
            _assign(quest_events, (record.quest_id, record.content_type), record.sound_id)
            if record.quest_title:
                title = _match_name(record.quest_title)
                titles[record.content_type, title].append(record)
            if record.content_type == "accept":
                result[f"{actor}IDLookupByQuestID"][record.quest_id] = record.entity_id
        else:
            if actor == "Item" or record.content_type != "gossip":
                raise ExportValidationError("Unsupported VoiceOver gossip event")
            by_id = result[f"GossipLookupBy{actor}ID"].setdefault(record.entity_id, {})
            _assign(by_id, record.source_text, record.sound_id)
            if record.npc_name:
                by_name = result[f"GossipLookupBy{actor}Name"].setdefault(
                    _match_name(record.npc_name), {}
                )
                _assign(by_name, record.source_text, record.sound_id)

    for (source, title), candidates in titles.items():
        result["QuestIDLookup"][source][title] = _quest_matches(candidates)
    return result


def render_player_module(spec: ExportAdapterSpec) -> str:
    """Return a fixed Lua 5.0-compatible loader. Only adapter constants enter code."""
    return f'''-- VoiceOver data module v1. The preceding files contain all dialogue data.
local lookup = {spec.lookup_table_global}
local durations = {spec.sound_length_table_global}
local addon = lookup.player
local paths = {{}}
local seconds = {{}}

local function bind(key, row)
    paths[key] = string.gsub(row.path, "/", "\\\\")
    seconds[key] = durations[row.sound_id]
end

for _, row in pairs(lookup.quests) do
    bind(string.format("%d-%s", row.quest_id, row.content_type), row)
end
for _, row in pairs(lookup.gossip) do
    bind(row.sound_id, row)
end

addon.SoundLengthLookupByFileName = seconds
function addon:GetSoundPath(key)
    return paths[key]
end

VoiceOver.DataModules:Register("{spec.module_name}", addon)
'''
