"""Generate the v1 VoiceOver data module from approved export records only."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

from wow_voice_remaker.domain import ExportValidationError, GameFlavor
from wow_voice_remaker.export.base import ExportAdapterSpec, ExportRecord

# The release whose code the contract in docs/PLAYER_CONTRACT.md was read from.
PLAYER_VERSION = "1.4.5"
MODULE_FILE = "Module.lua"
PLAYER_METADATA = (
    "## LoadOnDemand: 1",
    "## RequiredDeps: AI_VoiceOver",
    "## X-VoiceOver-DataModule-Version: 1",
    "## X-VoiceOver-DataModule-Priority: 101",
)
QUEST_EVENTS = ("accept", "progress", "complete")
_ACTORS = {"creature": "NPC", "gameobject": "Object", "item": "Item"}
_LEGACY_FLAVORS = {GameFlavor.LEGACY_1_12_1.value, GameFlavor.LEGACY_2_4_3.value}
_LINE_BREAK = re.compile(r"\$[bB]|\|n|\s+")
_BY_SEX = re.compile(r"\$[gG]\s*([^:;]*):([^;]*);")
_PLAYER_WORDS = {"n": "Playername", "c": "Warrior", "r": "Human"}


def _assign(target: dict, key: Any, value: Any) -> None:
    if key in target and target[key] != value:
        raise ExportValidationError(
            "Two records match the same VoiceOver player event",
            error_codes=("VAL_DUPLICATE_LOOKUP_KEY",),
        )
    target[key] = value


def match_text(text: str) -> str:
    """Separate words as the client displays them. The player compares whole words."""
    return " ".join(_LINE_BREAK.sub(" ", text).split())


def displayed_text(text: str, sex: int) -> str:
    """Fill in an example character as the client does. Sex 0 reads the first $g wording."""
    words = _BY_SEX.sub(rf"\{sex + 1}", match_text(text))
    return re.sub(r"\$([ncrNCR])", lambda m: _PLAYER_WORDS[m[1].lower()], words)


def heard_words(text: str) -> tuple[frozenset[str], ...]:
    """Return the words a player character reads, for each wording by sex."""
    return tuple({frozenset(displayed_text(text, sex).split()): None for sex in (0, 1)})


def _similarity(heard: frozenset[str], key: frozenset[str]) -> float:
    union = len(heard | key)
    return len(heard & key) / union if union else 0.0


class GossipMatcher:
    """Collect one speaker's lines for as long as the player can tell them apart.

    The player takes the text sharing the largest part of its words with the displayed one.
    Between equal candidates its choice is arbitrary.
    """

    def __init__(self) -> None:
        self._lines: list[tuple[frozenset[str], list[tuple[frozenset[str], float]]]] = []

    def add(self, text: str) -> bool:
        """Add a line, or return False if it or an earlier line would play another one."""
        key = frozenset(match_text(text).split())
        heard = [(words, _similarity(words, key)) for words in heard_words(text)]
        for other_key, other_heard in self._lines:
            if any(_similarity(words, other_key) >= own for words, own in heard) or any(
                _similarity(words, key) >= own for words, own in other_heard
            ):
                return False
        self._lines.append((key, heard))
        return True


def select_reachable(
    records: Iterable[ExportRecord],
) -> tuple[list[ExportRecord], list[ExportRecord]]:
    """Split records into those the player can address and those another one would hide.

    A quest event has room for one recording, even if several speakers offer or end the
    quest. Earlier records take precedence.
    """
    kept: list[ExportRecord] = []
    hidden: list[ExportRecord] = []
    events: set[tuple] = set()
    titles: dict[tuple, int | None] = {}
    speakers: dict[tuple, GossipMatcher] = defaultdict(GossipMatcher)
    for record in records:
        legacy = record.game_flavor in _LEGACY_FLAVORS
        name = _match_name(record.npc_name)
        if record.lookup_category == "quests":
            event = (record.quest_id, record.content_type)
            title = (
                record.content_type, _match_name(record.quest_title or ""), name,
                frozenset(_quest_words(record.source_text).split()),
            )
            reachable = event not in events and not (
                legacy and titles.get(title, record.quest_id) != record.quest_id
            )
            if reachable:
                events.add(event)
                titles[title] = record.quest_id
        else:
            # Without speaker IDs, legacy clients merge the lines of everyone with this name.
            speaker = (record.entity_type, name if legacy else record.entity_id)
            reachable = speakers[speaker].add(record.source_text)
        (kept if reachable else hidden).append(record)
    return kept, hidden


def _quest_words(text: str) -> str:
    words = match_text(text).split()
    return _match_name(" ".join(words[:15] + words[-15:]))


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
            _assign(by_text, _quest_words(record.source_text), record.quest_id)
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
            text = match_text(record.source_text)
            _assign(by_id, text, record.sound_id)
            if record.npc_name:
                by_name = result[f"GossipLookupBy{actor}Name"].setdefault(
                    _match_name(record.npc_name), {}
                )
                if record.game_flavor in _LEGACY_FLAVORS:
                    _assign(by_name, text, record.sound_id)
                else:
                    # Modern clients ask by ID, so speakers may share a name and a text.
                    by_name.setdefault(text, record.sound_id)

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
