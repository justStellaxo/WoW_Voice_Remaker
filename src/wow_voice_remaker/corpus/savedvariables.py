"""Importer for local WoW SavedVariables dialogue discovery captures.

Reads a user-selected SavedVariables Lua file locally using the bounded data-only
Lua literal parser, extracts server/client/build provenance, and never uploads data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from wow_voice_remaker.corpus.base import (
    CorpusImportError,
    ImportSourceMeta,
    ParsedBatch,
    ParsedNPC,
    ParsedUtterance,
    normalize_content_type,
    normalize_entity_type,
    parse_optional_int,
)
from wow_voice_remaker.corpus.lua_parser import (
    LuaParserLimits,
    lua_json_value,
    lua_table_values,
    parse_lua_snapshot,
)
from wow_voice_remaker.domain import ContentType, SpeakerKey, sha256_text

# A player's file grows with every session, so it may be larger than an exported table.
CAPTURE_LIMITS = LuaParserLimits(
    max_bytes=64 * 1024 * 1024, max_tokens=4_000_000, max_table_entries=1_000_000
)
# The game's internal race names where they differ from the displayed English name.
_RACE_FILES = {"Scourge": "Undead", "NightElf": "Night Elf", "BloodElf": "Blood Elf"}


def _race(entry: dict[Any, Any]) -> tuple[Any, str | None]:
    """Return a race that does not depend on the language, and its variant if there is one."""
    shown, internal = entry.get("race"), entry.get("raceFile")
    for value in (internal, shown):
        if isinstance(value, str) and "skyborne" in value.lower():
            variant = str(shown or value).strip()
            return "Skyborne", variant if variant.lower() != "skyborne" else None
    if isinstance(internal, str) and internal.strip():
        return _RACE_FILES.get(internal.strip(), internal.strip()), None
    return shown, None


def _speaker_facts(entry: dict[Any, Any], race_variant: str | None) -> dict[str, Any]:
    """Collect the facts that have no column of their own."""
    facts: dict[str, Any] = {}
    creature_type = entry.get("creatureType", entry.get("creature_type"))
    if isinstance(creature_type, str) and creature_type.strip():
        facts["creature_type"] = creature_type.strip()
    type_id = parse_optional_int(entry.get("creatureTypeId", entry.get("creature_type_id")))
    if type_id is not None:
        facts["creature_type_id"] = type_id
    if race_variant:
        facts["race_variant"] = race_variant
    single = entry.get("subzone")
    subzones = {
        value.strip() for value in (single, *lua_table_values(entry.get("subzones")))
        if isinstance(value, str) and value.strip()
    }
    if subzones:
        facts["subzones"] = sorted(subzones)
    maps = {parse_optional_int(value) for value in lua_table_values(entry.get("mapIds"))}
    if maps - {None}:
        facts["map_ids"] = sorted(maps - {None})
    return facts


class SavedVariablesImporter:
    """Two-phase compatible importer for `VoiceOverDiscoveryDB` SavedVariables Lua captures."""

    adapter_id: str = "savedvariables_lua"

    def __init__(
        self,
        *,
        root_variable: str = "VoiceOverDiscoveryDB",
        limits: LuaParserLimits | None = None,
    ) -> None:
        self.root_variable = root_variable
        self.limits = limits or CAPTURE_LIMITS

    def parse(self, source_path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"SavedVariables file not found: {path}")

        assignments, file_hash = parse_lua_snapshot(path, limits=self.limits)
        if not assignments:
            raise CorpusImportError(
                f"SavedVariables file contains no top-level assignments: {path}"
            )

        root_name, root_table = self._select_root_table(assignments)
        if not isinstance(root_table, dict):
            raise CorpusImportError(
                f"SavedVariables root variable {root_name!r} must be a Lua table"
            )

        warnings: list[str] = []
        raw_meta = root_table.get("meta")
        provenance: dict[str, Any] = {}
        if isinstance(raw_meta, dict):
            for key in (
                "schemaVersion",
                "gameFlavor",
                "locale",
                "clientVersion",
                "clientBuild",
                "realmName",
                "serverRegion",
                "capturedAt",
                "addonVersion",
                "licenseNote",
            ):
                if raw_meta.get(key) is not None:
                    provenance[key] = lua_json_value(raw_meta[key])

            file_flavor = raw_meta.get("gameFlavor")
            if (
                isinstance(file_flavor, str)
                and file_flavor.strip()
                and file_flavor.strip() != meta.game_flavor.value
            ):
                warnings.append(
                    f"SavedVariables meta.gameFlavor={file_flavor!r} differs from requested "
                    f"{meta.game_flavor.value!r}"
                )
            file_locale = raw_meta.get("locale")
            if (
                isinstance(file_locale, str)
                and file_locale.strip()
                and file_locale.strip() != meta.locale
            ):
                warnings.append(
                    f"SavedVariables meta.locale={file_locale!r} differs from requested "
                    f"{meta.locale!r}"
                )
            if not raw_meta.get("clientVersion") or not raw_meta.get("clientBuild"):
                warnings.append(
                    "SavedVariables capture is missing clientVersion or clientBuild provenance"
                )
        else:
            warnings.append("SavedVariables capture has no 'meta' server/client/build block")

        extra_metadata: dict[str, Any] = {
            "root_variable": root_name,
            "local_only": True,
            "discovery_provenance": provenance,
        }

        npcs: list[ParsedNPC] = []
        raw_npcs = root_table.get("npcs")
        if raw_npcs is not None:
            for idx, entry in enumerate(lua_table_values(raw_npcs)):
                if not isinstance(entry, dict):
                    warnings.append(f"npcs[{idx}]: skipped non-table entry")
                    continue
                entity_id = parse_optional_int(
                    entry.get("entityId", entry.get("entity_id", entry.get("id")))
                )
                name = entry.get("name")
                if (
                    entity_id is None
                    or entity_id < 0
                    or not isinstance(name, str)
                    or not name.strip()
                ):
                    warnings.append(f"npcs[{idx}]: skipped record missing valid entityId or name")
                    continue
                entity_type = normalize_entity_type(
                    entry.get("entityType", entry.get("entity_type")), default="creature"
                )
                display_ids: list[int] = []
                single_disp = parse_optional_int(entry.get("displayId", entry.get("display_id")))
                if single_disp is not None and single_disp > 0:
                    display_ids.append(single_disp)
                for d in lua_table_values(entry.get("displayIds", entry.get("display_ids"))):
                    parsed_d = parse_optional_int(d)
                    if parsed_d is not None and parsed_d > 0:
                        display_ids.append(parsed_d)

                zones: list[str] = []
                if isinstance(entry.get("zone"), str) and entry["zone"].strip():
                    zones.append(entry["zone"].strip())
                for z in lua_table_values(entry.get("zones")):
                    if isinstance(z, str) and z.strip():
                        zones.append(z.strip())

                race, race_variant = _race(entry)
                factual_meta = _speaker_facts(entry, race_variant)
                if provenance:
                    factual_meta["discovery_provenance"] = dict(provenance)

                npcs.append(
                    ParsedNPC(
                        game_flavor=meta.game_flavor,
                        entity_type=entity_type,
                        entity_id=entity_id,
                        locale=meta.locale,
                        name=name.strip(),
                        subname=entry.get("subname"),
                        display_ids=tuple(display_ids),
                        race=race,
                        sex=entry.get("sex"),
                        faction=entry.get("faction"),
                        rank=entry.get("rank"),
                        zones=tuple(zones),
                        factual_meta=factual_meta,
                    )
                )

        utterances: list[ParsedUtterance] = []
        raw_utterances = root_table.get("utterances")
        if raw_utterances is not None:
            for idx, entry in enumerate(lua_table_values(raw_utterances)):
                if not isinstance(entry, dict):
                    warnings.append(f"utterances[{idx}]: skipped non-table entry")
                    continue
                text = entry.get("text")
                if not isinstance(text, str) or not text.strip():
                    warnings.append(f"utterances[{idx}]: skipped empty text")
                    continue
                entity_id = parse_optional_int(
                    entry.get("entityId", entry.get("entity_id", entry.get("id")))
                )
                if entity_id is None or entity_id < 0:
                    warnings.append(f"utterances[{idx}]: skipped invalid entityId")
                    continue
                entity_type = normalize_entity_type(
                    entry.get("entityType", entry.get("entity_type")), default="creature"
                )
                raw_ct = str(entry.get("contentType", entry.get("content_type", "gossip")))
                try:
                    content_type = normalize_content_type(raw_ct)
                except ValueError:
                    warnings.append(f"utterances[{idx}]: skipped unknown contentType {raw_ct!r}")
                    continue

                explicit_src_id = entry.get("sourceIdentifier", entry.get("source_identifier"))
                quest_id = parse_optional_int(entry.get("questId", entry.get("quest_id")))
                if isinstance(explicit_src_id, str) and explicit_src_id.strip():
                    source_identifier = explicit_src_id.strip()
                elif content_type in (
                    ContentType.ACCEPT,
                    ContentType.PROGRESS,
                    ContentType.COMPLETE,
                ) and quest_id is not None:
                    source_identifier = f"quest:{quest_id}"
                elif quest_id is not None:
                    source_identifier = f"{content_type.value}:{quest_id}"
                else:
                    source_identifier = f"{content_type.value}:{sha256_text(text.strip())[:16]}"

                utterances.append(
                    ParsedUtterance(
                        game_flavor=meta.game_flavor,
                        locale=meta.locale,
                        content_type=content_type,
                        source_identifier=source_identifier,
                        speaker_key=SpeakerKey(
                            game_flavor=meta.game_flavor,
                            entity_type=entity_type,
                            entity_id=entity_id,
                        ),
                        source_text=text.strip(),
                        raw_payload={
                            "record_kind": "savedvariables_discovery",
                            "provenance": dict(provenance),
                            "entry": lua_json_value(entry),
                        },
                    )
                )

        unidentified = lua_table_values(root_table.get("unidentified"))
        if unidentified:
            warnings.append(
                f"{len(unidentified)} captured text(s) have no readable speaker ID and were skipped"
            )

        return ParsedBatch(
            adapter_id=self.adapter_id,
            source_path=path,
            file_sha256=file_hash,
            npcs=tuple(npcs),
            utterances=tuple(utterances),
            warnings=tuple(warnings),
            extra_metadata=extra_metadata,
        )

    def _select_root_table(self, assignments: dict[str, Any]) -> tuple[str, Any]:
        if self.root_variable in assignments:
            return self.root_variable, assignments[self.root_variable]
        if "__return__" in assignments:
            return "__return__", assignments["__return__"]
        for key, value in assignments.items():
            if isinstance(value, dict):
                return key, value
        first_key = next(iter(assignments))
        return first_key, assignments[first_key]


__all__ = ["SavedVariablesImporter"]
