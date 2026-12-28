"""Importer for QuestieDB-shaped Lua entity supplements and display_id overrides."""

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
from wow_voice_remaker.domain import SpeakerKey, sha256_text


class QuestieLuaImporter:
    """Two-phase compatible importer for bounded QuestieDB Lua table supplements."""

    adapter_id: str = "questie_lua"

    def __init__(self, *, limits: LuaParserLimits | None = None) -> None:
        self.limits = limits

    def parse(self, source_path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"Questie Lua supplement not found: {path}")

        assignments, file_hash = parse_lua_snapshot(path, limits=self.limits)
        if not assignments:
            raise CorpusImportError(f"Questie Lua file contains no top-level tables: {path}")

        root_name, root_table = self._select_root_table(assignments)
        if not isinstance(root_table, dict):
            raise CorpusImportError(
                f"Questie Lua root table {root_name!r} must be a keyed Lua table"
            )

        warnings: list[str] = []
        extra_metadata: dict[str, Any] = {"root_variable": root_name}

        lua_meta = root_table.get("meta")
        if isinstance(lua_meta, dict):
            extra_metadata["questie_meta"] = lua_json_value(lua_meta)
            file_flavor = lua_meta.get("gameFlavor") or lua_meta.get("game_flavor")
            if (
                isinstance(file_flavor, str)
                and file_flavor.strip()
                and file_flavor.strip() != meta.game_flavor.value
            ):
                warnings.append(
                    f"Questie Lua declares gameFlavor={file_flavor!r} while import requested "
                    f"{meta.game_flavor.value!r}"
                )
            file_locale = lua_meta.get("locale")
            if (
                isinstance(file_locale, str)
                and file_locale.strip()
                and file_locale.strip() != meta.locale
            ):
                warnings.append(
                    f"Questie Lua declares locale={file_locale!r} while import requested "
                    f"{meta.locale!r}"
                )

        # Extract questLinks first so quest associations can enrich NPCs
        quest_links = root_table.get("questLinks") or root_table.get("quest_links") or {}
        npc_quest_links: dict[int, set[int]] = {}
        if isinstance(quest_links, dict):
            extra_metadata["quest_link_count"] = len(quest_links)
            for q_key, q_val in quest_links.items():
                quest_id = parse_optional_int(q_key)
                if quest_id is None or not isinstance(q_val, dict):
                    continue
                for role_key in ("startedBy", "finishedBy", "started_by", "finished_by"):
                    for spk in lua_table_values(q_val.get(role_key)):
                        spk_id = parse_optional_int(spk)
                        if spk_id is not None and spk_id >= 0:
                            npc_quest_links.setdefault(spk_id, set()).add(quest_id)

        npcs_by_key: dict[tuple[str, int], ParsedNPC] = {}

        # 1. npcCorrections / npcs / creatures
        corrections = (
            root_table.get("npcCorrections")
            or root_table.get("npcs")
            or root_table.get("creatures")
            or {}
        )
        if isinstance(corrections, dict):
            items_iter = [(k, v) for k, v in corrections.items()]
        elif isinstance(corrections, list):
            items_iter = [(None, v) for v in corrections]
        else:
            raise CorpusImportError("Questie Lua 'npcCorrections' must be a Lua table")

        for raw_key, entry in items_iter:
            if not isinstance(entry, dict):
                warnings.append(f"npcCorrections[{raw_key!r}]: skipped non-table entry")
                continue
            entity_id = parse_optional_int(
                entry.get("entity_id", entry.get("entityId", entry.get("id", raw_key)))
            )
            if entity_id is None or entity_id < 0:
                warnings.append(f"npcCorrections[{raw_key!r}]: skipped invalid entity ID")
                continue

            entity_type = normalize_entity_type(
                entry.get("entity_type", entry.get("entityType")), default="creature"
            )
            name = str(entry.get("name", "")).strip()
            is_supplement_only = not bool(name)

            display_ids: list[int] = []
            for d in lua_table_values(entry.get("display_ids", entry.get("displayIds"))):
                parsed_d = parse_optional_int(d)
                if parsed_d is not None and parsed_d > 0:
                    display_ids.append(parsed_d)
            single_disp = parse_optional_int(entry.get("display_id", entry.get("displayId")))
            if single_disp is not None and single_disp > 0:
                display_ids.append(single_disp)

            zones: list[str] = []
            for z in lua_table_values(entry.get("zones")):
                if isinstance(z, str) and z.strip():
                    zones.append(z.strip())
            if isinstance(entry.get("zone"), str) and entry["zone"].strip():
                zones.append(entry["zone"].strip())

            factual_meta: dict[str, Any] = {}
            if isinstance(entry.get("notes"), str) and entry["notes"].strip():
                factual_meta["questie_notes"] = entry["notes"].strip()
            chains: set[int] = set(npc_quest_links.get(entity_id, set()))
            for q in lua_table_values(entry.get("questChains", entry.get("quest_chains"))):
                qid = parse_optional_int(q)
                if qid is not None:
                    chains.add(qid)
            if chains:
                factual_meta["quest_chains"] = sorted(chains)

            npcs_by_key[(entity_type, entity_id)] = ParsedNPC(
                game_flavor=meta.game_flavor,
                entity_type=entity_type,
                entity_id=entity_id,
                locale=meta.locale,
                name=name,
                subname=entry.get("subname"),
                display_ids=tuple(display_ids),
                race=entry.get("race"),
                sex=entry.get("sex"),
                faction=entry.get("faction"),
                rank=entry.get("rank"),
                zones=tuple(zones),
                factual_meta=factual_meta,
                is_supplement_only=is_supplement_only,
            )

        # 2. displayOverrides (standalone display_id overrides)
        overrides = root_table.get("displayOverrides") or root_table.get("display_overrides") or {}
        if isinstance(overrides, dict):
            for raw_id, raw_val in overrides.items():
                entity_id = parse_optional_int(raw_id)
                if entity_id is None or entity_id < 0:
                    warnings.append(f"displayOverrides[{raw_id!r}]: skipped invalid entity ID")
                    continue
                entity_type = "creature"
                override_ids: list[int] = []
                if isinstance(raw_val, dict):
                    entity_type = normalize_entity_type(
                        raw_val.get("entity_type", raw_val.get("entityType")),
                        default="creature",
                    )
                    single = parse_optional_int(raw_val.get("display_id", raw_val.get("displayId")))
                    if single is not None and single > 0:
                        override_ids.append(single)
                    raw_display_ids = raw_val.get("display_ids", raw_val.get("displayIds"))
                    for d in lua_table_values(raw_display_ids):
                        parsed_d = parse_optional_int(d)
                        if parsed_d is not None and parsed_d > 0:
                            override_ids.append(parsed_d)
                else:
                    single = parse_optional_int(raw_val)
                    if single is not None and single > 0:
                        override_ids.append(single)

                if not override_ids:
                    warnings.append(f"displayOverrides[{raw_id!r}]: skipped empty display_id")
                    continue

                key = (entity_type, entity_id)
                if key in npcs_by_key:
                    existing = npcs_by_key[key]
                    merged_displays = tuple(sorted(set(existing.display_ids) | set(override_ids)))
                    npcs_by_key[key] = ParsedNPC(
                        game_flavor=existing.game_flavor,
                        entity_type=existing.entity_type,
                        entity_id=existing.entity_id,
                        locale=existing.locale,
                        name=existing.name,
                        subname=existing.subname,
                        display_ids=merged_displays,
                        race=existing.race,
                        sex=existing.sex,
                        faction=existing.faction,
                        rank=existing.rank,
                        zones=existing.zones,
                        factual_meta=dict(existing.factual_meta),
                        is_supplement_only=existing.is_supplement_only,
                    )
                else:
                    extra_meta: dict[str, Any] = {}
                    if entity_id in npc_quest_links:
                        extra_meta["quest_chains"] = sorted(npc_quest_links[entity_id])
                    npcs_by_key[key] = ParsedNPC(
                        game_flavor=meta.game_flavor,
                        entity_type=entity_type,
                        entity_id=entity_id,
                        locale=meta.locale,
                        name="",
                        display_ids=tuple(override_ids),
                        factual_meta=extra_meta,
                        is_supplement_only=True,
                    )

        # 3. Optional utterances table (Questie rarely carries dialogue, supported if present)
        utterances: list[ParsedUtterance] = []
        raw_utterances = root_table.get("utterances")
        if raw_utterances is not None:
            for idx, item in enumerate(lua_table_values(raw_utterances)):
                if not isinstance(item, dict):
                    warnings.append(f"utterances[{idx}]: skipped non-table entry")
                    continue
                text = item.get("text")
                if not isinstance(text, str) or not text.strip():
                    warnings.append(f"utterances[{idx}]: skipped empty text")
                    continue
                entity_id = parse_optional_int(item.get("entityId", item.get("entity_id")))
                if entity_id is None or entity_id < 0:
                    warnings.append(f"utterances[{idx}]: skipped invalid entityId")
                    continue
                entity_type = normalize_entity_type(
                    item.get("entityType", item.get("entity_type")), default="creature"
                )
                raw_ct = str(item.get("contentType", item.get("content_type", "gossip")))
                try:
                    content_type = normalize_content_type(raw_ct)
                except ValueError:
                    warnings.append(f"utterances[{idx}]: skipped unknown contentType {raw_ct!r}")
                    continue

                src_id = item.get("sourceIdentifier", item.get("source_identifier"))
                quest_id = parse_optional_int(item.get("questId", item.get("quest_id")))
                if isinstance(src_id, str) and src_id.strip():
                    source_identifier = src_id.strip()
                elif quest_id is not None:
                    source_identifier = f"quest:{quest_id}"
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
                            "record_kind": "questie_utterance", "entry": lua_json_value(item),
                        },
                    )
                )

        return ParsedBatch(
            adapter_id=self.adapter_id,
            source_path=path,
            file_sha256=file_hash,
            npcs=tuple(npcs_by_key.values()),
            utterances=tuple(utterances),
            warnings=tuple(warnings),
            extra_metadata=extra_metadata,
        )

    @staticmethod
    def _select_root_table(assignments: dict[str, Any]) -> tuple[str, Any]:
        for preferred in ("QuestieSupplementDB", "QuestieDB", "__return__"):
            if preferred in assignments:
                return preferred, assignments[preferred]
        for key, value in assignments.items():
            if isinstance(value, dict):
                return key, value
        first_key = next(iter(assignments))
        return first_key, assignments[first_key]


__all__ = ["QuestieLuaImporter"]
