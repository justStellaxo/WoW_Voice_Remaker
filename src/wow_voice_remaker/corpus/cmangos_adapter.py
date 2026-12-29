"""Importer for structured CMaNGOS Classic/TBC JSON world extracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wow_voice_remaker.corpus.base import (
    CorpusImportError,
    ImportSourceMeta,
    ParsedBatch,
    ParsedNPC,
    ParsedUtterance,
    normalize_entity_type,
    parse_optional_int,
)
from wow_voice_remaker.domain import ContentType, SpeakerKey, sha256_file, sha256_text


class CMaNGOSExtractImporter:
    """Two-phase compatible importer for CMaNGOS structured JSON extracts."""

    adapter_id: str = "cmangos_extract"

    def parse(self, source_path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        path = Path(source_path)
        if not path.is_file():
            raise FileNotFoundError(f"CMaNGOS extract file not found: {path}")

        file_hash = sha256_file(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CorpusImportError(f"Failed to parse CMaNGOS JSON extract {path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise CorpusImportError(f"CMaNGOS extract root must be a JSON object: {path}")

        warnings: list[str] = []
        extra_metadata: dict[str, Any] = {}

        doc_flavor = raw.get("game_flavor")
        if (
            isinstance(doc_flavor, str)
            and doc_flavor.strip()
            and doc_flavor.strip() != meta.game_flavor.value
        ):
            warnings.append(
                f"Extract declares game_flavor={doc_flavor!r} while import requested "
                f"{meta.game_flavor.value!r}"
            )
        doc_locale = raw.get("locale")
        if isinstance(doc_locale, str) and doc_locale.strip() and doc_locale.strip() != meta.locale:
            warnings.append(
                f"Extract declares locale={doc_locale!r} while import requested {meta.locale!r}"
            )

        if isinstance(raw.get("schema_version"), str):
            extra_metadata["schema_version"] = raw["schema_version"]
        if isinstance(raw.get("license_notes"), str):
            extra_metadata["extract_license_notes"] = raw["license_notes"]
        if isinstance(raw.get("copyright_notes"), str) and raw["copyright_notes"].strip():
            extra_metadata["copyright_notes"] = raw["copyright_notes"].strip()
        elif not meta.copyright_notes:
            warnings.append(
                "CMaNGOS extract lacks explicit copyright_notes distinguishing GPL database code "
                "from game-text rights"
            )

        npcs: list[ParsedNPC] = []
        utterances: list[ParsedUtterance] = []

        # 1. Creatures
        creatures = raw.get("creatures", [])
        if not isinstance(creatures, list):
            raise CorpusImportError("CMaNGOS extract 'creatures' must be a list")
        for idx, entry in enumerate(creatures):
            parsed = self._parse_entity(entry, "creature", idx, meta, warnings)
            if parsed is not None:
                npcs.append(parsed)

        # 2. Gameobjects
        gameobjects = raw.get("gameobjects", [])
        if not isinstance(gameobjects, list):
            raise CorpusImportError("CMaNGOS extract 'gameobjects' must be a list")
        for idx, entry in enumerate(gameobjects):
            parsed = self._parse_entity(entry, "gameobject", idx, meta, warnings)
            if parsed is not None:
                npcs.append(parsed)

        # Items that start a quest, so the player can show their names
        items = raw.get("items", [])
        if not isinstance(items, list):
            raise CorpusImportError("CMaNGOS extract 'items' must be a list")
        for idx, entry in enumerate(items):
            parsed = self._parse_entity(entry, "item", idx, meta, warnings)
            if parsed is not None:
                npcs.append(parsed)

        # 3. Quests -> accept / progress / complete utterances
        quests = raw.get("quests", [])
        if not isinstance(quests, list):
            raise CorpusImportError("CMaNGOS extract 'quests' must be a list")
        for idx, q in enumerate(quests):
            if not isinstance(q, dict):
                warnings.append(f"quests[{idx}]: skipped non-object record")
                continue
            quest_id = parse_optional_int(q.get("quest_id", q.get("id")))
            if quest_id is None or quest_id < 0:
                warnings.append(f"quests[{idx}]: skipped record missing valid quest_id")
                continue

            starter_type = normalize_entity_type(q.get("starter_entity_type"), default="creature")
            starter_id = parse_optional_int(q.get("starter_entity_id", q.get("entity_id")))
            ender_type = normalize_entity_type(q.get("ender_entity_type"), default=starter_type)
            raw_ender = q.get("ender_entity_id")
            ender_id = starter_id if raw_ender is None else parse_optional_int(raw_ender)

            stage_specs = (
                (
                    ContentType.ACCEPT,
                    q.get("accept_text") or q.get("offer_text") or q.get("details"),
                    starter_type,
                    starter_id,
                ),
                (
                    ContentType.PROGRESS,
                    q.get("progress_text") or q.get("request_text"),
                    ender_type,
                    ender_id,
                ),
                (
                    ContentType.COMPLETE,
                    q.get("complete_text") or q.get("reward_text"),
                    ender_type,
                    ender_id,
                ),
            )

            for content_type, raw_text, spk_type, spk_id in stage_specs:
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                if spk_id is None or spk_id < 0:
                    warnings.append(
                        f"quests[{idx}] ({quest_id}/{content_type.value}): "
                        "skipped missing speaker ID"
                    )
                    continue
                utterances.append(
                    ParsedUtterance(
                        game_flavor=meta.game_flavor,
                        locale=meta.locale,
                        content_type=content_type,
                        source_identifier=f"quest:{quest_id}",
                        speaker_key=SpeakerKey(
                            game_flavor=meta.game_flavor,
                            entity_type=spk_type,
                            entity_id=spk_id,
                        ),
                        source_text=raw_text.strip(),
                        raw_payload={
                            "record_kind": "quest",
                            "stage": content_type.value,
                            "quest": q,
                        },
                    )
                )

        # 4. Gossip
        gossips = raw.get("gossip", [])
        if not isinstance(gossips, list):
            raise CorpusImportError("CMaNGOS extract 'gossip' must be a list")
        for idx, g in enumerate(gossips):
            if not isinstance(g, dict):
                warnings.append(f"gossip[{idx}]: skipped non-object record")
                continue
            text = g.get("text")
            if not isinstance(text, str) or not text.strip():
                warnings.append(f"gossip[{idx}]: skipped empty text")
                continue
            entity_id = parse_optional_int(g.get("entity_id", g.get("creature_entry")))
            if entity_id is None or entity_id < 0:
                warnings.append(f"gossip[{idx}]: skipped missing entity_id")
                continue
            entity_type = normalize_entity_type(g.get("entity_type"), default="creature")
            explicit_id = g.get("source_identifier")
            gossip_id = g.get("gossip_id", g.get("menu_id", g.get("text_id")))
            if isinstance(explicit_id, str) and explicit_id.strip():
                source_identifier = explicit_id.strip()
            elif gossip_id is not None and str(gossip_id).strip():
                source_identifier = f"gossip:{str(gossip_id).strip()}"
            else:
                source_identifier = f"gossip:{sha256_text(text.strip())[:16]}"

            utterances.append(
                ParsedUtterance(
                    game_flavor=meta.game_flavor,
                    locale=meta.locale,
                    content_type=ContentType.GOSSIP,
                    source_identifier=source_identifier,
                    speaker_key=SpeakerKey(
                        game_flavor=meta.game_flavor,
                        entity_type=entity_type,
                        entity_id=entity_id,
                    ),
                    source_text=text.strip(),
                    raw_payload={"record_kind": "gossip", "gossip": g},
                )
            )

        # 5. Scripted texts
        scripted = raw.get("scripted_texts", [])
        if not isinstance(scripted, list):
            raise CorpusImportError("CMaNGOS extract 'scripted_texts' must be a list")
        for idx, s in enumerate(scripted):
            if not isinstance(s, dict):
                warnings.append(f"scripted_texts[{idx}]: skipped non-object record")
                continue
            text = s.get("text")
            if not isinstance(text, str) or not text.strip():
                warnings.append(f"scripted_texts[{idx}]: skipped empty text")
                continue
            entity_id = parse_optional_int(s.get("entity_id", s.get("creature_entry")))
            if entity_id is None or entity_id < 0:
                warnings.append(f"scripted_texts[{idx}]: skipped missing entity_id")
                continue
            entity_type = normalize_entity_type(s.get("entity_type"), default="creature")
            script_id = s.get("script_id", s.get("entry"))
            if script_id is not None and str(script_id).strip():
                source_identifier = f"script:{str(script_id).strip()}"
            else:
                source_identifier = f"script:{sha256_text(text.strip())[:16]}"

            utterances.append(
                ParsedUtterance(
                    game_flavor=meta.game_flavor,
                    locale=meta.locale,
                    content_type=ContentType.SCRIPTED,
                    source_identifier=source_identifier,
                    speaker_key=SpeakerKey(
                        game_flavor=meta.game_flavor,
                        entity_type=entity_type,
                        entity_id=entity_id,
                    ),
                    source_text=text.strip(),
                    raw_payload={"record_kind": "scripted", "script": s},
                )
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

    @staticmethod
    def _parse_entity(
        entry: Any,
        default_type: str,
        idx: int,
        meta: ImportSourceMeta,
        warnings: list[str],
    ) -> ParsedNPC | None:
        if not isinstance(entry, dict):
            warnings.append(f"{default_type}s[{idx}]: skipped non-object record")
            return None
        entity_id = parse_optional_int(entry.get("entry", entry.get("entity_id", entry.get("id"))))
        name = entry.get("name")
        if entity_id is None or entity_id < 0 or not isinstance(name, str) or not name.strip():
            warnings.append(f"{default_type}s[{idx}]: skipped record missing valid entry or name")
            return None

        display_ids_raw = entry.get("display_ids")
        display_ids: list[int] = []
        if isinstance(display_ids_raw, list):
            for d in display_ids_raw:
                parsed = parse_optional_int(d)
                if parsed is not None and parsed > 0:
                    display_ids.append(parsed)
        single_display = parse_optional_int(entry.get("display_id"))
        if single_display is not None and single_display > 0:
            display_ids.append(single_display)

        zones_raw = entry.get("zones")
        zones: list[str] = []
        if isinstance(zones_raw, list):
            zones.extend(str(z).strip() for z in zones_raw if str(z).strip())
        elif isinstance(entry.get("zone"), str) and entry["zone"].strip():
            zones.append(entry["zone"].strip())

        factual_meta: dict[str, Any] = {}
        for extra_key in (
            "role", "age_band", "profession", "class", "quest_chains", "archetype_hint"
        ):
            if entry.get(extra_key) is not None:
                factual_meta[extra_key] = entry[extra_key]

        return ParsedNPC(
            game_flavor=meta.game_flavor,
            entity_type=normalize_entity_type(entry.get("entity_type"), default=default_type),
            entity_id=entity_id,
            locale=meta.locale,
            name=name.strip(),
            subname=entry.get("subname"),
            display_ids=tuple(display_ids),
            race=entry.get("race"),
            sex=entry.get("sex"),
            faction=entry.get("faction"),
            rank=entry.get("rank"),
            zones=tuple(zones),
            factual_meta=factual_meta,
        )


__all__ = ["CMaNGOSExtractImporter"]
