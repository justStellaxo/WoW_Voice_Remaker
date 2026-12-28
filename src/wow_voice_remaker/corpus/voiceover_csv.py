"""Importer for mrthinger/wow-voiceover and TBC/WotLK VoiceOver CSV exports."""

from __future__ import annotations

import csv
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
from wow_voice_remaker.domain import ContentType, SpeakerKey, sha256_file, sha256_text

_REQUIRED_COLUMNS: frozenset[str] = frozenset({"source", "text", "name", "id"})


class VoiceOverCSVImporter:
    """Two-phase compatible importer for VoiceOver CSV corpus exports."""

    adapter_id: str = "voiceover_csv"

    def parse(self, source_path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        path = Path(source_path)
        try:
            return self._parse_csv(path, meta)
        except (csv.Error, UnicodeDecodeError) as exc:
            raise CorpusImportError(f"Invalid VoiceOver CSV file: {exc}") from exc

    def _parse_csv(self, path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        if not path.is_file():
            raise FileNotFoundError(f"VoiceOver CSV snapshot not found: {path}")

        file_hash = sha256_file(path)
        warnings: list[str] = []
        npcs_by_key: dict[tuple[str, int, str], ParsedNPC] = {}
        utterances: list[ParsedUtterance] = []

        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if not reader.fieldnames:
                raise CorpusImportError(f"CSV file has no header row: {path}")

            header_map = {col.strip().lower(): col for col in reader.fieldnames if col is not None}
            if len(header_map) != len(reader.fieldnames):
                raise CorpusImportError("VoiceOver CSV contains duplicate column names")
            missing = sorted(_REQUIRED_COLUMNS - set(header_map))
            if missing:
                raise CorpusImportError(
                    f"VoiceOver CSV missing required column(s): {', '.join(missing)}"
                )

            def _get(row: dict[str, str | None], col: str) -> str:
                actual = header_map.get(col)
                if actual is None:
                    return ""
                val = row.get(actual)
                return "" if val is None else val.strip()

            for row_num, raw_row in enumerate(reader, start=2):
                if None in raw_row:
                    raise CorpusImportError(f"Row {row_num}: more values than CSV columns")
                source_role = _get(raw_row, "source")
                text = _get(raw_row, "text")
                npc_name = _get(raw_row, "name")
                raw_id = _get(raw_row, "id")

                if not text:
                    warnings.append(f"Row {row_num}: skipped empty dialogue text")
                    continue
                if not npc_name:
                    warnings.append(f"Row {row_num}: skipped row missing speaker name")
                    continue

                entity_id = parse_optional_int(raw_id)
                if entity_id is None:
                    warnings.append(f"Row {row_num}: skipped invalid entity id {raw_id!r}")
                    continue

                try:
                    content_type = normalize_content_type(source_role)
                except ValueError:
                    warnings.append(f"Row {row_num}: skipped unknown content role {source_role!r}")
                    continue

                entity_type = normalize_entity_type(_get(raw_row, "type"), default="creature")
                row_locale = _get(raw_row, "locale") or meta.locale
                if row_locale != meta.locale:
                    warnings.append(
                        f"Row {row_num}: row locale {row_locale!r} differs from import locale "
                        f"{meta.locale!r}; using row locale"
                    )

                raw_display_id = _get(raw_row, "display_id")
                display_ids: tuple[int, ...] = ()
                if raw_display_id:
                    parsed_disp = parse_optional_int(raw_display_id)
                    if parsed_disp:
                        display_ids = (parsed_disp,)
                    elif parsed_disp is None:
                        warnings.append(
                            f"Row {row_num}: ignored invalid display_id {raw_display_id!r}"
                        )

                subname = _get(raw_row, "subname") or None
                race = _get(raw_row, "race") or None
                sex = _get(raw_row, "sex") or None
                faction = _get(raw_row, "faction") or None
                rank = _get(raw_row, "rank") or None
                zone = _get(raw_row, "zone")
                zones = (zone,) if zone else ()

                factual_meta: dict[str, Any] = {}
                archetype_hint = _get(raw_row, "archetype_hint")
                if archetype_hint:
                    factual_meta["archetype_hint"] = archetype_hint
                voice_name = _get(raw_row, "voice_name")
                if voice_name:
                    factual_meta["upstream_voice_name"] = voice_name

                npc_record = ParsedNPC(
                    game_flavor=meta.game_flavor,
                    entity_type=entity_type,
                    entity_id=entity_id,
                    locale=row_locale,
                    name=npc_name,
                    subname=subname,
                    display_ids=display_ids,
                    race=race,
                    sex=sex,
                    faction=faction,
                    rank=rank,
                    zones=zones,
                    factual_meta=factual_meta,
                )

                npc_lookup = (entity_type, entity_id, row_locale)
                if npc_lookup not in npcs_by_key:
                    npcs_by_key[npc_lookup] = npc_record
                else:
                    existing_npc = npcs_by_key[npc_lookup]
                    npcs_by_key[npc_lookup] = _merge_intra_file_npc(
                        existing_npc, npc_record, row_num, warnings
                    )

                quest_id = _get(raw_row, "quest")
                explicit_src_id = _get(raw_row, "source_identifier")
                gossip_id = _get(raw_row, "gossip_id")

                if explicit_src_id:
                    source_identifier = explicit_src_id
                elif content_type in (
                    ContentType.ACCEPT,
                    ContentType.PROGRESS,
                    ContentType.COMPLETE,
                ):
                    if quest_id:
                        source_identifier = f"quest:{quest_id}"
                    else:
                        warnings.append(
                            f"Row {row_num}: quest role {content_type.value!r} missing quest ID; "
                            "falling back to text hash identifier"
                        )
                        source_identifier = f"{content_type.value}:{sha256_text(text)[:16]}"
                elif content_type == ContentType.GOSSIP:
                    if gossip_id:
                        source_identifier = f"gossip:{gossip_id}"
                    else:
                        source_identifier = f"gossip:{sha256_text(text)[:16]}"
                elif quest_id:
                    source_identifier = f"{content_type.value}:{quest_id}"
                else:
                    source_identifier = f"{content_type.value}:{sha256_text(text)[:16]}"

                speaker_key = SpeakerKey(
                    game_flavor=meta.game_flavor,
                    entity_type=entity_type,
                    entity_id=entity_id,
                )
                payload = {
                    k.strip().lower(): ("" if v is None else v)
                    for k, v in raw_row.items()
                    if k is not None
                }
                payload["_row_number"] = row_num

                utterances.append(
                    ParsedUtterance(
                        game_flavor=meta.game_flavor,
                        locale=row_locale,
                        content_type=content_type,
                        source_identifier=source_identifier,
                        speaker_key=speaker_key,
                        source_text=text,
                        raw_payload=payload,
                    )
                )

        return ParsedBatch(
            adapter_id=self.adapter_id,
            source_path=path,
            file_sha256=file_hash,
            npcs=tuple(npcs_by_key.values()),
            utterances=tuple(utterances),
            warnings=tuple(warnings),
            extra_metadata={"csv_columns": sorted(header_map)},
        )


def _merge_intra_file_npc(
    existing: ParsedNPC,
    incoming: ParsedNPC,
    row_num: int,
    warnings: list[str],
) -> ParsedNPC:
    """Merge non-conflicting attributes for repeated NPC rows inside the same CSV file."""
    for field_name in ("name", "subname", "race", "sex", "faction", "rank"):
        ex_val = getattr(existing, field_name)
        in_val = getattr(incoming, field_name)
        if ex_val and in_val and ex_val != in_val:
            warnings.append(
                f"Row {row_num}: intra-CSV {field_name} mismatch for "
                f"{existing.speaker_key.as_string()} ({ex_val!r} vs {in_val!r}); "
                "keeping first value"
            )

    merged_meta = dict(existing.factual_meta)
    for k, v in incoming.factual_meta.items():
        merged_meta.setdefault(k, v)

    return ParsedNPC(
        game_flavor=existing.game_flavor,
        entity_type=existing.entity_type,
        entity_id=existing.entity_id,
        locale=existing.locale,
        name=existing.name or incoming.name,
        subname=existing.subname or incoming.subname,
        display_ids=tuple(sorted(set(existing.display_ids) | set(incoming.display_ids))),
        race=existing.race or incoming.race,
        sex=existing.sex or incoming.sex,
        faction=existing.faction or incoming.faction,
        rank=existing.rank or incoming.rank,
        zones=tuple(sorted(set(existing.zones) | set(incoming.zones))),
        factual_meta=merged_meta,
    )


__all__ = ["VoiceOverCSVImporter"]
