"""Canonical corpus reconciliation, conflict resolution, display-model mapping, and coverage."""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.corpus.base import (
    ConflictPreview,
    CorpusImportError,
    ImportSourceMeta,
    InspectReport,
    ParsedBatch,
    ParsedNPC,
)
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    GameFlavor,
    RemakerError,
    SpeakerKey,
    canonical_json,
    utc_now_iso,
)

# Whitelisted NPC columns subject to explicit cross-source conflict detection & resolution.
NPC_CONFLICT_FIELDS: tuple[str, ...] = (
    "name",
    "subname",
    "race",
    "sex",
    "faction",
    "rank",
    "display_ids_json",
)

# Supported WoW template tokens (all others of shape `$<letter>` are flagged unsupported).
_SUPPORTED_SINGLE_TOKENS: frozenset[str] = frozenset({"N", "n", "C", "c", "R", "r", "B", "b"})
_WOW_DOLLAR_TOKEN_RE = re.compile(r"\$([A-Za-z])")
_WOW_GENDER_TOKEN_RE = re.compile(r"\$[Gg][^:;]+:[^:;]+;")


def npc_canonical_key(speaker_key: SpeakerKey, locale: str) -> str:
    """Return canonical reconciliation key for an NPC including its locale."""
    return f"{speaker_key.as_string()}|{locale.strip()}"


def _parse_npc_canonical_key(canonical_key: str) -> tuple[SpeakerKey, str]:
    if "|" not in canonical_key:
        raise RemakerError(f"Malformed NPC canonical_key: {canonical_key!r}")
    speaker_raw, locale = canonical_key.rsplit("|", 1)
    return SpeakerKey.from_string(speaker_raw), locale


def _parse_utterance_canonical_key(canonical_key: str) -> tuple[str, str, str, str, str]:
    parts = canonical_key.split("|")
    if len(parts) != 5:
        raise RemakerError(f"Malformed utterance canonical_key: {canonical_key!r}")
    return parts[0], parts[1], parts[2], parts[3], parts[4]


def _serialize_display_ids(display_ids: tuple[int, ...]) -> str | None:
    if not display_ids:
        return None
    return canonical_json(list(display_ids))


def _normalize_display_ids_json(raw: str | None) -> str | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    if not isinstance(parsed, list) or not parsed:
        return None
    clean = sorted({int(x) for x in parsed if int(x) > 0})
    return canonical_json(clean) if clean else None


def _parse_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return val if isinstance(val, list) else []


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return val if isinstance(val, dict) else {}


def _npc_incoming_field_map(npc: ParsedNPC) -> dict[str, str | None]:
    return {
        "name": npc.name if npc.name else None,
        "subname": npc.subname,
        "race": npc.race,
        "sex": npc.sex,
        "faction": npc.faction,
        "rank": npc.rank,
        "display_ids_json": _serialize_display_ids(npc.display_ids),
    }


def _npc_existing_field_value(row: Any, field_name: str) -> str | None:
    raw = row[field_name]
    if raw is None:
        return None
    if field_name == "display_ids_json":
        return _normalize_display_ids_json(str(raw))
    text = str(raw).strip()
    return text if text else None


def _npc_effective_field_source(row: Any, field_name: str) -> str:
    meta = _parse_json_dict(row["factual_meta_json"])
    resolutions = meta.get("conflict_resolutions")
    if isinstance(resolutions, dict):
        entry = resolutions.get(field_name)
        if isinstance(entry, dict) and isinstance(entry.get("winning_source_id"), str):
            return str(entry["winning_source_id"])
    return str(row["source_id"])


def _utterance_effective_text_and_source(row: Any) -> tuple[str, str, str]:
    payload = _parse_json_dict(row["raw_payload_json"])
    override = payload.get("authoritative_source_text")
    override_src = payload.get("authoritative_source_id")
    if isinstance(override, str) and override.strip():
        from wow_voice_remaker.domain import sha256_text

        resolved_src = (
            str(override_src)
            if isinstance(override_src, str) and override_src
            else str(row["source_id"])
        )
        return (override, sha256_text(override), resolved_src)
    return str(row["source_text"]), str(row["source_text_sha256"]), str(row["source_id"])


# ---------------------------------------------------------------------------
# Two-phase inspect (zero DB writes) and transactional apply reconciliation
# ---------------------------------------------------------------------------


def reconcile_batch_preview(
    db: ProjectDatabase,
    project_id: str,
    batch: ParsedBatch,
    meta: ImportSourceMeta,
) -> InspectReport:
    """Compute a complete dry-run InspectReport with strictly zero database writes."""
    warnings = list(batch.warnings)
    conflicts: list[ConflictPreview] = []

    existing_npcs_rows = db.fetchall(
        """
        SELECT id, game_flavor, entity_type, entity_id, locale,
               name, subname, display_ids_json, race, sex, faction, rank,
               zones_json, factual_meta_json, source_id
        FROM npc
        WHERE project_id = ?
        """,
        (project_id,),
    )
    existing_npcs: dict[tuple[str, str, int, str], Any] = {
        (
            str(r["game_flavor"]),
            str(r["entity_type"]),
            int(r["entity_id"]),
            str(r["locale"]),
        ): r
        for r in existing_npcs_rows
    }

    npc_new = 0
    npc_existing = 0
    npc_enriched = 0
    seen_npc_keys: set[tuple[str, str, int, str]] = set()

    for npc in batch.npcs:
        key = (npc.game_flavor.value, npc.entity_type, npc.entity_id, npc.locale)
        if key in seen_npc_keys:
            continue
        seen_npc_keys.add(key)

        existing = existing_npcs.get(key)
        if existing is None:
            if npc.is_supplement_only and not npc.name:
                warnings.append(
                    f"Supplement-only update for unknown NPC {npc.speaker_key.as_string()} "
                    "will be skipped (no existing NPC record)"
                )
                continue
            npc_new += 1
            continue

        npc_existing += 1
        canonical_npc_key = npc_canonical_key(npc.speaker_key, npc.locale)
        incoming_fields = _npc_incoming_field_map(npc)
        will_enrich = False

        for field_name in NPC_CONFLICT_FIELDS:
            in_val = incoming_fields[field_name]
            if in_val is None:
                continue
            ex_val = _npc_existing_field_value(existing, field_name)
            if ex_val is None:
                will_enrich = True
            elif ex_val != in_val:
                conflicts.append(
                    ConflictPreview(
                        entity_kind="npc",
                        canonical_key=canonical_npc_key,
                        field_name=field_name,
                        existing_source_id=_npc_effective_field_source(existing, field_name),
                        existing_value=ex_val,
                        incoming_value=in_val,
                    )
                )

        existing_zones = set(_parse_json_list(existing["zones_json"]))
        if npc.zones and not set(npc.zones).issubset(existing_zones):
            will_enrich = True
        existing_meta = _parse_json_dict(existing["factual_meta_json"])
        if any(k not in existing_meta for k in npc.factual_meta):
            will_enrich = True

        if will_enrich:
            npc_enriched += 1

    existing_utt_rows = db.fetchall(
        """
        SELECT id, game_flavor, locale, content_type, source_identifier, speaker_key,
               source_text, source_text_sha256, raw_payload_json, source_id
        FROM utterance
        WHERE project_id = ?
        """,
        (project_id,),
    )
    existing_utts: dict[tuple[str, str, str, str, str], Any] = {
        (
            str(r["game_flavor"]),
            str(r["locale"]),
            str(r["content_type"]),
            str(r["source_identifier"]),
            str(r["speaker_key"]),
        ): r
        for r in existing_utt_rows
    }

    counts_by_content_type: Counter[str] = Counter()
    seen_utts_in_batch: dict[tuple[str, str, str, str, str], str] = {}
    utterance_new = 0
    utterance_duplicates_in_source = 0
    utterance_duplicates_in_db = 0

    for utt in batch.utterances:
        counts_by_content_type[utt.content_type.value] += 1
        u_key = (
            utt.game_flavor.value,
            utt.locale,
            utt.content_type.value,
            utt.source_identifier,
            utt.speaker_key.as_string(),
        )
        text_hash = utt.source_text_sha256

        if u_key in seen_utts_in_batch:
            if seen_utts_in_batch[u_key] == text_hash:
                utterance_duplicates_in_source += 1
            else:
                warnings.append(
                    f"Intra-source text mismatch for utterance {utt.utterance_key.as_string()}; "
                    "first occurrence will be used"
                )
            continue
        seen_utts_in_batch[u_key] = text_hash

        existing = existing_utts.get(u_key)
        if existing is None:
            utterance_new += 1
        else:
            eff_text, eff_hash, eff_src = _utterance_effective_text_and_source(existing)
            if eff_hash == text_hash:
                utterance_duplicates_in_db += 1
            else:
                conflicts.append(
                    ConflictPreview(
                        entity_kind="utterance",
                        canonical_key=utt.utterance_key.as_string(),
                        field_name="source_text",
                        existing_source_id=eff_src,
                        existing_value=eff_text,
                        incoming_value=utt.source_text,
                    )
                )

    return InspectReport(
        adapter_id=batch.adapter_id,
        source_path=str(batch.source_path),
        file_sha256=batch.file_sha256,
        game_flavor=meta.game_flavor.value,
        locale=meta.locale,
        npc_total=len(batch.npcs),
        npc_new=npc_new,
        npc_existing=npc_existing,
        npc_enriched=npc_enriched,
        utterance_total=len(batch.utterances),
        utterance_new=utterance_new,
        utterance_duplicates_in_source=utterance_duplicates_in_source,
        utterance_duplicates_in_db=utterance_duplicates_in_db,
        counts_by_content_type=dict(sorted(counts_by_content_type.items())),
        conflicts=tuple(conflicts),
        warnings=tuple(warnings),
        extra_metadata=dict(batch.extra_metadata),
    )


def reconcile_batch_apply(
    db: ProjectDatabase,
    project_id: str,
    source_id: str,
    batch: ParsedBatch,
) -> dict[str, Any]:
    """Persist reconciled NPCs, utterances, and conflicts inside an active transaction."""
    now = utc_now_iso()
    warnings = list(batch.warnings)
    conflict_ids: list[str] = []

    npcs_inserted = 0
    npcs_enriched = 0
    utterances_inserted = 0
    utterances_deduplicated = 0
    counts_by_content_type: Counter[str] = Counter()

    # Load existing NPCs indexed by canonical DB uniqueness tuple
    npc_rows = db.fetchall(
        """
        SELECT id, game_flavor, entity_type, entity_id, locale,
               name, subname, display_ids_json, race, sex, faction, rank,
               zones_json, factual_meta_json, source_id
        FROM npc
        WHERE project_id = ?
        """,
        (project_id,),
    )
    npc_by_tuple: dict[tuple[str, str, int, str], dict[str, Any]] = {
        (
            str(r["game_flavor"]),
            str(r["entity_type"]),
            int(r["entity_id"]),
            str(r["locale"]),
        ): dict(r)
        for r in npc_rows
    }

    seen_npc_tuples: set[tuple[str, str, int, str]] = set()
    for npc in batch.npcs:
        key = (npc.game_flavor.value, npc.entity_type, npc.entity_id, npc.locale)
        if key in seen_npc_tuples:
            continue
        seen_npc_tuples.add(key)

        existing = npc_by_tuple.get(key)
        if existing is None:
            if npc.is_supplement_only and not npc.name:
                warnings.append(
                    f"Supplement-only update for unknown NPC {npc.speaker_key.as_string()} skipped"
                )
                continue

            npc_id = f"npc-{uuid.uuid4().hex[:12]}"
            display_ids_json = _serialize_display_ids(npc.display_ids)
            zones_json = canonical_json(list(npc.zones)) if npc.zones else None
            factual_meta_json = canonical_json(npc.factual_meta) if npc.factual_meta else None

            db.execute(
                """
                INSERT INTO npc (
                    id, project_id, game_flavor, entity_type, entity_id, locale,
                    name, subname, display_ids_json, race, sex, faction, rank,
                    zones_json, factual_meta_json, inferred_brief_json, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    npc_id,
                    project_id,
                    npc.game_flavor.value,
                    npc.entity_type,
                    npc.entity_id,
                    npc.locale,
                    npc.name,
                    npc.subname,
                    display_ids_json,
                    npc.race,
                    npc.sex,
                    npc.faction,
                    npc.rank,
                    zones_json,
                    factual_meta_json,
                    source_id,
                ),
            )
            npc_by_tuple[key] = {
                "id": npc_id,
                "game_flavor": npc.game_flavor.value,
                "entity_type": npc.entity_type,
                "entity_id": npc.entity_id,
                "locale": npc.locale,
                "name": npc.name,
                "subname": npc.subname,
                "display_ids_json": display_ids_json,
                "race": npc.race,
                "sex": npc.sex,
                "faction": npc.faction,
                "rank": npc.rank,
                "zones_json": zones_json,
                "factual_meta_json": factual_meta_json,
                "source_id": source_id,
            }
            # Retroactively link any unlinked utterances for this speaker + locale
            db.execute(
                """
                UPDATE utterance
                SET npc_id = ?
                WHERE project_id = ?
                  AND game_flavor = ?
                  AND locale = ?
                  AND speaker_key = ?
                  AND npc_id IS NULL
                """,
                (
                    npc_id,
                    project_id,
                    npc.game_flavor.value,
                    npc.locale,
                    npc.speaker_key.as_string(),
                ),
            )
            npcs_inserted += 1
            continue

        # Existing NPC: enrich missing NULL fields; record conflicts on differing non-null values
        canonical_npc_key = npc_canonical_key(npc.speaker_key, npc.locale)
        incoming_fields = _npc_incoming_field_map(npc)
        enrich_updates: dict[str, Any] = {}

        for field_name in NPC_CONFLICT_FIELDS:
            in_val = incoming_fields[field_name]
            if in_val is None:
                continue
            ex_val = _npc_existing_field_value(existing, field_name)
            if ex_val is None:
                enrich_updates[field_name] = in_val
            elif ex_val != in_val:
                cid = _insert_conflict(
                    db,
                    project_id=project_id,
                    entity_kind="npc",
                    canonical_key=canonical_npc_key,
                    field_name=field_name,
                    existing_source_id=_npc_effective_field_source(existing, field_name),
                    existing_value=ex_val,
                    incoming_source_id=source_id,
                    incoming_value=in_val,
                    detected_at=now,
                )
                conflict_ids.append(cid)

        # Merge zones (additive set union)
        existing_zones = _parse_json_list(existing["zones_json"])
        if npc.zones:
            merged_zones = sorted(set(str(z) for z in existing_zones) | set(npc.zones))
            if merged_zones != existing_zones:
                enrich_updates["zones_json"] = canonical_json(merged_zones)

        # Merge non-conflicting factual_meta keys
        existing_meta = _parse_json_dict(existing["factual_meta_json"])
        if npc.factual_meta:
            merged_meta = dict(existing_meta)
            meta_changed = False
            for mk, mv in npc.factual_meta.items():
                if mk not in merged_meta:
                    merged_meta[mk] = mv
                    meta_changed = True
            if meta_changed:
                enrich_updates["factual_meta_json"] = canonical_json(merged_meta)

        if enrich_updates:
            set_clauses = ", ".join(f"{col} = ?" for col in enrich_updates)
            values = list(enrich_updates.values()) + [existing["id"]]
            db.execute(f"UPDATE npc SET {set_clauses} WHERE id = ?", values)
            existing.update(enrich_updates)
            npcs_enriched += 1

    # Load existing utterances for canonical deduplication & conflict detection
    utt_rows = db.fetchall(
        """
        SELECT id, game_flavor, locale, content_type, source_identifier, speaker_key,
               source_text, source_text_sha256, raw_payload_json, source_id
        FROM utterance
        WHERE project_id = ?
        """,
        (project_id,),
    )
    utt_by_tuple: dict[tuple[str, str, str, str, str], dict[str, Any]] = {
        (
            str(r["game_flavor"]),
            str(r["locale"]),
            str(r["content_type"]),
            str(r["source_identifier"]),
            str(r["speaker_key"]),
        ): dict(r)
        for r in utt_rows
    }

    seen_batch_utts: dict[tuple[str, str, str, str, str], str] = {}
    for utt in batch.utterances:
        counts_by_content_type[utt.content_type.value] += 1
        speaker_str = utt.speaker_key.as_string()
        u_key = (
            utt.game_flavor.value,
            utt.locale,
            utt.content_type.value,
            utt.source_identifier,
            speaker_str,
        )
        text_hash = utt.source_text_sha256

        if u_key in seen_batch_utts:
            if seen_batch_utts[u_key] == text_hash:
                utterances_deduplicated += 1
            else:
                warnings.append(
                    f"Intra-source text mismatch for utterance {utt.utterance_key.as_string()}; "
                    "kept first occurrence"
                )
            continue
        seen_batch_utts[u_key] = text_hash

        existing_utt = utt_by_tuple.get(u_key)
        if existing_utt is not None:
            eff_text, eff_hash, eff_src = _utterance_effective_text_and_source(existing_utt)
            if eff_hash == text_hash:
                utterances_deduplicated += 1
            else:
                cid = _insert_conflict(
                    db,
                    project_id=project_id,
                    entity_kind="utterance",
                    canonical_key=utt.utterance_key.as_string(),
                    field_name="source_text",
                    existing_source_id=eff_src,
                    existing_value=eff_text,
                    incoming_source_id=source_id,
                    incoming_value=utt.source_text,
                    detected_at=now,
                )
                conflict_ids.append(cid)
            continue

        npc_lookup = (
            utt.game_flavor.value,
            utt.speaker_key.entity_type,
            utt.speaker_key.entity_id,
            utt.locale,
        )
        npc_row = npc_by_tuple.get(npc_lookup)
        npc_id = str(npc_row["id"]) if npc_row is not None else None
        utt_id = f"utt-{uuid.uuid4().hex[:12]}"

        db.execute(
            """
            INSERT INTO utterance (
                id, project_id, game_flavor, locale, content_type,
                source_identifier, npc_id, speaker_key, source_text,
                source_text_sha256, raw_payload_json, source_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utt_id,
                project_id,
                utt.game_flavor.value,
                utt.locale,
                utt.content_type.value,
                utt.source_identifier,
                npc_id,
                speaker_str,
                utt.source_text,
                text_hash,
                canonical_json(utt.raw_payload),
                source_id,
                now,
            ),
        )
        utt_by_tuple[u_key] = {
            "id": utt_id,
            "game_flavor": utt.game_flavor.value,
            "locale": utt.locale,
            "content_type": utt.content_type.value,
            "source_identifier": utt.source_identifier,
            "speaker_key": speaker_str,
            "source_text": utt.source_text,
            "source_text_sha256": text_hash,
            "raw_payload_json": canonical_json(utt.raw_payload),
            "source_id": source_id,
        }
        utterances_inserted += 1

    return {
        "npcs_inserted": npcs_inserted,
        "npcs_enriched": npcs_enriched,
        "utterances_inserted": utterances_inserted,
        "utterances_deduplicated": utterances_deduplicated,
        "conflicts_recorded": len(conflict_ids),
        "conflict_ids": conflict_ids,
        "counts_by_content_type": dict(sorted(counts_by_content_type.items())),
        "warnings": warnings,
    }


def _insert_conflict(
    db: ProjectDatabase,
    *,
    project_id: str,
    entity_kind: str,
    canonical_key: str,
    field_name: str,
    existing_source_id: str,
    existing_value: str | None,
    incoming_source_id: str,
    incoming_value: str | None,
    detected_at: str,
) -> str:
    conflict_id = f"cnf-{uuid.uuid4().hex[:12]}"
    db.execute(
        """
        INSERT INTO reconciliation_conflict (
            id, project_id, entity_kind, canonical_key, field_name,
            existing_source_id, existing_value, incoming_source_id, incoming_value,
            status, detected_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
        """,
        (
            conflict_id,
            project_id,
            entity_kind,
            canonical_key,
            field_name,
            existing_source_id,
            existing_value,
            incoming_source_id,
            incoming_value,
            detected_at,
        ),
    )
    return conflict_id


# ---------------------------------------------------------------------------
# Conflict listing and explicit priority resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConflictRecord:
    """Persisted reconciliation conflict row."""

    id: str
    project_id: str
    entity_kind: str
    canonical_key: str
    field_name: str
    existing_source_id: str
    existing_value: str | None
    incoming_source_id: str
    incoming_value: str | None
    status: str
    winning_source_id: str | None
    resolved_value: str | None
    resolution_note: str | None
    resolved_by: str | None
    resolved_at: str | None
    detected_at: str

    @classmethod
    def from_row(cls, row: Any) -> ConflictRecord:
        return cls(
            id=str(row["id"]),
            project_id=str(row["project_id"]),
            entity_kind=str(row["entity_kind"]),
            canonical_key=str(row["canonical_key"]),
            field_name=str(row["field_name"]),
            existing_source_id=str(row["existing_source_id"]),
            existing_value=row["existing_value"],
            incoming_source_id=str(row["incoming_source_id"]),
            incoming_value=row["incoming_value"],
            status=str(row["status"]),
            winning_source_id=row["winning_source_id"],
            resolved_value=row["resolved_value"],
            resolution_note=row["resolution_note"],
            resolved_by=row["resolved_by"],
            resolved_at=row["resolved_at"],
            detected_at=str(row["detected_at"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "entity_kind": self.entity_kind,
            "canonical_key": self.canonical_key,
            "field_name": self.field_name,
            "existing_source_id": self.existing_source_id,
            "existing_value": self.existing_value,
            "incoming_source_id": self.incoming_source_id,
            "incoming_value": self.incoming_value,
            "status": self.status,
            "winning_source_id": self.winning_source_id,
            "resolved_value": self.resolved_value,
            "resolution_note": self.resolution_note,
            "resolved_by": self.resolved_by,
            "resolved_at": self.resolved_at,
            "detected_at": self.detected_at,
        }


def list_conflicts(
    db: ProjectDatabase,
    project_id: str,
    *,
    status: str | None = "open",
    entity_kind: str | None = None,
) -> list[ConflictRecord]:
    """List reconciliation conflicts for a project with optional status/entity filters."""
    clauses = ["project_id = ?"]
    params: list[Any] = [project_id]
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if entity_kind is not None:
        clauses.append("entity_kind = ?")
        params.append(entity_kind)

    rows = db.fetchall(
        f"""
        SELECT * FROM reconciliation_conflict
        WHERE {' AND '.join(clauses)}
        ORDER BY detected_at ASC, rowid ASC
        """,
        params,
    )
    return [ConflictRecord.from_row(r) for r in rows]


def resolve_conflict(
    db: ProjectDatabase,
    conflict_id: str,
    winning_source_id: str,
    resolved_by: str,
    *,
    resolution_note: str | None = None,
    project_id: str | None = None,
) -> ConflictRecord:
    """Resolve an open conflict by explicitly choosing the authoritative source."""
    reviewer = resolved_by.strip()
    if not reviewer:
        raise ValueError("resolved_by must be non-empty")

    now = utc_now_iso()
    with db.transaction():
        row = db.fetchone(
            "SELECT * FROM reconciliation_conflict WHERE id = ? AND (? IS NULL OR project_id = ?)",
            (conflict_id, project_id, project_id),
        )
        if row is None:
            raise CorpusImportError(f"Reconciliation conflict not found: {conflict_id!r}")
        if str(row["status"]) != "open":
            raise CorpusImportError(
                f"Reconciliation conflict {conflict_id!r} is already {row['status']!r}"
            )

        existing_source_id = str(row["existing_source_id"])
        incoming_source_id = str(row["incoming_source_id"])
        if winning_source_id not in (existing_source_id, incoming_source_id):
            raise ValueError(
                f"winning_source_id {winning_source_id!r} must match either "
                f"existing_source_id ({existing_source_id!r}) or "
                f"incoming_source_id ({incoming_source_id!r})"
            )

        choose_incoming = winning_source_id == incoming_source_id
        resolved_value = row["incoming_value"] if choose_incoming else row["existing_value"]
        project_id = str(row["project_id"])
        entity_kind = str(row["entity_kind"])
        canonical_key = str(row["canonical_key"])
        field_name = str(row["field_name"])

        if choose_incoming:
            if entity_kind == "npc":
                if field_name not in NPC_CONFLICT_FIELDS:
                    raise CorpusImportError(
                        f"Unsupported NPC conflict field for resolution: {field_name!r}"
                    )
                speaker_key, locale = _parse_npc_canonical_key(canonical_key)
                npc_row = db.fetchone(
                    """
                    SELECT id, factual_meta_json FROM npc
                    WHERE project_id = ?
                      AND game_flavor = ?
                      AND entity_type = ?
                      AND entity_id = ?
                      AND locale = ?
                    """,
                    (
                        project_id,
                        speaker_key.game_flavor.value,
                        speaker_key.entity_type,
                        speaker_key.entity_id,
                        locale,
                    ),
                )
                if npc_row is None:
                    raise CorpusImportError(
                        f"Target NPC for conflict {conflict_id!r} not found: {canonical_key!r}"
                    )
                meta_dict = _parse_json_dict(npc_row["factual_meta_json"])
                resolutions = dict(meta_dict.get("conflict_resolutions", {}))
                resolutions[field_name] = {
                    "conflict_id": conflict_id,
                    "winning_source_id": winning_source_id,
                    "resolved_value": resolved_value,
                    "resolved_by": reviewer,
                    "resolved_at": now,
                }
                meta_dict["conflict_resolutions"] = resolutions
                db.execute(
                    f"UPDATE npc SET {field_name} = ?, factual_meta_json = ? WHERE id = ?",
                    (resolved_value, canonical_json(meta_dict), npc_row["id"]),
                )
            elif entity_kind == "utterance":
                flavor, locale, content_type, src_id, speaker_str = _parse_utterance_canonical_key(
                    canonical_key
                )
                utt_row = db.fetchone(
                    """
                    SELECT id, raw_payload_json FROM utterance
                    WHERE project_id = ?
                      AND game_flavor = ?
                      AND locale = ?
                      AND content_type = ?
                      AND source_identifier = ?
                      AND speaker_key = ?
                    """,
                    (project_id, flavor, locale, content_type, src_id, speaker_str),
                )
                if utt_row is None:
                    raise CorpusImportError(
                        f"Target utterance for conflict {conflict_id!r} not found: "
                        f"{canonical_key!r}"
                    )
                # Preserve immutable utterance.source_text (enforced by DB trigger) while
                # recording the authoritative source resolution in raw_payload_json.
                payload = _parse_json_dict(utt_row["raw_payload_json"])
                if field_name == "source_text":
                    payload["authoritative_source_text"] = resolved_value
                    payload["authoritative_source_id"] = winning_source_id
                    payload["authoritative_conflict_id"] = conflict_id
                    payload["authoritative_resolved_by"] = reviewer
                    payload["authoritative_resolved_at"] = now
                    db.execute(
                        "UPDATE utterance SET raw_payload_json = ? WHERE id = ?",
                        (canonical_json(payload), utt_row["id"]),
                    )
                else:
                    raise CorpusImportError(
                        f"Unsupported utterance conflict field for resolution: {field_name!r}"
                    )

        db.execute(
            """
            UPDATE reconciliation_conflict
            SET status = 'resolved',
                winning_source_id = ?,
                resolved_value = ?,
                resolution_note = ?,
                resolved_by = ?,
                resolved_at = ?
            WHERE id = ?
            """,
            (winning_source_id, resolved_value, resolution_note, reviewer, now, conflict_id),
        )
        updated = db.fetchone(
            "SELECT * FROM reconciliation_conflict WHERE id = ?",
            (conflict_id,),
        )
        assert updated is not None
        return ConflictRecord.from_row(updated)


def apply_source_priority(
    db: ProjectDatabase,
    project_id: str,
    source_priority: Sequence[str],
    resolved_by: str,
    *,
    resolution_note: str | None = None,
) -> list[ConflictRecord]:
    """Resolve open conflicts where both sources appear in `source_priority` (highest first)."""
    rank_by_source = {src_id: idx for idx, src_id in enumerate(source_priority)}
    resolved: list[ConflictRecord] = []
    for conflict in list_conflicts(db, project_id, status="open"):
        ex_rank = rank_by_source.get(conflict.existing_source_id)
        in_rank = rank_by_source.get(conflict.incoming_source_id)
        if ex_rank is None or in_rank is None:
            continue
        winner = (
            conflict.existing_source_id if ex_rank <= in_rank else conflict.incoming_source_id
        )
        resolved.append(
            resolve_conflict(
                db,
                conflict.id,
                winner,
                resolved_by,
                resolution_note=resolution_note or "Resolved via explicit source priority policy",
            )
        )
    return resolved


def get_effective_utterance_text(db: ProjectDatabase, utterance_id: str) -> str:
    """Return the authoritative template text for an utterance (respecting resolved conflicts)."""
    row = db.fetchone(
        "SELECT source_text, raw_payload_json FROM utterance WHERE id = ?",
        (utterance_id,),
    )
    if row is None:
        raise CorpusImportError(f"Utterance not found: {utterance_id!r}")
    payload = _parse_json_dict(row["raw_payload_json"])
    override = payload.get("authoritative_source_text")
    if isinstance(override, str) and override.strip():
        return override
    return str(row["source_text"])


# ---------------------------------------------------------------------------
# Versioned display_model_map import and NPC race/sex resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DisplayModelImportReport:
    """Summary of importing a versioned display_id -> race/sex lookup table."""

    map_version: str
    game_flavor: str
    inserted: int
    updated: int
    total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_version": self.map_version,
            "game_flavor": self.game_flavor,
            "inserted": self.inserted,
            "updated": self.updated,
            "total": self.total,
        }


@dataclass(frozen=True, slots=True)
class DisplayResolutionReport:
    """Summary of resolving missing NPC race/sex attributes from display_model_map."""

    map_version: str | None
    npcs_checked: int
    npcs_resolved: int
    npcs_unresolved: int
    resolved_npc_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_version": self.map_version,
            "npcs_checked": self.npcs_checked,
            "npcs_resolved": self.npcs_resolved,
            "npcs_unresolved": self.npcs_unresolved,
            "resolved_npc_ids": list(self.resolved_npc_ids),
        }


def import_display_model_map(
    db: ProjectDatabase,
    project_id: str,
    map_path: Path | str,
    *,
    map_version: str | None = None,
    game_flavor: GameFlavor | str | None = None,
) -> DisplayModelImportReport:
    """Import a versioned JSON display_id -> {race, sex} mapping into SQLite."""
    path = Path(map_path)
    if not path.is_file():
        raise FileNotFoundError(f"Display model map not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusImportError(f"Failed to parse display model map {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise CorpusImportError("Display model map root must be a JSON object")

    resolved_version = (map_version or str(raw.get("map_version", ""))).strip()
    if not resolved_version:
        raise CorpusImportError("Display model map must declare a non-empty map_version")

    raw_flavor = game_flavor if game_flavor is not None else raw.get("game_flavor")
    if raw_flavor is None:
        raise CorpusImportError("Display model map must declare game_flavor")
    flavor = raw_flavor if isinstance(raw_flavor, GameFlavor) else GameFlavor(str(raw_flavor))
    source_notes = str(raw.get("source_notes", "")).strip() or None

    models = raw.get("models")
    if not isinstance(models, list):
        raise CorpusImportError("Display model map 'models' must be a list")

    now = utc_now_iso()
    inserted = 0
    updated = 0

    with db.transaction():
        for idx, item in enumerate(models):
            if not isinstance(item, dict):
                raise CorpusImportError(f"models[{idx}] must be an object")
            display_id = int(item["display_id"])
            race = str(item["race"]).strip().lower()
            sex = str(item["sex"]).strip().lower()
            if display_id <= 0 or not race or not sex:
                raise CorpusImportError(
                    f"models[{idx}] requires positive display_id and non-empty race/sex"
                )
            existing = db.fetchone(
                """
                SELECT id FROM display_model_map
                WHERE project_id = ?
                  AND game_flavor = ?
                  AND display_id = ?
                  AND map_version = ?
                """,
                (project_id, flavor.value, display_id, resolved_version),
            )
            if existing is None:
                db.execute(
                    """
                    INSERT INTO display_model_map (
                        id, project_id, game_flavor, display_id, race, sex,
                        map_version, source_notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"dmm-{uuid.uuid4().hex[:12]}",
                        project_id,
                        flavor.value,
                        display_id,
                        race,
                        sex,
                        resolved_version,
                        source_notes,
                        now,
                    ),
                )
                inserted += 1
            else:
                db.execute(
                    """
                    UPDATE display_model_map
                    SET race = ?, sex = ?, source_notes = ?
                    WHERE id = ?
                    """,
                    (race, sex, source_notes, existing["id"]),
                )
                updated += 1

    return DisplayModelImportReport(
        map_version=resolved_version,
        game_flavor=flavor.value,
        inserted=inserted,
        updated=updated,
        total=inserted + updated,
    )


def resolve_npc_race_sex_from_display_models(
    db: ProjectDatabase,
    project_id: str,
    *,
    game_flavor: GameFlavor | str | None = None,
    map_version: str | None = None,
) -> DisplayResolutionReport:
    """Resolve missing NPC race/sex values using versioned display_model_map rows."""
    flavor_str = (
        game_flavor.value
        if isinstance(game_flavor, GameFlavor)
        else (GameFlavor(game_flavor).value if game_flavor is not None else None)
    )

    npc_clauses = [
        "project_id = ?",
        "display_ids_json IS NOT NULL",
        "(race IS NULL OR race = '' OR sex IS NULL OR sex = '')",
    ]
    npc_params: list[Any] = [project_id]
    if flavor_str is not None:
        npc_clauses.append("game_flavor = ?")
        npc_params.append(flavor_str)

    candidate_npcs = db.fetchall(
        f"""
        SELECT id, game_flavor, display_ids_json, race, sex, factual_meta_json
        FROM npc
        WHERE {' AND '.join(npc_clauses)}
        ORDER BY id ASC
        """,
        npc_params,
    )

    # Load display_model_map lookup ordered so latest version wins when map_version is omitted
    map_clauses = ["project_id = ?"]
    map_params: list[Any] = [project_id]
    if flavor_str is not None:
        map_clauses.append("game_flavor = ?")
        map_params.append(flavor_str)
    if map_version is not None:
        map_clauses.append("map_version = ?")
        map_params.append(map_version)

    map_rows = db.fetchall(
        f"""
        SELECT game_flavor, display_id, race, sex, map_version, created_at
        FROM display_model_map
        WHERE {' AND '.join(map_clauses)}
        ORDER BY created_at DESC, map_version DESC
        """,
        map_params,
    )
    lookup: dict[tuple[str, int], tuple[str, str, str]] = {}
    for row in map_rows:
        key = (str(row["game_flavor"]), int(row["display_id"]))
        if key not in lookup:
            lookup[key] = (str(row["race"]), str(row["sex"]), str(row["map_version"]))

    now = utc_now_iso()
    resolved_ids: list[str] = []
    unresolved = 0

    with db.transaction():
        for npc in candidate_npcs:
            display_ids = _parse_json_list(npc["display_ids_json"])
            matched: tuple[int, str, str, str] | None = None
            for raw_disp in display_ids:
                try:
                    disp_int = int(raw_disp)
                except (TypeError, ValueError):
                    continue
                hit = lookup.get((str(npc["game_flavor"]), disp_int))
                if hit is not None:
                    matched = (disp_int, hit[0], hit[1], hit[2])
                    break

            if matched is None:
                unresolved += 1
                continue

            disp_id, mapped_race, mapped_sex, used_version = matched
            new_race = npc["race"] if npc["race"] else mapped_race
            new_sex = npc["sex"] if npc["sex"] else mapped_sex
            meta_dict = _parse_json_dict(npc["factual_meta_json"])
            meta_dict["display_model_resolution"] = {
                "display_id": disp_id,
                "map_version": used_version,
                "resolved_race": mapped_race,
                "resolved_sex": mapped_sex,
                "resolved_at": now,
            }
            db.execute(
                "UPDATE npc SET race = ?, sex = ?, factual_meta_json = ? WHERE id = ?",
                (new_race, new_sex, canonical_json(meta_dict), npc["id"]),
            )
            resolved_ids.append(str(npc["id"]))

    return DisplayResolutionReport(
        map_version=map_version,
        npcs_checked=len(candidate_npcs),
        npcs_resolved=len(resolved_ids),
        npcs_unresolved=unresolved,
        resolved_npc_ids=tuple(resolved_ids),
    )


# ---------------------------------------------------------------------------
# Coverage reporting (docs/DATA_SOURCES.md)
# ---------------------------------------------------------------------------


def detect_unsupported_dynamic_variables(text: str) -> list[str]:
    """Scan WoW dialogue template text for unknown or malformed `$` dynamic variables."""
    found: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        idx = text.find("$", pos)
        if idx == -1 or idx + 1 >= length:
            break
        nxt = text[idx + 1]
        if not nxt.isalpha():
            pos = idx + 1
            continue
        if nxt in ("G", "g"):
            m = _WOW_GENDER_TOKEN_RE.match(text, idx)
            if m is not None:
                pos = m.end()
            else:
                found.append(f"${nxt}_malformed")
                pos = idx + 2
        elif nxt in _SUPPORTED_SINGLE_TOKENS:
            pos = idx + 2
        else:
            found.append(f"${nxt}")
            pos = idx + 2
    return found


def _conflict_matches_scope(
    entity_kind: str,
    canonical_key: str,
    game_flavor: str | None,
    locale: str | None,
) -> bool:
    if game_flavor is None and locale is None:
        return True
    if entity_kind == "npc" and "|" in canonical_key:
        spk_part, loc_part = canonical_key.rsplit("|", 1)
        flavor_part = spk_part.split(":", 1)[0]
    elif entity_kind == "utterance":
        parts = canonical_key.split("|")
        if len(parts) != 5:
            return True
        flavor_part, loc_part = parts[0], parts[1]
    else:
        return True

    if game_flavor is not None and flavor_part != game_flavor:
        return False
    if locale is not None and loc_part != locale:
        return False
    return True


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Machine-readable and human-reportable corpus coverage summary (docs/DATA_SOURCES.md)."""

    project_id: str
    game_flavor: str | None
    locale: str | None
    snapshot_ids: tuple[str, ...]
    snapshot_revisions: dict[str, str]
    total_npcs: int
    npcs_with_factual_race_sex: int
    total_utterances: int
    totals_by_content_type: dict[str, int]
    included_content_types: tuple[str, ...]
    records_with_resolved_speakers: int
    records_with_factual_race_sex: int
    records_with_voice_assignment: int
    speech_revisions_total: int
    speech_revisions_approved: int
    renders_pending: int
    renders_running: int
    renders_succeeded: int
    renders_failed: int
    renders_approved: int
    renders_cancelled: int
    open_conflicts: int
    resolved_conflicts: int
    conflicts_by_entity_kind: dict[str, int]
    dynamic_exclusions: int
    unsupported_dynamic_variables: dict[str, int]
    generated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "snapshot_ids": list(self.snapshot_ids),
            "snapshot_revisions": dict(self.snapshot_revisions),
            "total_npcs": self.total_npcs,
            "npcs_with_factual_race_sex": self.npcs_with_factual_race_sex,
            "total_utterances": self.total_utterances,
            "totals_by_content_type": dict(self.totals_by_content_type),
            "included_content_types": list(self.included_content_types),
            "records_with_resolved_speakers": self.records_with_resolved_speakers,
            "records_with_factual_race_sex": self.records_with_factual_race_sex,
            "records_with_voice_assignment": self.records_with_voice_assignment,
            "speech_revisions_total": self.speech_revisions_total,
            "speech_revisions_approved": self.speech_revisions_approved,
            "renders_pending": self.renders_pending,
            "renders_running": self.renders_running,
            "renders_succeeded": self.renders_succeeded,
            "renders_failed": self.renders_failed,
            "renders_approved": self.renders_approved,
            "renders_cancelled": self.renders_cancelled,
            "open_conflicts": self.open_conflicts,
            "resolved_conflicts": self.resolved_conflicts,
            "conflicts_by_entity_kind": dict(self.conflicts_by_entity_kind),
            "dynamic_exclusions": self.dynamic_exclusions,
            "unsupported_dynamic_variables": dict(self.unsupported_dynamic_variables),
            "generated_at": self.generated_at,
        }

    def format_summary(self) -> str:
        """Return a concise text summary naming snapshots, scope, content types, and exclusions."""
        snaps = ", ".join(
            f"{sid} ({self.snapshot_revisions.get(sid, 'unknown')})" for sid in self.snapshot_ids
        ) or "none"
        types = ", ".join(
            f"{ct}={cnt}" for ct, cnt in sorted(self.totals_by_content_type.items())
        ) or "none"
        unsupported = ", ".join(
            f"{tok}={cnt}" for tok, cnt in sorted(self.unsupported_dynamic_variables.items())
        ) or "none"
        lines = [
            f"Coverage Report [{self.project_id}] "
            f"flavor={self.game_flavor or 'all'} locale={self.locale or 'all'}",
            f"Snapshots: {snaps}",
            f"NPCs: {self.total_npcs} (factual race/sex: {self.npcs_with_factual_race_sex})",
            f"Utterances: {self.total_utterances} ({types})",
            f"Resolved speakers: {self.records_with_resolved_speakers}/{self.total_utterances}",
            (
                "Factual race/sex records: "
                f"{self.records_with_factual_race_sex}/{self.total_utterances}"
            ),
            f"Voice assigned: {self.records_with_voice_assignment}/{self.total_utterances}",
            (
                "Speech revisions approved: "
                f"{self.speech_revisions_approved}/{self.speech_revisions_total}"
            ),
            (
                f"Renders: approved={self.renders_approved}, succeeded={self.renders_succeeded}, "
                f"failed={self.renders_failed}, pending={self.renders_pending}, "
                f"running={self.renders_running}, cancelled={self.renders_cancelled}"
            ),
            f"Conflicts: open={self.open_conflicts}, resolved={self.resolved_conflicts}",
            f"Dynamic exclusions: {self.dynamic_exclusions}; Unsupported vars: {unsupported}",
        ]
        return "\n".join(lines)


def generate_coverage_report(
    db: ProjectDatabase,
    project_id: str,
    game_flavor: GameFlavor | str | None = None,
    locale: str | None = None,
    *,
    source_id: str | None = None,
) -> CoverageReport:
    """Compute coverage across corpus, revisions, voices, renders, and conflicts."""
    flavor_str = (
        game_flavor.value
        if isinstance(game_flavor, GameFlavor)
        else (GameFlavor(game_flavor).value if game_flavor is not None else None)
    )
    locale_str = locale.strip() if locale is not None and locale.strip() else None

    # 1. Matching snapshots
    src_clauses = ["project_id = ?"]
    src_params: list[Any] = [project_id]
    if flavor_str is not None:
        src_clauses.append("game_flavor = ?")
        src_params.append(flavor_str)
    if locale_str is not None:
        src_clauses.append("locale = ?")
        src_params.append(locale_str)
    if source_id is not None:
        src_clauses.append("id = ?")
        src_params.append(source_id)

    src_rows = db.fetchall(
        f"""
        SELECT id, upstream_revision FROM corpus_source
        WHERE {' AND '.join(src_clauses)}
        ORDER BY imported_at ASC, rowid ASC
        """,
        src_params,
    )
    snapshot_ids = tuple(str(r["id"]) for r in src_rows)
    snapshot_revisions = {str(r["id"]): str(r["upstream_revision"]) for r in src_rows}

    # 2. NPCs
    npc_clauses = ["project_id = ?"]
    npc_params: list[Any] = [project_id]
    if flavor_str is not None:
        npc_clauses.append("game_flavor = ?")
        npc_params.append(flavor_str)
    if locale_str is not None:
        npc_clauses.append("locale = ?")
        npc_params.append(locale_str)
    if source_id is not None:
        npc_clauses.append("source_id = ?")
        npc_params.append(source_id)

    npc_rows = db.fetchall(
        f"""
        SELECT id, name, race, sex, factual_meta_json, inferred_brief_json
        FROM npc
        WHERE {' AND '.join(npc_clauses)}
        """,
        npc_params,
    )
    npc_map: dict[str, Any] = {str(r["id"]): r for r in npc_rows}
    # Also fetch all project NPCs for resolving utterance.npc_id even when filtering by source_id
    all_project_npcs: dict[str, Any] = npc_map
    if source_id is not None:
        all_rows = db.fetchall(
            """
            SELECT id, name, race, sex, factual_meta_json, inferred_brief_json
            FROM npc
            WHERE project_id = ?
            """,
            (project_id,),
        )
        all_project_npcs = {str(r["id"]): r for r in all_rows}

    npcs_with_factual_race_sex = sum(
        1
        for r in npc_rows
        if r["race"] and str(r["race"]).strip() and r["sex"] and str(r["sex"]).strip()
    )

    # 3. Utterances
    utt_clauses = ["project_id = ?"]
    utt_params: list[Any] = [project_id]
    if flavor_str is not None:
        utt_clauses.append("game_flavor = ?")
        utt_params.append(flavor_str)
    if locale_str is not None:
        utt_clauses.append("locale = ?")
        utt_params.append(locale_str)
    if source_id is not None:
        utt_clauses.append("source_id = ?")
        utt_params.append(source_id)

    utt_rows = db.fetchall(
        f"""
        SELECT id, content_type, npc_id, speaker_key, source_text, raw_payload_json
        FROM utterance
        WHERE {' AND '.join(utt_clauses)}
        """,
        utt_params,
    )

    # 4. Active voice assignments for this project
    va_rows = db.fetchall(
        """
        SELECT scope_type, scope_key
        FROM voice_assignment
        WHERE project_id = ? AND active = 1
        """,
        (project_id,),
    )
    exact_keys: set[str] = set()
    named_keys: set[str] = set()
    archetype_keys: set[str] = set()
    race_sex_keys: set[str] = set()
    has_narrator_fallback = False

    for va in va_rows:
        st = str(va["scope_type"]).strip().lower()
        sk = str(va["scope_key"]).strip()
        if st == "exact_npc":
            exact_keys.add(sk)
        elif st == "named_override":
            named_keys.add(sk.lower())
        elif st == "archetype":
            archetype_keys.add(sk.lower())
        elif st == "race_sex_baseline":
            race_sex_keys.add(sk.lower())
        elif st == "narrator":
            has_narrator_fallback = True

    # 5. Latest utterance revisions per utterance
    rev_rows = db.fetchall(
        """
        SELECT r.id, r.utterance_id, r.revision_number, r.approval_status,
               r.dynamic_var_status, r.transformation_log_json
        FROM utterance_revision r
        INNER JOIN utterance u ON u.id = r.utterance_id
        WHERE u.project_id = ?
        ORDER BY r.utterance_id ASC, r.revision_number DESC
        """,
        (project_id,),
    )
    latest_rev_by_utt: dict[str, Any] = {}
    approved_rev_utts: set[str] = set()
    for rev in rev_rows:
        uid = str(rev["utterance_id"])
        if uid not in latest_rev_by_utt:
            latest_rev_by_utt[uid] = rev
        if str(rev["approval_status"]) == "approved":
            approved_rev_utts.add(uid)

    # 6. Latest render job per utterance
    job_rows = db.fetchall(
        """
        SELECT j.id, r.utterance_id, j.state, j.updated_at, j.created_at,
               a.approval_status AS delivery_approval_status
        FROM render_job j
        INNER JOIN utterance_revision r ON r.id = j.utterance_revision_id
        LEFT JOIN artifact a ON a.id = j.delivery_artifact_id
        WHERE j.project_id = ?
        ORDER BY j.updated_at DESC, j.created_at DESC, j.rowid DESC
        """,
        (project_id,),
    )
    latest_job_by_utt: dict[str, Any] = {}
    for job in job_rows:
        uid = str(job["utterance_id"])
        if uid not in latest_job_by_utt:
            latest_job_by_utt[uid] = job

    # Aggregate utterance-level metrics
    totals_by_content_type: Counter[str] = Counter()
    records_with_resolved_speakers = 0
    records_with_factual_race_sex = 0
    records_with_voice_assignment = 0
    speech_revisions_total = 0
    speech_revisions_approved = 0
    dynamic_exclusions = 0
    unsupported_vars: Counter[str] = Counter()
    render_state_counts: Counter[str] = Counter()

    for utt in utt_rows:
        uid = str(utt["id"])
        ct = str(utt["content_type"])
        totals_by_content_type[ct] += 1

        npc_id = utt["npc_id"]
        npc = all_project_npcs.get(str(npc_id)) if npc_id is not None else None
        if npc is not None:
            records_with_resolved_speakers += 1
            if (
                npc["race"]
                and str(npc["race"]).strip()
                and npc["sex"]
                and str(npc["sex"]).strip()
            ):
                records_with_factual_race_sex += 1

        # Voice assignment resolution check across all 5 scopes
        speaker_str = str(utt["speaker_key"])
        assigned = False
        if speaker_str in exact_keys or (npc_id is not None and str(npc_id) in exact_keys):
            assigned = True
        elif npc is not None:
            if str(npc["name"]).strip().lower() in named_keys:
                assigned = True
            else:
                fmeta = _parse_json_dict(npc["factual_meta_json"])
                ibrief = _parse_json_dict(npc["inferred_brief_json"])
                arch_hint = str(
                    fmeta.get("archetype_hint") or ibrief.get("archetype_id") or ""
                ).strip().lower()
                if arch_hint and arch_hint in archetype_keys:
                    assigned = True
                elif npc["race"] and npc["sex"]:
                    r_val = str(npc["race"]).strip().lower()
                    s_val = str(npc["sex"]).strip().lower()
                    if f"{r_val}:{s_val}" in race_sex_keys or f"{r_val}_{s_val}" in race_sex_keys:
                        assigned = True
        if not assigned and has_narrator_fallback:
            assigned = True
        if assigned:
            records_with_voice_assignment += 1

        # Revisions & dynamic exclusions
        latest_rev = latest_rev_by_utt.get(uid)
        if latest_rev is not None:
            speech_revisions_total += 1
            if uid in approved_rev_utts:
                speech_revisions_approved += 1
            if str(latest_rev["dynamic_var_status"]) == "excluded_dynamic":
                dynamic_exclusions += 1

        # Unsupported dynamic variables (from effective text + revision transformation logs)
        payload = _parse_json_dict(utt["raw_payload_json"])
        effective_text = (
            str(payload["authoritative_source_text"])
            if isinstance(payload.get("authoritative_source_text"), str)
            and payload["authoritative_source_text"].strip()
            else str(utt["source_text"])
        )
        detected_for_utt = detect_unsupported_dynamic_variables(effective_text)
        if not detected_for_utt and latest_rev is not None:
            for log_entry in _parse_json_list(latest_rev["transformation_log_json"]):
                if isinstance(log_entry, dict):
                    token = log_entry.get("unsupported_variable") or log_entry.get(
                        "unsupported_token"
                    )
                    if isinstance(token, str) and token.strip():
                        detected_for_utt.append(token.strip())
        for tok in detected_for_utt:
            unsupported_vars[tok] += 1

        # Render state coverage
        latest_job = latest_job_by_utt.get(uid)
        if latest_job is not None:
            state = str(latest_job["state"])
            delivery_approval = str(latest_job["delivery_approval_status"] or "")
            if state == "approved" or delivery_approval == "approved":
                render_state_counts["approved"] += 1
            else:
                render_state_counts[state] += 1

    # 7. Conflicts scoped to flavor/locale
    conflict_rows = db.fetchall(
        """
        SELECT entity_kind, canonical_key, status, existing_source_id, incoming_source_id
        FROM reconciliation_conflict
        WHERE project_id = ?
        """,
        (project_id,),
    )
    open_conflicts = 0
    resolved_conflicts = 0
    conflicts_by_entity_kind: Counter[str] = Counter()
    for c in conflict_rows:
        ek = str(c["entity_kind"])
        ck = str(c["canonical_key"])
        if not _conflict_matches_scope(ek, ck, flavor_str, locale_str):
            continue
        if source_id is not None and source_id not in (
            str(c["existing_source_id"]),
            str(c["incoming_source_id"]),
        ):
            continue
        conflicts_by_entity_kind[ek] += 1
        if str(c["status"]) == "open":
            open_conflicts += 1
        else:
            resolved_conflicts += 1

    sorted_types = dict(sorted(totals_by_content_type.items()))
    return CoverageReport(
        project_id=project_id,
        game_flavor=flavor_str,
        locale=locale_str,
        snapshot_ids=snapshot_ids,
        snapshot_revisions=snapshot_revisions,
        total_npcs=len(npc_rows),
        npcs_with_factual_race_sex=npcs_with_factual_race_sex,
        total_utterances=len(utt_rows),
        totals_by_content_type=sorted_types,
        included_content_types=tuple(sorted_types.keys()),
        records_with_resolved_speakers=records_with_resolved_speakers,
        records_with_factual_race_sex=records_with_factual_race_sex,
        records_with_voice_assignment=records_with_voice_assignment,
        speech_revisions_total=speech_revisions_total,
        speech_revisions_approved=speech_revisions_approved,
        renders_pending=render_state_counts["pending"],
        renders_running=render_state_counts["running"],
        renders_succeeded=render_state_counts["succeeded"],
        renders_failed=render_state_counts["failed"],
        renders_approved=render_state_counts["approved"],
        renders_cancelled=render_state_counts["cancelled"],
        open_conflicts=open_conflicts,
        resolved_conflicts=resolved_conflicts,
        conflicts_by_entity_kind=dict(sorted(conflicts_by_entity_kind.items())),
        dynamic_exclusions=dynamic_exclusions,
        unsupported_dynamic_variables=dict(sorted(unsupported_vars.items())),
        generated_at=utc_now_iso(),
    )


__all__ = [
    "ConflictRecord",
    "CoverageReport",
    "DisplayModelImportReport",
    "DisplayResolutionReport",
    "NPC_CONFLICT_FIELDS",
    "apply_source_priority",
    "detect_unsupported_dynamic_variables",
    "generate_coverage_report",
    "get_effective_utterance_text",
    "import_display_model_map",
    "list_conflicts",
    "npc_canonical_key",
    "reconcile_batch_apply",
    "reconcile_batch_preview",
    "resolve_conflict",
    "resolve_npc_race_sex_from_display_models",
]
