"""Base corpus importer data models, protocol, and two-phase inspect/apply engine."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ContentType,
    GameFlavor,
    ProvenanceError,
    RemakerError,
    SpeakerKey,
    UtteranceKey,
    canonical_json,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.storage.artifact_store import ArtifactStore


class CorpusImportError(RemakerError):
    """Raised when a corpus snapshot cannot be parsed or applied cleanly."""


@dataclass(frozen=True, slots=True)
class ImportSourceMeta:
    """Explicit snapshot provenance required for every corpus import."""

    adapter_id: str
    source_name: str
    upstream_revision: str
    game_flavor: GameFlavor
    locale: str
    license_notes: str
    source_url: str | None = None
    copyright_notes: str | None = None
    user_notes: str | None = None
    server_provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.game_flavor, GameFlavor):
            object.__setattr__(self, "game_flavor", GameFlavor(self.game_flavor))
        adapter_id = self.adapter_id.strip()
        source_name = self.source_name.strip()
        upstream_revision = self.upstream_revision.strip()
        locale = self.locale.strip()
        license_notes = self.license_notes.strip()

        if not adapter_id:
            raise ProvenanceError("ImportSourceMeta.adapter_id must be non-empty")
        if not source_name:
            raise ProvenanceError("ImportSourceMeta.source_name must be non-empty")
        if not upstream_revision:
            raise ProvenanceError("ImportSourceMeta.upstream_revision must be non-empty")
        if not locale:
            raise ProvenanceError("ImportSourceMeta.locale must be non-empty")
        if not license_notes:
            raise ProvenanceError(
                "ImportSourceMeta.license_notes must be non-empty per content provenance policy"
            )

        object.__setattr__(self, "adapter_id", adapter_id)
        object.__setattr__(self, "source_name", source_name)
        object.__setattr__(self, "upstream_revision", upstream_revision)
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "license_notes", license_notes)


@dataclass(frozen=True, slots=True)
class ParsedNPC:
    """Normalized factual NPC/speaker entity extracted from a corpus source."""

    game_flavor: GameFlavor
    entity_type: str
    entity_id: int
    locale: str
    name: str
    subname: str | None = None
    display_ids: tuple[int, ...] = ()
    race: str | None = None
    sex: str | None = None
    faction: str | None = None
    rank: str | None = None
    zones: tuple[str, ...] = ()
    factual_meta: dict[str, Any] = field(default_factory=dict)
    is_supplement_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.game_flavor, GameFlavor):
            object.__setattr__(self, "game_flavor", GameFlavor(self.game_flavor))
        entity_type = self.entity_type.strip().lower()
        locale = self.locale.strip()
        name = self.name.strip()
        if not entity_type:
            raise ValueError("ParsedNPC.entity_type must be non-empty")
        if self.entity_id < 0:
            raise ValueError(f"ParsedNPC.entity_id must be >= 0, got {self.entity_id}")
        if not locale:
            raise ValueError("ParsedNPC.locale must be non-empty")
        if not name and not self.is_supplement_only:
            raise ValueError("ParsedNPC.name must be non-empty unless is_supplement_only=True")

        object.__setattr__(self, "entity_type", entity_type)
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "subname", _clean_opt_str(self.subname))
        object.__setattr__(self, "race", _clean_opt_lower(self.race))
        object.__setattr__(self, "sex", _clean_opt_lower(self.sex))
        object.__setattr__(self, "faction", _clean_opt_str(self.faction))
        object.__setattr__(self, "rank", _clean_opt_str(self.rank))
        unique_displays = tuple(sorted({int(d) for d in self.display_ids if int(d) > 0}))
        object.__setattr__(self, "display_ids", unique_displays)
        unique_zones = tuple(sorted({z.strip() for z in self.zones if z and z.strip()}))
        object.__setattr__(self, "zones", unique_zones)

    @property
    def speaker_key(self) -> SpeakerKey:
        return SpeakerKey(
            game_flavor=self.game_flavor,
            entity_type=self.entity_type,
            entity_id=self.entity_id,
        )


@dataclass(frozen=True, slots=True)
class ParsedUtterance:
    """Normalized immutable source dialogue record extracted from a corpus source."""

    game_flavor: GameFlavor
    locale: str
    content_type: ContentType
    source_identifier: str
    speaker_key: SpeakerKey
    source_text: str
    raw_payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.game_flavor, GameFlavor):
            object.__setattr__(self, "game_flavor", GameFlavor(self.game_flavor))
        if not isinstance(self.content_type, ContentType):
            object.__setattr__(self, "content_type", ContentType(self.content_type))
        locale = self.locale.strip()
        src_id = self.source_identifier.strip()
        if not locale:
            raise ValueError("ParsedUtterance.locale must be non-empty")
        if not src_id:
            raise ValueError("ParsedUtterance.source_identifier must be non-empty")
        if not self.source_text or not self.source_text.strip():
            raise ValueError("ParsedUtterance.source_text must be non-empty")
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "source_identifier", src_id)

    @property
    def utterance_key(self) -> UtteranceKey:
        return UtteranceKey(
            game_flavor=self.game_flavor,
            locale=self.locale,
            content_type=self.content_type,
            source_identifier=self.source_identifier,
            speaker_key=self.speaker_key,
        )

    @property
    def source_text_sha256(self) -> str:
        return sha256_text(self.source_text)


@dataclass(frozen=True, slots=True)
class ParsedBatch:
    """Output of an importer's read-only parse phase."""

    adapter_id: str
    source_path: Path
    file_sha256: str
    npcs: tuple[ParsedNPC, ...]
    utterances: tuple[ParsedUtterance, ...]
    warnings: tuple[str, ...] = ()
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ConflictPreview:
    """Dry-run representation of a detected cross-source conflict."""

    entity_kind: str
    canonical_key: str
    field_name: str
    existing_source_id: str
    existing_value: str | None
    incoming_value: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_kind": self.entity_kind,
            "canonical_key": self.canonical_key,
            "field_name": self.field_name,
            "existing_source_id": self.existing_source_id,
            "existing_value": self.existing_value,
            "incoming_value": self.incoming_value,
        }


@dataclass(frozen=True, slots=True)
class InspectReport:
    """Read-only inspect summary produced with zero database writes."""

    adapter_id: str
    source_path: str
    file_sha256: str
    game_flavor: str
    locale: str
    npc_total: int
    npc_new: int
    npc_existing: int
    npc_enriched: int
    utterance_total: int
    utterance_new: int
    utterance_duplicates_in_source: int
    utterance_duplicates_in_db: int
    counts_by_content_type: dict[str, int]
    conflicts: tuple[ConflictPreview, ...]
    warnings: tuple[str, ...] = ()
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "source_path": self.source_path,
            "file_sha256": self.file_sha256,
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "npc_total": self.npc_total,
            "npc_new": self.npc_new,
            "npc_existing": self.npc_existing,
            "npc_enriched": self.npc_enriched,
            "utterance_total": self.utterance_total,
            "utterance_new": self.utterance_new,
            "utterance_duplicates_in_source": self.utterance_duplicates_in_source,
            "utterance_duplicates_in_db": self.utterance_duplicates_in_db,
            "counts_by_content_type": dict(self.counts_by_content_type),
            "conflict_count": len(self.conflicts),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "warnings": list(self.warnings),
            "extra_metadata": dict(self.extra_metadata),
        }


@dataclass(frozen=True, slots=True)
class ApplyReport:
    """Transactional apply summary recording persisted provenance and conflicts."""

    source_id: str
    adapter_id: str
    source_path: str
    file_sha256: str
    raw_snapshot_rel_path: str | None
    game_flavor: str
    locale: str
    npcs_inserted: int
    npcs_enriched: int
    utterances_inserted: int
    utterances_deduplicated: int
    conflicts_recorded: int
    conflict_ids: tuple[str, ...]
    counts_by_content_type: dict[str, int]
    warnings: tuple[str, ...]
    imported_at: str
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "adapter_id": self.adapter_id,
            "source_path": self.source_path,
            "file_sha256": self.file_sha256,
            "raw_snapshot_rel_path": self.raw_snapshot_rel_path,
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "npcs_inserted": self.npcs_inserted,
            "npcs_enriched": self.npcs_enriched,
            "utterances_inserted": self.utterances_inserted,
            "utterances_deduplicated": self.utterances_deduplicated,
            "conflicts_recorded": self.conflicts_recorded,
            "conflict_ids": list(self.conflict_ids),
            "counts_by_content_type": dict(self.counts_by_content_type),
            "warnings": list(self.warnings),
            "imported_at": self.imported_at,
            "extra_metadata": dict(self.extra_metadata),
        }


class CorpusImporter(Protocol):
    """Protocol implemented by every corpus snapshot adapter."""

    adapter_id: str

    def parse(self, source_path: Path, meta: ImportSourceMeta) -> ParsedBatch:
        """Parse a local snapshot file into canonical NPCs and utterances without DB writes."""
        ...


class CorpusImportEngine:
    """Orchestrates two-phase (`inspect` and transactional `apply`) corpus imports."""

    def __init__(
        self,
        db: ProjectDatabase,
        project_id: str,
        *,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.db = db
        self.project_id = project_id
        self.artifact_store = artifact_store

    def _resolve_importer(self, importer: CorpusImporter | str) -> CorpusImporter:
        if isinstance(importer, str):
            from wow_voice_remaker.corpus import get_importer

            return get_importer(importer)
        return importer

    def _verify_project_exists(self) -> None:
        row = self.db.fetchone("SELECT id FROM project WHERE id = ?", (self.project_id,))
        if row is None:
            raise CorpusImportError(f"Project not found in database: {self.project_id!r}")

    def inspect(
        self,
        importer: CorpusImporter | str,
        source_path: Path | str,
        meta: ImportSourceMeta,
    ) -> InspectReport:
        """Analyze a snapshot against the database with strictly zero writes."""
        self._verify_project_exists()
        adapter = self._resolve_importer(importer)
        if meta.adapter_id != adapter.adapter_id:
            raise CorpusImportError(
                f"ImportSourceMeta.adapter_id ({meta.adapter_id!r}) does not match "
                f"importer.adapter_id ({adapter.adapter_id!r})"
            )
        path = Path(source_path)
        batch = adapter.parse(path, meta)
        if sha256_file(path) != batch.file_sha256:
            raise CorpusImportError("Source changed during inspection. Inspect it again.")

        from wow_voice_remaker.corpus.reconciliation import reconcile_batch_preview

        return reconcile_batch_preview(self.db, self.project_id, batch, meta)

    def apply(
        self,
        importer: CorpusImporter | str,
        source_path: Path | str,
        meta: ImportSourceMeta,
        *,
        copy_raw_snapshot: bool = True,
        source_id: str | None = None,
    ) -> ApplyReport:
        """Import a snapshot transactionally with full provenance and conflict preservation."""
        self._verify_project_exists()
        adapter = self._resolve_importer(importer)
        if meta.adapter_id != adapter.adapter_id:
            raise CorpusImportError(
                f"ImportSourceMeta.adapter_id ({meta.adapter_id!r}) does not match "
                f"importer.adapter_id ({adapter.adapter_id!r})"
            )
        if source_id is not None and (not isinstance(source_id, str) or not source_id.strip()):
            raise CorpusImportError("source_id must be a non-empty string")
        resolved_source_id = source_id.strip() if source_id else f"src-{uuid.uuid4().hex[:12]}"
        path = Path(source_path)
        batch = adapter.parse(path, meta)

        raw_snapshot_rel_path: str | None = None
        if not (copy_raw_snapshot and self.artifact_store is not None):
            if sha256_file(path) != batch.file_sha256:
                raise CorpusImportError("Source changed during import. Inspect it again.")
        imported_at = utc_now_iso()

        merged_extra = dict(batch.extra_metadata)
        if meta.server_provenance:
            merged_extra["server_provenance"] = dict(meta.server_provenance)
        if meta.user_notes:
            merged_extra["user_notes"] = meta.user_notes

        copyright_notes = meta.copyright_notes
        if not copyright_notes and isinstance(batch.extra_metadata.get("copyright_notes"), str):
            copyright_notes = str(batch.extra_metadata["copyright_notes"])

        from wow_voice_remaker.corpus.reconciliation import reconcile_batch_apply

        with self.db.transaction():
            if self.db.fetchone("SELECT 1 FROM corpus_source WHERE id = ?", (resolved_source_id,)):
                raise CorpusImportError("A corpus source with this ID already exists")
            self.db.execute(
                """
                INSERT INTO corpus_source (
                    id, project_id, adapter_id, source_name, source_url,
                    upstream_revision, game_flavor, locale, import_sha256,
                    license_notes, copyright_notes, raw_snapshot_path,
                    stats_json, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_source_id,
                    self.project_id,
                    adapter.adapter_id,
                    meta.source_name,
                    meta.source_url,
                    meta.upstream_revision,
                    meta.game_flavor.value,
                    meta.locale,
                    batch.file_sha256,
                    meta.license_notes,
                    copyright_notes,
                    raw_snapshot_rel_path,
                    "{}",
                    imported_at,
                ),
            )

            applied = reconcile_batch_apply(
                self.db,
                self.project_id,
                resolved_source_id,
                batch,
            )

            stats_payload = {
                "source_path": str(path),
                "npcs_inserted": applied["npcs_inserted"],
                "npcs_enriched": applied["npcs_enriched"],
                "utterances_inserted": applied["utterances_inserted"],
                "utterances_deduplicated": applied["utterances_deduplicated"],
                "conflicts_recorded": applied["conflicts_recorded"],
                "counts_by_content_type": applied["counts_by_content_type"],
                "warnings": list(applied["warnings"]),
                "extra_metadata": merged_extra,
            }
            stats_json = canonical_json(stats_payload)
            if copy_raw_snapshot and self.artifact_store is not None:
                stored = self.artifact_store.store_file(
                    "raw", path, expected_sha256=batch.file_sha256
                )
                raw_snapshot_rel_path = stored.rel_path
            self.db.execute(
                "UPDATE corpus_source SET stats_json = ?, raw_snapshot_path = ? WHERE id = ?",
                (stats_json, raw_snapshot_rel_path, resolved_source_id),
            )

        return ApplyReport(
            source_id=resolved_source_id,
            adapter_id=adapter.adapter_id,
            source_path=str(path),
            file_sha256=batch.file_sha256,
            raw_snapshot_rel_path=raw_snapshot_rel_path,
            game_flavor=meta.game_flavor.value,
            locale=meta.locale,
            npcs_inserted=applied["npcs_inserted"],
            npcs_enriched=applied["npcs_enriched"],
            utterances_inserted=applied["utterances_inserted"],
            utterances_deduplicated=applied["utterances_deduplicated"],
            conflicts_recorded=applied["conflicts_recorded"],
            conflict_ids=tuple(applied["conflict_ids"]),
            counts_by_content_type=dict(applied["counts_by_content_type"]),
            warnings=tuple(applied["warnings"]),
            imported_at=imported_at,
            extra_metadata=merged_extra,
        )


def _clean_opt_str(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _clean_opt_lower(value: str | None) -> str | None:
    cleaned = _clean_opt_str(value)
    return cleaned.lower() if cleaned is not None else None


def normalize_content_type(raw: str) -> ContentType:
    """Map source-specific role strings into canonical ContentType enum values."""
    key = raw.strip().lower()
    mapping: dict[str, ContentType] = {
        "accept": ContentType.ACCEPT,
        "quest_accept": ContentType.ACCEPT,
        "offer": ContentType.ACCEPT,
        "detail": ContentType.ACCEPT,
        "details": ContentType.ACCEPT,
        "progress": ContentType.PROGRESS,
        "quest_progress": ContentType.PROGRESS,
        "request": ContentType.PROGRESS,
        "complete": ContentType.COMPLETE,
        "quest_complete": ContentType.COMPLETE,
        "reward": ContentType.COMPLETE,
        "gossip": ContentType.GOSSIP,
        "greeting": ContentType.GOSSIP,
        "scripted": ContentType.SCRIPTED,
        "say": ContentType.SCRIPTED,
        "yell": ContentType.SCRIPTED,
        "whisper": ContentType.SCRIPTED,
        "item": ContentType.ITEM,
        "object": ContentType.OBJECT,
        "gameobject": ContentType.OBJECT,
        "narrator": ContentType.NARRATOR,
    }
    if key in mapping:
        return mapping[key]
    return ContentType(key)


def normalize_entity_type(raw: str | None, *, default: str = "creature") -> str:
    """Map source-specific speaker entity types to canonical names."""
    if raw is None or not str(raw).strip():
        return default
    key = str(raw).strip().lower()
    mapping = {
        "creature": "creature",
        "npc": "creature",
        "unit": "creature",
        "gameobject": "gameobject",
        "object": "gameobject",
        "item": "item",
        "narrator": "narrator",
    }
    return mapping.get(key, key)


def parse_optional_int(raw: Any) -> int | None:
    """Parse a nonnegative source ID that can be stored in an SQLite INTEGER."""
    if type(raw) is int:
        value = raw
    elif isinstance(raw, str) and raw.strip().isdecimal():
        try:
            value = int(raw)
        except ValueError:
            return None
    elif isinstance(raw, float) and raw.is_integer():
        value = int(raw)
    else:
        return None
    return value if 0 <= value < 2**63 else None


__all__ = [
    "ApplyReport",
    "ConflictPreview",
    "CorpusImportError",
    "CorpusImportEngine",
    "CorpusImporter",
    "ImportSourceMeta",
    "InspectReport",
    "ParsedBatch",
    "ParsedNPC",
    "ParsedUtterance",
    "normalize_content_type",
    "normalize_entity_type",
    "parse_optional_int",
]
