"""Base export adapter protocol, immutable staging/validation/install data models."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import ExportValidationError, GameFlavor, SecurityError
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.storage.artifact_store import ArtifactStore


def create_staging_modules(root: Path, build_id: str, names: Sequence[str]) -> list[Path]:
    """Reserve a new build directory without deleting or following existing content."""
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}", build_id):
        raise SecurityError("Invalid export build ID")
    build = Path(root).resolve() / build_id
    try:
        build.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ExportValidationError(
            "Staging build directory already exists", error_codes=("VAL_BUILD_EXISTS",)
        ) from exc
    modules = [build / name for name in names]
    for module in modules:
        for category in ("quests", "gossip"):
            (module / "generated" / "sounds" / category).mkdir(parents=True)
    return modules


@dataclass(frozen=True, slots=True)
class ExportRecord:
    """Single approved utterance + voice + delivery artifact bound to an addon output path."""

    utterance_id: str
    utterance_revision_id: str
    voice_profile_id: str
    artifact_id: str
    game_flavor: str
    locale: str
    content_type: str
    source_identifier: str
    speaker_key: str
    entity_type: str
    entity_id: int
    npc_name: str  # Empty if no imported source names the speaker
    quest_id: int | None
    source_text: str
    spoken_text: str
    sound_id: str
    lookup_category: str
    lookup_key: str
    staged_rel_path: str
    artifact_rel_path: str
    artifact_abs_path: Path
    artifact_sha256: str
    format: str
    duration_ms: int
    provider_id: str
    model_revision: str
    mastering_preset_id: str
    source_id: str
    quest_title: str | None = None

    @property
    def duration_seconds(self) -> float:
        return round(self.duration_ms / 1000.0, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "utterance_id": self.utterance_id,
            "utterance_revision_id": self.utterance_revision_id,
            "voice_profile_id": self.voice_profile_id,
            "artifact_id": self.artifact_id,
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "content_type": self.content_type,
            "source_identifier": self.source_identifier,
            "speaker_key": self.speaker_key,
            "entity_type": self.entity_type,
            "entity_id": self.entity_id,
            "npc_name": self.npc_name,
            "quest_id": self.quest_id,
            "sound_id": self.sound_id,
            "lookup_category": self.lookup_category,
            "lookup_key": self.lookup_key,
            "staged_rel_path": self.staged_rel_path,
            "artifact_rel_path": self.artifact_rel_path,
            "artifact_sha256": self.artifact_sha256,
            "format": self.format,
            "duration_ms": self.duration_ms,
            "duration_seconds": self.duration_seconds,
            "provider_id": self.provider_id,
            "model_revision": self.model_revision,
            "mastering_preset_id": self.mastering_preset_id,
            "source_id": self.source_id,
        }


@dataclass(frozen=True, slots=True)
class ExportAdapterSpec:
    """Adapter-owned metadata isolating client-specific TOC, table, and audio policies."""

    adapter_id: str
    display_name: str
    module_name: str
    toc_filename: str
    interface_version: str
    game_flavor: GameFlavor
    target_clients: tuple[str, ...]
    required_preset_id: str
    audio_format: str
    lookup_table_global: str
    sound_length_table_global: str
    required_files: tuple[str, ...]
    playback_notes: str = ""
    legacy_mode: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "display_name": self.display_name,
            "module_name": self.module_name,
            "toc_filename": self.toc_filename,
            "interface_version": self.interface_version,
            "game_flavor": self.game_flavor.value,
            "target_clients": list(self.target_clients),
            "required_preset_id": self.required_preset_id,
            "audio_format": self.audio_format,
            "lookup_table_global": self.lookup_table_global,
            "sound_length_table_global": self.sound_length_table_global,
            "required_files": list(self.required_files),
            "playback_notes": self.playback_notes,
            "legacy_mode": self.legacy_mode,
        }


@dataclass(frozen=True, slots=True)
class StagingResult:
    """Output summary produced by staging a validated or pending VoiceOver addon build.

    `staging_dir` is the module folder, or the folder around all modules of a divided build.
    """

    build_id: str
    adapter_id: str
    module_name: str
    staging_dir: Path
    game_flavor: str
    locale: str
    exported_count: int
    missing_count: int
    excluded_dynamic_count: int
    build_completeness: str
    module_names: tuple[str, ...]
    manifest_sha256: str
    records: tuple[ExportRecord, ...]
    missing_utterance_ids: tuple[str, ...] = ()
    unplayed_progress_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "adapter_id": self.adapter_id,
            "module_name": self.module_name,
            "staging_dir": str(self.staging_dir),
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "exported_count": self.exported_count,
            "missing_count": self.missing_count,
            "unplayed_progress_count": self.unplayed_progress_count,
            "excluded_dynamic_count": self.excluded_dynamic_count,
            "build_completeness": self.build_completeness,
            "module_names": list(self.module_names),
            "manifest_sha256": self.manifest_sha256,
            "missing_utterance_ids": list(self.missing_utterance_ids),
        }


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single machine-readable finding emitted by `StagingValidator`."""

    code: str
    severity: str
    message: str
    path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "path": self.path,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Aggregate report emitted by `StagingValidator.validate`."""

    staging_dir: str
    passed: bool
    issues: tuple[ValidationIssue, ...]
    checked_files: int
    checked_audio_files: int
    total_bytes: int
    validated_at: str

    @property
    def error_codes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for issue in self.issues:
            if issue.severity == "error" and issue.code not in seen:
                seen.append(issue.code)
        return tuple(seen)

    @property
    def warning_codes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for issue in self.issues:
            if issue.severity == "warning" and issue.code not in seen:
                seen.append(issue.code)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "staging_dir": self.staging_dir,
            "passed": self.passed,
            "error_codes": list(self.error_codes),
            "warning_codes": list(self.warning_codes),
            "issues": [issue.to_dict() for issue in self.issues],
            "checked_files": self.checked_files,
            "checked_audio_files": self.checked_audio_files,
            "total_bytes": self.total_bytes,
            "validated_at": self.validated_at,
        }


@dataclass(frozen=True, slots=True)
class InstallReceipt:
    """External installation receipt persisted outside `Interface/AddOns/`.

    A divided build has one receipt. `installed_path` then names its first module.
    """

    receipt_id: str
    build_id: str | None
    adapter_id: str
    module_name: str
    installed_path: str
    addons_dir: str
    backup_path: str | None
    receipt_path: str
    manifest_sha256: str
    file_count: int
    total_bytes: int
    use_symlink: bool
    installed_at: str
    installed_paths: tuple[str, ...] = ()
    backup_paths: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "build_id": self.build_id,
            "adapter_id": self.adapter_id,
            "module_name": self.module_name,
            "installed_path": self.installed_path,
            "addons_dir": self.addons_dir,
            "backup_path": self.backup_path,
            "receipt_path": self.receipt_path,
            "manifest_sha256": self.manifest_sha256,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "use_symlink": self.use_symlink,
            "installed_at": self.installed_at,
            "installed_paths": list(self.installed_paths),
            "backup_paths": list(self.backup_paths),
        }


@runtime_checkable
class ExportAdapter(Protocol):
    """Protocol implemented by every client-specific VoiceOver addon export adapter."""

    @property
    def spec(self) -> ExportAdapterSpec: ...

    def stage_build(
        self,
        db: ProjectDatabase,
        artifact_store: ArtifactStore,
        project_id: str,
        staging_root: Path,
        *,
        locale: str | None = None,
        allow_partial: bool = False,
        build_id: str | None = None,
        recipe_registry: RecipeRegistry | None = None,
        known_limitations: Sequence[str] = (),
        max_module_clips: int | None = None,
        max_module_audio_bytes: int | None = None,
    ) -> StagingResult: ...


__all__ = [
    "ExportAdapter",
    "ExportAdapterSpec",
    "ExportRecord",
    "InstallReceipt",
    "StagingResult",
    "ValidationIssue",
    "ValidationReport",
]
