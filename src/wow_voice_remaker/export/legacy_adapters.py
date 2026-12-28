"""Isolated legacy WoW 1.12.1 and 2.4.3 VoiceOver export adapters.

These adapters are intentionally separated from modern Classic Era / TBC Anniversary
adapters because legacy clients differ in Interface numbers, TOC path separators,
strict CBR MP3 framing (no ID3v2 / no bit reservoir), and lack of StopSound handles.
"""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path

from wow_voice_remaker import __version__
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import ExportValidationError, GameFlavor, sha256_file
from wow_voice_remaker.export.base import ExportAdapterSpec, StagingResult, create_staging_module
from wow_voice_remaker.export.lua_writer import (
    render_lookup_table_lua,
    render_sound_length_table_lua,
)
from wow_voice_remaker.export.manifest import build_export_manifest
from wow_voice_remaker.export.player import MODULE_FILE, PLAYER_METADATA, render_player_module
from wow_voice_remaker.export.voiceover_classic import query_approved_export_records
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.storage.artifact_store import ArtifactStore


def _render_legacy_toc(spec: ExportAdapterSpec, locale: str) -> str:
    """Render legacy-client TOC with explicit CBR & playback-control metadata."""
    lines = [
        f"## Interface: {spec.interface_version}",
        f"## Title: {spec.display_name} ({locale})",
        "## Notes: AI-generated legacy VoiceOver data module (strict CBR MP3, no ID3v2).",
        "## Author: WOW Voice Remaker",
        f"## Version: {__version__}",
        *PLAYER_METADATA,
        f"## X-WVR-Adapter: {spec.adapter_id}",
        f"## X-WVR-Flavor: {spec.game_flavor.value}",
        f"## X-WVR-Locale: {locale}",
        f"## X-WVR-Audio-Preset: {spec.required_preset_id}",
        "## X-WVR-Legacy-Mode: true",
        "## X-WVR-AI-Generated: true",
        "",
        "generated\\lookup-data.lua",
        "generated\\sound-length-data.lua",
        MODULE_FILE,
        "",
    ]
    return "\n".join(lines)


class _LegacyVoiceOverAdapterBase:
    """Isolated staging implementation for legacy 1.12.1 and 2.4.3 client targets."""

    _spec: ExportAdapterSpec

    @property
    def spec(self) -> ExportAdapterSpec:
        return self._spec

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
    ) -> StagingResult:
        project_row = db.get_project(project_id)
        if project_row is None:
            raise KeyError(f"Project not found: {project_id!r}")

        target_locale = (locale or str(project_row["locale"])).strip()
        resolved_build_id = (
            build_id.strip() if build_id else f"exp-{uuid.uuid4().hex[:12]}"
        )

        records, missing_ids, excluded_dynamic_count, total_utterances = (
            query_approved_export_records(
                db=db,
                artifact_store=artifact_store,
                project_id=project_id,
                spec=self._spec,
                locale=target_locale,
            )
        )

        if missing_ids and not allow_partial:
            raise ExportValidationError(
                f"Legacy export {resolved_build_id!r} ({self._spec.adapter_id}) blocked: "
                f"{len(missing_ids)} utterance(s) lack approved revisions, approved voices, "
                "approved delivery audio, or legacy event data "
                "(quest ID and title, or gossip speaker name)",
                error_codes=("VAL_INCOMPLETE_BUILD",),
            )
        if not records:
            raise ExportValidationError(
                f"Legacy export {resolved_build_id!r} found zero approved exportable utterances "
                f"for {self._spec.game_flavor.value}/{target_locale}",
                error_codes=("VAL_INCOMPLETE_BUILD",),
            )

        lookup_lua = render_lookup_table_lua(
            records,
            table_name=self._spec.lookup_table_global,
            module_name=self._spec.module_name,
            game_flavor=self._spec.game_flavor.value,
            locale=target_locale,
            adapter_id=self._spec.adapter_id,
        )

        module_dir = create_staging_module(
            staging_root, resolved_build_id, self._spec.module_name
        )

        for rec in records:
            dest_audio = module_dir / rec.staged_rel_path
            dest_audio.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rec.artifact_abs_path, dest_audio)

        (module_dir / self._spec.toc_filename).write_text(
            _render_legacy_toc(self._spec, target_locale),
            encoding="utf-8",
        )

        (module_dir / MODULE_FILE).write_text(
            render_player_module(self._spec), encoding="utf-8", newline="\n"
        )
        (module_dir / "generated" / "lookup-data.lua").write_text(lookup_lua, encoding="utf-8")

        length_lua = render_sound_length_table_lua(
            records,
            table_name=self._spec.sound_length_table_global,
            module_name=self._spec.module_name,
            game_flavor=self._spec.game_flavor.value,
            locale=target_locale,
            adapter_id=self._spec.adapter_id,
        )
        (module_dir / "generated" / "sound-length-data.lua").write_text(
            length_lua, encoding="utf-8"
        )

        limitations = list(known_limitations)
        if any(rec.mastering_preset_id != self._spec.required_preset_id for rec in records):
            limitations.append(
                "Warning: one or more clips were not mastered with the recommended legacy "
                f"strict-CBR preset ({self._spec.required_preset_id})."
            )

        manifest_payload = build_export_manifest(
            db=db,
            project_id=project_id,
            build_id=resolved_build_id,
            spec=self._spec,
            locale=target_locale,
            records=records,
            total_utterances=total_utterances,
            missing_utterance_ids=missing_ids,
            excluded_dynamic_count=excluded_dynamic_count,
            staging_dir=module_dir,
            recipe_registry=recipe_registry,
            known_limitations=limitations,
        )
        manifest_path = module_dir / "generated" / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest_sha = sha256_file(manifest_path)

        return StagingResult(
            build_id=resolved_build_id,
            adapter_id=self._spec.adapter_id,
            module_name=self._spec.module_name,
            staging_dir=module_dir,
            game_flavor=self._spec.game_flavor.value,
            locale=target_locale,
            exported_count=len(records),
            missing_count=len(missing_ids),
            excluded_dynamic_count=excluded_dynamic_count,
            build_completeness="partial" if missing_ids else "complete",
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            records=tuple(records),
            missing_utterance_ids=tuple(missing_ids),
        )


class Legacy1121Adapter(_LegacyVoiceOverAdapterBase):
    """Isolated export adapter for legacy WoW 1.12.1 clients (Interface 11200)."""

    _spec = ExportAdapterSpec(
        adapter_id="legacy_1_12_1",
        display_name="AI VoiceOver Data - Legacy 1.12.1",
        module_name="AI_VoiceOverData_Legacy112",
        toc_filename="AI_VoiceOverData_Legacy112.toc",
        interface_version="11200",
        game_flavor=GameFlavor.LEGACY_1_12_1,
        target_clients=("Legacy WoW 1.12.1 (Interface 11200)",),
        required_preset_id="legacy_112_mp3_cbr",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Legacy112_Lookup",
        sound_length_table_global="AI_VoiceOverData_Legacy112_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Legacy112.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes=(
            "Legacy 1.12.1 requires strict CBR MP3 without ID3v2 tags and does not support "
            "modern StopSound handles; do not mix with Classic Era 1.15.x packs."
        ),
        legacy_mode=True,
    )


class Legacy243Adapter(_LegacyVoiceOverAdapterBase):
    """Isolated export adapter for legacy WoW 2.4.3 TBC clients (Interface 20400)."""

    _spec = ExportAdapterSpec(
        adapter_id="legacy_2_4_3",
        display_name="AI VoiceOver Data - Legacy 2.4.3",
        module_name="AI_VoiceOverData_Legacy243",
        toc_filename="AI_VoiceOverData_Legacy243.toc",
        interface_version="20400",
        game_flavor=GameFlavor.LEGACY_2_4_3,
        target_clients=("Legacy WoW 2.4.3 (Interface 20400)",),
        required_preset_id="legacy_243_mp3_cbr",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Legacy243_Lookup",
        sound_length_table_global="AI_VoiceOverData_Legacy243_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Legacy243.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes=(
            "Legacy 2.4.3 requires strict CBR MP3 without ID3v2 tags and legacy sound channel "
            "handling; isolated from modern TBC Anniversary 2.5.x packs."
        ),
        legacy_mode=True,
    )


__all__ = ["Legacy1121Adapter", "Legacy243Adapter"]
