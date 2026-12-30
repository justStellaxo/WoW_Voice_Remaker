"""Modern Classic Era, TBC Anniversary and Forever VoiceOver data-module export adapters."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wow_voice_remaker import __version__
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    ContentType,
    ExportValidationError,
    GameFlavor,
    JobState,
    SecurityError,
    SpeakerKey,
    sha256_text,
)
from wow_voice_remaker.export.base import (
    ExportAdapterSpec,
    ExportRecord,
    StagingResult,
    create_staging_modules,
)
from wow_voice_remaker.export.lua_writer import (
    render_lookup_table_lua,
    render_sound_length_table_lua,
)
from wow_voice_remaker.export.manifest import build_export_manifest
from wow_voice_remaker.export.player import (
    MODULE_FILE,
    PLAYER_METADATA,
    PLAYER_VERSION,
    render_player_module,
    select_reachable,
)
from wow_voice_remaker.export.split import (
    MANIFEST_PATH,
    ModulePart,
    part_spec,
    plan_modules,
    staged_digest,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.assignment import (
    AssignmentResolutionError,
    AssignmentResolver,
    VoiceKey,
    voice_key,
)
from wow_voice_remaker.voices.registry import VoiceRegistry, voice_is_eligible

_QUEST_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        ContentType.ACCEPT.value,
        ContentType.PROGRESS.value,
        ContentType.COMPLETE.value,
    }
)
_EXCLUDED_DYNAMIC_STATUS = "excluded_dynamic"
_SAFE_SEGMENT_RE = re.compile(r"[^a-z0-9_]+")


def _sanitize_token(raw: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned or "x"


def _quest_fields(
    source_identifier: str, raw_payload_json: str | None,
) -> tuple[int | None, str | None]:
    """Accept the CSV, CMaNGOS and Lua source layouts, including custom source IDs."""
    try:
        payload = json.loads(raw_payload_json or "{}")
    except json.JSONDecodeError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    prefix, _, tail = source_identifier.partition(":")
    candidates = [tail] if prefix.strip().lower() == "quest" else []
    title = None
    for row in (payload, payload.get("quest"), payload.get("entry")):
        if not isinstance(row, dict):
            continue
        candidates.extend(row.get(k) for k in ("quest", "quest_id", "questId", "questid"))
        if row is payload.get("quest"):
            candidates.append(row.get("id"))
        for key in ("quest_title", "questTitle", "questtitle", "title"):
            value = row.get(key)
            if isinstance(value, str) and value.strip() and title is None:
                title = value.strip()
    for candidate in candidates:
        value = str(candidate).strip()
        if re.fullmatch(r"[0-9]{1,10}", value) and 0 < int(value) <= 2_147_483_647:
            return int(value), title
    return None, title


def compute_modern_voiceover_keys(
    *,
    content_type: str,
    source_identifier: str,
    speaker_key: str,
    entity_type: str,
    entity_id: int,
    quest_id: int | None,
    source_text: str,
    audio_format: str,
) -> tuple[str, str, str, str]:
    """Return deterministic `(lookup_category, lookup_key, sound_id, staged_rel_path)`."""
    safe_etype = _sanitize_token(entity_type)
    safe_ctype = _sanitize_token(content_type)
    ext = _sanitize_token(audio_format)

    if content_type in _QUEST_CONTENT_TYPES:
        category = "quests"
        if quest_id is not None:
            lookup_key = f"{quest_id}:{safe_ctype}:{safe_etype}:{entity_id}"
            sound_id = f"q{quest_id}_{safe_ctype}_{safe_etype}_{entity_id}"
        else:
            digest = sha256_text(f"{source_identifier}|{speaker_key}|{safe_ctype}")[:12]
            lookup_key = f"{safe_ctype}:{safe_etype}:{entity_id}:{digest}"
            sound_id = f"q_{safe_ctype}_{safe_etype}_{entity_id}_{digest}"
        staged_rel_path = f"generated/sounds/quests/{sound_id}.{ext}"
        return category, lookup_key, sound_id, staged_rel_path

    category = "gossip"
    digest = sha256_text(f"{source_identifier}|{speaker_key}|{source_text}")[:12]
    lookup_key = f"{safe_ctype}:{safe_etype}:{entity_id}:{digest}"
    sound_id = f"g_{safe_ctype}_{safe_etype}_{entity_id}_{digest}"
    staged_rel_path = f"generated/sounds/gossip/{sound_id}.{ext}"
    return category, lookup_key, sound_id, staged_rel_path


def query_approved_export_records(
    *,
    db: ProjectDatabase,
    artifact_store: ArtifactStore,
    project_id: str,
    spec: ExportAdapterSpec,
    locale: str,
) -> tuple[list[ExportRecord], list[str], int, int, int]:
    """Pure-build DB query selecting ONLY approved revisions, approved voices, and approved audio.

    NEVER invokes TTS or audio mastering. Recordings that the player could not tell apart
    from an earlier one count as missing. Quest progress lines without a recording are
    counted separately, because the player never plays them. Returns:
      `(records, missing_utterance_ids, unplayed_progress_count, excluded_dynamic_count,
      total_utterances)`.
    """
    utterances = db.fetchall(
        """
        SELECT
            u.id,
            u.game_flavor,
            u.locale,
            u.content_type,
            u.source_identifier,
            u.npc_id,
            u.speaker_key,
            u.effective_source_text AS source_text,
            u.raw_payload_json,
            u.effective_source_id AS source_id,
            n.name AS npc_name
        FROM effective_utterance u
        LEFT JOIN npc n ON n.id = u.npc_id
        WHERE u.project_id = ?
          AND u.game_flavor = ?
          AND u.locale = ?
        ORDER BY u.content_type ASC, u.source_identifier ASC, u.speaker_key ASC, u.id ASC
        """,
        (project_id, spec.game_flavor.value, locale),
    )

    resolver = AssignmentResolver(db).for_batch(project_id)
    registry = VoiceRegistry(db)
    resolved_profiles: dict[VoiceKey, dict[str, Any] | None] = {}

    records: list[ExportRecord] = []
    missing_utterance_ids: list[str] = []
    excluded_dynamic_count = 0
    seen_lookup_keys: set[tuple[str, str]] = set()
    seen_sound_ids: set[str] = set()

    for utt in utterances:
        utt_id = str(utt["id"])

        latest_any_rev = db.fetchone(
            """
            SELECT id, dynamic_var_status, approval_status
            FROM current_utterance_revision
            WHERE utterance_id = ?
            ORDER BY revision_number DESC
            LIMIT 1
            """,
            (utt_id,),
        )
        if (
            latest_any_rev is not None
            and str(latest_any_rev["dynamic_var_status"]) == _EXCLUDED_DYNAMIC_STATUS
        ):
            excluded_dynamic_count += 1
            continue

        approved_rev = db.fetchone(
            """
            SELECT id, spoken_text, dynamic_var_status
            FROM current_utterance_revision
            WHERE utterance_id = ?
              AND approval_status = ?
            ORDER BY revision_number DESC
            LIMIT 1
            """,
            (utt_id, ApprovalStatus.APPROVED.value),
        )
        if approved_rev is None or not approved_rev["spoken_text"].strip():
            missing_utterance_ids.append(utt_id)
            continue

        if str(approved_rev["dynamic_var_status"]) == _EXCLUDED_DYNAMIC_STATUS:
            excluded_dynamic_count += 1
            continue

        rev_id = str(approved_rev["id"])
        spoken_text = str(approved_rev["spoken_text"])

        npc_id = utt["npc_id"]
        speaker_key = str(utt["speaker_key"])
        identity = voice_key(npc_id, speaker_key, utt["source_text"])
        if identity not in resolved_profiles:
            try:
                resolution = resolver.resolve_line(project_id, identity)
            except AssignmentResolutionError:
                resolved_profiles[identity] = None
            else:
                resolved_profiles[identity] = registry.get_profile(resolution.voice_profile_id)
        profile = resolved_profiles[identity]
        if profile is None or profile["project_id"] != project_id or not voice_is_eligible(profile):
            missing_utterance_ids.append(utt_id)
            continue

        delivery_row = db.fetchone(
            """
            SELECT
                rj.id AS job_id,
                rj.provider_id AS provider_id,
                rj.model_revision AS model_revision,
                rj.mastering_preset_id AS mastering_preset_id,
                a.id AS artifact_id,
                a.rel_path AS rel_path,
                a.sha256 AS sha256,
                a.format AS format,
                a.duration_ms AS duration_ms
            FROM render_job rj
            JOIN artifact a ON a.id = rj.delivery_artifact_id AND a.project_id = rj.project_id
            WHERE rj.project_id = ?
              AND rj.utterance_revision_id = ?
              AND rj.voice_profile_id = ?
              AND rj.state IN (?, ?)
              AND a.kind = 'delivery'
              AND a.approval_status = ?
              AND a.format = ?
              AND rj.mastering_preset_id = ?
            ORDER BY
                CASE WHEN rj.state = ? THEN 0 ELSE 1 END,
                rj.updated_at DESC,
                rj.id DESC
            LIMIT 1
            """,
            (
                project_id,
                rev_id,
                str(profile["id"]),
                JobState.APPROVED.value,
                JobState.SUCCEEDED.value,
                ApprovalStatus.APPROVED.value,
                spec.audio_format,
                spec.required_preset_id,
                JobState.APPROVED.value,
            ),
        )
        if delivery_row is None:
            missing_utterance_ids.append(utt_id)
            continue

        rel_path = str(delivery_row["rel_path"])
        expected_sha = str(delivery_row["sha256"])
        try:
            if not artifact_store.verify(rel_path, expected_sha):
                missing_utterance_ids.append(utt_id)
                continue
            abs_path = artifact_store.resolve_path(rel_path)
        except SecurityError:
            missing_utterance_ids.append(utt_id)
            continue

        duration_ms = int(delivery_row["duration_ms"] or 0)
        speaker_str = str(utt["speaker_key"])
        speaker = SpeakerKey.from_string(speaker_str)
        content_type = str(utt["content_type"])
        source_identifier = str(utt["source_identifier"])
        source_text = str(utt["source_text"])
        quest_id, quest_title = _quest_fields(source_identifier, utt["raw_payload_json"])
        # Only the following VoiceOver events can address a recording.
        if content_type in _QUEST_CONTENT_TYPES:
            supported = (
                speaker.entity_type in {"creature", "gameobject", "item"}
                and quest_id is not None
                and (not spec.legacy_mode or bool(quest_title))
            )
        else:
            supported = (
                content_type == ContentType.GOSSIP.value
                and speaker.entity_type in {"creature", "gameobject"}
                and (not spec.legacy_mode or bool(utt["npc_name"]))
            )
        if not supported:
            missing_utterance_ids.append(utt_id)
            continue

        category, lookup_key, sound_id, staged_rel_path = compute_modern_voiceover_keys(
            content_type=content_type,
            source_identifier=source_identifier,
            speaker_key=speaker_str,
            entity_type=speaker.entity_type,
            entity_id=speaker.entity_id,
            quest_id=quest_id,
            source_text=source_text,
            audio_format=str(delivery_row["format"]),
        )

        cat_key = (category, lookup_key)
        if cat_key in seen_lookup_keys or sound_id in seen_sound_ids:
            raise ExportValidationError(
                "Duplicate lookup key or sound_id collision detected during build: "
                f"{category}:{lookup_key} ({sound_id})",
                error_codes=("VAL_DUPLICATE_LOOKUP_KEY",),
            )
        seen_lookup_keys.add(cat_key)
        seen_sound_ids.add(sound_id)

        records.append(
            ExportRecord(
                utterance_id=utt_id,
                utterance_revision_id=rev_id,
                voice_profile_id=str(profile["id"]),
                artifact_id=str(delivery_row["artifact_id"]),
                game_flavor=str(utt["game_flavor"]),
                locale=str(utt["locale"]),
                content_type=content_type,
                source_identifier=source_identifier,
                speaker_key=speaker_str,
                entity_type=speaker.entity_type,
                entity_id=speaker.entity_id,
                npc_name=str(utt["npc_name"] or ""),
                quest_id=quest_id,
                quest_title=quest_title,
                source_text=source_text,
                spoken_text=spoken_text,
                sound_id=sound_id,
                lookup_category=category,
                lookup_key=lookup_key,
                staged_rel_path=staged_rel_path,
                artifact_rel_path=rel_path,
                artifact_abs_path=abs_path,
                artifact_sha256=expected_sha,
                format=str(delivery_row["format"]),
                duration_ms=duration_ms,
                provider_id=str(delivery_row["provider_id"]),
                model_revision=str(delivery_row["model_revision"]),
                mastering_preset_id=str(delivery_row["mastering_preset_id"]),
                source_id=str(utt["source_id"]),
            )
        )

    records.sort(key=lambda r: (r.lookup_category, r.lookup_key, r.sound_id))
    records, hidden = select_reachable(records)
    missing_utterance_ids.extend(record.utterance_id for record in hidden)
    progress = {
        str(utt["id"]) for utt in utterances if utt["content_type"] == ContentType.PROGRESS.value
    }
    missing = [utt_id for utt_id in missing_utterance_ids if utt_id not in progress]
    unplayed = len(missing_utterance_ids) - len(missing)
    return records, missing, unplayed, excluded_dynamic_count, len(utterances)


def _player_limitations(
    db: ProjectDatabase, project_id: str, records: Sequence[ExportRecord], missing: Sequence[str],
    unplayed_progress: int,
) -> list[str]:
    """Describe what a listener will notice about these recordings in the player."""
    notes = []
    progress = sum(record.content_type == ContentType.PROGRESS.value for record in records)
    if progress or unplayed_progress:
        notes.append(
            f"VoiceOver {PLAYER_VERSION} does not play quest progress lines. "
            f"This build has {progress}"
            + (f" and leaves out {unplayed_progress}." if unplayed_progress else ".")
        )
    voiced = {r.speaker_key for r in records if r.lookup_category == "gossip"}
    omitted = set(missing)
    incomplete = {
        str(row["speaker_key"])
        for row in (
            db.fetchall(
                "SELECT id, speaker_key FROM effective_utterance "
                "WHERE project_id = ? AND content_type = ?",
                (project_id, ContentType.GOSSIP.value),
            )
            if omitted
            else ()
        )
        if row["id"] in omitted
    } & voiced
    if incomplete:
        notes.append(
            f"{len(incomplete)} speaker(s) have recordings for only some of their gossip. The "
            "player always picks the closest recorded text, so it can play the wrong line."
        )
    return notes


def _render_modern_toc(spec: ExportAdapterSpec, locale: str) -> str:
    """Render deterministic VoiceOver `.toc` file for modern clients."""
    lines = [
        f"## Interface: {spec.interface_version}",
        f"## Title: {spec.display_name} ({locale})",
        "## Notes: AI-generated VoiceOver data module built by WOW Voice Remaker.",
        "## Author: WOW Voice Remaker",
        f"## Version: {__version__}",
        *PLAYER_METADATA,
        f"## X-WVR-Adapter: {spec.adapter_id}",
        f"## X-WVR-Flavor: {spec.game_flavor.value}",
        f"## X-WVR-Locale: {locale}",
        "## X-WVR-AI-Generated: true",
        "",
        "generated/lookup-data.lua",
        "generated/sound-length-data.lua",
        MODULE_FILE,
        "",
    ]
    return "\n".join(lines)


class VoiceOverAdapterBase:
    """Shared staging of one or several data modules. Clients differ in spec and TOC."""

    _spec: ExportAdapterSpec
    _render_toc = staticmethod(_render_modern_toc)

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
        max_module_clips: int | None = None,
        max_module_audio_bytes: int | None = None,
    ) -> StagingResult:
        project_row = db.get_project(project_id)
        if project_row is None:
            raise KeyError(f"Project not found: {project_id!r}")

        spec = self._spec
        target_locale = (locale or str(project_row["locale"])).strip()
        resolved_build_id = (
            build_id.strip() if build_id else f"exp-{uuid.uuid4().hex[:12]}"
        )

        records, missing_ids, unplayed_progress, excluded_dynamic_count, total_utterances = (
            query_approved_export_records(
                db=db,
                artifact_store=artifact_store,
                project_id=project_id,
                spec=spec,
                locale=target_locale,
            )
        )

        if missing_ids and not allow_partial:
            event_data = (
                "a quest ID and title, or a gossip speaker name"
                if spec.legacy_mode else "a valid ID"
            )
            raise ExportValidationError(
                f"Export build {resolved_build_id!r} blocked: {len(missing_ids)} utterance(s) "
                f"lack approved revisions, approved voices, or approved {spec.audio_format} "
                f"delivery audio, share a player event with another recording, "
                f"or cannot map to a player event with {event_data} "
                "(pass allow_partial=True for an explicitly partial build)",
                error_codes=("VAL_INCOMPLETE_BUILD",),
            )
        if not records:
            raise ExportValidationError(
                f"Export build {resolved_build_id!r} found zero approved exportable utterances "
                f"for {spec.game_flavor.value}/{target_locale}",
                error_codes=("VAL_INCOMPLETE_BUILD",),
            )

        known_limitations = [
            *known_limitations,
            *_player_limitations(db, project_id, records, missing_ids, unplayed_progress),
        ]
        plan = plan_modules(
            records, max_clips=max_module_clips, max_audio_bytes=max_module_audio_bytes
        )
        modules: list[tuple[ExportAdapterSpec, list[ExportRecord], ModulePart | None, str]] = []
        for number, module_records in enumerate(plan, start=1):
            divided = len(plan) > 1
            module_spec = part_spec(spec, number, len(plan)) if divided else spec
            modules.append((
                module_spec,
                module_records,
                ModulePart(number, len(plan), len(records)) if divided else None,
                render_lookup_table_lua(
                    module_records,
                    table_name=module_spec.lookup_table_global,
                    module_name=module_spec.module_name,
                    game_flavor=spec.game_flavor.value,
                    locale=target_locale,
                    adapter_id=spec.adapter_id,
                ),
            ))

        names = tuple(module_spec.module_name for module_spec, *_ in modules)
        dirs = create_staging_modules(staging_root, resolved_build_id, names)
        for module_dir, (module_spec, module_records, part, lookup_lua) in zip(
            dirs, modules, strict=True
        ):
            for rec in module_records:
                dest_audio = module_dir / rec.staged_rel_path
                dest_audio.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rec.artifact_abs_path, dest_audio)

            (module_dir / module_spec.toc_filename).write_text(
                self._render_toc(module_spec, target_locale), encoding="utf-8"
            )
            (module_dir / MODULE_FILE).write_text(
                render_player_module(module_spec), encoding="utf-8", newline="\n"
            )
            (module_dir / "generated" / "lookup-data.lua").write_text(
                lookup_lua, encoding="utf-8"
            )
            length_lua = render_sound_length_table_lua(
                module_records,
                table_name=module_spec.sound_length_table_global,
                module_name=module_spec.module_name,
                game_flavor=spec.game_flavor.value,
                locale=target_locale,
                adapter_id=spec.adapter_id,
            )
            (module_dir / "generated" / "sound-length-data.lua").write_text(
                length_lua, encoding="utf-8"
            )

            manifest_payload = build_export_manifest(
                db=db,
                project_id=project_id,
                build_id=resolved_build_id,
                spec=module_spec,
                locale=target_locale,
                records=module_records,
                total_utterances=total_utterances,
                missing_utterance_ids=missing_ids,
                unplayed_progress_count=unplayed_progress,
                excluded_dynamic_count=excluded_dynamic_count,
                staging_dir=module_dir,
                recipe_registry=recipe_registry,
                known_limitations=known_limitations,
                part=part,
            )
            (module_dir / MANIFEST_PATH).write_text(
                json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        staging_dir = dirs[0] if len(dirs) == 1 else dirs[0].parent
        return StagingResult(
            build_id=resolved_build_id,
            adapter_id=spec.adapter_id,
            module_name=spec.module_name,
            staging_dir=staging_dir,
            game_flavor=spec.game_flavor.value,
            locale=target_locale,
            exported_count=len(records),
            missing_count=len(missing_ids),
            excluded_dynamic_count=excluded_dynamic_count,
            build_completeness="partial" if missing_ids else "complete",
            module_names=names,
            manifest_sha256=staged_digest(staging_dir),
            records=tuple(records),
            missing_utterance_ids=tuple(missing_ids),
            unplayed_progress_count=unplayed_progress,
        )


class ClassicEraVoiceOverAdapter(VoiceOverAdapterBase):
    """VoiceOver data-module exporter targeting modern WoW Classic Era (1.15.x)."""

    _spec = ExportAdapterSpec(
        adapter_id="classic_era_voiceover",
        display_name="AI VoiceOver Data - Classic Era",
        module_name="AI_VoiceOverData_Classic",
        toc_filename="AI_VoiceOverData_Classic.toc",
        interface_version="11509",
        game_flavor=GameFlavor.CLASSIC_ERA,
        target_clients=("WoW Classic Era 1.15.x", "AI_VoiceOver Data Module v1"),
        required_preset_id="classic_voiceover_mp3_64k",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Classic_Lookup",
        sound_length_table_global="AI_VoiceOverData_Classic_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Classic.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes="Targets modern Classic Era sound engine (PlaySoundFile + StopSound).",
        legacy_mode=False,
    )


class TBCAnniversaryVoiceOverAdapter(VoiceOverAdapterBase):
    """VoiceOver data-module exporter targeting modern WoW TBC Anniversary (2.5.x)."""

    _spec = ExportAdapterSpec(
        adapter_id="tbc_anniversary_voiceover",
        display_name="AI VoiceOver Data - TBC Anniversary",
        module_name="AI_VoiceOverData_TBC",
        toc_filename="AI_VoiceOverData_TBC.toc",
        interface_version="20506",
        game_flavor=GameFlavor.TBC_ANNIVERSARY,
        target_clients=("WoW TBC Anniversary 2.5.x", "AI_VoiceOver Data Module v1"),
        required_preset_id="tbc_voiceover_mp3_64k",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_TBC_Lookup",
        sound_length_table_global="AI_VoiceOverData_TBC_SoundLengths",
        required_files=(
            "AI_VoiceOverData_TBC.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes="Targets modern TBC Anniversary sound engine (PlaySoundFile + StopSound).",
        legacy_mode=False,
    )


class ForeverVoiceOverAdapter(VoiceOverAdapterBase):
    """VoiceOver data-module exporter targeting World of Warcraft: Forever (1.60.x).

    The client reads the plain TOC when no `_Forever.toc` or `_Camelot.toc` exists. It refuses
    a module whose Interface number belongs to another client, even as an outdated addon.
    """

    _spec = ExportAdapterSpec(
        adapter_id="forever_voiceover",
        display_name="AI VoiceOver Data - Forever",
        module_name="AI_VoiceOverData_Forever",
        toc_filename="AI_VoiceOverData_Forever.toc",
        interface_version="16001",
        game_flavor=GameFlavor.WOW_FOREVER,
        target_clients=("World of Warcraft: Forever 1.60.x", "AI_VoiceOver Data Module v1"),
        required_preset_id="forever_voiceover_mp3_64k",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Forever_Lookup",
        sound_length_table_global="AI_VoiceOverData_Forever_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Forever.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes=(
            f"VoiceOver {PLAYER_VERSION} does not load on this client without changes. "
            "See docs/PLAYER_CONTRACT.md."
        ),
        legacy_mode=False,
    )


__all__ = [
    "ClassicEraVoiceOverAdapter",
    "ForeverVoiceOverAdapter",
    "TBCAnniversaryVoiceOverAdapter",
    "VoiceOverAdapterBase",
    "compute_modern_voiceover_keys",
    "query_approved_export_records",
]
