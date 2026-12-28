"""Selective render invalidation planner for voice profile and assignment changes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import JobState, utc_now_iso
from wow_voice_remaker.voices.assignment import (
    AssignmentResolution,
    AssignmentResolutionError,
    AssignmentResolver,
)
from wow_voice_remaker.voices.registry import VoiceRegistry


@dataclass(frozen=True, slots=True)
class InvalidationReport:
    """Summary of affected NPCs, utterances, and invalidated vs untouched render jobs."""

    trigger_profile_id: str
    affected_npc_ids: tuple[str, ...]
    affected_utterance_ids: tuple[str, ...]
    invalidated_job_ids: tuple[str, ...]
    untouched_job_ids: tuple[str, ...]
    new_profile_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_profile_id": self.trigger_profile_id,
            "new_profile_id": self.new_profile_id,
            "affected_npc_ids": list(self.affected_npc_ids),
            "affected_utterance_ids": list(self.affected_utterance_ids),
            "invalidated_job_ids": list(self.invalidated_job_ids),
            "untouched_job_ids": list(self.untouched_job_ids),
        }


class InvalidationPlanner:
    """Computes affected utterances and selectively invalidates only stale render jobs."""

    def __init__(self, db: ProjectDatabase) -> None:
        self.db = db
        self.registry = VoiceRegistry(db)
        self.resolver = AssignmentResolver(db)

    def _lineage_family(self, profile_id: str) -> set[str]:
        """Collect `profile_id`, its active successor chain, and all retired predecessors."""
        family: set[str] = {profile_id}
        if self.registry.get_profile(profile_id) is None:
            return family

        terminal, forward_lineage = self.registry.trace_replacement_lineage(profile_id)
        family.update(forward_lineage)
        family.update(self.registry.find_lineage_predecessors(profile_id))
        if str(terminal["id"]) != profile_id:
            family.update(self.registry.find_lineage_predecessors(str(terminal["id"])))
        return family

    @staticmethod
    def _resolution_matches_profiles(
        resolution: AssignmentResolution,
        profile_ids: set[str],
    ) -> bool:
        if resolution.voice_profile_id in profile_ids:
            return True
        if resolution.original_profile_id in profile_ids:
            return True
        return any(pid in profile_ids for pid in resolution.lineage)

    def _resolve_project_entities(
        self,
        project_id: str,
    ) -> tuple[dict[str, AssignmentResolution], dict[str, AssignmentResolution]]:
        npc_rows = self.db.fetchall(
            """
            SELECT id FROM npc
            WHERE project_id = ?
            ORDER BY game_flavor ASC, entity_type ASC, entity_id ASC, locale ASC, id ASC
            """,
            (project_id,),
        )
        resolver = self.resolver.for_batch(project_id)
        npc_resolutions: dict[str, AssignmentResolution] = {}
        for row in npc_rows:
            npc_id = str(row["id"])
            try:
                npc_resolutions[npc_id] = resolver.resolve_npc(project_id, npc_id)
            except AssignmentResolutionError:
                continue

        utterance_rows = self.db.fetchall(
            """
            SELECT id, npc_id, speaker_key
            FROM utterance
            WHERE project_id = ?
            ORDER BY id ASC
            """,
            (project_id,),
        )
        utterance_resolutions: dict[str, AssignmentResolution] = {}
        for row in utterance_rows:
            utt_id = str(row["id"])
            if row["npc_id"] is not None:
                npc_id = str(row["npc_id"])
                if npc_id in npc_resolutions:
                    utterance_resolutions[utt_id] = npc_resolutions[npc_id]
            else:
                try:
                    utterance_resolutions[utt_id] = resolver.resolve_speaker_key_only(
                        project_id,
                        str(row["speaker_key"]),
                    )
                except AssignmentResolutionError:
                    continue

        return npc_resolutions, utterance_resolutions

    def find_affected_npcs(self, project_id: str, voice_profile_id: str) -> list[str]:
        """Return sorted NPC IDs currently resolving to `voice_profile_id` or its lineage."""
        target_family = self._lineage_family(voice_profile_id)
        npc_resolutions, _ = self._resolve_project_entities(project_id)
        affected = [
            npc_id
            for npc_id, res in npc_resolutions.items()
            if self._resolution_matches_profiles(res, target_family)
        ]
        return sorted(affected)

    def find_affected_utterances(self, project_id: str, voice_profile_id: str) -> list[str]:
        """Return sorted utterance IDs resolving to `voice_profile_id` or its predecessor."""
        target_family = self._lineage_family(voice_profile_id)
        _, utt_resolutions = self._resolve_project_entities(project_id)
        affected = [
            utt_id
            for utt_id, res in utt_resolutions.items()
            if self._resolution_matches_profiles(res, target_family)
        ]
        return sorted(affected)

    def invalidate_for_profile_change(
        self,
        project_id: str,
        old_profile_id: str,
        new_profile_id: str | None = None,
    ) -> InvalidationReport:
        """Selectively cancel ONLY stale render jobs for utterances using the changed profile.

        Approved/succeeded/pending jobs and artifacts for all other voice profiles (including
        exact-NPC overrides pointing to unaffected profiles) remain completely untouched.
        """
        target_family = self._lineage_family(old_profile_id)
        if new_profile_id is not None:
            target_family.update(self._lineage_family(new_profile_id))

        # Determine the active target profile ID if a replacement exists.
        effective_target_id: str | None = new_profile_id
        if effective_target_id is None and self.registry.get_profile(old_profile_id) is not None:
            terminal, lineage = self.registry.trace_replacement_lineage(old_profile_id)
            if len(lineage) > 1:
                effective_target_id = str(terminal["id"])

        npc_resolutions, utt_resolutions = self._resolve_project_entities(project_id)

        affected_npc_ids = sorted(
            npc_id
            for npc_id, res in npc_resolutions.items()
            if self._resolution_matches_profiles(res, target_family)
        )
        affected_utterance_set = {
            utt_id
            for utt_id, res in utt_resolutions.items()
            if self._resolution_matches_profiles(res, target_family)
        }
        affected_utterance_ids = sorted(affected_utterance_set)

        job_rows = self.db.fetchall(
            """
            SELECT
                rj.id AS job_id,
                rj.voice_profile_id AS job_profile_id,
                rj.state AS job_state,
                ur.utterance_id AS utterance_id
            FROM render_job rj
            JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
            WHERE rj.project_id = ?
            ORDER BY rj.id ASC
            """,
            (project_id,),
        )

        invalidated_job_ids: list[str] = []
        untouched_job_ids: list[str] = []

        now = utc_now_iso()
        in_place_change = effective_target_id is None or effective_target_id == old_profile_id
        reason_target = effective_target_id if effective_target_id else "modified_in_place"
        error_msg = (
            "Render job invalidated by voice profile change: "
            f"{old_profile_id} -> {reason_target}"
        )

        with self.db.transaction():
            for row in job_rows:
                job_id = str(row["job_id"])
                job_profile_id = str(row["job_profile_id"])
                job_state = str(row["job_state"])
                utt_id = str(row["utterance_id"])

                if utt_id not in affected_utterance_set:
                    untouched_job_ids.append(job_id)
                    continue

                if job_state == JobState.CANCELLED.value:
                    untouched_job_ids.append(job_id)
                    continue

                if in_place_change:
                    # In-place acoustic update on old_profile_id: invalidate jobs rendered with
                    # old_profile_id (or any profile other than old_profile_id).
                    is_stale = job_profile_id in target_family
                else:
                    # Replacement profile exists: invalidate only jobs not matching the new profile.
                    is_stale = job_profile_id != effective_target_id

                if is_stale:
                    self.db.execute(
                        """
                        UPDATE render_job
                        SET state = ?,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            error_code = ?,
                            error_message = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            JobState.CANCELLED.value,
                            "E_VOICE_PROFILE_INVALIDATED",
                            error_msg,
                            now,
                            job_id,
                        ),
                    )
                    invalidated_job_ids.append(job_id)
                else:
                    untouched_job_ids.append(job_id)

        return InvalidationReport(
            trigger_profile_id=old_profile_id,
            affected_npc_ids=tuple(affected_npc_ids),
            affected_utterance_ids=tuple(affected_utterance_ids),
            invalidated_job_ids=tuple(invalidated_job_ids),
            untouched_job_ids=tuple(untouched_job_ids),
            new_profile_id=effective_target_id,
        )

    def invalidate_for_assignment_change(
        self,
        project_id: str,
        *,
        npc_ids: Sequence[str] | None = None,
    ) -> InvalidationReport:
        """Invalidate render jobs whose voice_profile_id no longer matches current resolution."""
        npc_resolutions, utt_resolutions = self._resolve_project_entities(project_id)
        scope_npcs = set(npc_ids) if npc_ids is not None else set(npc_resolutions.keys())

        job_rows = self.db.fetchall(
            """
            SELECT
                rj.id AS job_id,
                rj.voice_profile_id AS job_profile_id,
                rj.state AS job_state,
                ur.utterance_id AS utterance_id,
                u.npc_id AS npc_id
            FROM render_job rj
            JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
            JOIN utterance u ON u.id = ur.utterance_id
            WHERE rj.project_id = ?
            ORDER BY rj.id ASC
            """,
            (project_id,),
        )

        affected_npc_set: set[str] = set()
        affected_utt_set: set[str] = set()
        invalidated_job_ids: list[str] = []
        untouched_job_ids: list[str] = []
        now = utc_now_iso()

        with self.db.transaction():
            for row in job_rows:
                job_id = str(row["job_id"])
                job_profile_id = str(row["job_profile_id"])
                job_state = str(row["job_state"])
                utt_id = str(row["utterance_id"])
                npc_id = str(row["npc_id"]) if row["npc_id"] is not None else None

                if npc_ids is not None and (npc_id is None or npc_id not in scope_npcs):
                    untouched_job_ids.append(job_id)
                    continue

                if job_state == JobState.CANCELLED.value:
                    untouched_job_ids.append(job_id)
                    continue

                current_res = utt_resolutions.get(utt_id)
                if current_res is None:
                    untouched_job_ids.append(job_id)
                    continue
                if job_profile_id != current_res.voice_profile_id:
                    self.db.execute(
                        """
                        UPDATE render_job
                        SET state = ?,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            error_code = ?,
                            error_message = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            JobState.CANCELLED.value,
                            "E_VOICE_ASSIGNMENT_CHANGED",
                            (
                                f"Render job voice_profile_id {job_profile_id!r} no longer "
                                f"matches resolved profile {current_res.voice_profile_id!r}"
                            ),
                            now,
                            job_id,
                        ),
                    )
                    invalidated_job_ids.append(job_id)
                    affected_utt_set.add(utt_id)
                    if npc_id is not None:
                        affected_npc_set.add(npc_id)
                else:
                    untouched_job_ids.append(job_id)

        return InvalidationReport(
            trigger_profile_id="assignment_change",
            affected_npc_ids=tuple(sorted(affected_npc_set)),
            affected_utterance_ids=tuple(sorted(affected_utt_set)),
            invalidated_job_ids=tuple(invalidated_job_ids),
            untouched_job_ids=tuple(untouched_job_ids),
            new_profile_id=None,
        )
