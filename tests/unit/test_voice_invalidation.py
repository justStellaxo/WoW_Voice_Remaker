"""Layer 1 unit tests for selective voice profile and assignment invalidation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import temp_dir
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    AssignmentScope,
    CreationMethod,
    GameFlavor,
    JobState,
    ProfileStatus,
    ProjectConfig,
    QCStatus,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.voices.assignment import AssignmentResolver
from wow_voice_remaker.voices.invalidation import InvalidationPlanner
from wow_voice_remaker.voices.registry import VoiceRegistry


class TestVoiceInvalidation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = temp_dir(prefix="wvr_vinv_")
        self.root: Path = self._tmp.__enter__()
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-inv",
                name="Invalidation Test",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.root,
        )
        self.source_id = "src-inv"
        self.db.execute(
            """
            INSERT INTO corpus_source (
                id, project_id, adapter_id, source_name, upstream_revision,
                game_flavor, locale, import_sha256, license_notes,
                stats_json, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.source_id,
                self.project_id,
                "voiceover_csv",
                "synthetic_fixture",
                "v1",
                GameFlavor.CLASSIC_ERA.value,
                "enUS",
                sha256_text("fixture"),
                "Original synthetic fixture",
                "{}",
                utc_now_iso(),
            ),
        )
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)
        self.planner = InvalidationPlanner(self.db)

        # Create four distinct profiles: Profile A, Profile B, Profile C (exact override), Narrator
        self.prof_a = self._make_profile("profile_a", "Human Commander Voice")
        self.prof_b = self._make_profile("profile_b", "Dwarf Smith Voice")
        self.prof_c = self._make_profile("profile_c", "Unique Marshal Override")
        self.prof_n = self._make_profile("profile_narrator", "Chronicle Narrator")

        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:military_commander",
            self.prof_a["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "dwarf:male:elderly:blacksmith",
            self.prof_b["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:1002",
            self.prof_c["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.NARRATOR,
            "narrator",
            self.prof_n["id"],
        )

        # NPC 1: resolves to Profile A via archetype
        self._insert_npc(
            "npc-1",
            1001,
            "Captain Torin",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        # NPC 2: same human commander archetype, BUT exact_npc override -> Profile C!
        self._insert_npc(
            "npc-2",
            1002,
            "Marshal Aldric Stonehelm",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        # NPC 3: resolves to Profile B via archetype
        self._insert_npc(
            "npc-3",
            1003,
            "Runesmith Borin Deepforge",
            race="dwarf",
            sex="male",
            inferred_brief={"age_band": "elderly", "role": "blacksmith"},
        )
        # NPC 4: resolves to Narrator (missing race/sex)
        self._insert_npc("npc-4", 1004, "Stone Marker", entity_type="gameobject")

        # Create utterances, revisions, artifacts, and approved render jobs
        self.job_a1 = self._create_approved_job(
            utt_id="utt-a1",
            rev_id="rev-a1",
            job_id="job-a1",
            art_id="art-a1",
            npc_id="npc-1",
            speaker_key="classic_era:creature:1001",
            source_identifier="quest:101",
            text="Hold the ridge until the signal horn sounds.",
            profile_id=self.prof_a["id"],
        )
        self.job_a2 = self._create_approved_job(
            utt_id="utt-a2",
            rev_id="rev-a2",
            job_id="job-a2",
            art_id="art-a2",
            npc_id="npc-1",
            speaker_key="classic_era:creature:1001",
            source_identifier="quest:102",
            text="Report back to the watchtower at dusk.",
            profile_id=self.prof_a["id"],
        )
        self.job_c = self._create_approved_job(
            utt_id="utt-c1",
            rev_id="rev-c1",
            job_id="job-c1",
            art_id="art-c1",
            npc_id="npc-2",
            speaker_key="classic_era:creature:1002",
            source_identifier="quest:201",
            text="The frontier rests upon steady resolve.",
            profile_id=self.prof_c["id"],
        )
        self.job_b = self._create_approved_job(
            utt_id="utt-b1",
            rev_id="rev-b1",
            job_id="job-b1",
            art_id="art-b1",
            npc_id="npc-3",
            speaker_key="classic_era:creature:1003",
            source_identifier="quest:301",
            text="Bring me four ingots of highland iron.",
            profile_id=self.prof_b["id"],
        )
        self.job_n = self._create_approved_job(
            utt_id="utt-n1",
            rev_id="rev-n1",
            job_id="job-n1",
            art_id="art-n1",
            npc_id="npc-4",
            speaker_key="classic_era:gameobject:1004",
            source_identifier="object:401",
            text="An inscription marks the old border trail.",
            profile_id=self.prof_n["id"],
        )
        # Utterance without an NPC row (plaque speaker_key only -> narrator)
        self.job_n_orphan = self._create_approved_job(
            utt_id="utt-n2",
            rev_id="rev-n2",
            job_id="job-n2",
            art_id="art-n2",
            npc_id=None,
            speaker_key="classic_era:narrator:0",
            source_identifier="narrator:501",
            text="Winter settled early over the border keeps.",
            profile_id=self.prof_n["id"],
        )

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.__exit__(None, None, None)

    def _make_profile(self, slug: str, display_name: str) -> dict[str, Any]:
        return self.registry.create_profile(
            self.project_id,
            slug=slug,
            display_name=display_name,
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic voice profile.",
            design_instruction=f"Original voice prompt for {display_name}.",
            status=ProfileStatus.APPROVED,
            reviewed_by="director",
        )

    def _insert_npc(
        self,
        npc_id: str,
        entity_id: int,
        name: str,
        *,
        entity_type: str = "creature",
        race: str | None = None,
        sex: str | None = None,
        inferred_brief: dict[str, Any] | None = None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale,
                name, race, sex, inferred_brief_json, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                npc_id,
                self.project_id,
                GameFlavor.CLASSIC_ERA.value,
                entity_type,
                entity_id,
                "enUS",
                name,
                race,
                sex,
                json.dumps(inferred_brief) if inferred_brief is not None else None,
                self.source_id,
            ),
        )

    def _create_approved_job(
        self,
        *,
        utt_id: str,
        rev_id: str,
        job_id: str,
        art_id: str,
        npc_id: str | None,
        speaker_key: str,
        source_identifier: str,
        text: str,
        profile_id: str,
    ) -> str:
        now = utc_now_iso()
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utt_id,
                    self.project_id,
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "accept",
                    source_identifier,
                    npc_id,
                    speaker_key,
                    text,
                    sha256_text(text),
                    "{}",
                    self.source_id,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id,
                    utt_id,
                    1,
                    text,
                    sha256_text(text),
                    "rules-v1",
                    "{}",
                    "[]",
                    "none",
                    ApprovalStatus.APPROVED.value,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO artifact (
                    id, project_id, kind, rel_path, sha256, byte_size, format,
                    sample_rate_hz, channels, duration_ms, qc_status, approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    art_id,
                    self.project_id,
                    "delivery",
                    f"delivery/aa/{art_id}.mp3",
                    sha256_text(art_id),
                    4096,
                    "mp3",
                    44100,
                    1,
                    2500,
                    QCStatus.PASSED.value,
                    ApprovalStatus.APPROVED.value,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO render_job (
                    id, project_id, utterance_revision_id, voice_profile_id,
                    provider_id, model_revision, generation_params_json,
                    mastering_preset_id, cache_key, state, attempt_count,
                    max_attempts, delivery_artifact_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    self.project_id,
                    rev_id,
                    profile_id,
                    "synthetic-tts-local",
                    "synthetic-v1",
                    "{}",
                    "classic_voiceover_mp3_64k",
                    sha256_text(f"{rev_id}:{profile_id}"),
                    JobState.APPROVED.value,
                    1,
                    3,
                    art_id,
                    now,
                    now,
                ),
            )
        return job_id

    def _job_state(self, job_id: str) -> str:
        row = self.db.fetchone("SELECT state FROM render_job WHERE id = ?", (job_id,))
        assert row is not None
        return str(row["state"])

    def _artifact_approval(self, art_id: str) -> str:
        row = self.db.fetchone("SELECT approval_status FROM artifact WHERE id = ?", (art_id,))
        assert row is not None
        return str(row["approval_status"])

    def test_bump_profile_a_invalidates_only_profile_a_jobs(self) -> None:
        # Before bump: only NPC 1's utterances resolve to Profile A
        # (NPC 2 is exact-override Profile C)
        self.assertEqual(
            self.planner.find_affected_utterances(self.project_id, self.prof_a["id"]),
            ["utt-a1", "utt-a2"],
        )

        # Bump Profile A v1 -> v2 (retiring v1)
        prof_a_v2 = self.registry.bump_profile(
            self.prof_a["id"],
            retire_previous=True,
            design_instruction="Deeper imperial commander voice v2.",
        )
        self.registry.approve_profile(prof_a_v2["id"], reviewed_by="director")

        # Both old and new profile IDs resolve to the exact same affected utterances
        self.assertEqual(
            self.planner.find_affected_utterances(self.project_id, self.prof_a["id"]),
            ["utt-a1", "utt-a2"],
        )
        self.assertEqual(
            self.planner.find_affected_utterances(self.project_id, prof_a_v2["id"]),
            ["utt-a1", "utt-a2"],
        )

        # Also insert a fresh render job for utt-a2 already targeting v2
        # to prove matching jobs stay valid
        now = utc_now_iso()
        self.db.execute(
            """
            INSERT INTO render_job (
                id, project_id, utterance_revision_id, voice_profile_id,
                provider_id, model_revision, generation_params_json,
                mastering_preset_id, cache_key, state, attempt_count,
                max_attempts, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "job-a2-v2",
                self.project_id,
                "rev-a2",
                prof_a_v2["id"],
                "synthetic-tts-local",
                "synthetic-v1",
                "{}",
                "classic_voiceover_mp3_64k",
                sha256_text(f"rev-a2:{prof_a_v2['id']}"),
                JobState.SUCCEEDED.value,
                1,
                3,
                now,
                now,
            ),
        )

        report = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_a["id"],
            prof_a_v2["id"],
        )

        self.assertEqual(report.trigger_profile_id, self.prof_a["id"])
        self.assertEqual(report.new_profile_id, prof_a_v2["id"])
        self.assertEqual(report.affected_npc_ids, ("npc-1",))
        self.assertEqual(report.affected_utterance_ids, ("utt-a1", "utt-a2"))
        self.assertEqual(set(report.invalidated_job_ids), {"job-a1", "job-a2"})
        self.assertEqual(
            set(report.untouched_job_ids),
            {"job-a2-v2", "job-b1", "job-c1", "job-n1", "job-n2"},
        )

        # Verify DB states: ONLY stale Profile A jobs cancelled
        self.assertEqual(self._job_state("job-a1"), JobState.CANCELLED.value)
        self.assertEqual(self._job_state("job-a2"), JobState.CANCELLED.value)
        self.assertEqual(self._job_state("job-a2-v2"), JobState.SUCCEEDED.value)

        # Profile B, exact-override Profile C, and Narrator jobs + artifacts completely untouched
        for untouched_job, untouched_art in (
            ("job-b1", "art-b1"),
            ("job-c1", "art-c1"),
            ("job-n1", "art-n1"),
            ("job-n2", "art-n2"),
        ):
            self.assertEqual(self._job_state(untouched_job), JobState.APPROVED.value)
            self.assertEqual(self._artifact_approval(untouched_art), ApprovalStatus.APPROVED.value)

        # Idempotent re-run invalidates zero additional jobs
        report_second = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_a["id"],
            prof_a_v2["id"],
        )
        self.assertEqual(report_second.invalidated_job_ids, ())

    def test_in_place_profile_modification_invalidates_only_target_profile(self) -> None:
        # Update delivery anchor in-place on Profile B (no new profile ID)
        self.registry.set_delivery_anchor(
            self.prof_b["id"],
            "urgent",
            style_params={"pace": 1.15, "energy": 0.85},
        )
        self.assertEqual(self._job_state("job-b1"), JobState.CANCELLED.value)
        report = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_b["id"],
            new_profile_id=None,
        )

        self.assertEqual(report.affected_npc_ids, ("npc-3",))
        self.assertEqual(report.affected_utterance_ids, ("utt-b1",))
        self.assertEqual(report.invalidated_job_ids, ())
        self.assertEqual(self._job_state("job-b1"), JobState.CANCELLED.value)

        # All other profiles remain approved and untouched
        for job_id in ("job-a1", "job-a2", "job-c1", "job-n1", "job-n2"):
            self.assertEqual(self._job_state(job_id), JobState.APPROVED.value)

    def test_narrator_change_invalidates_both_npc_and_orphan_narrator_utterances(self) -> None:
        prof_n_v2 = self.registry.bump_profile(
            self.prof_n["id"],
            retire_previous=True,
            design_instruction="Refined chronicle narrator v2.",
        )
        report = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_n["id"],
            prof_n_v2["id"],
        )
        self.assertEqual(report.affected_npc_ids, ("npc-4",))
        self.assertEqual(report.affected_utterance_ids, ("utt-n1", "utt-n2"))
        self.assertEqual(set(report.invalidated_job_ids), {"job-n1", "job-n2"})
        for unaffected in ("job-a1", "job-a2", "job-b1", "job-c1"):
            self.assertEqual(self._job_state(unaffected), JobState.APPROVED.value)

    def test_invalidate_for_assignment_change_targets_only_reassigned_npc(self) -> None:
        # Add an exact_npc override reassigning NPC 3 from Profile B to Profile C
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:1003",
            self.prof_c["id"],
        )
        report = self.planner.invalidate_for_assignment_change(self.project_id)
        self.assertEqual(report.affected_npc_ids, ("npc-3",))
        self.assertEqual(report.affected_utterance_ids, ("utt-b1",))
        self.assertEqual(report.invalidated_job_ids, ("job-b1",))
        self.assertEqual(self._job_state("job-b1"), JobState.CANCELLED.value)
        for unaffected in ("job-a1", "job-a2", "job-c1", "job-n1", "job-n2"):
            self.assertEqual(self._job_state(unaffected), JobState.APPROVED.value)


if __name__ == "__main__":
    unittest.main()
