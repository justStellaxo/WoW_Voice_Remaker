"""Studio operations must belong to the selected project, even in a shared database."""

from __future__ import annotations

import unittest
from dataclasses import replace

from tests.helpers import fixture_path, temp_dir
from wow_voice_remaker.corpus.base import CorpusImportError
from wow_voice_remaker.domain import AssignmentScope
from wow_voice_remaker.services import StudioService


class TestProjectScopes(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("wvr_scope_"))
        csv = tmp / "fixture.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        csv.write_text("\n".join(lines.splitlines()[:2]) + "\n", encoding="utf-8")
        self.csv = csv
        self.owner = svc = self.enterContext(StudioService.init_project(tmp / "project"))
        other = replace(svc.config, project_id="other-project", name="Other project")
        svc.db.ensure_project(other, svc.paths.root)
        self.other = self.enterContext(StudioService(svc.paths.root, config=other))
        self.source = svc.apply_corpus(
            "voiceover_csv",
            csv,
            source_name="one",
            upstream_revision="v1",
            license_notes="Original test fixture",
        )
        svc.prepare_text()
        svc.seed_archetypes(auto_approve=True, reviewed_by="owner")
        self.assertEqual(svc.build_render_queue().created, 1)
        (self.job,) = svc.list_render_jobs()

    def test_voice_approval_does_not_cross_projects(self) -> None:
        voice = self.job["voice_profile_id"]
        with self.assertRaises(KeyError):
            self.other.approve_voice_profile(voice, "other")
        self.assertEqual(
            self.owner.db.fetchone("SELECT reviewed_by FROM voice_profile WHERE id = ?", (voice,))[
                "reviewed_by"
            ],
            "owner",
        )

    def test_voice_bump_does_not_cross_projects(self) -> None:
        before = self.owner.list_voice_profiles()
        with self.assertRaises(KeyError):
            self.other.bump_voice_profile(self.job["voice_profile_id"], design_instruction="New")
        self.assertEqual(self.owner.list_voice_profiles(), before)
        self.assertEqual(self.owner.list_render_jobs(), [self.job])

    def test_text_review_does_not_cross_projects(self) -> None:
        revision = self.job["utterance_revision_id"]
        with self.assertRaises(KeyError):
            self.other.approve_revision(revision, "other")
        result = self.owner.approve_revision(revision, "owner")
        self.assertEqual(result["reviewed_by"], "owner")

    def test_job_cancellation_does_not_cross_projects(self) -> None:
        self.assertFalse(self.other.cancel_job(self.job["id"]))
        self.assertEqual(self.owner.list_render_jobs(), [self.job])
        self.assertTrue(self.owner.cancel_job(self.job["id"]))

    def test_conflict_review_does_not_cross_projects(self) -> None:
        self.csv.write_text(
            self.csv.read_text("utf-8").replace("Well met", "Good morning"), encoding="utf-8"
        )
        self.owner.apply_corpus(
            "voiceover_csv",
            self.csv,
            source_name="two",
            upstream_revision="v2",
            license_notes="Original test fixture",
        )
        (conflict,) = self.owner.list_conflicts(status="open")
        with self.assertRaises(CorpusImportError):
            self.other.resolve_conflict(conflict.id, self.source.source_id, "other")
        self.assertEqual(self.owner.list_conflicts(status="open"), [conflict])

    def test_assignment_change_cancels_only_displaced_jobs(self) -> None:
        old = self.job["voice_profile_id"]
        new = next(row["id"] for row in self.owner.list_voice_profiles() if row["id"] != old)
        self.owner.add_voice_assignment(AssignmentScope.EXACT_NPC, "classic_era:creature:1001", new)
        self.assertEqual(self.owner.list_render_jobs()[0]["state"], "cancelled")
        self.assertEqual(self.owner.build_render_queue().created, 1)
        (current,) = self.owner.list_render_jobs(state="pending")
        self.assertEqual(current["voice_profile_id"], new)
        self.assertEqual(self.owner.run_render_queue().succeeded, 1)

    def test_new_unassigned_voice_version_leaves_previous_jobs_intact(self) -> None:
        old = self.job["voice_profile_id"]
        new = self.owner.bump_voice_profile(
            old, retire_previous=False, design_instruction="A possible alternative"
        )
        self.assertNotEqual(new["id"], old)
        self.assertEqual(self.owner.list_render_jobs(), [self.job])
        resolved = self.owner.explain_voice_assignment("classic_era:creature:1001")
        self.assertEqual(resolved.voice_profile_id, old)

    def test_assignment_rollback_preserves_old_voice_and_pending_job(self) -> None:
        from unittest.mock import patch

        from wow_voice_remaker.voices.invalidation import InvalidationPlanner

        old = self.job["voice_profile_id"]
        new = next(row["id"] for row in self.owner.list_voice_profiles() if row["id"] != old)
        speaker = "classic_era:creature:1001"
        with (
            patch.object(
                InvalidationPlanner, "invalidate_for_assignment_change", side_effect=RuntimeError
            ),
            self.assertRaises(RuntimeError),
        ):
            self.owner.add_voice_assignment(AssignmentScope.EXACT_NPC, speaker, new)
        self.assertEqual(self.owner.explain_voice_assignment(speaker).voice_profile_id, old)
        self.assertEqual(self.owner.list_render_jobs(), [self.job])

    def test_explicit_text_selection_checks_every_id_before_preparation(self) -> None:
        from unittest.mock import Mock

        utterance = self.owner.list_utterances()[0]["id"]
        provider = Mock()
        for use_llm in (True, False):
            with self.subTest(use_llm=use_llm):
                with self.assertRaises(KeyError):
                    self.other.prepare_text(
                        utterance_ids=[utterance], use_llm=use_llm, text_provider=provider
                    )
                with self.assertRaises(KeyError):
                    self.owner.prepare_text(
                        utterance_ids=[utterance, "absent"], use_llm=use_llm, text_provider=provider
                    )
        provider.propose_speech_revision.assert_not_called()
        self.assertEqual(self.owner.list_utterances()[0]["latest_revision_number"], 1)
        result = self.owner.prepare_text(utterance_ids=[utterance, utterance])
        self.assertEqual(result["prepared_count"], 1)
