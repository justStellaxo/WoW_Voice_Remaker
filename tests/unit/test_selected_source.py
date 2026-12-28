"""Choosing a different source keeps the baseline intact and moves current speech work."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

from tests.helpers import temp_dir
from wow_voice_remaker.corpus import get_effective_utterance_text
from wow_voice_remaker.domain import RemakerError
from wow_voice_remaker.services import StudioService


class TestSelectedSource(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("wvr_choice_"))
        self.csv = tmp / "line.csv"
        self.svc = self.enterContext(StudioService.init_project(tmp / "project"))
        self.first = self._apply("first", "Light the lantern.")
        self.utt = self.svc.list_utterances()[0]["id"]
        self.previous = self.svc.prepare_text(auto_approve_deterministic=True)["revision_ids"][0]
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.svc.build_render_queue()
        self.second = self._apply("second", "Close the gate.")
        (self.conflict,) = self.svc.list_conflicts(status="open")

    def _apply(self, name: str, text: str) -> str:
        self.csv.write_text(
            "source,quest,text,display_id,race,sex,name,type,id,subname,faction,zone,archetype_hint\n"
            f"accept,9101,{text},30001,human,male,The Guard,creature,1001,,,,\n",
            encoding="utf-8",
        )
        return self.svc.apply_corpus(
            "voiceover_csv",
            self.csv,
            source_name=name,
            upstream_revision=name,
            license_notes="Fictional test source",
        ).source_id

    def _choose(self, source: str) -> None:
        self.svc.resolve_conflict(self.conflict.id, source, "tester")

    def test_selected_text_is_used_for_normalization_and_llm_input(self) -> None:
        self._choose(self.second)
        self.svc.prepare_text(auto_approve_deterministic=True)
        detail = self.svc.get_utterance_detail(self.utt)
        self.assertEqual(detail["utterance"]["source_text"], "Light the lantern.")
        self.assertEqual(detail["revisions"][-1]["spoken_text"], "Close the gate.")
        self.assertEqual(detail["utterance"]["effective_source_id"], self.second)
        self.assertEqual(self.svc.list_utterances()[0]["effective_source_text"], "Close the gate.")
        provider = Mock()
        provider.propose_speech_revision.side_effect = RuntimeError("offline")
        self.svc.prepare_text(use_llm=True, text_provider=provider)
        self.assertEqual(
            provider.propose_speech_revision.call_args.kwargs["source_text"], "Close the gate."
        )
        self.assertEqual(self.svc.list_utterances()[0]["latest_spoken_text"], "Close the gate.")

    def test_changing_source_excludes_obsolete_approvals_and_pending_jobs(self) -> None:
        self._choose(self.second)
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "cancelled")
        self.assertIsNone(self.svc.list_utterances()[0]["latest_revision_id"])
        self.assertEqual(self.svc.approve_revisions(include_needs_review=True, reviewed_by="t"), 0)
        with self.assertRaises(KeyError):
            self.svc.approve_revision(self.previous, "t")
        self.assertEqual(self.svc.build_render_queue().created, 0)
        self.assertEqual(self.svc.build_render_queue(only_approved_revisions=True).created, 0)
        edited = self.svc.update_revision_text(self.utt, "Shut the gate.", "editor")
        self.assertEqual(edited["revision_number"], 2)
        self.assertEqual(self.svc.build_render_queue(only_approved_revisions=True).created, 1)
        self.assertEqual(
            self.svc.list_render_jobs(state="pending")[0]["utterance_revision_id"], edited["id"]
        )
        detail = self.svc.get_utterance_detail(self.utt)
        self.assertEqual(len(detail["revisions"]), 2)
        self.assertEqual(detail["revisions"][0]["approval_status"], "approved")

    def test_keeping_same_source_preserves_work(self) -> None:
        self._choose(self.first)
        self.assertEqual(self.svc.list_utterances()[0]["latest_revision_id"], self.previous)
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "pending")

    def test_later_resolution_can_select_the_original_again(self) -> None:
        self._apply("third", "Carry the torch.")
        (other,) = [c for c in self.svc.list_conflicts(status="open") if c.id != self.conflict.id]
        self._choose(self.second)
        self.svc.resolve_conflict(other.id, self.first, "tester")
        self.assertEqual(get_effective_utterance_text(self.svc.db, self.utt), "Light the lantern.")

    def test_inflight_llm_response_cannot_be_attributed_to_a_new_source(self) -> None:
        provider = Mock()

        def change_choice(**kwargs):
            self._choose(self.second)
            raise RuntimeError("stale provider")

        provider.propose_speech_revision.side_effect = change_choice
        with self.assertRaises(RemakerError):
            self.svc.prepare_text(use_llm=True, text_provider=provider)
        self.assertEqual(len(self.svc.get_utterance_detail(self.utt)["revisions"]), 1)
