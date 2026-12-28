"""Corpus coverage should use actual speaker and casting decisions."""

from __future__ import annotations

import unittest

from tests.helpers import temp_dir
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.voices.registry import VoiceRegistry


class VoiceCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("studio-coverage-"))
        self.svc = self.enterContext(StudioService.init_project(tmp / "workspace"))
        self.registry = VoiceRegistry(self.svc.db)
        self.csv = tmp / "speakers.csv"
        self.csv.write_text(
            "source,quest,text,id,name,locale,race,sex\n"
            "accept,123,Hallo.,90,Wache,deDE,High Elf,F\n"
            "accept,123,Hello.,90,Guard,enUS,High Elf,F\n"
            "complete,123,Farewell.,90,Guard,enUS,High Elf,F\n",
            encoding="utf-8",
        )
        self.source = self.svc.apply_corpus("voiceover_csv", self.csv)
        self.voice = self._voice("guide")

    def _voice(self, slug: str) -> str:
        return self.registry.create_profile(
            self.svc.project_id, slug=slug, display_name=slug, creation_method="voice_design",
            rights_status="original_design", consent_notes="Original test character.",
            design_instruction="A calm, unhurried speaker.", status="approved", reviewed_by="test",
        )["id"]

    def test_bulk_resolution_fetches_rules_once_and_refreshes_for_next_request(self) -> None:
        self.csv.write_text(
            "source,quest,text,id,name\n"
            + "".join(f"accept,{i},Listen.,{i},Guide {i}\n" for i in range(100, 140)),
            encoding="utf-8",
        )
        self.svc.apply_corpus("voiceover_csv", self.csv)
        self.svc.add_voice_assignment("narrator", "narrator", self.voice)
        conn = self.svc.db.connect()
        for action in (self.svc.coverage_report, self.svc.assign_voices):
            queries = []
            conn.set_trace_callback(queries.append)
            try:
                action()
            finally:
                conn.set_trace_callback(None)
            self.assertLess(len(queries), 25, action.__name__)
        self.registry.retire_profile(self.voice)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 0)
        self.assertTrue(all(r.needs_reassignment for r in self.svc.assign_voices()))

    def test_baseline_and_aliases_count_exactly_as_rendered(self) -> None:
        self.svc.add_voice_assignment("race_sex_baseline", "high_elf:female", self.voice)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 2)
        self.svc.prepare_text()
        self.assertEqual(self.svc.build_render_queue().created, 2)

    def test_wildcard_archetype_and_normalized_traits(self) -> None:
        self.svc.db.execute(
            """UPDATE npc SET inferred_brief_json = '{"role":"Guide","age_band":"adult"}'"""
        )
        self.svc.add_voice_assignment("archetype", "HighElf:F:*:guide", self.voice)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 2)
        self.assertEqual(self.svc.assign_voices()[0].voice_profile_id, self.voice)

    def test_retired_voice_is_no_longer_counted_without_successor(self) -> None:
        self.svc.add_voice_assignment("narrator", "narrator", self.voice)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 2)
        replacement = self._voice("other")
        self.registry.retire_profile(self.voice, replaced_by_profile_id=replacement)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 2)
        self.registry.retire_profile(replacement)
        self.assertEqual(self.svc.coverage_report().records_with_voice_assignment, 0)

    def test_explanation_and_snapshot_follow_the_requested_language(self) -> None:
        alternate = self._voice("alternate")
        self.svc.add_voice_assignment("named_override", "Guard", self.voice)
        self.svc.add_voice_assignment("named_override", "Wache", alternate)
        key = "classic_era:creature:90"
        self.assertEqual(self.svc.explain_voice_assignment(key).voice_profile_id, self.voice)
        self.assertEqual(
            self.svc.explain_voice_assignment(key, locale="deDE").voice_profile_id, alternate
        )
        self.assertEqual(self.svc.coverage_report(locale="deDE").snapshot_ids,
                         (self.source.source_id,))
