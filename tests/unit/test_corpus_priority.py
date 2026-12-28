"""Cross-source decisions remain consistent with a third source in the workspace."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from tests.helpers import temp_dir
from wow_voice_remaker.corpus import apply_source_priority, resolve_conflict
from wow_voice_remaker.services import StudioService


class SourcePriorityTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("studio-priority-"))
        self.svc = self.enterContext(StudioService.init_project(tmp / "project"))
        self.db = self.svc.db
        self.csv = tmp / "line.csv"
        self._add("a", "Amy", "First")
        self._add("b", "Ben", "Second", "human")

    def _add(self, source, speaker, text, race=""):
        self.csv.write_text(
            f"source,quest,text,id,name,race\naccept,1,{text},1,{speaker},{race}\n",
            encoding="utf-8",
        )
        preview = self.svc.inspect_corpus("voiceover_csv", self.csv)
        self.svc.apply_corpus("voiceover_csv", self.csv, source_id=source)
        return preview

    def _prioritize(self, *sources):
        return apply_source_priority(self.db, self.svc.project_id, sources, "reviewer")

    def _current(self):
        item, = self.svc.list_utterances()
        return item["npc_name"], item["effective_source_text"], item["npc_race"]

    def test_enrichment_source_is_preserved_in_preview_and_conflict(self) -> None:
        preview = self._add("c", "Amy", "First", "dwarf")
        for conflicts in (preview.conflicts, self.svc.list_conflicts(status="open")):
            race, = (c for c in conflicts if c.field_name == "race")
            self.assertEqual(race.existing_value, "human")
            self.assertEqual(race.existing_source_id, "b")
        self._prioritize("b", "c")
        self.assertFalse(any(c.field_name == "race" for c in self.svc.list_conflicts()))

    def test_best_source_wins_regardless_of_last_import(self) -> None:
        self._add("c", "Cat", "Third", "dwarf")
        decisions = self._prioritize("b", "c", "a")
        self.assertEqual(len(decisions), 5)
        self.assertEqual(self._current(), ("Ben", "Second", "human"))
        self.assertEqual(self.svc.list_conflicts(), [])
        self.assertEqual(self._prioritize("b", "c", "a"), [])

    def test_partial_priority_does_not_replace_an_explicit_unranked_winner(self) -> None:
        self._add("c", "Cat", "Third")
        for conflict in self.svc.list_conflicts():
            if conflict.incoming_source_id == "b":
                self.svc.resolve_conflict(conflict.id, "b", "tester")
        self.assertEqual(self._current(), ("Ben", "Second", "human"))
        self._prioritize("c", "a")
        self.assertEqual(self._current(), ("Ben", "Second", "human"))

    def test_priority_application_is_atomic_when_a_later_decision_fails(self) -> None:
        before = self._current()
        first = True

        def fail_second(*args, **kwargs):
            nonlocal first
            if first:
                first = False
                return resolve_conflict(*args, **kwargs)
            raise RuntimeError("interrupted")

        with (
            patch("wow_voice_remaker.corpus.reconciliation.resolve_conflict", fail_second),
            self.assertRaises(RuntimeError),
        ):
            self._prioritize("b", "a")
        self.assertEqual(self._current(), before)
        self.assertEqual(len(self.svc.list_conflicts()), 2)
