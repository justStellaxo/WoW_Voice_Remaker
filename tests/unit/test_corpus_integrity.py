"""Corpus provenance, language boundaries, malformed rows and file consistency."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from tests.helpers import temp_dir
from wow_voice_remaker.corpus import CorpusImportError, VoiceOverCSVImporter
from wow_voice_remaker.domain import RemakerError
from wow_voice_remaker.services import StudioService


class CorpusIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("studio-corpus-"))
        self.svc = self.enterContext(StudioService.init_project(self.tmp / "project"))
        self.csv = self.tmp / "dialogue.csv"
        self.header = "source,quest,text,id,name,locale,race\n"
        self.row = "accept,123,Hello.,90,Guard,enUS,\n"
        self.csv.write_text(self.header + self.row, encoding="utf-8")

    def test_speakers_and_names_are_distinct_per_locale(self) -> None:
        self.csv.write_text(
            self.header + self.row + "accept,123,Hallo.,90,Wache,deDE,human\n", encoding="utf-8"
        )
        preview = self.svc.inspect_corpus("voiceover_csv", self.csv)
        applied = self.svc.apply_corpus("voiceover_csv", self.csv)
        self.assertEqual(preview.npc_new, 2)
        self.assertEqual(applied.npcs_inserted, 2)
        rows = {r["locale"]: r for r in self.svc.list_utterances()}
        self.assertEqual(rows["deDE"]["npc_name"], "Wache")
        self.assertEqual(rows["enUS"]["npc_name"], "Guard")
        self.assertIsNone(rows["enUS"]["npc_race"])
        self.assertNotEqual(rows["enUS"]["npc_id"], rows["deDE"]["npc_id"])

    def test_csv_refuses_ambiguous_headers_or_silent_field_shifts(self) -> None:
        for text in (
            "source,text,id,name, Text \ngossip,First,1,Guide,Second\n",
            "source,text,id,name\ngossip,Hello,1,Guide,more\n",
            'source,text,id,name\ngossip,"Hello,1,Guide\n',
        ):
            with self.subTest(text=text):
                self.csv.write_text(text, encoding="utf-8")
                with self.assertRaises(CorpusImportError):
                    self.svc.apply_corpus("voiceover_csv", self.csv)
        self.assertEqual(self.svc.list_sources(), [])

    def test_invalid_ids_do_not_drop_valid_records_or_overflow_sqlite(self) -> None:
        for adapter, name, text in (
            ("voiceover_csv", "a.csv", self.header + self.row
             + "accept,1,Oops.,1234567890123456789012345,Invalid,enUS,\n"),
            ("cmangos_extract", "a.json", json.dumps({
                "creatures": [{"entry": "error", "name": "Bad"}, {"entry": 91, "name": "Good"}],
                "quests": [{"quest_id": 1, "starter_entity_id": 91, "accept_text": "Start.",
                            "ender_entity_id": "bad", "complete_text": "No speaker."}],
            })),
            ("questie_lua", "q.lua", 'QuestieSupplementDB = { npcs = {'
             '{ id = "bad", name = "Bad" }, { id = 92, name = "Good" } } }'),
            ("savedvariables_lua", "s.lua", 'VoiceOverDiscoveryDB = { npcs = {'
             '{ id = "bad", name = "Bad" }, { id = 93, name = "Good" } } }'),
        ):
            with self.subTest(adapter=adapter):
                path = self.tmp / name
                path.write_text(text, encoding="utf-8")
                report = self.svc.apply_corpus(adapter, path)
                self.assertEqual(report.npcs_inserted, 1)
                self.assertTrue(report.warnings)
                if adapter == "cmangos_extract":
                    self.assertEqual(report.utterances_inserted, 1)

    def test_parsed_snapshot_must_match_the_recorded_file(self) -> None:
        original = VoiceOverCSVImporter.parse

        def replaced(adapter, path, meta):
            parsed = original(adapter, path, meta)
            path.write_text(self.header + self.row.replace("Hello", "Goodbye"), encoding="utf-8")
            return parsed

        for copy in (True, False):
            with self.subTest(copy=copy), patch.object(VoiceOverCSVImporter, "parse", replaced):
                self.csv.write_text(self.header + self.row, encoding="utf-8")
                with self.assertRaises(RemakerError):
                    self.svc.apply_corpus("voiceover_csv", self.csv, copy_raw_snapshot=copy)
        self.assertEqual(self.svc.list_sources(), [])
        self.assertEqual(self.svc.list_utterances(), [])
        self.assertEqual(list((self.svc.paths.data_dir / "raw").rglob("*.csv")), [])

    def test_failed_reconciliation_leaves_no_raw_file_or_partial_database(self) -> None:
        with (
            patch("wow_voice_remaker.corpus.reconciliation.reconcile_batch_apply",
                  side_effect=CorpusImportError("conflict")),
            self.assertRaises(CorpusImportError),
        ):
            self.svc.apply_corpus("voiceover_csv", self.csv)
        self.assertEqual(self.svc.list_sources(), [])
        self.assertEqual(self.svc.list_utterances(), [])
        self.assertEqual(list((self.svc.paths.data_dir / "raw").rglob("*.csv")), [])

    def test_invalid_or_duplicate_source_id_never_stores_an_unlinked_file(self) -> None:
        for source_id in ("", "  "):
            with self.subTest(source_id=source_id), self.assertRaises(CorpusImportError):
                self.svc.apply_corpus("voiceover_csv", self.csv, source_id=source_id)
        self.svc.apply_corpus("voiceover_csv", self.csv, source_id="source")
        self.csv.write_text(self.header + self.row.replace("Hello", "Goodbye"), encoding="utf-8")
        with self.assertRaises(CorpusImportError):
            self.svc.apply_corpus("voiceover_csv", self.csv, source_id="source")
        self.assertEqual(len(self.svc.list_sources()), 1)
        self.assertEqual(len(list((self.svc.paths.data_dir / "raw").rglob("*.csv"))), 1)
