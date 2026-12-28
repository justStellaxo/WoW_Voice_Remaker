"""Unit tests for synthetic fixtures, safe Lua literal parser, and all 4 corpus importers."""

from __future__ import annotations

import csv
import json
import sqlite3
import unittest

from tests.helpers import fixture_path, temp_workspace
from wow_voice_remaker.corpus import (
    CMaNGOSExtractImporter,
    CorpusImportEngine,
    CorpusImportError,
    ImportSourceMeta,
    LuaParseError,
    LuaParserLimits,
    QuestieLuaImporter,
    SavedVariablesImporter,
    VoiceOverCSVImporter,
    get_importer,
    list_importers,
    parse_lua_assignments,
    parse_lua_value,
)
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import GameFlavor, ProjectConfig, ProvenanceError, sha256_file
from wow_voice_remaker.storage.artifact_store import ArtifactStore


class TestSyntheticFixtures(unittest.TestCase):
    def test_vertical_slice_csv_fixture_counts_and_edge_cases(self) -> None:
        csv_path = fixture_path("vertical_slice", "voiceover_sample.csv")
        self.assertTrue(csv_path.is_file())

        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 200)
        npc_ids = {r["id"] for r in rows}
        archetypes = {r["archetype_hint"] for r in rows}
        self.assertEqual(len(npc_ids), 20)
        self.assertEqual(len(archetypes), 8)

        roles = {r["source"] for r in rows}
        self.assertEqual(roles, {"accept", "progress", "complete", "gossip"})

        all_text = "\n".join(r["text"] for r in rows)
        for token in (
            "$N",
            "$C",
            "$R",
            "$Gbrother:sister;",
            "$B",
            "|cffffd100",
            "|r",
            "|Hitem:9001|h[Sunstone Shard]|h",
            "|TInterface\\Icons\\",
            "|t",
            "Kaelthar",
            "Veylshade",
            "Drakmoor",
            "Osthaven",
            "Zulveth",
            "4g 25s 10c",
            "x12",
            "Order IV",
            "Sgt.",
            "Capt.",
            "Arch.",
        ):
            self.assertIn(token, all_text)

        # Identical greeting spoken by two distinct NPCs
        shared_greeting = "Well met, traveler. Keep your blade sharp."
        speakers = {r["id"] for r in rows if r["text"] == shared_greeting}
        self.assertEqual(speakers, {"1001", "1002"})

        # Both short 2-5 word greetings and 40+ word narrations exist
        word_counts = [len(r["text"].split()) for r in rows]
        self.assertTrue(any(2 <= wc <= 5 for wc in word_counts))
        self.assertGreaterEqual(sum(1 for wc in word_counts if wc >= 40), 5)

    def test_bakeoff_eval_corpus_covers_all_10_models_md_categories(self) -> None:
        eval_path = fixture_path("bakeoff_eval", "eval_corpus.json")
        watchlist_path = fixture_path("bakeoff_eval", "entity_watchlist.json")
        self.assertTrue(eval_path.is_file())
        self.assertTrue(watchlist_path.is_file())

        corpus = json.loads(eval_path.read_text(encoding="utf-8"))
        watchlist = json.loads(watchlist_path.read_text(encoding="utf-8"))

        expected_categories = {
            "short_greetings",
            "questions_and_exclamations",
            "long_narration",
            "nested_punctuation_and_pauses",
            "invented_names_and_locations",
            "numbers_abbreviations_currencies",
            "emotional_delivery",
            "reference_clip_conditions",
            "demographic_archetypes",
            "vocal_textures",
        }
        self.assertEqual(set(corpus["categories"]), expected_categories)
        item_categories = {item["category"] for item in corpus["items"]}
        self.assertEqual(item_categories, expected_categories)

        # All 7 emotional delivery modes covered
        emo_deliveries = {
            item["delivery"]
            for item in corpus["items"]
            if item["category"] == "emotional_delivery"
        }
        self.assertEqual(
            emo_deliveries,
            {"calm", "warm", "suspicious", "sad", "urgent", "angry", "mysterious"},
        )

        # Clean and degraded authorized reference conditions covered
        ref_conditions = {
            item["reference_condition"]
            for item in corpus["items"]
            if item["category"] == "reference_clip_conditions"
        }
        self.assertEqual(ref_conditions, {"clean", "degraded_authorized"})

        # Watch-list entities are populated with phonetic guidance
        terms = {e["term"] for e in watchlist["entities"]}
        for required_term in ("Kaelthar", "Veylshade", "Drakmoor", "Osthaven", "Zulveth"):
            self.assertIn(required_term, terms)

    def test_fixtures_contain_zero_blizzard_ip_terms(self) -> None:
        forbidden = (
            "azeroth",
            "stormwind",
            "orgrimmar",
            "ironforge",
            "undercity",
            "darnassus",
            "elwynn",
            "durotar",
            "westfall",
            "barrens",
            "thrall",
            "jaina",
            "arthas",
            "sylvanas",
            "mankrik",
            "tauren",
        )
        fixtures_root = fixture_path()
        checked = 0
        for file_path in sorted(fixtures_root.rglob("*")):
            if not file_path.is_file() or file_path.name == "README.md":
                continue
            checked += 1
            text_lower = file_path.read_text(encoding="utf-8").lower()
            for term in forbidden:
                self.assertNotIn(
                    term,
                    text_lower,
                    f"Forbidden Blizzard IP term {term!r} found in {file_path}",
                )
        self.assertGreaterEqual(checked, 7)


class TestSafeLuaParser(unittest.TestCase):
    def test_parses_tables_comments_strings_numbers_and_assignments(self) -> None:
        lua_src = """
        -- Leading single-line comment
        --[[
           Multi-line block comment with nested ] bracket
        ]]
        SampleDB = {
            ["meta"] = {
                version = 2,
                ratio = -3.25e1,
                hexVal = 0x1A,
                enabled = true,
                deprecated = false,
                ignored = nil,
            },
            [1001] = {
                name = 'Marshal "Aldric"\\nStonehelm',
                note = [=[Long string with [[nested]] brackets]=],
                tags = { "watch", "frontier", },
            };
        }
        """
        parsed = parse_lua_assignments(lua_src)
        self.assertIn("SampleDB", parsed)
        db = parsed["SampleDB"]
        self.assertEqual(db["meta"]["version"], 2)
        self.assertAlmostEqual(db["meta"]["ratio"], -32.5)
        self.assertEqual(db["meta"]["hexVal"], 26)
        self.assertTrue(db["meta"]["enabled"])
        self.assertFalse(db["meta"]["deprecated"])
        self.assertNotIn("ignored", db["meta"])
        self.assertEqual(db[1001]["name"], 'Marshal "Aldric"\nStonehelm')
        self.assertEqual(db[1001]["note"], "Long string with [[nested]] brackets")
        self.assertEqual(db[1001]["tags"], ["watch", "frontier"])

    def test_parses_return_table_and_escapes(self) -> None:
        val = parse_lua_value(r'{ a = "\x41\u{0042}\067", b = "hi\z   there" }')
        self.assertEqual(val, {"a": "ABC", "b": "hithere"})

        ret = parse_lua_assignments("return { [1] = 'one', [2] = 'two' }")
        self.assertEqual(ret["__return__"], {1: "one", 2: "two"})

    def test_rejects_executable_lua_and_malformed_syntax(self) -> None:
        malicious_samples = [
            'os.execute("echo pwned")',
            'Evil = function() return 1 end',
            'Evil = loadstring("return 1")',
            'Evil = 1 + 2',
            'Evil = { [nil] = "bad" }',
            'Evil = { if = "keyword_key" }',
            'Evil = { a = "unterminated }',
            'Evil = { a = 1 ',
            'Evil = --[[ unterminated comment',
        ]
        for sample in malicious_samples:
            with self.subTest(sample=sample):
                with self.assertRaises(LuaParseError):
                    parse_lua_assignments(sample)

    def test_enforces_depth_token_entry_and_byte_limits(self) -> None:
        deep = "X = " + ("{" * 12) + ("}" * 12)
        with self.assertRaises(LuaParseError) as ctx_depth:
            parse_lua_assignments(deep, limits=LuaParserLimits(max_depth=6))
        self.assertIn("depth", str(ctx_depth.exception).lower())

        many_tokens = "X = { " + ", ".join(str(i) for i in range(50)) + " }"
        with self.assertRaises(LuaParseError) as ctx_tokens:
            parse_lua_assignments(many_tokens, limits=LuaParserLimits(max_tokens=20))
        self.assertIn("token", str(ctx_tokens.exception).lower())

        with self.assertRaises(LuaParseError) as ctx_entries:
            parse_lua_assignments(many_tokens, limits=LuaParserLimits(max_table_entries=10))
        self.assertIn("entry", str(ctx_entries.exception).lower())

        with self.assertRaises(LuaParseError) as ctx_bytes:
            parse_lua_assignments(many_tokens, limits=LuaParserLimits(max_bytes=16))
        self.assertIn("size", str(ctx_bytes.exception).lower())


class TestCorpusImporters(unittest.TestCase):
    def _table_row_counts(self, db: ProjectDatabase) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in sorted(db.list_tables()):
            row = db.fetchone(f"SELECT COUNT(*) AS cnt FROM {table}")
            counts[table] = int(row["cnt"]) if row is not None else 0
        return counts

    def test_importer_registry(self) -> None:
        self.assertEqual(
            list_importers(),
            ("cmangos_extract", "questie_lua", "savedvariables_lua", "voiceover_csv"),
        )
        self.assertIsInstance(get_importer("voiceover_csv"), VoiceOverCSVImporter)
        self.assertIsInstance(get_importer("cmangos_extract"), CMaNGOSExtractImporter)
        self.assertIsInstance(get_importer("questie_lua"), QuestieLuaImporter)
        self.assertIsInstance(get_importer("savedvariables_lua"), SavedVariablesImporter)
        with self.assertRaises(CorpusImportError):
            get_importer("nonexistent_adapter")

    def test_provenance_meta_requires_license_notes(self) -> None:
        with self.assertRaises(ProvenanceError):
            ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="test",
                upstream_revision="v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="   ",
            )

    def test_voiceover_csv_inspect_zero_writes_apply_and_dedup(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-vo", name="VoiceOver Slice")
            db.ensure_project(cfg, paths.root)
            store = ArtifactStore(paths.data_dir)
            engine = CorpusImportEngine(db, cfg.project_id, artifact_store=store)

            csv_path = fixture_path("vertical_slice", "voiceover_sample.csv")
            meta = ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="voiceover_vertical_slice",
                upstream_revision="synth-v1.0",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="100% original synthetic vertical-slice test fixture",
                source_url="local://fixtures/vertical_slice/voiceover_sample.csv",
            )

            before_counts = self._table_row_counts(db)
            inspect_report = engine.inspect("voiceover_csv", csv_path, meta)
            after_inspect_counts = self._table_row_counts(db)

            # Inspect must perform strictly ZERO DB writes and ZERO raw store writes
            self.assertEqual(before_counts, after_inspect_counts)
            self.assertEqual(list(paths.raw_dir.rglob("*")), [])

            self.assertEqual(inspect_report.npc_total, 20)
            self.assertEqual(inspect_report.npc_new, 20)
            self.assertEqual(inspect_report.utterance_total, 200)
            self.assertEqual(inspect_report.utterance_new, 200)
            self.assertEqual(inspect_report.utterance_duplicates_in_source, 0)
            self.assertEqual(inspect_report.utterance_duplicates_in_db, 0)
            self.assertEqual(len(inspect_report.conflicts), 0)
            self.assertEqual(
                inspect_report.counts_by_content_type,
                {"accept": 60, "complete": 60, "gossip": 20, "progress": 60},
            )

            # Apply transactionally
            apply_report = engine.apply("voiceover_csv", csv_path, meta)
            self.assertEqual(apply_report.npcs_inserted, 20)
            self.assertEqual(apply_report.utterances_inserted, 200)
            self.assertEqual(apply_report.utterances_deduplicated, 0)
            self.assertEqual(apply_report.conflicts_recorded, 0)
            self.assertEqual(apply_report.file_sha256, sha256_file(csv_path))
            self.assertIsNotNone(apply_report.raw_snapshot_rel_path)
            assert apply_report.raw_snapshot_rel_path is not None
            self.assertTrue(
                store.verify(apply_report.raw_snapshot_rel_path, apply_report.file_sha256)
            )

            # Verify corpus_source provenance persisted
            src_row = db.fetchone(
                "SELECT * FROM corpus_source WHERE id = ?", (apply_report.source_id,)
            )
            self.assertIsNotNone(src_row)
            assert src_row is not None
            self.assertEqual(src_row["import_sha256"], sha256_file(csv_path))
            self.assertEqual(src_row["adapter_id"], "voiceover_csv")
            self.assertEqual(src_row["upstream_revision"], "synth-v1.0")
            self.assertEqual(src_row["raw_snapshot_path"], apply_report.raw_snapshot_rel_path)

            # Verify identical greeting text from 2 distinct NPCs stays 2 distinct utterances
            greeting_rows = db.fetchall(
                "SELECT id, speaker_key, npc_id, raw_payload_json "
                "FROM utterance WHERE source_text = ?",
                ("Well met, traveler. Keep your blade sharp.",),
            )
            self.assertEqual(len(greeting_rows), 2)
            self.assertEqual(
                {str(r["speaker_key"]) for r in greeting_rows},
                {"classic_era:creature:1001", "classic_era:creature:1002"},
            )
            self.assertEqual(len({str(r["npc_id"]) for r in greeting_rows}), 2)
            # Raw payload preserved
            payload = json.loads(greeting_rows[0]["raw_payload_json"])
            self.assertIn("_row_number", payload)
            self.assertEqual(payload["source"], "gossip")

            # Re-importing the exact same CSV deduplicates all 200 utterances with 0 conflicts
            inspect_again = engine.inspect("voiceover_csv", csv_path, meta)
            self.assertEqual(inspect_again.npc_new, 0)
            self.assertEqual(inspect_again.npc_existing, 20)
            self.assertEqual(inspect_again.utterance_new, 0)
            self.assertEqual(inspect_again.utterance_duplicates_in_db, 200)
            self.assertEqual(len(inspect_again.conflicts), 0)

            apply_again = engine.apply("voiceover_csv", csv_path, meta)
            self.assertEqual(apply_again.npcs_inserted, 0)
            self.assertEqual(apply_again.utterances_inserted, 0)
            self.assertEqual(apply_again.utterances_deduplicated, 200)
            self.assertEqual(apply_again.conflicts_recorded, 0)

            total_utts = db.fetchone("SELECT COUNT(*) AS cnt FROM utterance")
            assert total_utts is not None
            self.assertEqual(int(total_utts["cnt"]), 200)

    def test_duplicate_rows_within_single_csv_deduplicate_while_distinct_flavors_stay_separate(
        self,
    ) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-dup", name="Dup & Flavor Scope")
            db.ensure_project(cfg, paths.root)
            engine = CorpusImportEngine(db, cfg.project_id)

            dup_csv = paths.root / "dup_sample.csv"
            dup_csv.write_text(
                "\n".join(
                    [
                        (
                            "source,quest,text,display_id,race,sex,name,type,id,"
                            "subname,faction,zone,archetype_hint"
                        ),
                        (
                            'accept,9901,"Hold the ridge, traveler.",30001,human,male,'
                            "Marshal Aldric Stonehelm,creature,1001,Osthaven Garrison,"
                            "Sunreach Watch,Osthaven,highland_commander"
                        ),
                        (
                            'accept,9901,"Hold the ridge, traveler.",30001,human,male,'
                            "Marshal Aldric Stonehelm,creature,1001,Osthaven Garrison,"
                            "Sunreach Watch,Osthaven,highland_commander"
                        ),
                        (
                            'gossip,,"Hold the ridge, traveler.",30002,human,female,'
                            "Captain Brenna Stormvale,creature,1002,Vanguard Officer,"
                            "Sunreach Watch,Osthaven,highland_commander"
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            meta_classic = ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="dup_classic",
                upstream_revision="v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Synthetic unit test CSV",
            )
            insp = engine.inspect("voiceover_csv", dup_csv, meta_classic)
            self.assertEqual(insp.utterance_total, 3)
            self.assertEqual(insp.utterance_new, 2)
            self.assertEqual(insp.utterance_duplicates_in_source, 1)

            rep_classic = engine.apply("voiceover_csv", dup_csv, meta_classic)
            self.assertEqual(rep_classic.utterances_inserted, 2)
            self.assertEqual(rep_classic.utterances_deduplicated, 1)

            # Same numeric NPC IDs imported under TBC Anniversary remain distinct entities
            meta_tbc = ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="dup_tbc",
                upstream_revision="v1",
                game_flavor=GameFlavor.TBC_ANNIVERSARY,
                locale="enUS",
                license_notes="Synthetic unit test CSV (TBC scope)",
            )
            rep_tbc = engine.apply("voiceover_csv", dup_csv, meta_tbc)
            self.assertEqual(rep_tbc.npcs_inserted, 2)
            self.assertEqual(rep_tbc.utterances_inserted, 2)
            self.assertEqual(rep_tbc.conflicts_recorded, 0)

            npc_count = db.fetchone("SELECT COUNT(*) AS cnt FROM npc")
            assert npc_count is not None
            self.assertEqual(int(npc_count["cnt"]), 4)

    def test_cmangos_questie_and_savedvariables_importers_standalone(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-all", name="All Adapters")
            db.ensure_project(cfg, paths.root)
            store = ArtifactStore(paths.data_dir)
            engine = CorpusImportEngine(db, cfg.project_id, artifact_store=store)

            # 1. CMaNGOS JSON extract
            cm_path = fixture_path("vertical_slice", "cmangos_extract_sample.json")
            cm_meta = ImportSourceMeta(
                adapter_id="cmangos_extract",
                source_name="cmangos_sample",
                upstream_revision="cmangos-synth-2026.12",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic CMaNGOS-shaped fixture",
            )
            before = self._table_row_counts(db)
            cm_insp = engine.inspect("cmangos_extract", cm_path, cm_meta)
            self.assertEqual(before, self._table_row_counts(db))
            self.assertEqual(cm_insp.npc_new, 5)  # 4 creatures + 1 gameobject
            self.assertEqual(cm_insp.utterance_new, 8)  # 5 quest lines + 2 gossip + 1 scripted
            self.assertEqual(
                cm_insp.counts_by_content_type,
                {"accept": 3, "complete": 1, "gossip": 2, "progress": 1, "scripted": 1},
            )
            cm_apply = engine.apply("cmangos_extract", cm_path, cm_meta)
            self.assertEqual(cm_apply.npcs_inserted, 5)
            self.assertEqual(cm_apply.utterances_inserted, 8)
            src_cm = db.fetchone(
                "SELECT copyright_notes FROM corpus_source WHERE id = ?",
                (cm_apply.source_id,),
            )
            assert src_cm is not None
            self.assertIn("GPL", str(src_cm["copyright_notes"]))

            # 2. Questie Lua supplement
            q_path = fixture_path("vertical_slice", "questie_supplement_sample.lua")
            q_meta = ImportSourceMeta(
                adapter_id="questie_lua",
                source_name="questie_sample",
                upstream_revision="questie-synth-2026.12",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic Questie-shaped Lua fixture",
            )
            before_q = self._table_row_counts(db)
            q_insp = engine.inspect("questie_lua", q_path, q_meta)
            self.assertEqual(before_q, self._table_row_counts(db))
            # 1004, 1019, 1023 are new named NPCs; 1013 is supplement-only
            # (unknown in this DB -> skipped with warning)
            self.assertEqual(q_insp.npc_new, 3)
            self.assertTrue(any("1013" in w for w in q_insp.warnings))
            q_apply = engine.apply("questie_lua", q_path, q_meta)
            self.assertEqual(q_apply.npcs_inserted, 3)

            # 3. SavedVariables Lua discovery capture
            sv_path = fixture_path("vertical_slice", "savedvariables_sample.lua")
            sv_meta = ImportSourceMeta(
                adapter_id="savedvariables_lua",
                source_name="savedvariables_sample",
                upstream_revision="sv-2026-12-20",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic SavedVariables discovery capture",
            )
            before_sv = self._table_row_counts(db)
            sv_insp = engine.inspect("savedvariables_lua", sv_path, sv_meta)
            self.assertEqual(before_sv, self._table_row_counts(db))
            self.assertEqual(sv_insp.utterance_new, 6)
            self.assertEqual(
                sv_insp.counts_by_content_type,
                {"accept": 1, "complete": 1, "gossip": 2, "item": 1, "object": 1},
            )
            self.assertEqual(
                sv_insp.extra_metadata["discovery_provenance"]["clientBuild"], "58185"
            )
            self.assertEqual(
                sv_insp.extra_metadata["discovery_provenance"]["realmName"], "Sunreach-TestRealm"
            )
            sv_apply = engine.apply("savedvariables_lua", sv_path, sv_meta)
            self.assertEqual(sv_apply.utterances_inserted, 6)
            # NPC 1001 already came from CMaNGOS with subname "Lord Commander of Osthaven"
            # while SavedVariables had "Osthaven Garrison" -> conflict preserved!
            self.assertEqual(sv_apply.conflicts_recorded, 1)

            sv_src = db.fetchone(
                "SELECT stats_json FROM corpus_source WHERE id = ?",
                (sv_apply.source_id,),
            )
            assert sv_src is not None
            sv_stats = json.loads(sv_src["stats_json"])
            self.assertEqual(
                sv_stats["extra_metadata"]["discovery_provenance"]["clientVersion"], "1.15.6"
            )

    def test_apply_rolls_back_atomically_on_mid_transaction_error(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-rb", name="Rollback Test")
            db.ensure_project(cfg, paths.root)
            engine = CorpusImportEngine(db, cfg.project_id)

            csv_path = fixture_path("vertical_slice", "voiceover_sample.csv")
            meta = ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="rollback_slice",
                upstream_revision="v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Synthetic rollback test",
            )

            # Force a mid-transaction failure by installing an abort trigger on utterance insert
            db.execute(
                """
                CREATE TRIGGER trg_fail_third_utterance
                BEFORE INSERT ON utterance
                WHEN (SELECT COUNT(*) FROM utterance) >= 2
                BEGIN
                    SELECT RAISE(ABORT, 'simulated mid-import failure');
                END;
                """
            )
            before = self._table_row_counts(db)
            with self.assertRaises(sqlite3.IntegrityError):
                engine.apply("voiceover_csv", csv_path, meta)

            # Zero partial rows in corpus_source, npc, or utterance!
            self.assertEqual(self._table_row_counts(db), before)


if __name__ == "__main__":
    unittest.main()
