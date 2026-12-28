"""TBC slice: scoped imports, casting, pronunciation, synthetic audio and both client exports."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tests.helpers import fixture_path, temp_dir
from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import AssignmentScope
from wow_voice_remaker.services import StudioService


def _tbc(name: str) -> Path:
    return fixture_path("tbc_slice", name)


def _import_tbc(svc: StudioService) -> tuple[str, str]:
    csv = svc.apply_corpus("voiceover_csv", _tbc("voiceover_tbc_sample.csv"))
    extract = svc.apply_corpus("cmangos_extract", _tbc("cmangos_tbc_extract_sample.json"))
    return csv.source_id, extract.source_id


class TestTBCSlice(unittest.TestCase):
    def test_reused_ids_stay_separate_and_only_real_differences_conflict(self) -> None:
        with temp_dir("wvr_tbc_ids_") as tmp, StudioService.init_project(
            tmp / "studio", name="TBC", game_flavor="tbc_anniversary"
        ) as svc:
            vanilla = svc.apply_corpus(
                "voiceover_csv", fixture_path("vertical_slice", "voiceover_sample.csv"),
                game_flavor="classic_era",
            )
            svc.import_display_model_map(fixture_path("vertical_slice", "display_model_map.json"))
            csv_id, extract_id = _import_tbc(svc)

            conflicts = {(c.canonical_key, c.field_name): c for c in svc.list_conflicts()}
            subname = ("tbc_anniversary:creature:2101|enUS", "subname")
            reward = (
                "tbc_anniversary|enUS|complete|quest:9101|tbc_anniversary:creature:1001",
                "source_text",
            )
            # Spelling "Blood Elf" as "blood_elf" or female as "F" is no contradiction.
            self.assertEqual(set(conflicts), {subname, reward})

            svc.resolve_conflict(conflicts[reward].id, extract_id, "reviewer")
            svc.resolve_conflict(conflicts[subname].id, csv_id, "reviewer")
            rows = svc.db.fetchall(
                "SELECT game_flavor, effective_source_text AS text, effective_source_id AS source "
                "FROM effective_utterance WHERE source_identifier = 'quest:9101' "
                "AND content_type = 'complete' AND speaker_key LIKE '%:creature:1001'"
            )
            texts = {row["game_flavor"]: row for row in rows}
            self.assertIn("we owe them a lamp", texts["tbc_anniversary"]["text"])
            self.assertIn("Osthaven lighthouse", texts["classic_era"]["text"])
            self.assertEqual(texts["classic_era"]["source"], vanilla.source_id)

            names = {
                row["game_flavor"]: (row["name"], row["race"])
                for row in svc.db.fetchall("SELECT * FROM npc WHERE entity_id = 1001")
            }
            self.assertEqual(names, {
                "classic_era": ("Marshal Aldric Stonehelm", "human"),
                "tbc_anniversary": ("Loremaster Ilverane", "blood_elf"),
            })

            # Model 30001 is a human man in the Vanilla map and a draenei woman in this one.
            svc.import_display_model_map(_tbc("display_model_map_tbc.json"))
            cook = svc.db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 2104")
            self.assertEqual(tuple(cook), ("draenei", "female"))

            tbc = svc.coverage_report()
            classic = svc.coverage_report(game_flavor="classic_era")
            self.assertEqual((tbc.total_utterances, tbc.resolved_conflicts), (14, 2))
            self.assertEqual((classic.total_utterances, classic.resolved_conflicts), (200, 0))

    def test_both_tbc_clients_receive_a_validated_module(self) -> None:
        for flavor, adapter_id, module_name in (
            ("tbc_anniversary", "tbc_anniversary_voiceover", "AI_VoiceOverData_TBC"),
            ("legacy_2_4_3", "legacy_2_4_3", "AI_VoiceOverData_Legacy243"),
        ):
            with self.subTest(flavor=flavor), temp_dir("wvr_tbc_") as tmp, (
                StudioService.init_project(tmp / "studio", name="TBC", game_flavor=flavor)
            ) as svc:
                csv_id, _ = _import_tbc(svc)
                for conflict in svc.list_conflicts():
                    svc.resolve_conflict(conflict.id, csv_id, "reviewer")
                svc.import_display_model_map(
                    _tbc("display_model_map_tbc.json"), game_flavor=flavor
                )
                self._check_casting(svc, flavor)
                self._check_pronunciation(svc)

                svc.build_render_queue(only_approved_revisions=True)
                svc.run_render_queue()
                self.assertEqual(svc.master_succeeded_jobs(max_workers=2)["mastered_count"], 14)
                svc.run_qc()
                svc.approve_passing_artifacts("reviewer")
                built = svc.build_export()

                self.assertEqual(built["adapter_id"], adapter_id)
                self.assertEqual(built["module_name"], module_name)
                self.assertEqual(
                    (built["exported_count"], built["build_completeness"]), (14, "complete")
                )
                self._check_lookup(Path(built["staging_dir"]), flavor)
                receipt = svc.install_export(built["build_id"], tmp / "Interface" / "AddOns")
                self.assertTrue((Path(receipt.installed_path) / f"{module_name}.toc").is_file())

    def _check_casting(self, svc: StudioService, flavor: str) -> None:
        svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
        slugs = {p["id"]: p["slug"] for p in svc.list_voice_profiles()}
        cast = {
            int(r.speaker_key.rsplit(":", 1)[1]): (r.winning_scope, slugs[r.voice_profile_id])
            for r in svc.assign_voices()
        }
        baseline = AssignmentScope.RACE_SEX_BASELINE
        self.assertEqual(cast[1001], (baseline, "blood_elf_mage_adult_m"))
        self.assertEqual(cast[2101], (baseline, "draenei_priest_adult_m"))
        self.assertEqual(cast[2102], (baseline, "draenei_blacksmith_adult_f"))
        self.assertEqual(cast[2103], (baseline, "blood_elf_rogue_young_f"))
        self.assertEqual(cast[2104], (baseline, "draenei_blacksmith_adult_f"))
        self.assertEqual(cast[3001][0], AssignmentScope.NARRATOR)
        row = svc.db.fetchone(
            "SELECT faction, zones_json FROM npc WHERE game_flavor = ? AND entity_id = 1001",
            (flavor,),
        )
        self.assertEqual(row["faction"], "Emberlight Covenant")
        self.assertEqual(json.loads(row["zones_json"]), ["Quor'Thalan", "Shal'Veyra"])

    def _check_pronunciation(self, svc: StudioService) -> None:
        svc.import_pronunciations(_tbc("pronunciations_tbc.json"))
        svc.prepare_text(auto_approve_deterministic=True, reviewed_by="reviewer")
        spoken = " ".join(row["latest_spoken_text"] for row in svc.list_utterances())
        for name in ("Quor'Thalan", "Veyra", "Umbral", "Azurewake", "Orsuun", "$"):
            self.assertNotIn(name, spoken)
        # Possessives and a curly apostrophe in the source use the same entry.
        self.assertIn("Shahl Vay-rah's towers", spoken)
        self.assertIn("Shahl Vay-rah is a long walk", spoken)

    def _check_lookup(self, staging: Path, flavor: str) -> None:
        text = (staging / "generated" / "lookup-data.lua").read_text(encoding="utf-8")
        (table,) = parse_lua_assignments(text).values()
        player = table["player"]
        self.assertEqual(player["ItemNameLookupByItemID"], {3101: "Wax-Sealed Letter"})
        # A quest giver absent from every source stays unnamed instead of exposing its key.
        self.assertEqual(player["NPCIDLookupByQuestID"][9204], 2199)
        self.assertNotIn(2199, player["NPCNameLookupByNPCID"])
        self.assertNotIn(f"{flavor}:", json.dumps(player))
        self.assertEqual(
            player["QuestIDLookup"]["accept"]["Glass Under Umbral Shelf"],
            {"Lampwright Orsuun": 9201, "Maruun the Tinsmith": 9202},
        )


if __name__ == "__main__":
    unittest.main()
