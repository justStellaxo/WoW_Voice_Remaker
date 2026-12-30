"""Seeding culture voices, changing one accent, previews, invalidation and the overview."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest import mock

from tests.helpers import temp_dir
from tests.unit.test_speech_cultures import small_catalog
from wow_voice_remaker.domain import RecipeValidationError
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.voices.assignment import AssignmentResolver
from wow_voice_remaker.voices.cultures import CATALOG_FILE, SpeechCulture, load_catalog
from wow_voice_remaker.voices.registry import VoiceRegistry

SPEAKERS = """source,quest,text,id,name,locale,race,sex,faction,zone
accept,1,Hello there.,11,City Man,enUS,human,male,Stormwind,Elwynn Forest
accept,2,Hold the line.,12,Farm Woman,enUS,human,female,,Westfall
accept,3,Aye.,13,Dwarf Man,enUS,dwarf,male,Stormwind,Westfall
complete,3,Well done.,13,Dwarf Man,enUS,dwarf,male,Stormwind,Westfall
accept,4,Who am I?,14,Nobody,enUS,,,,Westfall
"""


class CultureWorkspace(unittest.TestCase):
    """A project with five lines whose speakers come from known places."""

    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("culture-casting-"))
        self.svc = self.enterContext(StudioService.init_project(self.tmp / "workspace"))
        source = self.tmp / "speakers.csv"
        source.write_text(SPEAKERS, encoding="utf-8")
        self.svc.apply_corpus("voiceover_csv", source)
        self._set_facts()
        self.catalog_file = self.tmp / "catalog.json"
        self.write(small_catalog())
        self.registry = VoiceRegistry(self.svc.db)

    def _set_facts(self) -> None:
        for entity_id, faction, zones in (
            (11, "Stormwind", ["Elwynn Forest"]), (12, None, ["Westfall"]),
            (13, "Stormwind", ["Westfall"]), (14, None, ["Westfall"]),
        ):
            self.svc.db.execute(
                "UPDATE npc SET faction = ?, zones_json = ? WHERE entity_id = ?",
                (faction, json.dumps(zones), entity_id),
            )

    def write(self, payload: dict[str, Any]) -> None:
        self.catalog_file.write_text(json.dumps(payload), encoding="utf-8")

    def seed(self, **options: Any) -> dict[str, Any]:
        return self.svc.seed_cultures(catalog_path=self.catalog_file, **options)

    def voice(self, slug: str) -> dict[str, Any]:
        found = self.registry.get_profile_by_slug(self.svc.project_id, f"culture.{slug}")
        assert found is not None
        return found

    def approve_all(self) -> None:
        for profile in self.svc.list_voice_profiles(status="draft"):
            self.svc.approve_voice_profile(profile["id"], "tester")

    def state(self) -> list[tuple[Any, ...]]:
        rows: list[tuple[Any, ...]] = []
        for table in ("voice_profile", "voice_assignment", "render_job"):
            rows += [tuple(r) for r in self.svc.db.fetchall(f"SELECT * FROM {table} ORDER BY id")]
        return rows

    def queue(self) -> dict[str, str]:
        """Build jobs and return speaker name -> job state."""
        self.svc.build_render_queue()
        return self.job_states()

    def job_states(self) -> dict[str, str]:
        return {
            f"{row['name']}/{row['content_type']}": row["state"]
            for row in self.svc.db.fetchall(
                """
                SELECT n.name, u.content_type, j.state FROM render_job j
                JOIN utterance_revision r ON r.id = j.utterance_revision_id
                JOIN utterance u ON u.id = r.utterance_id JOIN npc n ON n.id = u.npc_id
                ORDER BY j.created_at, j.rowid
                """
            )
        }


class CultureCastingTests(CultureWorkspace):
    def test_seeding_creates_drafts_that_share_the_accent_sentence(self) -> None:
        report = self.seed()
        self.assertEqual(len(report["created"]), 11)
        dwarf = self.voice("dwarf.male_1")
        self.assertEqual(dwarf["status"], "draft")
        self.assertEqual(
            dwarf["design_instruction"],
            "A rolling accent. Adult male. Character of dwarf.male_1.",
        )
        again = self.seed()
        self.assertEqual((again["created"], again["rules_added"]), ([], 0))
        self.assertEqual({p["status"] for p in self.svc.list_voice_profiles()}, {"draft"})

    def test_preview_changes_nothing(self) -> None:
        before = self.state()
        report = self.seed(preview=True)
        self.assertEqual((report["speakers_changed"], report["lines_changed"]), (3, 4))
        self.assertEqual(self.state(), before)
        self.assertFalse((self.svc.db.db_path.parent / CATALOG_FILE).exists())

    def test_only_cultures_in_use_receive_voices(self) -> None:
        self.seed(used_only=True)
        slugs = {p["slug"] for p in self.svc.list_voice_profiles()}
        self.assertIn("culture.human.farm.female_1", slugs)
        self.assertNotIn("culture.human.outlaw.male_1", slugs)
        self.assertNotIn("culture.human.male_1", slugs)
        with self.assertRaisesRegex(KeyError, "elf"):
            self.seed(cultures=["elf"])

    def test_one_accent_sentence_updates_its_voices_and_only_their_lines(self) -> None:
        self.seed()
        self.approve_all()
        self.svc.add_voice_assignment(
            "narrator", "narrator", self.voice("human.neutral_1")["id"]
        )
        self.svc.prepare_text()
        jobs = self.queue()
        self.assertEqual(len(jobs), 5)
        human = self.voice("human.city.male_1")

        preview = self.svc.set_culture_speech("dwarf", accent="A new accent.", preview=True)
        self.assertEqual((preview["speakers_changed"], preview["lines_changed"]), (1, 2))
        self.assertEqual(preview["lines_waiting_for_approval"], 2)
        self.assertEqual(self.job_states(), jobs)

        report = self.svc.set_culture_speech("dwarf", accent="A new accent.")
        self.assertEqual(
            sorted(report["updated"]), ["culture.dwarf.female_1", "culture.dwarf.male_1"]
        )
        self.assertEqual(report["jobs_cancelled"], 2)
        states = self.job_states()
        self.assertEqual({k for k, v in states.items() if v == "cancelled"},
                         {k for k in states if k.startswith("Dwarf Man")})
        dwarf = self.voice("dwarf.male_1")
        self.assertEqual((dwarf["version"], dwarf["status"]), (2, "draft"))
        self.assertEqual(
            dwarf["design_instruction"], "A new accent. Adult male. Character of dwarf.male_1."
        )
        self.assertEqual(self.voice("human.city.male_1")["id"], human["id"])
        # The rule still leads to the voice through its new version.
        self.assertEqual(
            self.svc.explain_culture("classic_era:creature:13")["voice"]["slug"],
            "culture.dwarf.male_1",
        )

    def test_children_follow_an_inherited_accent(self) -> None:
        self.seed()
        report = self.svc.set_culture_speech("human", accent="A brighter accent.")
        self.assertIn("culture.human.city.male_1", report["updated"])
        self.assertNotIn("culture.human.farm.female_1", report["updated"])
        self.assertEqual(self.voice("human.farm.female_1")["version"], 1)

    def test_auditions_with_the_old_accent_are_dropped(self) -> None:
        self.seed()
        dwarf = self.voice("dwarf.male_1")
        self.registry.bump_profile(dwarf["id"], reference_audio_sha256="a" * 64)
        # The rhythm is not part of the description, so it changes no voice.
        report = self.svc.set_culture_speech("dwarf", rhythm="Slower.")
        self.assertEqual((report["updated"], report["recordings_dropped"]), ([], []))
        report = self.svc.set_culture_speech("dwarf", accent="A new accent.")
        self.assertEqual(report["recordings_dropped"], ["culture.dwarf.male_1"])
        self.assertIsNone(self.voice("dwarf.male_1")["reference_audio_sha256"])

    def test_a_recording_that_is_the_accent_source_survives_new_sentences(self) -> None:
        self.seed()
        self.registry.bump_profile(
            self.voice("dwarf.male_1")["id"], reference_audio_sha256="a" * 64
        )
        kept = self.voice("dwarf.male_1")["id"]
        self.svc.set_culture_speech("dwarf", source="reference")
        report = self.svc.set_culture_speech("dwarf", accent="A new accent.")
        self.assertEqual(report["kept_recordings"], ["culture.dwarf.male_1"])
        self.assertEqual(self.voice("dwarf.male_1")["id"], kept)

    def test_voices_edited_by_the_user_stay_untouched(self) -> None:
        self.seed()
        self.registry.bump_profile(
            self.voice("dwarf.male_1")["id"], design_instruction="My own description."
        )
        report = self.svc.set_culture_speech("dwarf", accent="A new accent.")
        self.assertEqual(report["kept_edited"], ["culture.dwarf.male_1"])
        self.assertEqual(report["updated"], ["culture.dwarf.female_1"])
        self.assertEqual(
            self.voice("dwarf.male_1")["design_instruction"], "My own description."
        )

    def _with_old_descriptions(self) -> dict[str, str]:
        """Give the project the voices of an earlier version, approved and with render jobs."""
        with mock.patch.object(SpeechCulture, "design_prompt", SpeechCulture.old_design_prompt):
            self.seed()
        self.registry.bump_profile(
            self.voice("dwarf.male_1")["id"], reference_audio_sha256="a" * 64,
            reference_transcript="Aye.",
        )
        self.registry.bump_profile(
            self.voice("human.farm.female_1")["id"],
            design_instruction="My farmer. Way of speaking: A rural accent. Even pacing.",
        )
        self.approve_all()
        self.svc.add_voice_assignment(
            "narrator", "narrator", self.voice("human.neutral_1")["id"]
        )
        self.svc.prepare_text()
        return self.queue()

    def test_untouched_old_descriptions_take_the_new_form(self) -> None:
        jobs = self._with_old_descriptions()
        self.assertEqual(
            self.voice("human.city.male_1")["design_instruction"],
            "Character of human.city.male_1. Way of speaking: A plain accent. Even pacing.",
        )
        same = {name: self.voice(name) for name in ("dwarf.male_1", "human.farm.female_1")}
        before = self.state()
        preview = self.seed(preview=True)
        self.assertEqual(self.state(), before)
        report = self.seed()
        self.assertEqual(report, {**preview, "preview": False})
        self.assertEqual(len(report["reworded"]), 9)
        self.assertEqual(report["reworded"], report["updated"])
        self.assertEqual(report["kept_recordings"], ["culture.dwarf.male_1"])
        self.assertEqual(report["kept_edited"], ["culture.human.farm.female_1"])
        self.assertEqual(report["recordings_dropped"], [])
        city = self.voice("human.city.male_1")
        self.assertEqual((city["version"], city["status"]), (2, "draft"))
        self.assertEqual(
            city["design_instruction"],
            "A plain accent. Adult male. Character of human.city.male_1.",
        )
        # A recording and an edited description keep voice, approval and finished lines.
        for name, profile in same.items():
            self.assertEqual(self.voice(name), profile)
        cancelled = {k for k, v in self.job_states().items() if v == "cancelled"}
        self.assertEqual(cancelled, {k for k in jobs if k.startswith(("City Man", "Nobody"))})
        self.assertEqual(self.seed()["updated"], [])

    def test_an_accent_changes_old_descriptions_of_its_culture_only(self) -> None:
        self._with_old_descriptions()
        report = self.svc.set_culture_speech("dwarf", rhythm="Slower.")
        self.assertEqual(report["updated"], ["culture.dwarf.female_1"])
        self.assertEqual(report["kept_recordings"], ["culture.dwarf.male_1"])
        report = self.svc.set_culture_speech("dwarf", accent="A new accent.")
        self.assertEqual(report["updated"], ["culture.dwarf.female_1"])
        self.assertEqual(self.voice("human.city.male_1")["version"], 1)

    def test_rules_follow_the_catalog_but_respect_the_user(self) -> None:
        self.seed()
        resolver = AssignmentResolver(self.svc.db)
        off = f"{self.svc.project_id}/culture/human.city.male_2/any"
        resolver.deactivate_assignment(off)
        changed = small_catalog()
        changed["cultures"][4]["voices"].pop(0)
        self.write(changed)
        self.assertEqual(self.seed()["rules_removed"], 1)
        active = {rule["id"] for rule in resolver.list_assignments(self.svc.project_id)}
        self.assertNotIn(f"{self.svc.project_id}/culture/dwarf.male_1/any", active)
        self.write(small_catalog())
        self.seed()
        active = {rule["id"] for rule in resolver.list_assignments(self.svc.project_id)}
        self.assertIn(f"{self.svc.project_id}/culture/dwarf.male_1/any", active)
        self.assertNotIn(off, active)

    def test_the_project_keeps_its_catalog_until_told_otherwise(self) -> None:
        self.seed()
        self.assertTrue(self.svc.culture_overview()["newer_catalog_available"])
        self.assertEqual(self.svc.seed_cultures()["created"], [])
        self.assertEqual(len(self.svc.culture_overview()["cultures"]), 5)
        self.svc.seed_cultures(use_shipped=True, used_only=True)
        overview = self.svc.culture_overview()
        self.assertFalse(overview["newer_catalog_available"])
        self.assertEqual(len(overview["cultures"]), len(load_catalog().cultures))

    def test_a_broken_catalog_leaves_the_project_alone(self) -> None:
        self.seed()
        before = self.state()
        broken = small_catalog()
        broken["cultures"][4].pop("accent")
        self.write(broken)
        with self.assertRaises(RecipeValidationError):
            self.seed()
        with self.assertRaises(ValueError):
            self.svc.set_culture_speech("dwarf", accent="  ")
        with self.assertRaises(KeyError):
            self.svc.set_culture_speech("elf", accent="Any.")
        self.assertEqual(self.state(), before)

    def test_overview_counts_speakers_lines_voices_and_gaps(self) -> None:
        self.seed()
        self.registry.approve_profile(self.voice("human.farm.female_1")["id"], "tester")
        overview = self.svc.culture_overview()
        rows = {row["id"]: row for row in overview["cultures"]}
        self.assertEqual((rows["dwarf"]["npcs"], rows["dwarf"]["lines"]), (1, 2))
        self.assertEqual(rows["dwarf"]["lines_without_approved_voice"], 2)
        self.assertEqual(rows["human.farm"]["lines_without_approved_voice"], 0)
        self.assertEqual(
            (rows["human.farm"]["voices_created"], rows["human.farm"]["voices_approved"]), (1, 1)
        )
        (missing,) = overview["without_culture"]
        self.assertEqual((missing["reason"], missing["speakers"], missing["lines"]),
                         ("race_missing", 1, 1))
        self.assertEqual(missing["examples"][0]["name"], "Nobody")

    def test_imported_role_and_age_choose_among_the_voices_of_a_culture(self) -> None:
        extract = self.tmp / "extract.json"
        dwarf = {"race": "dwarf", "sex": "male"}
        extract.write_text(json.dumps({"creatures": [
            {"entry": 21, "name": "Old Dwarf", "age_band": "elderly", **dwarf},
            {"entry": 22, "name": "Dwarf Child", "age_band": "young", **dwarf},
            {"entry": 23, "name": "Dwarf Guard", "role": "guard", **dwarf},
            {"entry": 24, "name": "Dwarf Cook", "role": "cook", **dwarf},
        ]}), encoding="utf-8")
        self.svc.apply_corpus("cmangos_extract", extract)
        self.svc.seed_cultures(used_only=True)
        rules = {
            name: self.svc.explain_voice_assignment(f"classic_era:creature:{entry}").rule_id
            for entry, name in ((21, "elder"), (22, "young"), (23, "guard"), (24, "cook"))
        }
        self.assertIn("dwarf.male_elder", rules["elder"])
        self.assertIn("dwarf.male_young", rules["young"])
        self.assertRegex(rules["guard"], "dwarf.male_(1|martial)/")
        self.assertRegex(rules["cook"], "dwarf.male_(2|trade)/")

    def test_explanation_names_the_facts(self) -> None:
        self.seed()
        dwarf = self.svc.explain_culture("classic_era:creature:13")
        self.assertEqual((dwarf["culture_id"], dwarf["basis"]), ("dwarf", "race"))
        self.assertEqual(dwarf["facts"]["zones"], ["Westfall"])
        self.assertEqual(dwarf["voice"]["scope"], "culture")
        nobody = self.svc.explain_culture("classic_era:creature:14")
        self.assertEqual((nobody["culture_id"], nobody["voice"]), (None, None))
        for key, error in (("dwarf", ValueError), ("classic_era:creature:99", KeyError)):
            with self.assertRaises(error):
                self.svc.explain_culture(key)


if __name__ == "__main__":
    unittest.main()
