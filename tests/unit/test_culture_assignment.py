"""Choosing a voice by speech culture: precedence, fallbacks, spread and untouched projects."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from typing import Any
from unittest import mock

from tests.helpers import temp_dir
from tests.unit.test_speech_cultures import small_catalog
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    AssignmentScope,
    GameFlavor,
    ProfileStatus,
    ProjectConfig,
    canonical_json,
    utc_now_iso,
)
from wow_voice_remaker.voices.assignment import AssignmentResolutionError, AssignmentResolver
from wow_voice_remaker.voices.cultures import CATALOG_FILE
from wow_voice_remaker.voices.registry import VoiceRegistry

PROJECT = "proj-culture"


class CultureProject(unittest.TestCase):
    """A project with a small catalog of its own and helpers for speakers and rules."""

    def setUp(self) -> None:
        tmp = temp_dir(prefix="wvr_culture_")
        self.root = tmp.__enter__()
        self.addCleanup(tmp.__exit__, None, None, None)
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.addCleanup(self.db.close)
        self.db.migrate()
        self.db.ensure_project(
            ProjectConfig(
                project_id=PROJECT, name="Cultures", game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.root,
        )
        self.db.execute(
            """
            INSERT INTO corpus_source (
                id, project_id, adapter_id, source_name, upstream_revision, game_flavor,
                locale, import_sha256, license_notes, stats_json, imported_at
            ) VALUES ('src', ?, 'synthetic', 'synthetic', 'v1', 'classic_era', 'enUS',
                      'sha', 'Original synthetic test data', '{}', ?)
            """,
            (PROJECT, utc_now_iso()),
        )
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)
        self.write_catalog(small_catalog())
        self._next_npc = 1000

    def write_catalog(self, payload: dict[str, Any]) -> None:
        (self.root / CATALOG_FILE).write_text(json.dumps(payload), encoding="utf-8")

    def npc(
        self, race: str | None = "human", sex: str | None = "male", *, faction: str | None = None,
        zones: tuple[str, ...] = (), age: str | None = None, role: str | None = None,
        entity_type: str = "creature", **meta: Any,
    ) -> str:
        self._next_npc += 1
        npc_id = f"npc-{self._next_npc}"
        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale, name, race, sex,
                faction, zones_json, factual_meta_json, inferred_brief_json, source_id
            ) VALUES (?, ?, 'classic_era', ?, ?, 'enUS', ?, ?, ?, ?, ?, ?, ?, 'src')
            """,
            (
                npc_id, PROJECT, entity_type, self._next_npc, f"Speaker {self._next_npc}", race,
                sex, faction, canonical_json(list(zones)), canonical_json(meta),
                canonical_json({"age_band": age, "role": role}),
            ),
        )
        return npc_id

    def profile(self, slug: str) -> str:
        return str(self.registry.create_profile(
            PROJECT, slug=slug, display_name=slug, rights_status="original_design",
            consent_notes="Original synthetic voice.", design_instruction=f"Voice {slug}.",
            status=ProfileStatus.APPROVED, reviewed_by="tester",
        )["id"])

    def rule(self, scope: AssignmentScope, key: str, slug: str) -> str:
        profile_id = self.profile(slug)
        self.resolver.add_assignment(PROJECT, scope, key, profile_id)
        return profile_id

    def slug(self, npc_id: str) -> str:
        resolution = self.resolver.resolve_npc(PROJECT, npc_id)
        return str(self.registry.require_profile(resolution.voice_profile_id)["slug"])


class TestCultureTier(CultureProject):
    def test_culture_beats_generic_rules_but_not_named_ones(self) -> None:
        self.rule(AssignmentScope.NARRATOR, "narrator", "narrator")
        self.rule(AssignmentScope.RACE_SEX_BASELINE, "human:male", "baseline")
        self.rule(AssignmentScope.ARCHETYPE, "human:male:adult:guard", "archetype")
        npc_id = self.npc(zones=("Westfall",), age="adult", role="guard")
        self.assertEqual(self.slug(npc_id), "archetype")

        self.rule(AssignmentScope.CULTURE, "human.farm:male", "farm")
        resolution = self.resolver.resolve_npc(PROJECT, npc_id)
        self.assertEqual(resolution.winning_scope, AssignmentScope.CULTURE)
        self.assertEqual(self.slug(npc_id), "farm")
        self.assertIn("zone 'Westfall'", resolution.explanation)

        name = str(self.db.fetchone("SELECT name FROM npc WHERE id = ?", (npc_id,))["name"])
        self.rule(AssignmentScope.NAMED_OVERRIDE, name, "named")
        self.assertEqual(self.slug(npc_id), "named")
        self.rule(AssignmentScope.EXACT_NPC, f"classic_era:creature:{self._next_npc}", "exact")
        self.assertEqual(self.slug(npc_id), "exact")

    def test_dwarf_in_westfall_keeps_the_dwarf_voice(self) -> None:
        self.rule(AssignmentScope.CULTURE, "human.farm:male", "farm")
        self.rule(AssignmentScope.CULTURE, "dwarf:male", "dwarf")
        self.assertEqual(self.slug(self.npc("dwarf", zones=("Westfall",))), "dwarf")

    def test_missing_race_uses_the_generic_rules_and_never_the_zone(self) -> None:
        self.rule(AssignmentScope.NARRATOR, "narrator", "narrator")
        self.rule(AssignmentScope.CULTURE, "human.farm:male", "farm")
        self.assertEqual(self.slug(self.npc(None, zones=("Westfall",))), "narrator")
        self.assertEqual(self.slug(self.npc(entity_type="gameobject")), "narrator")

    def test_missing_sex_only_uses_a_neutral_voice(self) -> None:
        self.rule(AssignmentScope.NARRATOR, "narrator", "narrator")
        self.rule(AssignmentScope.CULTURE, "human:male", "man")
        npc_id = self.npc(sex=None)
        self.assertEqual(self.slug(npc_id), "narrator")
        self.rule(AssignmentScope.CULTURE, "human:neutral", "neutral")
        self.assertEqual(self.slug(npc_id), "neutral")
        self.assertIn("without a known", self.resolver.resolve_npc(PROJECT, npc_id).explanation)

    def test_age_and_role_narrow_the_choice(self) -> None:
        self.rule(AssignmentScope.CULTURE, "human.city:male", "any")
        self.rule(AssignmentScope.CULTURE, "human.city:male:*:martial", "guard")
        self.rule(AssignmentScope.CULTURE, "human.city:male:elderly:*", "elder")

        def city(**traits: str) -> str:
            return self.slug(self.npc(faction="Stormwind", **traits))

        self.assertEqual(city(), "any")
        self.assertEqual(city(age="adult", role="guard"), "guard")
        self.assertEqual(city(age="elderly", role="guard"), "elder")
        self.assertEqual(city(age="elderly", role="merchant"), "elder")
        self.assertEqual(city(age="young", role="merchant"), "any")

    def test_a_culture_without_a_fitting_voice_uses_the_more_general_one(self) -> None:
        self.rule(AssignmentScope.CULTURE, "human:male", "man")
        self.rule(AssignmentScope.CULTURE, "human.farm:female", "farm_woman")
        npc_id = self.npc(faction="Defias Brotherhood")
        self.assertEqual(self.slug(npc_id), "man")
        self.assertIn("no voice there yet, using 'human'",
                      self.resolver.resolve_npc(PROJECT, npc_id).explanation)
        self.assertEqual(self.slug(self.npc(sex="female", faction="Defias Brotherhood")),
                         "farm_woman")

    def test_subzone_from_the_source_is_used(self) -> None:
        self.rule(AssignmentScope.CULTURE, "human.city:male", "city")
        self.rule(AssignmentScope.CULTURE, "human.farm:male", "farm")
        self.assertEqual(self.slug(self.npc(zones=("Westfall",))), "farm")
        self.assertEqual(self.slug(self.npc(zones=("Westfall",), subzone="Harbor Camp")), "city")
        self.assertEqual(
            self.slug(self.npc(zones=("Westfall",), subzones=["Harbor Camp"])), "city"
        )

    def test_speakers_spread_and_stay_when_a_voice_is_added(self) -> None:
        for index in range(3):
            self.rule(AssignmentScope.CULTURE, "human:male", f"man{index}")
        speakers = [self.npc() for _ in range(120)]
        before = {npc_id: self.slug(npc_id) for npc_id in speakers}
        self.assertGreater(min(Counter(before.values()).values()), 20)
        self.rule(AssignmentScope.CULTURE, "human:male", "man3")
        after = {npc_id: self.slug(npc_id) for npc_id in speakers}
        moved = [npc_id for npc_id in speakers if before[npc_id] != after[npc_id]]
        self.assertTrue(moved)
        self.assertEqual({after[npc_id] for npc_id in moved}, {"man3"})

    def test_a_rejected_voice_hands_its_speakers_to_the_others(self) -> None:
        rejected = self.rule(AssignmentScope.CULTURE, "human:male", "rejected")
        speakers = [self.npc() for _ in range(5)]
        self.rule(AssignmentScope.CULTURE, "human:male", "kept")
        self.registry.retire_profile(rejected)
        self.assertEqual({self.slug(npc_id) for npc_id in speakers}, {"kept"})

    def test_projects_without_culture_rules_never_read_the_catalog(self) -> None:
        self.rule(AssignmentScope.RACE_SEX_BASELINE, "human:male", "baseline")
        npc_id = self.npc(zones=("Westfall",))
        with mock.patch(
            "wow_voice_remaker.voices.assignment.load_project_catalog", side_effect=AssertionError
        ):
            self.assertEqual(self.slug(npc_id), "baseline")
            with self.assertRaises(AssignmentResolutionError):
                self.resolver.resolve_npc(PROJECT, self.npc("orc"))

    def test_batches_read_the_catalog_and_rules_once(self) -> None:
        self.rule(AssignmentScope.CULTURE, "human:male", "man")
        speakers = [self.npc() for _ in range(30)]
        batch = self.resolver.for_batch(PROJECT)
        from wow_voice_remaker.voices import assignment

        with mock.patch.object(
            assignment, "load_project_catalog", wraps=assignment.load_project_catalog
        ) as load:
            for npc_id in speakers:
                batch.resolve_npc(PROJECT, npc_id)
        self.assertEqual(load.call_count, 1)

    def test_scope_keys_are_checked(self) -> None:
        profile_id = self.profile("any")
        for key in ("human", "human:other", "human:male:adult", ":male"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.resolver.add_assignment(PROJECT, AssignmentScope.CULTURE, key, profile_id)
        self.resolver.add_assignment(PROJECT, "culture", "Human.City:M:Any:*", profile_id)
        row = self.db.fetchone("SELECT scope_key FROM voice_assignment")
        self.assertEqual(row["scope_key"], "human.city:male:*:*")


if __name__ == "__main__":
    unittest.main()
