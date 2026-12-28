"""Layer 1 unit tests for 5-tier deterministic fallback voice assignment resolution."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import recipe_path, temp_dir
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    AssignmentScope,
    CreationMethod,
    GameFlavor,
    ProfileStatus,
    ProjectConfig,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.voices.assignment import (
    AssignmentResolutionError,
    AssignmentResolver,
)
from wow_voice_remaker.voices.registry import VoiceRegistry


class TestVoiceAssignment(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = temp_dir(prefix="wvr_vasgn_")
        self.root: Path = self._tmp.__enter__()
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-assign",
                name="Assignment Test",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.root,
        )
        self.source_id = "src-synthetic"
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
                "Original synthetic test data",
                "{}",
                utc_now_iso(),
            ),
        )
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.__exit__(None, None, None)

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
        factual_meta: dict[str, Any] | None = None,
    ) -> str:
        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale,
                name, race, sex, factual_meta_json, inferred_brief_json, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                json.dumps(factual_meta) if factual_meta is not None else None,
                json.dumps(inferred_brief) if inferred_brief is not None else None,
                self.source_id,
            ),
        )
        return npc_id

    def _make_profile(self, slug: str, *, display_name: str | None = None) -> dict[str, Any]:
        return self.registry.create_profile(
            self.project_id,
            slug=slug,
            display_name=display_name or slug.replace("_", " ").title(),
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic voice profile for testing.",
            design_instruction=f"Original fantasy voice for {slug}.",
            status=ProfileStatus.APPROVED,
            reviewed_by="tester",
        )

    def test_all_five_precedence_tiers_in_strict_order(self) -> None:
        p_exact = self._make_profile("exact_marshal")
        p_named = self._make_profile("named_marshal")
        p_arch = self._make_profile("arch_human_cmdr")
        p_base = self._make_profile("base_human_m")
        p_narr = self._make_profile("narrator_default")

        # Register all 5 tiers; intentionally give lower tiers better priority numbers
        # to prove tier precedence ALWAYS dominates raw priority across tiers.
        self.resolver.add_assignment(
            self.project_id, AssignmentScope.NARRATOR, "narrator", p_narr["id"], priority=1
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.RACE_SEX_BASELINE,
            "human:male",
            p_base["id"],
            priority=2,
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:military_commander",
            p_arch["id"],
            priority=3,
        )
        r_named = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.NAMED_OVERRIDE,
            "Marshal Aldric Stonehelm",
            p_named["id"],
            priority=4,
        )
        r_exact = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:1001",
            p_exact["id"],
            priority=999,
        )

        # NPC 1001 has full traits + matches exact_npc
        self._insert_npc(
            "npc-1001",
            1001,
            "Marshal Aldric Stonehelm",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        # Tier 1: exact_npc wins
        res1 = self.resolver.resolve_npc(self.project_id, "npc-1001")
        self.assertEqual(res1.winning_scope, AssignmentScope.EXACT_NPC)
        self.assertEqual(res1.voice_profile_id, p_exact["id"])
        self.assertEqual(res1.rule_id, r_exact)
        self.assertEqual(res1.speaker_key, "classic_era:creature:1001")

        # Deactivate exact_npc -> Tier 2: named_override wins
        self.resolver.deactivate_assignment(r_exact)
        res2 = self.resolver.resolve_npc(self.project_id, "npc-1001")
        self.assertEqual(res2.winning_scope, AssignmentScope.NAMED_OVERRIDE)
        self.assertEqual(res2.voice_profile_id, p_named["id"])
        self.assertEqual(res2.rule_id, r_named)

        # Deactivate named_override -> Tier 3: archetype wins (via inferred_brief_json)
        self.resolver.deactivate_assignment(r_named)
        res3 = self.resolver.resolve_npc(self.project_id, "npc-1001")
        self.assertEqual(res3.winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(res3.voice_profile_id, p_arch["id"])

        # NPC 1002 has race/sex only (no brief) -> Tier 4: race_sex_baseline wins
        self._insert_npc("npc-1002", 1002, "Watchman Garrick", race="Human", sex="M")
        res4 = self.resolver.resolve_npc(self.project_id, "npc-1002")
        self.assertEqual(res4.winning_scope, AssignmentScope.RACE_SEX_BASELINE)
        self.assertEqual(res4.voice_profile_id, p_base["id"])

        # NPC 1003 has unmatched role -> Tier 4: race_sex_baseline wins
        self._insert_npc(
            "npc-1003",
            1003,
            "Miller Rowan",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "baker"},
        )
        res4b = self.resolver.resolve_npc(self.project_id, "npc-1003")
        self.assertEqual(res4b.winning_scope, AssignmentScope.RACE_SEX_BASELINE)
        self.assertEqual(res4b.voice_profile_id, p_base["id"])

        # NPC 1004 has missing race/sex (object plaque) -> Tier 5: narrator fallback
        self._insert_npc(
            "npc-1004",
            1004,
            "Weathered Stone Plaque",
            entity_type="gameobject",
            race=None,
            sex=None,
        )
        res5 = self.resolver.resolve_npc(self.project_id, "npc-1004")
        self.assertEqual(res5.winning_scope, AssignmentScope.NARRATOR)
        self.assertEqual(res5.voice_profile_id, p_narr["id"])

    def test_partial_archetype_wildcards_and_specificity_order(self) -> None:
        p_exact4 = self._make_profile("dwarf_elder_smith")
        p_race_sex_role = self._make_profile("dwarf_any_age_smith")
        p_any_race_smith = self._make_profile("any_race_adult_smith")
        p_base = self._make_profile("dwarf_male_base")
        p_narr = self._make_profile("narrator")

        self.resolver.add_assignment(
            self.project_id, AssignmentScope.NARRATOR, "narrator", p_narr["id"]
        )
        self.resolver.add_assignment(
            self.project_id, AssignmentScope.RACE_SEX_BASELINE, "dwarf:male", p_base["id"]
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "*:male:adult:blacksmith",
            p_any_race_smith["id"],
            priority=10,
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "dwarf:male:*:blacksmith",
            p_race_sex_role["id"],
            priority=50,
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "dwarf:male:elderly:blacksmith",
            p_exact4["id"],
            priority=90,
        )

        # Exact 4-part match beats both wildcards even with higher priority number
        self._insert_npc(
            "npc-elder-dwarf",
            2001,
            "Borin Deepforge",
            race="dwarf",
            sex="male",
            inferred_brief={"age_band": "elderly", "role": "blacksmith"},
        )
        res_exact = self.resolver.resolve_npc(self.project_id, "npc-elder-dwarf")
        self.assertEqual(res_exact.winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(res_exact.voice_profile_id, p_exact4["id"])

        # Adult dwarf blacksmith matches {race}:{sex}:*:{role} over *:{sex}:{age_band}:{role}
        self._insert_npc(
            "npc-adult-dwarf",
            2002,
            "Krag Stoneanvil",
            race="dwarf",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "blacksmith"},
        )
        res_rsr = self.resolver.resolve_npc(self.project_id, "npc-adult-dwarf")
        self.assertEqual(res_rsr.winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(res_rsr.voice_profile_id, p_race_sex_role["id"])

        # Adult human blacksmith matches *:{sex}:{age_band}:{role}
        self._insert_npc(
            "npc-adult-human",
            2003,
            "Smith Halden",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "blacksmith"},
        )
        res_any_race = self.resolver.resolve_npc(self.project_id, "npc-adult-human")
        self.assertEqual(res_any_race.winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(res_any_race.voice_profile_id, p_any_race_smith["id"])

    def test_deterministic_tie_breaking_same_priority(self) -> None:
        p_a = self._make_profile("guard_variant_a")
        p_b = self._make_profile("guard_variant_b")
        p_c = self._make_profile("guard_variant_c")

        r_a = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:guard",
            p_a["id"],
            priority=50,
            assignment_id="asgn-guard-a",
        )
        r_b = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:guard",
            p_b["id"],
            priority=50,
            assignment_id="asgn-guard-b",
        )
        r_c = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:guard",
            p_c["id"],
            priority=50,
            assignment_id="asgn-guard-c",
        )

        self._insert_npc(
            "npc-guard-1",
            3001,
            "Gate Guard",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "guard"},
        )
        speaker_key = "classic_era:creature:3001"
        expected_rule = min(
            [r_a, r_b, r_c],
            key=lambda rid: sha256_text(f"{speaker_key}:{rid}"),
        )
        expected_profile = {r_a: p_a["id"], r_b: p_b["id"], r_c: p_c["id"]}[expected_rule]

        # Repeated resolutions never drift
        for _ in range(5):
            res = self.resolver.resolve_npc(self.project_id, "npc-guard-1")
            self.assertEqual(res.rule_id, expected_rule)
            self.assertEqual(res.voice_profile_id, expected_profile)

        # Adding a higher-precedence (lower priority int) rule overrides the tie deterministically
        p_priority = self._make_profile("guard_priority_winner")
        r_prio = self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:guard",
            p_priority["id"],
            priority=20,
            assignment_id="asgn-guard-top",
        )
        res_top = self.resolver.resolve_npc(self.project_id, "npc-guard-1")
        self.assertEqual(res_top.rule_id, r_prio)
        self.assertEqual(res_top.voice_profile_id, p_priority["id"])

    def test_retired_profile_follows_replacement_lineage_and_flags_dead_ends(self) -> None:
        v1 = self._make_profile("apothecary_voice")
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:4001",
            v1["id"],
        )
        self._insert_npc("npc-4001", 4001, "Apothecary Selene Ashveil", race="undead", sex="female")

        # Bump v1 -> v2 -> v3 retiring prior versions
        v2 = self.registry.bump_profile(
            v1["id"],
            retire_previous=True,
            design_instruction="Cool breathy alchemist v2.",
        )
        v3 = self.registry.bump_profile(
            v2["id"],
            retire_previous=True,
            design_instruction="Cool breathy alchemist v3.",
        )
        self.registry.approve_profile(v3["id"], reviewed_by="director")

        res = self.resolver.resolve_npc(self.project_id, "npc-4001")
        self.assertEqual(res.voice_profile_id, v3["id"])
        self.assertEqual(res.original_profile_id, v1["id"])
        self.assertEqual(res.lineage, (v1["id"], v2["id"], v3["id"]))
        self.assertFalse(res.needs_reassignment)
        self.assertIn(v1["id"], res.explanation)
        self.assertIn(v3["id"], res.explanation)

        # Now retire v3 with NO replacement -> flagged explicitly for reassignment
        self.registry.retire_profile(v3["id"], replaced_by_profile_id=None)
        res_dead = self.resolver.resolve_npc(self.project_id, "npc-4001")
        self.assertTrue(res_dead.needs_reassignment)
        self.assertEqual(res_dead.voice_profile_id, v3["id"])
        self.assertIn("requires reassignment", res_dead.explanation.lower())

    def test_seeded_catalog_resolves_vertical_slice_and_all_npcs(self) -> None:
        self.registry.seed_archetype_profiles(
            self.project_id,
            recipe_path("archetypes.json"),
            auto_approve=True,
        )

        self._insert_npc(
            "npc-vs-1",
            5001,
            "Marshal Aldric Stonehelm",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        self._insert_npc(
            "npc-vs-2",
            5002,
            "Archivist Lyra Dawnweaver",
            race="High Elf",
            sex="Female",
            inferred_brief={"age_band": "adult", "role": "scholar"},
        )
        self._insert_npc(
            "npc-vs-3",
            5003,
            "Sentinel Thalor Mistblade",
            race="Night Elf",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "scout"},
        )
        self._insert_npc(
            "npc-vs-4",
            5004,
            "Generic Elven Traveler",
            race="elf",
            sex="female",
        )
        self._insert_npc(
            "npc-vs-5",
            5005,
            "Ancient Obelisk",
            entity_type="gameobject",
            race=None,
            sex=None,
        )

        resolutions = self.resolver.resolve_all_npcs(self.project_id)
        self.assertEqual(len(resolutions), 5)
        by_npc = {r.npc_id: r for r in resolutions}

        self.assertEqual(by_npc["npc-vs-1"].winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(
            self.registry.require_profile(by_npc["npc-vs-1"].voice_profile_id)["archetype_id"],
            "human_commander_adult_m",
        )
        self.assertEqual(by_npc["npc-vs-2"].winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(
            self.registry.require_profile(by_npc["npc-vs-2"].voice_profile_id)["archetype_id"],
            "high_elf_scholar_adult_f",
        )
        self.assertEqual(by_npc["npc-vs-3"].winning_scope, AssignmentScope.ARCHETYPE)
        self.assertEqual(
            self.registry.require_profile(by_npc["npc-vs-3"].voice_profile_id)["archetype_id"],
            "night_elf_scout_adult_m",
        )
        self.assertEqual(by_npc["npc-vs-4"].winning_scope, AssignmentScope.RACE_SEX_BASELINE)
        self.assertEqual(by_npc["npc-vs-5"].winning_scope, AssignmentScope.NARRATOR)
        self.assertEqual(
            self.registry.require_profile(by_npc["npc-vs-5"].voice_profile_id)["archetype_id"],
            "chronicle_narrator_adult_n",
        )

    def test_no_matching_rules_raises_assignment_resolution_error(self) -> None:
        self._insert_npc("npc-lonely", 9999, "Unassigned Wanderer", race=None, sex=None)
        with self.assertRaises(AssignmentResolutionError):
            self.resolver.resolve_npc(self.project_id, "npc-lonely")


if __name__ == "__main__":
    unittest.main()
