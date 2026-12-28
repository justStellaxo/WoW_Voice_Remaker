"""Layer 1 unit tests for archetype catalog, VoiceRegistry, provenance gate, and lineage."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tests.helpers import recipe_path, temp_dir
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    AssignmentScope,
    CreationMethod,
    GameFlavor,
    ProfileStatus,
    ProjectConfig,
    ProvenanceError,
    RecipeValidationError,
    sha256_text,
)
from wow_voice_remaker.recipes.registry import load_archetypes
from wow_voice_remaker.voices.registry import (
    DELIVERY_ANCHOR_LABELS,
    VoiceLineageError,
    VoiceRegistry,
    compute_profile_revision_hash,
    load_archetypes_catalog,
)

EXPECTED_RACES = {
    "human",
    "dwarf",
    "high_elf",
    "night_elf",
    "gnome",
    "orc",
    "troll",
    "undead",
    "tauren",
    "blood_elf",
    "draenei",
    "goblin",
    "any",
}
EXPECTED_SEXES = {"male", "female", "neutral"}
EXPECTED_AGE_BANDS = {"young", "adult", "elderly"}
EXPECTED_ROLES = {
    "military_commander",
    "scholar",
    "merchant",
    "blacksmith",
    "apothecary",
    "tinker",
    "scout",
    "priest",
    "mage",
    "innkeeper",
    "guard",
    "noble",
    "rogue",
    "narrator",
}
EXPECTED_PITCHES = {"low", "mid", "high"}
EXPECTED_TEXTURES = {"smooth", "rough", "breathy", "resonant"}
EXPECTED_PACES = {"slow", "measured", "brisk"}
EXPECTED_ACCENT_FAMILIES = {
    "fantasy_highland",
    "fantasy_imperial",
    "fantasy_arcane",
    "fantasy_frontier",
    "fantasy_maritime",
    "fantasy_ancient",
    "fantasy_neutral",
}

FORBIDDEN_COPYRIGHT_OR_ACTOR_TERMS = (
    "arthas",
    "thrall",
    "jaina",
    "sylvanas",
    "illidan",
    "tyrande",
    "malfurion",
    "varian",
    "anduin",
    "bolvar",
    "magni",
    "cairne",
    "vol'jin",
    "kael'thas",
    "velen",
    "stormwind",
    "orgrimmar",
    "ironforge",
    "darnassus",
    "undercity",
    "silvermoon",
    "azeroth",
    "kalimdor",
    "lordaeron",
    "blizzard",
    "morgan freeman",
    "ian mckellen",
    "patrick stewart",
    "chris metzen",
)


class TestArchetypesCatalog(unittest.TestCase):
    def test_default_catalog_has_40_original_rights_safe_archetypes(self) -> None:
        catalog_path = recipe_path("archetypes.json")
        archetypes = load_archetypes_catalog(catalog_path)
        # Also compatible with recipes.registry.load_archetypes
        loaded_via_recipes = load_archetypes(catalog_path)
        self.assertEqual(len(loaded_via_recipes), 40)
        self.assertEqual(len(archetypes), 40)

        ids = [a.id for a in archetypes]
        self.assertEqual(len(set(ids)), 40)

        self.assertEqual({a.race for a in archetypes}, EXPECTED_RACES)
        self.assertEqual({a.sex for a in archetypes}, EXPECTED_SEXES)
        self.assertEqual({a.age_band for a in archetypes}, EXPECTED_AGE_BANDS)
        self.assertEqual({a.role for a in archetypes}, EXPECTED_ROLES)
        self.assertEqual({a.pitch for a in archetypes}, EXPECTED_PITCHES)
        self.assertEqual({a.texture for a in archetypes}, EXPECTED_TEXTURES)
        self.assertEqual({a.pace for a in archetypes}, EXPECTED_PACES)
        self.assertEqual({a.accent_family for a in archetypes}, EXPECTED_ACCENT_FAMILIES)

        # Verify all 8 vertical-slice archetypes are directly matched
        tuples = {(a.race, a.sex, a.age_band, a.role) for a in archetypes}
        vertical_slice_expected = {
            ("human", "male", "adult", "military_commander"),
            ("high_elf", "female", "adult", "scholar"),
            ("orc", "male", "adult", "military_commander"),
            ("undead", "female", "adult", "apothecary"),
            ("gnome", "male", "adult", "tinker"),
            ("night_elf", "male", "adult", "scout"),
            ("dwarf", "male", "elderly", "blacksmith"),
            ("any", "neutral", "adult", "narrator"),
        }
        self.assertTrue(vertical_slice_expected.issubset(tuples))

        # Verify race+sex pairs cover male & female for every non-'any' fantasy race
        race_sex = {(a.race, a.sex) for a in archetypes}
        for race in ("human", "dwarf", "orc", "high_elf", "night_elf", "gnome", "undead"):
            self.assertIn((race, "male"), race_sex)
            self.assertIn((race, "female"), race_sex)

        # Verify zero copyrighted character/location/actor names anywhere in catalog
        raw_text = catalog_path.read_text(encoding="utf-8").lower()
        for forbidden in FORBIDDEN_COPYRIGHT_OR_ACTOR_TERMS:
            self.assertNotIn(
                forbidden,
                raw_text,
                f"Forbidden copyrighted/actor term found in archetypes.json: {forbidden!r}",
            )

    def test_load_archetypes_catalog_rejects_invalid_entries(self) -> None:
        base = {
            "id": "valid_sample",
            "display_name": "Sample Voice",
            "race": "human",
            "sex": "male",
            "age_band": "adult",
            "role": "guard",
            "pitch": "low",
            "texture": "rough",
            "pace": "measured",
            "accent_family": "fantasy_frontier",
            "design_prompt": "Steady weathered adult baritone with clear frontier phrasing.",
            "priority": 50,
        }
        with temp_dir() as tmp:
            empty_path = tmp / "empty.json"
            empty_path.write_text(json.dumps({"archetypes": []}), encoding="utf-8")
            with self.assertRaises(RecipeValidationError):
                load_archetypes_catalog(empty_path)

            for field, bad_val in (
                ("sex", "unknown_sex"),
                ("age_band", "ancient"),
                ("pitch", "ultra_high"),
                ("texture", "metallic"),
                ("pace", "supersonic"),
                ("priority", -5),
                ("design_prompt", "too short"),
            ):
                bad_entry = dict(base)
                bad_entry[field] = bad_val
                bad_path = tmp / f"bad_{field}.json"
                bad_path.write_text(json.dumps({"archetypes": [bad_entry]}), encoding="utf-8")
                with self.assertRaises(RecipeValidationError, msg=f"Failed for {field}={bad_val}"):
                    load_archetypes_catalog(bad_path)


class TestVoiceRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = temp_dir(prefix="wvr_vreg_")
        self.root: Path = self._tmp.__enter__()
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-voices",
                name="Voice Registry Test",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.root,
        )
        self.registry = VoiceRegistry(self.db)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp.__exit__(None, None, None)

    def test_profile_creation_and_deterministic_revision_hash(self) -> None:
        p1 = self.registry.create_profile(
            self.project_id,
            slug="marshal_custom",
            display_name="Frontier Marshal",
            description="Initial descriptive notes.",
            archetype_id="human_commander_adult_m",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic voice design.",
            provider_id="ming-3.0-tts-0.5b",
            model_revision="rev-1",
            design_instruction="Deep commanding baritone with disciplined imperial phrasing.",
            supported_languages=("frFR", "enUS"),
        )
        self.assertEqual(p1["status"], ProfileStatus.DRAFT.value)
        self.assertEqual(p1["version"], 1)
        self.assertEqual(p1["supported_languages"], ["enUS", "frFR"])

        expected_hash = compute_profile_revision_hash(
            provider_id="ming-3.0-tts-0.5b",
            model_revision="rev-1",
            archetype_id="human_commander_adult_m",
            design_instruction="Deep commanding baritone with disciplined imperial phrasing.",
            supported_languages=("enUS", "frFR"),
        )
        self.assertEqual(p1["profile_revision_hash"], expected_hash)

        # Updating non-acoustic metadata MUST NOT change profile_revision_hash.
        updated = self.registry.update_profile_metadata(
            p1["id"],
            display_name="Frontier Marshal (Renamed)",
            description="Edited cosmetic note only.",
            consent_notes="Expanded provenance note.",
        )
        self.assertEqual(updated["profile_revision_hash"], p1["profile_revision_hash"])
        self.assertEqual(updated["display_name"], "Frontier Marshal (Renamed)")

        # Changing any acoustic/identity field changes profile_revision_hash.
        for kw in (
            {"provider_id": "voxcpm2"},
            {"model_revision": "rev-2"},
            {"design_instruction": "Softer baritone with relaxed phrasing."},
            {"reference_audio_sha256": sha256_text("ref-audio-bytes")},
            {"reference_transcript": "Hold the northern ridge."},
            {"reusable_prompt_sha256": sha256_text("prompt-tensor")},
            {"supported_languages": ("enUS", "deDE")},
            {"archetype_id": "human_guard_adult_m"},
        ):
            base_kwargs = {
                "provider_id": "ming-3.0-tts-0.5b",
                "model_revision": "rev-1",
                "archetype_id": "human_commander_adult_m",
                "design_instruction": (
                    "Deep commanding baritone with disciplined imperial phrasing."
                ),
                "supported_languages": ("enUS", "frFR"),
            }
            base_kwargs.update(kw)
            other_hash = compute_profile_revision_hash(**base_kwargs)
            self.assertNotEqual(other_hash, expected_hash, f"Hash did not change for {kw}")

    def test_provenance_gate_blocks_unverified_or_incomplete_profiles(self) -> None:
        # Invalid creation method rejected immediately
        with self.assertRaises(ProvenanceError):
            self.registry.create_profile(
                self.project_id,
                slug="bad_method",
                display_name="Bad Method",
                creation_method="unauthorized_scrape",
            )

        # Missing/unverified rights_status blocks approval
        for bad_rights in (
            "", "unverified", "pending", "unknown", "rejected", "revoked", "denied",
            "expired", "withdrawn", "unlicensed", "unrecognized",
        ):
            draft = self.registry.create_profile(
                self.project_id,
                slug=f"rights_{bad_rights or 'empty'}",
                display_name="Unverified Profile",
                creation_method=CreationMethod.VOICE_DESIGN,
                rights_status=bad_rights,
                consent_notes="Draft notes present.",
                design_instruction="Clear warm fantasy voice.",
            )
            with self.assertRaises(ProvenanceError):
                self.registry.approve_profile(draft["id"], reviewed_by="reviewer-1")

        # Empty consent_notes blocks approval
        no_consent = self.registry.create_profile(
            self.project_id,
            slug="no_consent",
            display_name="No Consent",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="   ",
            design_instruction="Clear warm fantasy voice.",
        )
        with self.assertRaises(ProvenanceError):
            self.registry.approve_profile(no_consent["id"], reviewed_by="reviewer-1")

        # Empty reviewed_by blocks approval
        valid_design = self.registry.create_profile(
            self.project_id,
            slug="valid_design",
            display_name="Valid Design",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original fantasy design.",
            design_instruction="Clear warm fantasy voice.",
        )
        with self.assertRaises(ProvenanceError):
            self.registry.approve_profile(valid_design["id"], reviewed_by="  ")

        approved = self.registry.approve_profile(valid_design["id"], reviewed_by="lead-director")
        self.assertEqual(approved["status"], ProfileStatus.APPROVED.value)
        self.assertEqual(approved["reviewed_by"], "lead-director")
        self.assertIsNotNone(approved["approved_at"])

        # Cloning methods require BOTH reference_audio_sha256 AND reference_transcript
        for clone_method in (CreationMethod.CONTRIBUTOR_SELF, CreationMethod.LICENSED_DATASET):
            missing_audio = self.registry.create_profile(
                self.project_id,
                slug=f"{clone_method.value}_no_audio",
                display_name="Missing Audio",
                creation_method=clone_method,
                rights_status="contributor_consented",
                consent_notes="Signed contributor release on file.",
                reference_transcript="Good day, traveler.",
            )
            with self.assertRaises(ProvenanceError):
                self.registry.approve_profile(missing_audio["id"], reviewed_by="reviewer-1")

            missing_tx = self.registry.create_profile(
                self.project_id,
                slug=f"{clone_method.value}_no_tx",
                display_name="Missing Transcript",
                creation_method=clone_method,
                rights_status="contributor_consented",
                consent_notes="Signed contributor release on file.",
                reference_audio_sha256=sha256_text("wav-data"),
            )
            with self.assertRaises(ProvenanceError):
                self.registry.approve_profile(missing_tx["id"], reviewed_by="reviewer-1")

            complete_clone = self.registry.create_profile(
                self.project_id,
                slug=f"{clone_method.value}_complete",
                display_name="Complete Clone",
                creation_method=clone_method,
                rights_status="licensed",
                consent_notes="Verified CC-BY-4.0 voice dataset with attribution.",
                reference_audio_sha256=sha256_text("verified-wav"),
                reference_transcript="The forge burns bright at dawn.",
            )
            approved_clone = self.registry.approve_profile(
                complete_clone["id"], reviewed_by="reviewer-2"
            )
            self.assertEqual(approved_clone["status"], ProfileStatus.APPROVED.value)

        # Direct create_profile(..., status="approved") cannot bypass provenance gate
        with self.assertRaises(ProvenanceError):
            self.registry.create_profile(
                self.project_id,
                slug="bypass_attempt",
                display_name="Bypass",
                creation_method=CreationMethod.CONTRIBUTOR_SELF,
                rights_status="unverified",
                consent_notes="",
                status=ProfileStatus.APPROVED,
                reviewed_by="reviewer-1",
            )

    def test_bump_versioning_retirement_lineage_and_cycle_detection(self) -> None:
        v1 = self.registry.create_profile(
            self.project_id,
            slug="runesmith",
            display_name="Runesmith",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original voice design.",
            design_instruction="Deep highland smith v1.",
        )
        self.registry.set_delivery_anchor(
            v1["id"],
            "warm",
            reference_audio_sha256=sha256_text("warm-anchor-wav"),
            style_params={"energy": 0.6, "pace": 0.95},
        )
        v1_with_anchor = self.registry.require_profile(v1["id"])
        self.registry.approve_profile(v1["id"], reviewed_by="director")

        v2 = self.registry.bump_profile(
            v1["id"],
            retire_previous=True,
            design_instruction="Deep highland smith v2 with warmer gravel.",
        )
        self.assertEqual(v2["version"], 2)
        self.assertEqual(v2["status"], ProfileStatus.DRAFT.value)
        self.assertNotEqual(v2["profile_revision_hash"], v1_with_anchor["profile_revision_hash"])
        # Delivery anchor carried forward to v2
        self.assertIn("warm", v2["delivery_anchors"])

        v1_after = self.registry.require_profile(v1["id"])
        self.assertEqual(v1_after["status"], ProfileStatus.RETIRED.value)
        self.assertEqual(v1_after["replaced_by_profile_id"], v2["id"])

        # Approving a retired profile is forbidden
        with self.assertRaises(ProvenanceError):
            self.registry.approve_profile(v1["id"], reviewed_by="director")

        # Multi-hop chain v1 -> v2 -> v3
        v3 = self.registry.bump_profile(
            v2["id"],
            retire_previous=True,
            design_instruction="Deep highland smith v3 final.",
        )
        self.registry.approve_profile(v3["id"], reviewed_by="director")

        resolved = self.registry.resolve_active_profile(v1["id"])
        self.assertEqual(resolved["id"], v3["id"])
        self.assertEqual(resolved["version"], 3)

        # Retired profile with no replacement raises VoiceLineageError
        dead_end = self.registry.create_profile(
            self.project_id,
            slug="retired_solo",
            display_name="Retired Solo",
            design_instruction="Temporary draft voice.",
        )
        self.registry.retire_profile(dead_end["id"], replaced_by_profile_id=None)
        with self.assertRaises(VoiceLineageError):
            self.registry.resolve_active_profile(dead_end["id"])

        # Attempting to link a replacement cycle via retire_profile raises VoiceLineageError
        with self.assertRaises(VoiceLineageError):
            self.registry.retire_profile(v3["id"], replaced_by_profile_id=v1["id"])

        # Corrupted DB cycle is also caught safely by resolve_active_profile
        self.db.execute(
            "UPDATE voice_profile SET status = 'retired', replaced_by_profile_id = ? WHERE id = ?",
            (v1["id"], v3["id"]),
        )
        with self.assertRaises(VoiceLineageError):
            self.registry.resolve_active_profile(v1["id"])

    def test_delivery_anchors_all_labels_and_hash_updates(self) -> None:
        profile = self.registry.create_profile(
            self.project_id,
            slug="anchor_test",
            display_name="Anchor Voice",
            design_instruction="Expressive original fantasy speaker.",
        )
        initial_hash = profile["profile_revision_hash"]

        for label in sorted(DELIVERY_ANCHOR_LABELS):
            anchor = self.registry.set_delivery_anchor(
                profile["id"],
                label,
                reference_audio_sha256=sha256_text(f"ref-{label}"),
                style_params={"style": label, "energy": 0.7},
            )
            self.assertEqual(anchor["delivery_label"], label)

        updated = self.registry.require_profile(profile["id"])
        self.assertEqual(set(updated["delivery_anchors"].keys()), DELIVERY_ANCHOR_LABELS)
        self.assertNotEqual(updated["profile_revision_hash"], initial_hash)

        # Upserting an anchor updates style_params and recomputes revision hash
        hash_before_upsert = updated["profile_revision_hash"]
        self.registry.set_delivery_anchor(
            profile["id"],
            "angry",
            reference_audio_sha256=sha256_text("ref-angry-v2"),
            style_params={"style": "angry", "energy": 0.95},
        )
        after_upsert = self.registry.require_profile(profile["id"])
        self.assertNotEqual(after_upsert["profile_revision_hash"], hash_before_upsert)
        self.assertEqual(after_upsert["delivery_anchors"]["angry"]["style_params"]["energy"], 0.95)

        # Invalid anchor label rejected
        with self.assertRaises(ValueError):
            self.registry.set_delivery_anchor(profile["id"], "sarcastic_robot")

        # Modifying anchors on a retired profile rejected
        self.registry.retire_profile(profile["id"])
        with self.assertRaises(ValueError):
            self.registry.set_delivery_anchor(profile["id"], "neutral")

    def test_anchor_update_validation_and_explicit_version_approval(self) -> None:
        profile = self.registry.create_profile(
            self.project_id, slug="speaker", display_name="Guide",
            design_instruction="A calm and clear guide.",
            rights_status="original_design", consent_notes="Original test voice.",
        )
        self.registry.set_delivery_anchor(profile["id"], "warm", style_params={"energy": 0.6})
        approved = self.registry.approve_profile(profile["id"], "director")
        for invalid in (
            {"reference_audio_sha256": "not a digest"},
            {"style_params": {"pace": float("inf")}},
            {"style_params": {"energy": -0.5}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, ProvenanceError)):
                self.registry.set_delivery_anchor(profile["id"], "warm", **invalid)
        self.assertEqual(self.registry.require_profile(profile["id"]), approved)
        new = self.registry.bump_profile(
            profile["id"], status=ProfileStatus.APPROVED, reviewed_by="new director",
        )
        self.assertEqual(new["status"], "approved")
        self.assertEqual(new["reviewed_by"], "new director")
        self.assertEqual(new["delivery_anchors"]["warm"]["style_params"], {"energy": 0.6})

    def test_consent_update_requires_review_and_seed_cannot_approve_an_edited_voice(self) -> None:
        seeded = self.registry.seed_archetype_profiles(
            self.project_id, auto_approve=True, reviewed_by="director"
        )
        original = seeded[0]
        renamed = self.registry.update_profile_metadata(original["id"], display_name="Renamed")
        self.assertEqual(renamed["status"], "approved")
        edited = self.registry.update_profile_metadata(original["id"], consent_notes="")
        self.assertEqual(edited["status"], "draft")
        self.assertIsNone(edited["approved_at"])
        self.assertIsNone(edited["reviewed_by"])
        with self.assertRaises(ProvenanceError):
            self.registry.approve_profile(edited["id"], reviewed_by="director")
        self.registry.update_profile_metadata(edited["id"], consent_notes="Changed use scope")
        self.registry.seed_archetype_profiles(
            self.project_id, auto_approve=True, reviewed_by="operator"
        )
        self.assertEqual(self.registry.require_profile(edited["id"])["status"], "draft")

    def test_reference_checks_reject_malformed_hash_or_falsely_declared_clone(self) -> None:
        for digest, rights in (("bad", "licensed"), (sha256_text("test"), "original_design")):
            with self.subTest(rights=rights), self.assertRaises(ProvenanceError):
                self.registry.create_profile(
                    self.project_id, slug=f"clone_{rights}", display_name="Test",
                    creation_method=CreationMethod.CONTRIBUTOR_SELF,
                    rights_status=rights, consent_notes="Test fixture",
                    reference_audio_sha256=digest, reference_transcript="Test.",
                    status=ProfileStatus.APPROVED, reviewed_by="director",
                )

    def test_seed_archetype_profiles_draft_approve_and_idempotency(self) -> None:
        catalog_path = recipe_path("archetypes.json")
        seeded_draft = self.registry.seed_archetype_profiles(
            self.project_id,
            catalog_path,
            auto_approve=False,
        )
        self.assertEqual(len(seeded_draft), 40)
        self.assertTrue(all(p["status"] == ProfileStatus.DRAFT.value for p in seeded_draft))

        # Verify assignments seeded for archetype, race_sex_baseline (including elf), and narrator
        asgn_rows = self.db.fetchall(
            "SELECT scope_type, scope_key FROM voice_assignment "
            "WHERE project_id = ? AND active = 1",
            (self.project_id,),
        )
        scopes = {(r["scope_type"], r["scope_key"]) for r in asgn_rows}
        self.assertIn((AssignmentScope.NARRATOR.value, "narrator"), scopes)
        self.assertIn(
            (AssignmentScope.ARCHETYPE.value, "human:male:adult:military_commander"),
            scopes,
        )
        for race in ("human", "dwarf", "orc", "elf", "high_elf", "night_elf", "gnome", "undead"):
            self.assertIn((AssignmentScope.RACE_SEX_BASELINE.value, f"{race}:male"), scopes)
            self.assertIn((AssignmentScope.RACE_SEX_BASELINE.value, f"{race}:female"), scopes)

        # Re-seeding with auto_approve=True is idempotent and upgrades drafts to approved
        seeded_approved = self.registry.seed_archetype_profiles(
            self.project_id,
            catalog_path,
            auto_approve=True,
            reviewed_by="qa-bot",
        )
        self.assertEqual(len(seeded_approved), 40)
        self.assertTrue(all(p["status"] == ProfileStatus.APPROVED.value for p in seeded_approved))
        count_profiles = self.db.fetchone(
            "SELECT COUNT(*) AS cnt FROM voice_profile WHERE project_id = ?",
            (self.project_id,),
        )
        assert count_profiles is not None
        self.assertEqual(int(count_profiles["cnt"]), 40)

        asgn_rows_after = self.db.fetchall(
            "SELECT id FROM voice_assignment WHERE project_id = ? AND active = 1",
            (self.project_id,),
        )
        self.assertEqual(len(asgn_rows_after), len(asgn_rows))


if __name__ == "__main__":
    unittest.main()
