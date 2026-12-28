"""Layer 1 unit tests for model recipe catalog validation and helper loaders."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

from tests.helpers import temp_dir
from wow_voice_remaker.domain import ModelTask, ModelTier, RecipeValidationError
from wow_voice_remaker.export.manifest import DISCLOSURE_TEXTS
from wow_voice_remaker.recipes.registry import (
    RecipeRegistry,
    load_archetypes,
    load_pronunciations,
)

EXPECTED_MODEL_IDS = {
    "ming-3.0-tts-0.5b",
    "ming-3.0-tts-tiny",
    "voxcpm2",
    "qwen3-tts-1.7b-base",
    "qwen3-tts-1.7b-voicedesign",
    "moss-tts-local-v1.5",
    "moss-tts-8b-v1.5",
    "moss-voice-generator",
    "moss-audio-tokenizer-v2",
    "moss-audio-tokenizer",
    "omnivoice",
    "fish-audio-drama-3",
    "chatterbox-multilingual-v3",
    "cosyvoice-3-0.5b",
    "qwen3.8-27b-q4",
    "muse-glimmer-1.5-30b-nvfp4",
    "faster-whisper-large-v3-turbo",
    "synthetic-tts-local",
}


def _valid_recipe_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "sample-tts-model",
        "display_name": "Sample TTS Model",
        "task": "tts",
        "default_tier": "alternative",
        "upstream_project": "Sample Project",
        "upstream_repo": "https://huggingface.co/example/sample-tts",
        "model_identifier": "example/sample-tts",
        "license_id": "Apache-2.0",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "commercial_allowed": True,
        "recommended_dtype": "bf16",
        "recommended_runtime": "pytorch-worker-venv",
        "vram_estimate_gb": 4.0,
        "requires_remote_code": False,
        "requires_auth": False,
        "download_revision": None,
        "expected_size_bytes": None,
        "capabilities": {
            "voice_cloning": True,
            "voice_design": False,
            "reusable_prompt_extraction": False,
            "instruction_style_control": False,
            "multilingual_synthesis": True,
            "batch_generation": True,
            "streaming": False,
            "pronunciation_controls": False,
            "deterministic_seed": True,
            "inline_paralinguistic_tags": False,
            "pause_markup": False,
            "multi_speaker": False,
            "supported_languages": ["enUS"],
            "native_sample_rate_hz": 24000,
            "disclosures": [],
        },
        "disclosure_requirements": [],
        "notes": "Sample test recipe.",
    }
    base.update(overrides)
    return base


class TestDefaultModelCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = RecipeRegistry.load_default()

    def test_contains_full_december_2026_catalog(self) -> None:
        actual_ids = {recipe.id for recipe in self.registry}
        self.assertEqual(actual_ids, EXPECTED_MODEL_IDS)
        self.assertEqual(len(self.registry), len(EXPECTED_MODEL_IDS))

    def test_primary_default_policy_and_specs(self) -> None:
        primaries = self.registry.list_recipes(tier=ModelTier.PRIMARY_DEFAULT)
        primary_ids = {r.id for r in primaries}
        self.assertEqual(
            primary_ids,
            {
                "ming-3.0-tts-0.5b",
                "ming-3.0-tts-tiny",
                "voxcpm2",
                "qwen3-tts-1.7b-base",
                "qwen3-tts-1.7b-voicedesign",
            },
        )
        for recipe in primaries:
            self.assertTrue(recipe.commercial_allowed)
            self.assertFalse(recipe.requires_remote_code)
            self.assertIn(recipe.license_id, {"MIT", "Apache-2.0"})

        # Excluded non-commercial baselines must never be tagged primary_default
        for excluded_id in ("higgs-audio-v3", "voxtral-tts", "f5-tts"):
            self.assertNotIn(excluded_id, primary_ids)

        self.assertEqual(self.registry.get("voxcpm2").capabilities.native_sample_rate_hz, 48000)
        self.assertEqual(
            self.registry.get("ming-3.0-tts-0.5b").capabilities.native_sample_rate_hz, 44100
        )
        base_caps = self.registry.get("qwen3-tts-1.7b-base").capabilities
        self.assertTrue(base_caps.reusable_prompt_extraction)
        self.assertTrue(self.registry.get("qwen3-tts-1.7b-voicedesign").capabilities.voice_design)

    def test_special_disclosures_and_tasks(self) -> None:
        fish = self.registry.get("fish-audio-drama-3")
        self.assertEqual(fish.default_tier, ModelTier.OPTIONAL_HEAVY)
        self.assertEqual(fish.recommended_dtype, "int4")
        self.assertGreaterEqual(fish.vram_estimate_gb, 20.0)
        self.assertEqual(
            set(fish.disclosure_requirements),
            {"fish_community_attribution", "revenue_cap_notice", "no_third_party_tts_api"},
        )

        chatterbox = self.registry.get("chatterbox-multilingual-v3")
        self.assertEqual(chatterbox.default_tier, ModelTier.ARCHIVED_REFERENCE)
        self.assertIn("perth_watermark", chatterbox.disclosure_requirements)

        qwen_text = self.registry.get("qwen3.8-27b-q4")
        self.assertEqual(qwen_text.task, ModelTask.TEXT)
        self.assertEqual(qwen_text.default_tier, ModelTier.TEXT_ANALYSIS)

        glimmer_text = self.registry.get("muse-glimmer-1.5-30b-nvfp4")
        self.assertEqual(glimmer_text.task, ModelTask.TEXT)
        self.assertEqual(glimmer_text.default_tier, ModelTier.TEXT_ANALYSIS)
        self.assertEqual(glimmer_text.model_identifier, "meta-models/Muse-Glimmer-1.5-30B-NVFP4")
        self.assertFalse(glimmer_text.requires_remote_code)
        self.assertIn("glimmer-local", glimmer_text.notes)
        self.assertIn("32K", glimmer_text.notes)
        self.assertIn("512K", glimmer_text.notes)
        self.assertIn("VRAM", glimmer_text.notes)

        whisper = self.registry.get("faster-whisper-large-v3-turbo")
        self.assertEqual(whisper.task, ModelTask.ASR)
        self.assertEqual(whisper.default_tier, ModelTier.ALTERNATIVE)

        synth = self.registry.get("synthetic-tts-local")
        self.assertEqual(synth.default_tier, ModelTier.TESTING_MOCK)
        self.assertEqual(synth.vram_estimate_gb, 0.0)

    def test_exports_spell_out_every_model_disclosure(self) -> None:
        # Text and recognition models never appear in an audio export.
        for recipe in (r for r in self.registry if r.task == ModelTask.TTS):
            for code in {*recipe.disclosure_requirements, *recipe.capabilities.disclosures}:
                self.assertIn(code, DISCLOSURE_TEXTS, recipe.id)

    def test_filtering_and_lookup(self) -> None:
        self.assertEqual(len(self.registry.list_recipes(task="text")), 2)
        self.assertEqual(len(self.registry.list_recipes(task="asr")), 1)
        self.assertEqual(
            len(self.registry.list_recipes(task="tts", tier="primary_default")),
            5,
        )
        self.assertEqual(len(self.registry.list_recipes(tier="all")), len(self.registry))
        self.assertIn("voxcpm2", self.registry)
        with self.assertRaises(KeyError):
            self.registry.get("nonexistent-model")
        with self.assertRaises(RecipeValidationError):
            self.registry.list_recipes(task="invalid_task")
        with self.assertRaises(RecipeValidationError):
            self.registry.list_recipes(tier="invalid_tier")


class TestRecipeValidationNegativeCases(unittest.TestCase):
    def test_rejects_non_commercial_primary_default(self) -> None:
        raw = _valid_recipe_dict(
            id="higgs-audio-v3",
            default_tier="primary_default",
            commercial_allowed=False,
            license_id="Research-Non-Commercial",
        )
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(raw)

    def test_rejects_missing_or_invalid_urls_and_repo(self) -> None:
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(license_url=""))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(license_url="not-a-url"))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(upstream_repo=""))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(upstream_repo="org/repo-no-url"))

    def test_rejects_invalid_requires_remote_code_and_numeric_types(self) -> None:
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(requires_remote_code="false"))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(requires_remote_code=0))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(vram_estimate_gb=-1.0))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(vram_estimate_gb=True))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(expected_size_bytes=-10))

    def test_rejects_invalid_enums_and_tts_sample_rate(self) -> None:
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(task="video"))
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(_valid_recipe_dict(default_tier="experimental"))

        bad_caps = copy.deepcopy(_valid_recipe_dict())
        bad_caps["capabilities"]["native_sample_rate_hz"] = 0
        with self.assertRaises(RecipeValidationError):
            RecipeRegistry.validate_recipe_dict(bad_caps)

    def test_rejects_duplicate_ids_and_malformed_json_file(self) -> None:
        with temp_dir() as tmp:
            dup_path = tmp / "dup_models.json"
            dup_path.write_text(
                json.dumps({"models": [_valid_recipe_dict(), _valid_recipe_dict()]}),
                encoding="utf-8",
            )
            with self.assertRaises(RecipeValidationError):
                RecipeRegistry.load_from_file(dup_path)

            bad_json = tmp / "broken.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(RecipeValidationError):
                RecipeRegistry.load_from_file(bad_json)

            with self.assertRaises(RecipeValidationError):
                RecipeRegistry.load_from_file(tmp / "does_not_exist.json")


class TestArchetypeAndPronunciationLoaders(unittest.TestCase):
    def test_load_archetypes_valid_and_invalid(self) -> None:
        valid_entry = {
            "id": "dwarf_smith_elder_m",
            "display_name": "Elderly Highland Smith",
            "race": "dwarf",
            "sex": "male",
            "age_band": "elderly",
            "role": "smith",
            "pitch": "low",
            "texture": "rough",
            "pace": "measured",
            "accent_family": "highland",
            "design_prompt": "Gravelly warm elderly highland blacksmith with steady cadence.",
            "priority": 50,
        }
        with temp_dir() as tmp:
            ok_path = tmp / "archetypes.json"
            ok_path.write_text(json.dumps({"archetypes": [valid_entry]}), encoding="utf-8")
            loaded = load_archetypes(ok_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].id, "dwarf_smith_elder_m")
            self.assertEqual(loaded[0].priority, 50)

            dup_path = tmp / "dup_archetypes.json"
            dup_path.write_text(
                json.dumps({"archetypes": [valid_entry, valid_entry]}),
                encoding="utf-8",
            )
            with self.assertRaises(RecipeValidationError):
                load_archetypes(dup_path)

    def test_load_pronunciations_valid_and_invalid(self) -> None:
        with temp_dir() as tmp:
            ok_path = tmp / "pronunciations.json"
            ok_path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "term": "Kaelthar",
                                "replacement": "KAYL-thar",
                                "locale": "enUS",
                                "notes": "Original fantasy town name",
                            },
                            {
                                "term": "Veylshade",
                                "spoken_form": "VAYL-shade",
                                "case_sensitive": True,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            entries = load_pronunciations(ok_path)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["replacement"], "KAYL-thar")
            self.assertEqual(entries[1]["replacement"], "VAYL-shade")
            self.assertTrue(entries[1]["case_sensitive"])

            dup_path = tmp / "dup_pronunciations.json"
            dup_path.write_text(
                json.dumps(
                    [
                        {"term": "Drakmoor", "replacement": "DRAK-more"},
                        {"term": "drakmoor", "replacement": "DRAHK-more"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RecipeValidationError):
                load_pronunciations(dup_path)


if __name__ == "__main__":
    unittest.main()
