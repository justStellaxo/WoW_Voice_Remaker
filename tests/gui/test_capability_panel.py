"""Layer 6 tests for capability-driven generation controls (pure-Python + PySide6 offscreen)."""

from __future__ import annotations

import os
import sys
import unittest

from wow_voice_remaker.domain import CapabilitySet
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.capability_panel import (
    CapabilityControlPanel,
    ControlSpec,
    build_capability_control_specs,
    serialize_generation_params,
)
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.recipes.registry import RecipeRegistry


def _minimal_cloning_capabilities() -> CapabilitySet:
    return CapabilitySet(
        voice_cloning=True,
        voice_design=False,
        reusable_prompt_extraction=False,
        instruction_style_control=False,
        multilingual_synthesis=False,
        batch_generation=True,
        streaming=False,
        pronunciation_controls=False,
        deterministic_seed=False,
        inline_paralinguistic_tags=False,
        pause_markup=False,
        multi_speaker=False,
        supported_languages=("enUS",),
        native_sample_rate_hz=24000,
        disclosures=(),
    )


def _full_capabilities() -> CapabilitySet:
    return CapabilitySet(
        voice_cloning=True,
        voice_design=True,
        reusable_prompt_extraction=True,
        instruction_style_control=True,
        multilingual_synthesis=True,
        batch_generation=True,
        streaming=True,
        pronunciation_controls=True,
        deterministic_seed=True,
        inline_paralinguistic_tags=True,
        pause_markup=True,
        multi_speaker=True,
        supported_languages=("enUS", "deDE", "frFR", "esES"),
        native_sample_rate_hz=44100,
        disclosures=("fish_community_attribution", "revenue_cap_notice"),
    )


class TestCapabilityViewModel(unittest.TestCase):
    """Pure-Python view-model tests that ALWAYS run (even without PySide6)."""

    def test_gui_package_import_has_no_heavy_side_effects(self) -> None:
        self.assertIsInstance(pyside6_available(), bool)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cuda", sys.modules)

    def test_minimal_cloning_only_disables_and_hides_unsupported_controls(self) -> None:
        caps = _minimal_cloning_capabilities()
        specs = build_capability_control_specs(caps)
        by_key = {spec.key: spec for spec in specs}

        self.assertTrue(all(isinstance(spec, ControlSpec) for spec in specs))
        self.assertTrue(by_key["language"].enabled)
        self.assertTrue(by_key["language"].visible)
        self.assertEqual(by_key["language"].options, ("enUS",))

        disabled_keys = (
            "voice_design_prompt",
            "delivery_style",
            "style_instruction",
            "pronunciation_override",
            "paralinguistic_tags",
            "pause_markup_enabled",
            "seed",
            "disclosures_banner",
        )
        for key in disabled_keys:
            with self.subTest(control=key):
                self.assertFalse(by_key[key].enabled)
                self.assertFalse(by_key[key].visible)

    def test_ming_and_synthetic_capabilities_enable_only_supported_controls(self) -> None:
        registry = RecipeRegistry.load_default()
        ming_caps = registry.get("ming-3.0-tts-0.5b").capabilities
        ming_specs = {spec.key: spec for spec in build_capability_control_specs(ming_caps)}

        for enabled_key in (
            "language",
            "voice_design_prompt",
            "delivery_style",
            "style_instruction",
            "paralinguistic_tags",
            "seed",
        ):
            self.assertTrue(ming_specs[enabled_key].enabled, enabled_key)
            self.assertTrue(ming_specs[enabled_key].visible, enabled_key)

        for disabled_key in (
            "pronunciation_override",
            "pause_markup_enabled",
            "disclosures_banner",
        ):
            self.assertFalse(ming_specs[disabled_key].enabled, disabled_key)
            self.assertFalse(ming_specs[disabled_key].visible, disabled_key)

        synth_caps = SyntheticTTSProvider().capabilities()
        synth_specs = {spec.key: spec for spec in build_capability_control_specs(synth_caps)}
        self.assertTrue(synth_specs["voice_design_prompt"].enabled)
        self.assertTrue(synth_specs["delivery_style"].enabled)
        self.assertTrue(synth_specs["style_instruction"].enabled)
        self.assertTrue(synth_specs["seed"].enabled)
        self.assertFalse(synth_specs["pronunciation_override"].enabled)
        self.assertFalse(synth_specs["paralinguistic_tags"].enabled)
        self.assertFalse(synth_specs["pause_markup_enabled"].enabled)

    def test_moss_and_fish_capabilities_map_pronunciation_pause_and_disclosures(self) -> None:
        registry = RecipeRegistry.load_default()
        moss_caps = registry.get("moss-tts-local-v1.5").capabilities
        moss_specs = {spec.key: spec for spec in build_capability_control_specs(moss_caps)}
        self.assertFalse(moss_specs["voice_design_prompt"].enabled)
        self.assertTrue(moss_specs["pronunciation_override"].enabled)
        self.assertTrue(moss_specs["pause_markup_enabled"].enabled)
        self.assertFalse(moss_specs["paralinguistic_tags"].enabled)

        fish_caps = registry.get("fish-audio-drama-3").capabilities
        fish_specs = {spec.key: spec for spec in build_capability_control_specs(fish_caps)}
        banner = fish_specs["disclosures_banner"]
        self.assertTrue(banner.enabled)
        self.assertTrue(banner.visible)
        self.assertFalse(banner.serializable)
        self.assertIn("500,000", banner.default_value)
        self.assertIn("Attribution", banner.default_value)

    def test_serialize_generation_params_drops_all_unsupported_controls(self) -> None:
        minimal_caps = _minimal_cloning_capabilities()
        raw_values = {
            "language": "deDE",  # Not in supported_languages=("enUS",)
            "voice_design_prompt": "Deep gravelly dwarven runesmith",
            "delivery_style": "angry",
            "style_instruction": "bark urgent orders",
            "pronunciation_override": "/ˈkeɪl.θɑːr/",
            "paralinguistic_tags": ["[Sigh]", "[Laughter]"],
            "pause_markup_enabled": True,
            "seed": 1337,
            "disclosures_banner": "ignored",
            "unsupported_custom_knob": "never_simulate",
        }
        serialized = serialize_generation_params(minimal_caps, raw_values)
        self.assertEqual(serialized, {"language": "enUS"})

    def test_serialize_generation_params_keeps_supported_values_and_normalizes(self) -> None:
        full_caps = _full_capabilities()
        serialized = serialize_generation_params(
            full_caps,
            {
                "language": "deDE",
                "voice_design_prompt": "  Weathered highland marshal  ",
                "delivery_style": " Urgent ",
                "style_instruction": "Speak with clipped military cadence",
                "pronunciation_override": "/ˈkeɪl.θɑːr/",
                "paralinguistic_tags": "[Sigh], [Laughter], [Sigh]",
                "pause_markup_enabled": True,
                "seed": 42,
                "disclosures_banner": "should never serialize",
                "extra_unknown": 999,
            },
        )
        self.assertEqual(
            serialized,
            {
                "language": "deDE",
                "voice_design_prompt": "Weathered highland marshal",
                "delivery_style": "urgent",
                "style_instruction": "Speak with clipped military cadence",
                "pronunciation_override": "/ˈkeɪl.θɑːr/",
                "paralinguistic_tags": ["[Sigh]", "[Laughter]"],
                "pause_markup_enabled": True,
                "seed": 42,
            },
        )

    def test_serialize_generation_params_ming_strips_unsupported_pronunciation_and_pause(
        self,
    ) -> None:
        ming_caps = RecipeRegistry.load_default().get("ming-3.0-tts-0.5b").capabilities
        serialized = serialize_generation_params(
            ming_caps,
            {
                "language": "frFR",
                "voice_design_prompt": "Calm arcane archivist",
                "delivery_style": "mysterious",
                "style_instruction": "measured and hushed",
                "pronunciation_override": "/veɪl.ʃeɪd/",
                "paralinguistic_tags": ["[Whisper]"],
                "pause_markup_enabled": True,
                "seed": -5,
            },
        )
        self.assertEqual(
            serialized,
            {
                "language": "frFR",
                "voice_design_prompt": "Calm arcane archivist",
                "delivery_style": "mysterious",
                "style_instruction": "measured and hushed",
                "paralinguistic_tags": ["[Whisper]"],
                "seed": 0,
            },
        )
        self.assertNotIn("pronunciation_override", serialized)
        self.assertNotIn("pause_markup_enabled", serialized)


@unittest.skipUnless(pyside6_available(), "PySide6 not installed")
class TestCapabilityControlPanelWidget(unittest.TestCase):
    """Headless Qt offscreen tests for CapabilityControlPanel (executed in CI gui-offscreen)."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_dynamic_enable_hide_and_serialization(self) -> None:
        assert CapabilityControlPanel is not None
        minimal = _minimal_cloning_capabilities()
        ming = RecipeRegistry.load_default().get("ming-3.0-tts-0.5b").capabilities
        fish = RecipeRegistry.load_default().get("fish-audio-drama-3").capabilities

        panel = CapabilityControlPanel(minimal)
        self.assertTrue(panel.is_control_enabled("language"))
        self.assertFalse(panel.is_control_enabled("voice_design"))
        self.assertFalse(panel.is_control_enabled("voice_design_prompt"))
        self.assertFalse(panel.is_control_enabled("instruction_style_control"))
        self.assertFalse(panel.is_control_enabled("pronunciation_controls"))
        self.assertFalse(panel.is_control_enabled("inline_paralinguistic_tags"))
        self.assertFalse(panel.is_control_enabled("pause_markup"))
        self.assertFalse(panel.is_control_enabled("deterministic_seed"))
        self.assertFalse(panel.is_control_visible("disclosures_banner"))
        self.assertEqual(panel.get_generation_params(), {"language": "enUS"})

        # Switch to Ming-3.0-tts capabilities
        panel.set_capabilities(ming)
        self.assertTrue(panel.is_control_enabled("voice_design"))
        self.assertTrue(panel.is_control_enabled("instruction_style_control"))
        self.assertTrue(panel.is_control_enabled("inline_paralinguistic_tags"))
        self.assertTrue(panel.is_control_enabled("deterministic_seed"))
        self.assertFalse(panel.is_control_enabled("pronunciation_controls"))
        self.assertFalse(panel.is_control_enabled("pause_markup"))

        panel.set_control_value("language", "deDE")
        panel.set_control_value("voice_design_prompt", "Gravelly dwarven smith")
        panel.set_control_value("delivery_style", "angry")
        panel.set_control_value("style_instruction", "bark orders loudly")
        panel.set_control_value("paralinguistic_tags", "[Cough], [Sigh]")
        panel.set_control_value("seed", 77)

        params = panel.get_generation_params()
        self.assertEqual(
            params,
            {
                "language": "deDE",
                "voice_design_prompt": "Gravelly dwarven smith",
                "delivery_style": "angry",
                "style_instruction": "bark orders loudly",
                "paralinguistic_tags": ["[Cough]", "[Sigh]"],
                "seed": 77,
            },
        )

        # Switching back to minimal cloning-only strictly strips previously entered values
        panel.set_capabilities(minimal)
        self.assertFalse(panel.is_control_enabled("voice_design_prompt"))
        self.assertFalse(panel.is_control_enabled("seed"))
        self.assertEqual(panel.get_generation_params(), {"language": "enUS"})

        # Switching to Fish Audio Drama 3 reveals disclosure warning banner
        panel.set_capabilities(fish)
        self.assertTrue(panel.is_control_visible("disclosures_banner"))
        self.assertTrue(panel.is_control_enabled("pronunciation_controls"))
        self.assertFalse(panel.is_control_enabled("voice_design"))
        self.assertNotIn("disclosures_banner", panel.get_generation_params())
        self.assertNotIn("torch", sys.modules)
        panel.close()


if __name__ == "__main__":
    unittest.main()
