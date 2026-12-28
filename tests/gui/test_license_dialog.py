"""Layer 6 tests for upstream model license confirmation gate (pure-Python + PySide6)."""

from __future__ import annotations

import os
import sys
import unittest

from wow_voice_remaker.domain import CapabilitySet, ModelRecipe, ModelTask, ModelTier
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.license_dialog import (
    LicenseConfirmationDialog,
    LicenseGateState,
    LicenseReviewModel,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry


def _make_remote_code_noncommercial_recipe() -> ModelRecipe:
    return ModelRecipe(
        id="custom-remote-research-tts",
        display_name="Custom Remote Research TTS",
        task=ModelTask.TTS,
        default_tier=ModelTier.ALTERNATIVE,
        upstream_project="Example Research Lab",
        upstream_repo="https://example.org/research-tts",
        model_identifier="example/research-tts-v1",
        license_id="CC-BY-NC-4.0",
        license_url="https://creativecommons.org/licenses/by-nc/4.0/",
        commercial_allowed=False,
        recommended_dtype="bf16",
        recommended_runtime="pytorch-worker-venv",
        vram_estimate_gb=6.0,
        requires_remote_code=True,
        requires_auth=True,
        capabilities=CapabilitySet(voice_cloning=True, native_sample_rate_hz=24000),
        disclosure_requirements=("research_only_notice",),
        notes="Synthetic test recipe exercising remote-code and non-commercial gates.",
    )


class TestLicenseReviewAndGateModel(unittest.TestCase):
    """Pure-Python view-model tests that ALWAYS run (even without PySide6)."""

    def test_permissive_ming_recipe_review_and_gate(self) -> None:
        recipe = RecipeRegistry.load_default().get("ming-3.0-tts-0.5b")
        review = LicenseReviewModel.from_recipe(recipe)

        self.assertEqual(review.recipe_id, "ming-3.0-tts-0.5b")
        self.assertEqual(review.display_name, recipe.display_name)
        self.assertEqual(review.upstream_repo, recipe.upstream_repo)
        self.assertEqual(review.model_identifier, recipe.model_identifier)
        self.assertEqual(review.license_id, "MIT")
        self.assertEqual(review.license_url, "https://opensource.org/licenses/MIT")
        self.assertTrue(review.commercial_allowed)
        self.assertFalse(review.requires_remote_code)
        self.assertEqual(review.disclosure_requirements, ())
        self.assertEqual(review.warning_lines, ())

        gate = LicenseGateState(review=review)
        self.assertFalse(gate.can_proceed)
        self.assertEqual(len(gate.blocking_reasons), 1)
        with self.assertRaises(PermissionError):
            gate.require_confirmed()

        self.assertTrue(gate.set_accepted(True))
        self.assertTrue(gate.can_proceed)
        self.assertEqual(gate.blocking_reasons, ())
        gate.require_confirmed()

    def test_conditional_fish_recipe_surfaces_revenue_cap_and_attribution(self) -> None:
        recipe = RecipeRegistry.load_default().get("fish-audio-drama-3")
        review = LicenseReviewModel.from_recipe(recipe)

        self.assertEqual(review.recipe_id, "fish-audio-drama-3")
        self.assertEqual(review.license_id, "Fish-Audio-Community-License")
        self.assertTrue(review.commercial_allowed)
        self.assertFalse(review.requires_remote_code)
        self.assertIn("fish_community_attribution", review.disclosure_requirements)
        self.assertIn("revenue_cap_notice", review.disclosure_requirements)
        self.assertIn("no_third_party_tts_api", review.disclosure_requirements)

        joined_warnings = "\n".join(review.warning_lines)
        self.assertIn("500,000", joined_warnings)
        self.assertIn("Attribution", joined_warnings)
        self.assertIn("revenue", joined_warnings.lower())

        gate = LicenseGateState(review=review)
        self.assertFalse(gate.can_proceed)
        gate.set_accepted(True)
        self.assertTrue(gate.can_proceed)

    def test_archived_chatterbox_recipe_surfaces_perth_watermark_disclosure(self) -> None:
        recipe = RecipeRegistry.load_default().get("chatterbox-multilingual-v3")
        review = LicenseReviewModel.from_recipe(recipe)

        self.assertEqual(review.recipe_id, "chatterbox-multilingual-v3")
        self.assertEqual(review.disclosure_requirements, ("perth_watermark",))
        joined_warnings = "\n".join(review.warning_lines)
        self.assertIn("perth_watermark", joined_warnings)
        self.assertIn("PerTh watermark", joined_warnings)
        self.assertIn("Archived", joined_warnings)

        gate = LicenseGateState(review=review)
        self.assertFalse(gate.can_proceed)
        gate.set_accepted(True)
        self.assertTrue(gate.can_proceed)

    def test_remote_code_recipe_requires_both_acknowledgements(self) -> None:
        recipe = _make_remote_code_noncommercial_recipe()
        review = LicenseReviewModel.from_recipe(recipe)

        self.assertFalse(review.commercial_allowed)
        self.assertTrue(review.requires_remote_code)
        self.assertTrue(review.requires_auth)
        joined = "\n".join(review.warning_lines).lower()
        self.assertIn("non-commercial", joined)
        self.assertIn("remote code", joined)
        self.assertIn("authentication", joined)

        gate = LicenseGateState(review=review)
        self.assertFalse(gate.can_proceed)
        self.assertEqual(len(gate.blocking_reasons), 2)

        # Accepting license alone MUST stay blocked
        self.assertFalse(gate.set_accepted(True))
        self.assertFalse(gate.can_proceed)
        self.assertEqual(len(gate.blocking_reasons), 1)
        with self.assertRaises(PermissionError):
            gate.require_confirmed()

        # Acknowledging remote code alone MUST stay blocked
        gate.reset()
        self.assertFalse(gate.set_remote_code_acknowledged(True))
        self.assertFalse(gate.can_proceed)

        # Both acknowledgements unblock the gate
        self.assertTrue(gate.set_accepted(True))
        self.assertTrue(gate.can_proceed)
        self.assertEqual(gate.blocking_reasons, ())
        gate.require_confirmed()

    def test_all_catalog_recipes_build_review_model_and_start_blocked(self) -> None:
        registry = RecipeRegistry.load_default()
        self.assertGreater(len(registry), 0)
        for recipe in registry:
            with self.subTest(recipe_id=recipe.id):
                review = LicenseReviewModel.from_recipe(recipe)
                self.assertEqual(review.recipe_id, recipe.id)
                self.assertTrue(review.upstream_repo)
                self.assertTrue(review.license_id)
                self.assertTrue(review.license_url)
                summary = review.format_summary_text()
                self.assertIn(recipe.upstream_repo, summary)
                self.assertIn(recipe.license_id, summary)
                gate = LicenseGateState(review=review)
                self.assertFalse(gate.can_proceed)


@unittest.skipUnless(pyside6_available(), "PySide6 not installed")
class TestLicenseConfirmationDialogWidget(unittest.TestCase):
    """Headless Qt offscreen tests for LicenseConfirmationDialog (executed in CI gui-offscreen)."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_dialog_blocks_until_explicit_acceptance_for_fish_and_chatterbox(self) -> None:
        assert LicenseConfirmationDialog is not None
        registry = RecipeRegistry.load_default()

        fish_dialog = LicenseConfirmationDialog(registry.get("fish-audio-drama-3"))
        self.assertFalse(fish_dialog.confirm_button.isEnabled())
        self.assertFalse(fish_dialog.can_confirm())
        self.assertTrue(fish_dialog.remote_code_checkbox.isHidden())
        self.assertIn("Fish-Audio-Community-License", fish_dialog.summary_text())
        self.assertIn("500,000", fish_dialog.summary_text())
        self.assertIn("Attribution", fish_dialog.summary_text())

        # Programmatic accept() cannot bypass unchecked gate
        fish_dialog.accept()
        self.assertFalse(fish_dialog.is_confirmed)

        # Checking accept enables confirm button and allows acceptance
        fish_dialog.accept_checkbox.setChecked(True)
        self.assertTrue(fish_dialog.confirm_button.isEnabled())
        self.assertTrue(fish_dialog.can_confirm())
        fish_dialog.confirm_button.click()
        self.assertTrue(fish_dialog.is_confirmed)
        fish_dialog.close()

        chatter_dialog = LicenseConfirmationDialog(registry.get("chatterbox-multilingual-v3"))
        self.assertIn("perth_watermark", chatter_dialog.summary_text())
        self.assertFalse(chatter_dialog.confirm_button.isEnabled())
        chatter_dialog.cancel_button.click()
        self.assertFalse(chatter_dialog.is_confirmed)
        chatter_dialog.close()

    def test_dialog_requires_remote_code_checkbox_when_flagged(self) -> None:
        assert LicenseConfirmationDialog is not None
        recipe = _make_remote_code_noncommercial_recipe()
        dialog = LicenseConfirmationDialog(recipe)

        self.assertFalse(dialog.remote_code_checkbox.isHidden())
        self.assertFalse(dialog.confirm_button.isEnabled())

        dialog.accept_checkbox.setChecked(True)
        self.assertFalse(dialog.confirm_button.isEnabled())
        dialog.accept()
        self.assertFalse(dialog.is_confirmed)

        dialog.remote_code_checkbox.setChecked(True)
        self.assertTrue(dialog.confirm_button.isEnabled())
        dialog.confirm_button.click()
        self.assertTrue(dialog.is_confirmed)
        self.assertNotIn("torch", sys.modules)
        dialog.close()


if __name__ == "__main__":
    unittest.main()
