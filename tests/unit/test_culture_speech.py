"""How a culture reaches the speech engine and the text model without changing the words."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from tests.unit.test_culture_casting import CultureWorkspace
from wow_voice_remaker.dialect import added_dialect
from wow_voice_remaker.domain import CastingBrief
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal
from wow_voice_remaker.queue.manager import RenderQueueManager
from wow_voice_remaker.text.normalizer import TextNormalizer


class _TextModel:
    provider_id = "stub"
    model_id = "stub"

    def __init__(self, change: str = "") -> None:
        self.change = change
        self.contexts: dict[str, dict[str, Any]] = {}

    def infer_casting_brief(self, npc_facts: dict[str, Any]) -> CastingBrief:
        raise NotImplementedError

    def propose_speech_revision(
        self, *, source_text: str, deterministic_text: str, context_facts: dict[str, Any]
    ) -> SpeechRevisionProposal:
        self.contexts[context_facts["npc_name"]] = context_facts
        return SpeechRevisionProposal(
            spoken_text=f"{deterministic_text}{self.change}", delivery_labels=("neutral",),
            changes=(), confidence=0.99, evidence=("npc.race",), model_id=self.model_id,
        )


class TextModelTests(CultureWorkspace):
    def test_without_culture_voices_the_context_is_unchanged(self) -> None:
        model = _TextModel()
        self.svc.prepare_text(use_llm=True, text_provider=model)
        self.assertNotIn("speech_culture", model.contexts["Dwarf Man"])

    def test_culture_is_context_and_added_dialect_waits_for_review(self) -> None:
        self.seed()
        model = _TextModel()
        report = self.svc.prepare_text(use_llm=True, text_provider=model)
        self.assertEqual(model.contexts["Dwarf Man"]["speech_culture"], "Dwarf. Hearty.")
        self.assertNotIn("dialect_wording", model.contexts["Dwarf Man"])
        self.assertNotIn("speech_culture", model.contexts["Nobody"])
        self.assertEqual(report["needs_review_count"], 0)
        report = self.svc.prepare_text(use_llm=True, text_provider=_TextModel(" Ye hear?"))
        self.assertEqual(report["needs_review_count"], 5)

    def test_dialect_wording_is_an_explicit_choice_with_review(self) -> None:
        for options in ({}, {"use_llm": True, "text_provider": _TextModel()}):
            with self.assertRaises(ValueError):
                self.svc.prepare_text(dialect_wording=True, **options)
        self.seed()
        model = _TextModel(" Off with you.")
        report = self.svc.prepare_text(use_llm=True, dialect_wording=True, text_provider=model)
        self.assertIn("A rolling accent.", model.contexts["Dwarf Man"]["dialect_wording"])
        # The speaker without a culture has no dialect, so an ordinary change stays a draft.
        self.assertEqual(report["needs_review_count"], 4)

    def test_spellings_from_the_source_reach_the_voice_unchanged(self) -> None:
        for line in (
            "Aye, ye'll need yer axe.", "Hey mon, da spirits be watchin' ya.",
            "You no take candle!", "'Tis no' my place.",
        ):
            result = TextNormalizer().normalize(line, locale="enUS")
            self.assertEqual((result.spoken_text, list(result.unsupported_tokens)), (line, []))

    def test_only_new_dialect_counts(self) -> None:
        self.assertEqual(added_dialect("Aye, mon.", "Aye, mon. The den."), ())
        self.assertEqual(added_dialect("Yes, man.", "Aye, mon, gonna go."), ("aye", "gonna", "mon"))


class DeliveryTests(CultureWorkspace):
    def _instruction(self, slug: str = "dwarf.male_1", **changes: Any) -> str:
        """Return the style text a real engine receives for one voice."""
        queue = RenderQueueManager(self.svc.db, self.svc.artifact_store)
        design = self.voice(slug)
        context = {
            "project_id": self.svc.project_id, "generation_params_json": "{}",
            "delivery_plan_json": "{}", "archetype_id": design["archetype_id"],
            "design_instruction": design["design_instruction"], "provider_id": "engine",
            "model_revision": "r", "spoken_text": "Aye.", "locale": "enUS", "job_id": "job",
            "utterance_id": "u", "cache_key": "k", "voice_profile_id": design["id"],
            "profile_revision_hash": design["profile_revision_hash"], **changes,
        }
        with mock.patch.object(
            queue, "_resolve_verified_artifact_path",
            side_effect=lambda _project, _kind, sha: Path("voice.wav") if sha else None,
        ):
            request = queue._build_synthesis_request(context, self.tmp / "out.wav")
        return request.delivery.instruction

    def test_accent_is_sent_with_a_description_and_beside_a_recording(self) -> None:
        self.seed()
        accent = "A rolling accent."
        self.assertIn(accent, self._instruction())
        recording = {"reference_audio_sha256": "a" * 64}
        self.assertEqual(self._instruction(**recording), accent)
        # A transcript means that the engine copies the recording in full.
        exact = {**recording, "reference_transcript": "Aye."}
        self.assertEqual(self._instruction(**exact), "")
        styled = {**exact, "delivery_plan_json": '{"instruction": "Whisper."}'}
        self.assertEqual(self._instruction(**styled), f"{accent} Whisper.")
        self.assertEqual(self._instruction("human.neutral_1", **recording), "A plain accent.")
        # Descriptions from earlier versions and those of users.
        old = "A man. Way of speaking: A rolling accent. Bouncing."
        self.assertEqual(
            self._instruction(**recording, design_instruction=old), f"{accent} Bouncing."
        )
        self.assertEqual(self._instruction(**recording, design_instruction="My own."), "")
        # Other voices keep the behaviour they had.
        self.assertEqual(self._instruction(**recording, archetype_id="dwarf_male"), "")


if __name__ == "__main__":
    unittest.main()
