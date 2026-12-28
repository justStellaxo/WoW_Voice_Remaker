"""Layer 3 tests for deterministic MockASRProvider across all 5 QC modes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wow_voice_remaker.domain import ProviderError
from wow_voice_remaker.providers.contracts import ASRProvider, ASRTranscript
from wow_voice_remaker.providers.mock_asr import VALID_ASR_MODES, MockASRProvider


class TestMockASRProvider(unittest.TestCase):
    def test_protocol_and_all_5_modes(self) -> None:
        self.assertEqual(
            VALID_ASR_MODES,
            {
                "exact",
                "minor_drift",
                "mispronounced_entity",
                "hallucination_loop",
                "severe_mismatch",
            },
        )
        reference = (
            "Bring the sealed charter to Kaelthar at the northern watchtower before sundown."
        )

        asr = MockASRProvider(
            default_mode="exact",
            entity_watchlist=("Kaelthar", "Ironridge"),
            entity_corruptions={"Kaelthar": "Kal tar"},
        )
        self.assertIsInstance(asr, ASRProvider)

        # 1. exact
        t_exact = asr.transcribe(Path("/tmp/utt_exact.wav"), "enUS", reference_text_hint=reference)
        self.assertIsInstance(t_exact, ASRTranscript)
        self.assertEqual(t_exact.text, reference)
        self.assertGreaterEqual(t_exact.confidence, 0.95)
        self.assertEqual(t_exact.locale, "enUS")

        # 2. minor_drift
        asr.set_default_mode("minor_drift")
        t_drift = asr.transcribe(Path("/tmp/utt_drift.wav"), "enUS", reference_text_hint=reference)
        self.assertNotEqual(t_drift.text, reference)
        self.assertIn("Kaelthar", t_drift.text)
        self.assertIn("watchtower", t_drift.text)

        # 3. mispronounced_entity (corrupts watch-list noun while keeping rest intact)
        asr.set_default_mode("mispronounced_entity")
        t_ent = asr.transcribe(Path("/tmp/utt_entity.wav"), "enUS", reference_text_hint=reference)
        self.assertNotIn("Kaelthar", t_ent.text)
        self.assertIn("Kal tar", t_ent.text)
        self.assertIn("northern watchtower before sundown", t_ent.text)

        # 4. hallucination_loop (appends repeated n-gram tail)
        asr.set_default_mode("hallucination_loop")
        t_loop = asr.transcribe(Path("/tmp/utt_loop.wav"), "enUS", reference_text_hint=reference)
        self.assertGreater(len(t_loop.text), len(reference) + 20)
        tail_phrase = "northern watchtower before sundown"
        self.assertGreaterEqual(t_loop.text.lower().count(tail_phrase), 3)

        # 5. severe_mismatch
        asr.set_default_mode("severe_mismatch")
        t_bad = asr.transcribe(Path("/tmp/utt_bad.wav"), "enUS", reference_text_hint=reference)
        self.assertNotIn("charter", t_bad.text.lower())
        self.assertLess(t_bad.confidence, 0.5)

    def test_per_path_per_utterance_and_watchlist_auto_corruption(self) -> None:
        asr = MockASRProvider(
            default_mode="exact",
            mode_by_path={"clip_loop.wav": "hallucination_loop"},
            mode_by_utterance={"utt_007": "mispronounced_entity"},
            entity_watchlist=("Valdris",),
            custom_transcripts={"override.wav": "Custom explicit transcript text."},
        )

        ref = "Seek Valdris beyond the frozen river."
        res_exact = asr.transcribe(Path("/tmp/utt_001.wav"), "enUS", reference_text_hint=ref)
        self.assertEqual(res_exact.text, ref)

        res_ent = asr.transcribe(Path("/tmp/utt_007_v1.wav"), "enUS", reference_text_hint=ref)
        self.assertNotIn("Valdris", res_ent.text)
        self.assertIn("frozen river", res_ent.text)

        res_loop = asr.transcribe(
            Path("/tmp/clip_loop.wav"), "enUS", reference_text_hint="Take this."
        )
        self.assertGreaterEqual(res_loop.text.count("bring me the crystal"), 3)

        res_custom = asr.transcribe(Path("/tmp/override.wav"), "enUS", reference_text_hint=ref)
        self.assertEqual(res_custom.text, "Custom explicit transcript text.")

    def test_validation_and_require_file_exists(self) -> None:
        with self.assertRaises(ValueError):
            MockASRProvider(default_mode="nonexistent_mode")

        strict_asr = MockASRProvider(require_file_exists=True)
        with self.assertRaises(ProviderError):
            strict_asr.transcribe(
                Path("/nonexistent/audio_clip.wav"), "enUS", reference_text_hint="Hi"
            )

        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "present.wav"
            existing.write_bytes(b"RIFF")
            t = strict_asr.transcribe(existing, "enUS", reference_text_hint="Hello friend.")
            self.assertEqual(t.text, "Hello friend.")


if __name__ == "__main__":
    unittest.main()
