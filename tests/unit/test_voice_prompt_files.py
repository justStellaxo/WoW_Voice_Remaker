"""Optional CPU tensor round-trips with no model or external downloads."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wow_voice_remaker.domain import WorkerError, sha256_file
from wow_voice_remaker.workers.protocol import E_INVALID_PARAMS, E_MODEL_LOAD
from wow_voice_remaker.workers.real_worker_templates.qwen3_tts_worker import Qwen3TTSBackend


class TestQwenPromptStorage(unittest.TestCase):
    def test_missing_format_dependency_fails_before_model_loading(self) -> None:
        with (
            patch.dict(sys.modules, {"safetensors.torch": None}),
            self.assertRaises(WorkerError) as err,
        ):
            Qwen3TTSBackend().extract_prompt(
                reference_audio_path=Path("unused.wav"),
                reference_transcript="",
                output_prompt_path=Path("unused.prompt"),
            )
        self.assertEqual(err.exception.code, E_MODEL_LOAD)

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
        "Optional CPU tensor round-trip requires torch and safetensors",
    )
    def test_reopen_replace_and_reject_wrong_checkpoint_or_legacy_data(self) -> None:
        import torch
        from safetensors import safe_open

        embedding = torch.tensor([0.25, 0.125], dtype=torch.bfloat16)
        codes = torch.tensor([[2, 4], [6, 8]], dtype=torch.long)

        def create_prompt(*, ref_audio: str, ref_text: str | None, x_vector_only_mode: bool):
            self.assertEqual(x_vector_only_mode, not ref_text)
            return [
                SimpleNamespace(
                    ref_spk_embedding=embedding, ref_code=None if x_vector_only_mode else codes
                )
            ]

        writer = Qwen3TTSBackend(device="cpu")
        writer._base_model = SimpleNamespace(create_voice_clone_prompt=create_prompt)
        reader = Qwen3TTSBackend(device="cpu")
        module = SimpleNamespace(VoiceClonePromptItem=SimpleNamespace)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"qwen_tts": module}),
            patch.object(torch, "load", side_effect=AssertionError("Unexpected object load")),
        ):
            target = Path(tmp) / "voice.prompt"
            for transcript in ("Hold fast.", "", "A new line."):
                out = writer.extract_prompt(
                    reference_audio_path=Path(tmp) / "test.wav",
                    reference_transcript=transcript,
                    output_prompt_path=target,
                )
                self.assertEqual(out["format_version"], "2")
                self.assertEqual(out["sha256"], sha256_file(target))
                with safe_open(str(target), framework="pt", device="cpu") as source:
                    self.assertEqual(source.metadata()["ref_text"], transcript)
                (item,) = reader._load_saved_prompt(target)
                self.assertTrue(torch.equal(item.ref_spk_embedding, embedding))
                self.assertEqual(item.ref_text, transcript or None)
                self.assertEqual(item.icl_mode, bool(transcript))
                self.assertEqual(item.x_vector_only_mode, not transcript)
                if transcript:
                    self.assertTrue(torch.equal(item.ref_code, codes))
                else:
                    self.assertIsNone(item.ref_code)
                del item
            with self.assertRaises(WorkerError) as incompatible:
                Qwen3TTSBackend(base_checkpoint="other")._load_saved_prompt(target)
            self.assertEqual(incompatible.exception.code, E_INVALID_PARAMS)
            target.write_bytes(b"old format")
            with self.assertRaises(WorkerError) as legacy:
                reader._load_saved_prompt(target)
            self.assertEqual(legacy.exception.code, E_INVALID_PARAMS)
