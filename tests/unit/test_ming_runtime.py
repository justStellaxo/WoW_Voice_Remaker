"""Model-free checks for the public Ming dense and Tiny reference APIs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from wow_voice_remaker.workers.colab_batch import (
    BatchRenderItem,
    BatchRequest,
    BatchVoiceDesignItem,
    build_single_file_batch_script,
    parse_result_json_marker,
)
from wow_voice_remaker.workers.real_worker_templates.ming3_tts_worker import (
    MING3_0_5B_CHECKPOINT,
    MING3_TINY_CHECKPOINT,
    Ming3TTSBackend,
)
from wow_voice_remaker.workers.real_worker_templates.ming_runtime import MingRuntime


class _DenseModel:
    sample_rate = 44100

    def __init__(self, checkpoint, *, device, text_normalization):
        self.checkpoint = checkpoint
        self.last = {}

    def synthesize(
        self,
        *,
        task,
        text,
        controls=None,
        language_id=None,
        prompt_wav_path=None,
        prompt_text=None,
        instruction=None,
        use_spk_emb=False,
        use_zero_spk_emb=False,
    ):
        self.last = locals()
        return [[0.125, -0.125] * 512]


class _TinyModel:
    sample_rate = 44100

    @classmethod
    def from_pretrained(cls, checkpoint, *, device, dtype, text_normalization):
        if dtype != "bf16":
            raise ValueError("Tiny requires BF16")
        return cls()

    def generate(
        self,
        *,
        task,
        text,
        style=None,
        prompt_wav=None,
        prompt_text=None,
        target_language=None,
        instruction=None,
    ):
        self.last = locals()
        return SimpleNamespace(waveform=[[0.125, -0.125] * 512])


@patch.dict(
    sys.modules,
    {
        "ming_tts": SimpleNamespace(MingTTS=_DenseModel),
        "ming_tiny": SimpleNamespace(MingTinyTTS=_TinyModel),
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False), manual_seed=lambda seed: None,
        ),
    },
)
class TestMingRuntime(unittest.TestCase):
    def test_dense_and_tiny_use_distinct_task_and_prompt_fields(self) -> None:
        for tiny, checkpoint in ((True, MING3_TINY_CHECKPOINT), (False, MING3_0_5B_CHECKPOINT)):
            with self.subTest(tiny=tiny):
                runtime = MingRuntime(checkpoint, tiny=tiny, device="cpu")
                wav, rate = runtime.design("One.", "measured")
                self.assertEqual((len(wav[0]), rate), (1024, 44100))
                last = runtime.model.last
                self.assertEqual(last["task"], "voice_design" if tiny else "VOICE_DESIGN")
                self.assertEqual(last["style"] if tiny else last["controls"]["style"], "measured")
                for locale, language in (("enUS", "English"), ("deDE", "German")):
                    runtime.speak("Two.", locale, reference="one.wav", transcript="One.")
                    last = runtime.model.last
                    expected = ("seed" if tiny else "TTS") if locale == "enUS" else "multilingual"
                    self.assertEqual(last["task"], expected if tiny else expected.upper())
                    self.assertEqual(last["target_language" if tiny else "language_id"], language)
                    self.assertEqual(last["prompt_text"], "One.")
                    self.assertEqual(last["prompt_wav" if tiny else "prompt_wav_path"], "one.wav")
                runtime.speak("Three.", "enUS", delivery={"instruction": "Confident"})
                self.assertEqual(runtime.model.last["instruction"], "Confident")
                self.assertEqual(runtime.model.last["task"], "freeform" if tiny else "FREEFORM")
                with self.assertRaises(ValueError):
                    runtime.speak("Four.", "unsupported")
        with self.assertRaises(ValueError):
            Ming3TTSBackend(checkpoint=MING3_TINY_CHECKPOINT, dtype="float16")

    def test_generated_runner_calls_both_reference_interfaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            # Each stage is a new process, so the stand-ins have to be importable files.
            for name, body in {
                "torch": """from types import SimpleNamespace
cuda = SimpleNamespace(is_available=lambda: True)
manual_seed = lambda seed: None
""",
                "ming_tts": "from tests.unit.test_ming_runtime import _DenseModel as MingTTS",
                "ming_tiny": "from tests.unit.test_ming_runtime import _TinyModel as MingTinyTTS",
            }.items():
                (directory / f"{name}.py").write_text(body, encoding="utf-8")
            root = Path(__file__).resolve().parents[2]
            paths = (directory, root, root / "src")
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
            for variant in ("0.5b", "tiny"):
                request = BatchRequest(
                    request_id="portable",
                    engine_id="ming-3.0-tts-" + variant,
                    items=(BatchRenderItem("job", "line", "key", "Test.", voice_profile_id="v"),),
                    voice_designs=(BatchVoiceDesignItem("v", "Calm.", "A short test."),),
                    audio_codec="wav",
                )
                script = directory / "single.py"
                build_single_file_batch_script(request, script)
                output = directory / (variant + ".zip")
                proc = subprocess.run(
                    [sys.executable, str(script), "--output-zip", str(output)],
                    env=env, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(parse_result_json_marker(proc.stdout)["status"], "ok")
                with zipfile.ZipFile(output) as zf:
                    doc = json.loads(zf.read("result.json"))
                    self.assertEqual(doc["device"], "cuda:0")
                    self.assertEqual(doc["model_revision"], request.model_revision)
                    self.assertEqual(doc["results"][0]["sample_rate_hz"], 44100)
                    self.assertTrue(zf.read("audio/job.wav").startswith(b"RIFF"))
