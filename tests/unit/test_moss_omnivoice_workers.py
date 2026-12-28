"""MOSS-TTS and OmniVoice workers against stand-ins with the upstream signatures."""

from __future__ import annotations

import importlib
import io
import json
import os
import random
import subprocess
import sys
import threading
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from tests.helpers import temp_dir
from tests.unit.test_real_worker_adapters import _InProcessRpcClient, _write_test_wav
from wow_voice_remaker.cookbook.model_files import OFFLINE_FILES
from wow_voice_remaker.domain import (
    ConfigError,
    DeliveryPlan,
    ProviderError,
    WorkerError,
    sha256_file,
)
from wow_voice_remaker.providers.contracts import DesignVoiceRequest, SynthesisRequest
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.gpu_probe import MockGpuProbe
from wow_voice_remaker.workers.local_models import (
    BUNDLED_WORKERS,
    LocalWorkerSpec,
    local_tts_session,
    worker_spec,
)
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_SYNTHESIS_FAILED,
    E_UNSUPPORTED_CAPABILITY,
)
from wow_voice_remaker.workers.real_worker_templates.moss_tts_worker import (
    MOSS_VARIANTS,
    MossTTSWorker,
)
from wow_voice_remaker.workers.real_worker_templates.omnivoice_worker import (
    OmniVoiceWorker,
    voice_attributes,
)

FAKES = Path(__file__).resolve().parents[1] / "upstream_fakes"
FAKE_MODULES = ("torch", "transformers", "omnivoice")
ENGINES = ("moss-tts-local-v1.5", "moss-tts-8b-v1.5", "moss-voice-generator", "omnivoice")
PROBE = MockGpuProbe()


def write_checkpoints(root: Path) -> dict[str, Path]:
    folders = {}
    for name in (*MOSS_VARIANTS, "codec-v1", "codec-v2"):
        folders[name] = root / name
        folders[name].mkdir(parents=True)
        (folders[name] / "config.json").write_text(json.dumps({"variant": name}), "utf-8")
    folders["omnivoice"] = root / "omnivoice"
    (root / "omnivoice" / "audio_tokenizer").mkdir(parents=True)
    (root / "omnivoice" / "audio_tokenizer" / "model.safetensors").write_bytes(b"fixture")
    return folders


class FakeUpstreamCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_upstream_"))
        self.enterContext(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.object(sys, "path", [str(FAKES), *sys.path]))
        for name in FAKE_MODULES:
            sys.modules.pop(name, None)
        self.torch, self.transformers, self.omnivoice = (
            importlib.import_module(name) for name in FAKE_MODULES
        )
        self.folders = write_checkpoints(self.tmp / "models")
        self.reference = self.tmp / "ref.wav"
        _write_test_wav(self.reference, 24000)
        self.out = self.tmp / "out.wav"

    def worker(self, engine: str, **options):
        options.update(stdout=io.BytesIO(), stderr=io.StringIO())
        if engine == "omnivoice":
            return OmniVoiceWorker(
                checkpoint=str(self.folders[engine]), gpu_probe=PROBE, **options
            )
        return MossTTSWorker(**self.moss_options(engine), **options)

    def moss_options(self, variant: str) -> dict:
        codec = "codec-v2" if variant == "local" else "codec-v1"
        return {
            "variant": variant, "checkpoint": str(self.folders[variant]),
            "codec_checkpoint": str(self.folders[codec]), "gpu_probe": PROBE,
        }

    def params(self, **changes) -> dict:
        return {
            "job_id": "job", "text": "Stay a while.", "locale": "enUS",
            "voice_profile_id": "profile", "output_wav_path": str(self.out), "seed": 7,
            **changes,
        }

    def cloning(self, **changes) -> dict:
        return self.params(
            reference_audio_path=str(self.reference), reference_transcript="Reference.", **changes
        )

    def design(self, **changes) -> dict:
        return {
            "request_id": "design", "description": "Elderly male baritone, calm.",
            "audition_text": "Greetings.", "locale": "enUS", "seed": 7,
            "output_wav_path": str(self.out), **changes,
        }

    def synthesize(self, worker, **changes) -> dict:
        return worker.handle_synthesize(self.params(**changes), threading.Event())

    def valid_params(self, engine: str) -> dict:
        if engine == "voice-generator":
            return self.params(delivery={"instruction": "Old man"})
        return self.cloning()

    def assert_code(self, code: str, call, *args) -> WorkerError:
        with self.assertRaises(WorkerError) as caught:
            call(*args)
        self.assertEqual(caught.exception.code, code, caught.exception)
        return caught.exception


class TestEveryEngine(FakeUpstreamCase):
    engines = (*MOSS_VARIANTS, "omnivoice")

    def each_worker(self):
        for engine in self.engines:
            with self.subTest(engine=engine):
                worker = self.worker(engine)
                yield engine, worker
                worker.on_shutdown()

    def step_module(self, engine: str):
        if engine == "omnivoice":
            return self.omnivoice.models[-1]
        model = self.transformers.models[-1]
        return model.transformer if engine == "local" else model

    def test_writes_mono_pcm16_at_the_declared_rate(self) -> None:
        for engine, worker in self.each_worker():
            result = worker.handle_synthesize(self.valid_params(engine), threading.Event())
            with wave.open(str(self.out), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth()), (1, 2))
                self.assertEqual(
                    wav.getframerate(), worker.get_capabilities().native_sample_rate_hz
                )
            self.assertEqual(result["sha256"], sha256_file(self.out))
            self.assertEqual((result["channels"], result["duration_ms"]), (1, 100))
            self.assertGreaterEqual(result["peak_vram_mb"], 1234)

    def test_seed_is_applied_after_the_cold_load(self) -> None:
        for engine, worker in self.each_worker():
            hashes = []
            for seed in (7, 7, 8):
                random.seed()
                params = {**self.valid_params(engine), "seed": seed}
                hashes.append(worker.handle_synthesize(params, threading.Event())["sha256"])
            # The first call also loads the model, which consumes random numbers.
            self.assertEqual(hashes[0], hashes[1])
            self.assertNotEqual(hashes[1], hashes[2])
            self.assertEqual(self.torch.seeds[-3:], [7, 7, 8])

    def test_cancellation_stops_generation_at_the_next_step(self) -> None:
        for engine, worker in self.each_worker():
            worker.handle_synthesize(self.valid_params(engine), threading.Event())
            self.out.unlink()
            module = self.step_module(engine)
            module.steps = 0
            cancel = threading.Event()
            module.on_step = cancel.set
            self.assert_code(
                E_CANCELLED, worker.handle_synthesize, self.valid_params(engine), cancel
            )
            self.assertEqual(module.steps, 1)
            self.assertFalse(module.hooks)
            self.assertFalse(self.out.exists())
            # A cancelled job does not affect the next one.
            module.on_step = None
            worker.handle_synthesize(self.valid_params(engine), threading.Event())

    def test_cancelled_before_start_does_not_load_a_model(self) -> None:
        cancel = threading.Event()
        cancel.set()
        for engine, worker in self.each_worker():
            self.assert_code(
                E_CANCELLED, worker.handle_synthesize, self.valid_params(engine), cancel
            )
        self.assertFalse(self.transformers.loads or self.omnivoice.models)

    def test_cuda_oom_is_retryable_and_clears_the_cache(self) -> None:
        for engine, worker in self.each_worker():
            module = self.omnivoice if engine == "omnivoice" else self.transformers
            self.torch.cache_clears.clear()
            with patch.object(module, "mode", "oom"):
                error = self.assert_code(
                    E_CUDA_OOM, worker.handle_synthesize, self.valid_params(engine),
                    threading.Event(),
                )
            self.assertTrue(error.retryable)
            self.assertIn("vram_free_mb", error.details)
            self.assertTrue(self.torch.cache_clears)
            worker.handle_synthesize(self.valid_params(engine), threading.Event())

    def test_invalid_requests_fail_before_loading(self) -> None:
        for engine, worker in self.each_worker():
            valid = self.valid_params(engine)
            for change in (
                {"text": " "}, {"text": None}, {"seed": 2**64}, {"seed": "7"}, {"locale": "xxXX"},
                {"output_wav_path": ""}, {"voice_profile_id": ""}, {"delivery": {"pace": 0}},
                {"reference_transcript": 3},
            ):
                with self.subTest(engine=engine, change=change):
                    self.assert_code(
                        E_INVALID_PARAMS, worker.handle_synthesize, {**valid, **change},
                        threading.Event(),
                    )
            self.assert_code(
                E_UNSUPPORTED_CAPABILITY, worker.handle_synthesize,
                {**valid, "reusable_prompt_path": "voice.pt"}, threading.Event(),
            )
            if worker.get_capabilities().voice_cloning:
                self.assert_code(
                    E_INVALID_PARAMS, worker.handle_synthesize,
                    {**valid, "reference_audio_path": str(self.tmp / "missing.wav")},
                    threading.Event(),
                )
        self.assertFalse(self.transformers.loads or self.omnivoice.models)

    def test_missing_dependencies_and_broken_checkpoints_are_load_errors(self) -> None:
        for engine, worker in self.each_worker():
            package = "omnivoice" if engine == "omnivoice" else "transformers"
            with patch.dict(sys.modules, {package: None}):
                self.assert_code(
                    E_MODEL_LOAD, worker.handle_synthesize, self.valid_params(engine),
                    threading.Event(),
                )
        (self.folders["omnivoice"] / "audio_tokenizer" / "model.safetensors").unlink()
        (self.folders["local"] / "config.json").unlink()
        for engine in ("local", "omnivoice"):
            self.assert_code(
                E_MODEL_LOAD, self.worker(engine).handle_synthesize, self.valid_params(engine),
                threading.Event(),
            )
        self.assertFalse(self.omnivoice.models)

    def test_rpc_lifecycle_unloads_once(self) -> None:
        for engine in self.engines:
            if engine == "omnivoice":
                cls, options = OmniVoiceWorker, {
                    "checkpoint": str(self.folders[engine]), "gpu_probe": PROBE,
                }
            else:
                cls, options = MossTTSWorker, self.moss_options(engine)
            with self.subTest(engine=engine), _InProcessRpcClient(cls, **options) as client:
                recipe = RecipeRegistry.load_default().get(client.worker.engine_id)
                self.assertEqual(
                    client.call("capabilities")["result"], recipe.capabilities.to_dict()
                )
                response = client.call("synthesize", self.valid_params(engine))
                self.assertIn("result", response, response)
                self.assertEqual(client.progress_events[-1]["percent"], 100)
                backend = client.worker._backend
                self.assertIsNotNone(backend._model)
                with patch.object(backend, "unload", wraps=backend.unload) as unload:
                    self.assertIn("result", client.call("shutdown", {"timeout_s": 1.0}))
                    client._thread.join(3)
                    client.worker.on_shutdown()
                    unload.assert_called_once_with()
                self.assertIsNone(backend._model)


class TestMoss(FakeUpstreamCase):
    def test_local_transformer_mixes_stereo_down_and_follows_the_model_card(self) -> None:
        worker = self.worker("local")
        result = worker.handle_synthesize(self.cloning(locale="deDE"), threading.Event())
        (processor,), (model,) = self.transformers.processors, self.transformers.models
        message = processor.messages[0]
        self.assertEqual(message["reference"], [str(self.reference)])
        self.assertEqual((message["language"], message["instruction"]), ("German", None))
        options = model.options[0]
        self.assertEqual(
            [options[key] for key in ("audio_temperature", "audio_top_p", "audio_top_k",
                                      "audio_repetition_penalty", "max_new_tokens")],
            [1.7, 0.8, 25, 1.0, 4096],
        )
        with wave.open(str(self.out), "rb") as wav:
            sample = int.from_bytes(wav.readframes(1), "little", signed=True)
        # The fixture's right channel is silent, so the mix has half the left level.
        random.seed(7)
        self.assertEqual(sample, round(random.randint(1, 900) / 1000 / 2 * 32768))
        self.assertEqual(result["warnings"], [])
        self.assertEqual(self.torch.cudnn_enabled, [False])
        self.assertEqual(self.transformers.loads[1][1]["attn_implementation"], "sdpa")
        self.assertEqual(self.transformers.loads[1][1]["torch_dtype"], "bfloat16")

    def test_codec_placement_and_cpu_precision(self) -> None:
        for variant, options, expected in (
            ("local", {}, ("cuda:0", "cuda:0")),
            ("8b", {}, ("cuda:0", "cpu")),
            ("8b", {"codec_device": "cuda:1"}, ("cuda:0", "cuda:1")),
            ("voice-generator", {}, ("cuda:0", "cuda:0")),
            ("local", {"device": "cpu"}, ("cpu", "cpu")),
        ):
            with self.subTest(variant=variant, options=options):
                worker = self.worker(variant, **options)
                worker.handle_synthesize(self.valid_params(variant), threading.Event())
                codec = self.transformers.processors[-1].audio_tokenizer
                self.assertEqual((self.transformers.models[-1].device, codec.device), expected)
        self.assertEqual(self.transformers.loads[-2][1]["codec_weight_dtype"], "fp32")
        self.assertEqual(self.transformers.loads[-1][1]["torch_dtype"], "float32")
        self.assertEqual(self.transformers.loads[-1][1]["attn_implementation"], "eager")

    def test_flash_attention_is_used_when_installed(self) -> None:
        sys.modules["flash_attn"] = types.ModuleType("flash_attn")
        sys.modules["flash_attn"].__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
        self.synthesize(self.worker("local"))
        (_, processor), (_, model) = self.transformers.loads
        self.assertEqual(model["attn_implementation"], "flash_attention_2")
        self.assertEqual(processor["codec_attention_implementation"], "flash_attention_2")

    def test_controls_the_model_card_does_not_document_produce_warnings(self) -> None:
        warnings = " ".join(self.synthesize(
            self.worker("8b"), delivery={"instruction": "angry", "pace": 1.2}
        )["warnings"])
        for text in ("delivery pace", "style instruction", "no reference"):
            self.assertIn(text, warnings)
        self.assertIsNone(self.transformers.processors[0].messages[0]["instruction"])

    def test_runaway_and_empty_results_are_not_saved(self) -> None:
        for mode, variant in (("truncated", "local"), ("truncated", "8b"), ("empty", "8b")):
            with self.subTest(mode=mode, variant=variant), patch.object(
                self.transformers, "mode", mode
            ):
                self.assert_code(
                    E_SYNTHESIS_FAILED, self.worker(variant).handle_synthesize, self.params(),
                    threading.Event(),
                )
            self.assertFalse(self.out.exists())
        with patch.object(self.transformers, "mode", "two_segments"):
            self.assertIn("2 segments", " ".join(self.synthesize(self.worker("8b"))["warnings"]))

    def test_out_of_memory_during_load_stays_retryable(self) -> None:
        with patch.object(self.transformers, "mode", "load_oom"):
            self.assert_code(
                E_CUDA_OOM, self.worker("8b").handle_synthesize, self.params(), threading.Event()
            )

    def test_voice_generator_designs_but_does_not_clone(self) -> None:
        worker = self.worker("voice-generator")
        result = worker.handle_design_voice(self.design(), threading.Event())
        self.assertEqual((result["sample_rate_hz"], result["reusable_prompt_path"]), (24000, None))
        message = self.transformers.processors[0].messages[0]
        self.assertEqual(message["instruction"], "Elderly male baritone, calm.")
        self.assertIs(message["normalize"], True)
        self.assertEqual(self.transformers.models[0].options[0]["audio_repetition_penalty"], 1.1)
        for code, params in (
            (E_INVALID_PARAMS, self.params()),
            (E_INVALID_PARAMS, self.params(locale="deDE", delivery={"instruction": "Old"})),
            (E_UNSUPPORTED_CAPABILITY, self.cloning()),
        ):
            self.assert_code(code, worker.handle_synthesize, params, threading.Event())

    def test_speech_models_do_not_design_voices(self) -> None:
        for variant in ("local", "8b"):
            self.assert_code(
                E_UNSUPPORTED_CAPABILITY, self.worker(variant).handle_design_voice, self.design(),
                threading.Event(),
            )


class TestOmniVoice(FakeUpstreamCase):
    def test_cloning_passes_transcript_language_and_speed(self) -> None:
        worker = self.worker("omnivoice")
        result = worker.handle_synthesize(
            self.cloning(locale="esMX", delivery={
                "pace": 1.25, "instruction": "Whispering young woman",
            }), threading.Event(),
        )
        (model,) = self.omnivoice.models
        self.assertEqual(model.load_options, {
            "path": str(self.folders["omnivoice"]), "device_map": "cuda:0", "dtype": "float16",
        })
        # The recording decides the identity, so only the style is taken from the text.
        self.assertEqual(model.calls, [{
            "text": "Stay a while.", "language": "es", "ref_text": "Reference.",
            "ref_audio": str(self.reference), "instruct": "whisper", "speed": 1.25,
        }])
        self.assertIn("whisper", " ".join(result["warnings"]))

    def test_reference_without_transcript_is_rejected(self) -> None:
        self.assert_code(
            E_INVALID_PARAMS, self.worker("omnivoice").handle_synthesize,
            self.params(reference_audio_path=str(self.reference)), threading.Event(),
        )
        self.assertFalse(self.omnivoice.models)

    def test_voice_design_uses_only_the_supported_vocabulary(self) -> None:
        worker = self.worker("omnivoice")
        worker.handle_design_voice(self.design(), threading.Event())
        self.assertEqual(
            self.omnivoice.models[0].calls[0]["instruct"], "male, elderly, low pitch"
        )
        error = self.assert_code(
            E_INVALID_PARAMS, worker.handle_design_voice,
            self.design(description="Heroic and noble"), threading.Event(),
        )
        self.assertIn("middle-aged", error.message)

    def test_description_mapping(self) -> None:
        for description, locale, expected in (
            ("A female voice, not male", "enUS", ["female"]),
            ("Warm adult female mezzo-soprano", "enUS", ["female"]),
            ("Stout elderly male bass-baritone", "enUS", ["male", "elderly", "low pitch"]),
            ("Clear young female soprano", "enUS", ["female", "young adult", "high pitch"]),
            ("Man with a british accent, very low pitch", "enUS",
             ["male", "very low pitch", "british accent"]),
            ("Man with a british accent", "deDE", ["male"]),
            ("Woman without a russian accent", "enUS", ["female"]),
            ("Balanced neutral narrator with whispery texture", "enUS", []),
        ):
            with self.subTest(description=description, locale=locale):
                self.assertEqual(voice_attributes(description, locale), expected)

    def test_gendered_archetypes_map_to_their_declared_attributes(self) -> None:
        data = json.loads(
            (FAKES.parents[1] / "recipes" / "archetypes.json").read_text("utf-8")
        )
        for item in data["archetypes"]:
            with self.subTest(archetype=item["id"]):
                found = voice_attributes(item["design_prompt"], "enUS")
                gender = [name for name in found if name in ("male", "female")]
                self.assertEqual(gender, [] if item["sex"] == "neutral" else [item["sex"]])
                self.assertEqual("elderly" in found, item["age_band"] == "elderly")

    def test_line_without_reference_or_attribute_warns_about_the_random_voice(self) -> None:
        result = self.synthesize(self.worker("omnivoice"))
        self.assertIn("from the seed", " ".join(result["warnings"]))
        self.assertIsNone(self.omnivoice.models[0].calls[0]["instruct"])


class TestInstalledSessions(unittest.TestCase):
    """Verified folders, codec routing and the real subprocess boundary."""

    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_sessions_"))
        self.models = self.tmp / "models"
        self.registry = RecipeRegistry.load_default()
        self.reference = self.tmp / "ref.wav"
        _write_test_wav(self.reference, 24000)
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(self.tmp), "USERPROFILE": str(self.tmp),
            "PYTHONPATH": os.pathsep.join((str(FAKES), os.environ.get("PYTHONPATH", ""))),
        }))
        self.enterContext(patch(
            "wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe", return_value=PROBE
        ))

    def install(self, recipe_id: str, variant: str) -> Path:
        recipe = self.registry.get(recipe_id)
        folder = self.models / recipe_id / str(recipe.download_revision)
        files = []
        for name in sorted(OFFLINE_FILES[recipe_id]):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps({"variant": variant}) if name == "config.json" else "fixture"
            path.write_text(text, "utf-8")
            files.append({
                "path": name, "size": path.stat().st_size, "sha256": sha256_file(path),
            })
        (folder / "provision_receipt.json").write_text(json.dumps({
            "schema_version": "1.0", "status": "verified", "recipe_id": recipe_id,
            "model_identifier": recipe.model_identifier, "revision": recipe.download_revision,
            "license": {
                "license_id": recipe.license_id, "license_accepted": True,
                "remote_code_acknowledged": recipe.requires_remote_code,
            },
            "total_bytes": sum(item["size"] for item in files), "files": files,
        }), "utf-8")
        return folder

    def session(self, engine: str):
        spec = worker_spec(engine)
        assert spec is not None
        command = [
            sys.executable, "-m", spec.default_module, "--worker-id", spec.worker_id, *spec.args,
        ]
        self.enterContext(patch.object(LocalWorkerSpec, "command", return_value=command))
        return local_tts_session(self.registry, engine, models_root=self.models)

    def install_engine(self, engine: str) -> None:
        spec = worker_spec(engine)
        assert spec is not None
        self.install(engine, spec.args[-1] if spec.args else "omnivoice")
        if spec.codec_recipe_id is not None:
            self.install(
                spec.codec_recipe_id, "codec-v2" if spec.codec_recipe_id[-1] == "2" else "codec-v1"
            )

    def test_each_engine_synthesizes_through_its_isolated_worker(self) -> None:
        for engine in ENGINES:
            self.install_engine(engine)
            clones = self.registry.get(engine).capabilities.voice_cloning
            out = self.tmp / f"{engine}.wav"
            with self.subTest(engine=engine), self.session(engine) as provider:
                result = provider.synthesize(SynthesisRequest(
                    job_id="job", text="For the Alliance.", locale="enUS",
                    voice_profile_id="profile", output_wav_path=out, seed=3,
                    reference_audio_path=self.reference if clones else None,
                    reference_transcript="Reference." if clones else None,
                    delivery=DeliveryPlan(instruction="" if clones else "Old man"),
                ))
                self.assertEqual(
                    result.sample_rate_hz,
                    self.registry.get(engine).capabilities.native_sample_rate_hz,
                )
                self.assertEqual(result.sha256, sha256_file(out))
                design = DesignVoiceRequest(
                    request_id="design", description="Elderly man", audition_text="Greetings.",
                    locale="enUS", seed=1, output_wav_path=out,
                )
                if self.registry.get(engine).capabilities.voice_design:
                    self.assertEqual(provider.design_voice(design).sample_rate_hz, 24000)
                else:
                    with self.assertRaises((ProviderError, WorkerError)):
                        provider.design_voice(design)

    def test_moss_requires_its_verified_codec(self) -> None:
        self.install("moss-tts-8b-v1.5", "8b")
        self.install("moss-audio-tokenizer-v2", "codec-v2")
        with self.assertRaisesRegex(ConfigError, "Install and verify moss-audio-tokenizer in"):
            with self.session("moss-tts-8b-v1.5"):
                self.fail("started without its codec")

    def test_recipes_match_the_worker_defaults(self) -> None:
        for spec in BUNDLED_WORKERS:
            if spec.recipe_id not in ENGINES:
                continue
            recipe = self.registry.get(spec.recipe_id)
            self.assertRegex(str(recipe.download_revision), r"^[0-9a-f]{40}$")
            if spec.codec_recipe_id is None:
                continue
            variant = MOSS_VARIANTS[spec.args[-1]]
            codec = self.registry.get(spec.codec_recipe_id)
            self.assertEqual(variant.checkpoint, recipe.model_identifier)
            self.assertEqual(variant.codec_checkpoint, codec.model_identifier)
            self.assertEqual((recipe.requires_remote_code, codec.requires_remote_code), (True,) * 2)
        omnivoice = self.registry.get("omnivoice")
        self.assertFalse(omnivoice.commercial_allowed)
        self.assertEqual(omnivoice.license_id, "CC-BY-NC")

    def test_modules_import_without_model_packages(self) -> None:
        code = (
            "import sys\n"
            "import wow_voice_remaker.workers.real_worker_templates.moss_tts_worker\n"
            "import wow_voice_remaker.workers.real_worker_templates.omnivoice_worker\n"
            "loaded = {'torch', 'transformers', 'omnivoice', 'numpy'} & set(sys.modules)\n"
            "sys.exit(str(loaded) if loaded else 0)\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
