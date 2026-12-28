"""Model-free speech recognition tests with an isolated Python subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from tests.helpers import run_cli_capture, temp_dir
from wow_voice_remaker.cookbook.model_files import (
    RECEIPT_NAME,
    WHISPER_FILES,
    model_installation_lock,
)
from wow_voice_remaker.domain import ConfigError, InsufficientVramError, WorkerError, sha256_file
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.workers import MockGpuProbe
from wow_voice_remaker.workers.local_models import ASR_WORKER, LocalWorkerSpec, local_asr_session

_RUNTIME = """
import os
from pathlib import Path

def log(event):
    with (Path(__file__).parent / "events").open("a", encoding="utf-8") as file:
        print(event, file=file)

class WhisperModel:
    def __init__(self, path, *, device, compute_type, local_files_only):
        assert (Path(path) / "model.bin").read_bytes() == b"fixture"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert local_files_only is True and device == "cuda" and compute_type == "float16"
        log("load")
        print("diagnostic on stdout", flush=True)

    def transcribe(self, audio, *, language, initial_prompt, beam_size, vad_filter):
        assert Path(audio).is_file()
        assert initial_prompt is None
        log("transcribe " + language)
        if Path(audio).stem == "oom":
            raise RuntimeError("CUDA out of memory")
        return iter([dict(start=0.1, end=0.4, text="Hello", confidence=0.9)]), {}
"""


class TestASRWorker(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = root = self.enterContext(temp_dir("wvr_asr_"))
        self.registry = RecipeRegistry.load_default()
        self.recipe = self.registry.get(ASR_WORKER.recipe_id)
        self.folder = folder = root / "models" / self.recipe.id / "main"
        folder.mkdir(parents=True)
        files = []
        for name in sorted(WHISPER_FILES):
            path = folder / name
            path.write_bytes(b"fixture")
            files.append({"path": name, "size": 7, "sha256": sha256_file(path)})
        (folder / RECEIPT_NAME).write_text(json.dumps({
            "schema_version": "1.0", "status": "verified",
            "recipe_id": self.recipe.id, "model_identifier": self.recipe.model_identifier,
            "license": {"license_id": self.recipe.license_id, "license_accepted": True},
            "revision": "main", "files": files, "total_bytes": 7 * len(files),
        }), encoding="utf-8")
        (root / "faster_whisper.py").write_text(_RUNTIME, encoding="utf-8")
        self.events = root / "events"
        self.audio = root / "speech.mp3"
        self.audio.write_bytes(b"example")
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(root), "USERPROFILE": str(root),
            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
            "WOW_VR_MODELS_DIR": str(root / "models"),
        }))
        self.probe = self.enterContext(patch(
            "wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe",
            return_value=MockGpuProbe(),
        ))
        self.command = self.enterContext(patch.object(
            LocalWorkerSpec, "command",
            return_value=[sys.executable, "-m", ASR_WORKER.default_module],
        ))

    def test_separate_cli_process_cannot_start_tts_until_asr_exits(self) -> None:
        program = """
import sys
from pathlib import Path
from unittest.mock import patch
from wow_voice_remaker.domain import ConfigError
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers import MockGpuProbe, local_models
spec = local_models.worker_spec("ming-3.0-tts-0.5b")
cmd = [sys.executable, "-m", spec.default_module, "--worker-id", spec.worker_id, *spec.args]
with (
    patch.object(local_models, "_installed_folder", return_value=Path.cwd()),
    patch.object(local_models, "_worker_command", return_value=cmd),
    patch.object(local_models, "NvidiaSmiGpuProbe", return_value=MockGpuProbe()) as probe,
):
    try:
        with local_models.local_tts_session(RecipeRegistry.load_default(), spec.recipe_id,
                                            models_root=Path("another-model-root")):
            print("started")
    except ConfigError as exc:
        if "already in use" not in str(exc):
            raise
        probe.assert_not_called()
        print("occupied")
"""

        def try_tts() -> str:
            return subprocess.check_output(
                [sys.executable, "-c", program], text=True, timeout=20
            ).strip()

        with local_asr_session(self.registry):
            self.assertEqual(try_tts(), "occupied")
        self.assertEqual(try_tts(), "started")
        self.assertFalse(self.events.exists())

    def test_slot_recovered_after_process_exit_and_reentrant_request(self) -> None:
        subprocess.run(
            [sys.executable, "-c", """
import os
from wow_voice_remaker.workers.local_models import _local_model_slot
with _local_model_slot():
    os._exit(0)
"""],
            check=True, timeout=20,
        )
        with local_asr_session(self.registry) as provider:
            with self.assertRaisesRegex(ConfigError, "already in use"):
                with local_asr_session(self.registry):
                    self.fail("overlapping sessions")
            self.assertTrue(provider._supervisor.is_running)
        self.assertFalse(provider._supervisor.is_running)

    def test_isolated_worker_receives_only_audio_and_reuses_one_model(self) -> None:
        with local_asr_session(self.registry) as provider:
            with self.assertRaisesRegex(ConfigError, "busy"):
                with model_installation_lock(self.folder):
                    self.fail("model replacement while recognizer is active")
            self.assertFalse(self.events.exists())
            with self.assertRaises(ValueError):
                provider.transcribe(self.audio, "enUS", reference_text_hint="The answer")
            self.assertFalse(self.events.exists())
            for locale in ("enUS", "deDE"):
                result = provider.transcribe(self.audio, locale)
                self.assertEqual((result.text, result.locale, result.confidence),
                                 ("Hello", locale, 0.9))
                self.assertEqual(result.model_id, self.recipe.model_identifier)
                self.assertEqual(result.segments[0]["end_ms"], 400)
        self.assertEqual(self.events.read_text("utf-8").splitlines(),
                         ["load", "transcribe en", "transcribe de"])
        self.assertFalse(provider._supervisor.is_running)
        self.assertEqual(provider._supervisor.last_returncode, 0)
        with model_installation_lock(self.folder):
            with self.assertRaisesRegex(ConfigError, "busy"):
                with local_asr_session(self.registry):
                    self.fail("started an ASR worker during a model refresh")

    def test_model_load_and_vram_preflight_happen_in_the_right_order(self) -> None:
        with patch.object(LocalWorkerSpec, "command", return_value=None):
            with self.assertRaisesRegex(ConfigError, "worker environment"):
                with local_asr_session(self.registry):
                    self.fail("no worker runtime")
        self.probe.assert_not_called()
        self.probe.return_value = MockGpuProbe(vram_free_mb=256)
        with self.assertRaises(InsufficientVramError):
            with local_asr_session(self.registry):
                self.fail("insufficient memory")
        (self.folder / "tokenizer.json").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ConfigError, "Install and verify"):
            with local_asr_session(self.registry):
                self.fail("invalid local model")
        self.assertFalse(self.events.exists())

    def test_out_of_memory_and_wrong_handshake_release_the_process_and_slot(self) -> None:
        self.command.return_value.extend(["--worker-id", "other"])
        with self.assertRaisesRegex(ConfigError, "different model"):
            with local_asr_session(self.registry):
                self.fail("wrong worker")
        self.assertFalse(self.events.exists())
        self.command.return_value = [sys.executable, "-m", ASR_WORKER.default_module]
        oom = self.tmp / "oom.wav"
        oom.write_bytes(b"example")
        with self.assertRaises(WorkerError) as failure:
            with local_asr_session(self.registry) as provider:
                provider.transcribe(oom, "enUS")
        self.assertEqual(failure.exception.code, "E_CUDA_OOM")
        self.assertFalse(provider._supervisor.is_running)
        with local_asr_session(self.registry) as another:
            self.assertEqual(another.transcribe(self.audio, "enUS").text, "Hello")

    def test_malformed_transcripts_are_not_scored(self) -> None:
        response = dict(
            locale="enUS", model_id=self.recipe.model_identifier, text="Hello",
            confidence=0.9, segments=[],
        )
        with local_asr_session(self.registry) as provider:
            for field, value in [("model_id", "other"), ("locale", "deDE"), ("text", None),
                                 ("confidence", True), ("confidence", 1.2), ("segments", [1])]:
                with (
                    self.subTest(field=field),
                    patch.object(provider._supervisor, "_call",
                                 return_value={**response, field: value}),
                    self.assertRaisesRegex(WorkerError, "E_MALFORMED_FRAME"),
                ):
                    provider.transcribe(self.audio, "enUS")

    def test_opt_in_via_cli_and_api_uses_actual_delivery_files(self) -> None:
        project = self.tmp / "project"
        svc = self.enterContext(StudioService.init_project(project))
        csv = self.tmp / "input.csv"
        csv.write_text(
            "source,quest,text,id,name\naccept,1,Hello.,2,Guard\n"
            "complete,1,Safe travels.,2,Guard\n", encoding="utf-8"
        )
        svc.apply_corpus("voiceover_csv", csv)
        svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        svc.assign_voices()
        svc.build_render_queue()
        self.assertEqual(svc.run_render_queue().succeeded, 2)
        self.assertEqual(svc.master_succeeded_jobs(max_workers=2)["mastered_count"], 2)
        self.assertEqual(svc.run_qc(max_workers=2)["evaluated"], 2)
        self.assertEqual(svc.run_qc(use_local_asr=True, artifact_ids=[])["evaluated"], 0)
        self.probe.assert_not_called()
        args = ["qc", "run", "--project", str(project), "--workers", "2",
                "--asr-provider", "faster-whisper", "--json"]
        code, output, error = run_cli_capture(args)
        self.assertEqual(code, 0, error)
        result = json.loads(output)
        self.assertEqual((result["evaluated"], result["failed"]), (2, 1))
        self.assertEqual(self.events.read_text("utf-8").splitlines(),
                         ["load", "transcribe en", "transcribe en"])
        self.assertTrue(all(
            row["qc_summary"]["asr_model_id"] == self.recipe.model_identifier
            for row in svc.list_qc_results()
        ))

        server = StudioAPIServer(models_root=self.tmp / "models", secret_store=MemorySecretStore())
        self.addCleanup(server.shutdown)
        server._dispatch("POST", "/api/project/open", {"project_root": str(project)})
        with patch.dict(os.environ, {"WOW_VR_MODELS_DIR": str(self.tmp / "unused")}):
            _, result = server._dispatch("POST", "/api/qc/run", {"use_local_asr": True})
            self.assertEqual(result["result"]["evaluated"], 0)
            opts = {"use_local_asr": True, "include_already_checked": True, "max_workers": 2}
            _, result = server._dispatch("POST", "/api/qc/run", opts)
            self.assertEqual(result["result"]["failed"], 1)
        self.assertEqual(self.probe.call_count, 2)
        row = svc.list_qc_results()[0]
        svc.artifact_store.resolve_path(row["rel_path"]).write_bytes(b"changed")
        checked = svc.run_qc(
            use_local_asr=True, include_already_checked=True, artifact_ids=[row["id"]]
        )
        self.assertIn("QC_HASH_MISMATCH", checked["reports"][0]["failed_codes"])
        self.assertEqual(self.probe.call_count, 2)
