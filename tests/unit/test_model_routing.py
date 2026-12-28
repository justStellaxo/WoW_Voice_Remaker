"""Model identity across project settings, API, CLI and queue requests."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.domain import ConfigError, InsufficientVramError, SecurityError, sha256_file
from wow_voice_remaker.queue import QueueRunReport, RenderQueueManager
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.voices.registry import VoiceRegistry
from wow_voice_remaker.workers.gpu_probe import MockGpuProbe
from wow_voice_remaker.workers.local_models import LocalWorkerSpec, local_tts_session, worker_spec


class TestModelRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_routing_"))
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(self.tmp), "USERPROFILE": str(self.tmp),
        }))
        csv = self.tmp / "one.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        csv.write_text("\n".join(lines.splitlines()[:2]) + "\n", encoding="utf-8")
        self.project = self.tmp / "project"
        self.engine = "ming-3.0-tts-0.5b"
        self.svc = self.enterContext(
            StudioService.init_project(self.project, default_tts_provider=self.engine)
        )
        self.svc.apply_corpus(
            "voiceover_csv",
            csv,
            source_name="one",
            upstream_revision="v1",
            license_notes="Original test fixture",
        )
        self.svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        self.revision = self.svc.get_recipe(self.engine).model_identifier

    def _build(self) -> None:
        profiles = self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.assertEqual({row["model_revision"] for row in profiles}, {self.revision})
        self.assertEqual(self.svc.build_render_queue().created, 1)

    def test_api_and_cli_build_the_same_worker_identity(self) -> None:
        server = StudioAPIServer(models_root=self.tmp / "models", secret_store=MemorySecretStore())
        self.addCleanup(server.shutdown)
        server._dispatch("POST", "/api/project/open", {"project_root": str(self.project)})
        _, result = server._dispatch("POST", "/api/voices/seed", {"auto_approve": True})
        self.assertEqual(result["profiles"][0]["model_revision"], self.revision)
        server._dispatch("POST", "/api/queue/build", {})
        code, _, error = run_cli_capture(["queue", "build", "--project", str(self.project)])
        self.assertEqual(code, 0, error)
        (job,) = self.svc.list_render_jobs()
        self.assertEqual((job["provider_id"], job["model_revision"]), (self.engine, self.revision))
        with self.assertRaises(ConfigError):
            server._dispatch("POST", "/api/queue/build", {"model_revision": False})

    def test_selected_model_and_explicit_custom_revision(self) -> None:
        profile = self.svc.create_voice_profile(
            slug="one", display_name="One", provider_id="qwen3-tts-1.7b"
        )
        recipe = self.svc.get_recipe("qwen3-tts-1.7b-base")
        self.assertEqual(profile["model_revision"], recipe.model_identifier)
        profile = self.svc.create_voice_profile(
            slug="two", display_name="Two", provider_id="custom", model_revision="custom-rev"
        )
        self.assertEqual(profile["model_revision"], "custom-rev")
        for provider in ("custom", "faster-whisper-large-v3-turbo"):
            with self.assertRaises(ConfigError):
                self.svc.build_render_queue(provider_id=provider)

    def test_voice_design_reaches_worker_but_cannot_replace_missing_reference(self) -> None:
        self._build()
        queue = RenderQueueManager(self.svc.db, self.svc.artifact_store)
        (job,) = self.svc.list_render_jobs()
        leased = queue._lease_job(job["id"], lease_owner="test", lease_ttl_seconds=30)
        assert leased
        target = self.tmp / "test.wav"
        request = queue._build_synthesis_request(leased, target)
        self.assertTrue(request.delivery.instruction)
        self.assertIn(leased["design_instruction"], request.delivery.instruction)
        for key in ("reference_audio_sha256", "reusable_prompt_sha256"):
            with self.subTest(key=key), self.assertRaises(SecurityError):
                queue._build_synthesis_request({**leased, key: "0" * 64}, target)

    def _install_fixture(self) -> Path:
        # The receipt covers invented bytes. Only the substitute Ming module
        # below knows how to interpret them.
        folder = self.tmp / "models" / self.engine / "main"
        folder.mkdir(parents=True)
        weights = folder / "test.safetensors"
        weights.write_bytes(b"fixture")
        (folder / "provision_receipt.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "status": "verified",
                    "recipe_id": self.engine,
                    "model_identifier": self.revision,
                    "revision": "main",
                    "license": {"license_id": "MIT", "license_accepted": True},
                    "total_bytes": 7,
                    "files": [{"path": weights.name, "size": 7, "sha256": sha256_file(weights)}],
                }
            ),
            "utf-8",
        )
        return weights

    def test_empty_and_zero_job_runs_do_not_start_a_worker(self) -> None:
        with patch("wow_voice_remaker.services.studio_service.local_tts_session") as start:
            self.assertEqual(self.svc.run_render_queue().processed, 0)
            self._build()
            self.assertEqual(self.svc.run_render_queue(max_jobs=0).processed, 0)
            self.assertTrue(self.svc.run_render_queue(should_pause=lambda: True).paused)
            start.assert_not_called()

    def test_other_provider_jobs_do_not_require_the_selected_runtime(self) -> None:
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.svc.build_render_queue(provider_id="synthetic-tts-local")
        with (
            patch("wow_voice_remaker.services.studio_service.local_tts_session") as start,
            self.assertRaisesRegex(ValueError, "No pending job matches"),
        ):
            self.svc.run_render_queue()
        start.assert_not_called()
        (job,) = self.svc.list_render_jobs()
        self.assertEqual((job["state"], job["attempt_count"]), ("pending", 0))

    def test_selected_anchor_recording_does_not_require_qwen_voice_design(self) -> None:
        engine = "qwen3-tts-1.7b-base"
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.svc.build_render_queue(provider_id=engine)
        (job,) = self.svc.list_render_jobs()
        profile_id = job["voice_profile_id"]
        registry = VoiceRegistry(self.svc.db)
        registry.set_delivery_anchor(profile_id, "neutral", reference_audio_sha256="b" * 64)
        registry.approve_profile(profile_id, "director")
        self.svc.build_render_queue(provider_id=engine)
        with (
            patch("wow_voice_remaker.services.studio_service.local_tts_session") as start,
            patch.object(self.svc, "run_render_queue",
                         return_value=QueueRunReport(0, 0, 0, 0, 0, False, 0)),
        ):
            self.svc.run_render_queue_subprocess(engine_id=engine)
        self.assertFalse(start.call_args.kwargs["needs_voice_design"])

    def test_tts_handshake_requires_the_selected_worker_on_the_probed_device(self) -> None:
        self._install_fixture()
        spec = worker_spec(self.engine)
        assert spec
        for worker_id, device in (
            ("other", "cuda:0"), (spec.worker_id, "cpu"), (spec.worker_id, "cuda:1"),
        ):
            cmd = [
                sys.executable, "-m", spec.default_module, "--worker-id", worker_id,
                "--device", device, *spec.args,
            ]
            with (
                self.subTest(worker_id=worker_id, device=device),
                patch("wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe",
                      return_value=MockGpuProbe()),
                patch.object(LocalWorkerSpec, "command", return_value=cmd),
                self.assertRaisesRegex(ConfigError, "worker|device"),
                local_tts_session(
                    self.svc.recipe_registry, self.engine, models_root=self.tmp / "models",
                ),
            ):
                self.fail("accepted misconfigured worker")

    def test_lazy_model_load_failure_releases_attempt_and_process(self) -> None:
        self._build()
        self._install_fixture()
        (self.tmp / "ming_tts.py").write_text(
            'raise ImportError("missing runtime fixture")\n', encoding="utf-8"
        )
        python_path = os.pathsep.join([str(self.tmp), os.environ.get("PYTHONPATH", "")])
        spec = worker_spec(self.engine)
        assert spec
        with (
            patch.dict(os.environ, {"PYTHONPATH": python_path}),
            patch("wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe",
                  return_value=MockGpuProbe()),
            patch.object(LocalWorkerSpec, "command", return_value=[
                sys.executable, "-m", spec.default_module, "--worker-id", spec.worker_id,
                *spec.args,
            ]),
            self.assertRaisesRegex(ConfigError, "E_MODEL_LOAD"),
        ):
            self.svc.run_render_queue_subprocess(models_root=self.tmp / "models")
        (job,) = self.svc.list_render_jobs()
        self.assertEqual((job["state"], job["attempt_count"]), ("pending", 0))
        self.assertEqual(job["error_code"], "E_MODEL_LOAD")
        self.assertIsNone(job["lease_owner"])
        self.assertIsNone(job["lease_expires_at"])
        self.assertFalse(self.svc.db.fetchall("SELECT * FROM artifact"))

    def test_unavailable_models_or_devices_leave_attempts_untouched(self) -> None:
        self._build()
        env = {
            "WOW_VR_MODELS_DIR": str(self.tmp / "models"),
            "WOW_VR_WORKER_VENVS_DIR": str(self.tmp / "venvs"),
        }
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(ConfigError, "Install and verify"):
                self.svc.run_render_queue()
            weights = self._install_fixture()
            with self.assertRaisesRegex(ConfigError, "worker environment"):
                self.svc.run_render_queue_subprocess()
            with self.assertRaisesRegex(ValueError, "one worker"):
                self.svc.run_render_queue_subprocess(max_workers=2)
            with (
                patch.object(LocalWorkerSpec, "command", return_value=["unused"]),
                patch(
                    "wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe",
                    return_value=MockGpuProbe(available=False),
                ),
                self.assertRaises(InsufficientVramError),
            ):
                self.svc.run_render_queue()
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ConfigError, "Install and verify"):
                self.svc.run_render_queue()
        (job,) = self.svc.list_render_jobs()
        self.assertEqual((job["state"], job["attempt_count"]), ("pending", 0))
        self.assertFalse(self.svc.db.fetchall("SELECT * FROM artifact"))

    def test_project_dispatches_to_selected_worker_and_stores_its_wav(self) -> None:
        self._build()
        self._install_fixture()
        (self.tmp / "ming_tts.py").write_text(
            """from pathlib import Path
import os

class MingTTS:
    sample_rate = 44100
    def __init__(self, path, *, device, text_normalization):
        assert (Path(path) / "test.safetensors").read_bytes() == b"fixture"
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        print("loading local model", flush=True)
    def synthesize(self, *, task, text, instruction, **kwargs):
        assert text.strip() and instruction.strip()
        assert task == "FREEFORM"
        return [[0.125, -0.125] * 22050]
""",
            encoding="utf-8",
        )
        server = StudioAPIServer(models_root=self.tmp / "models", secret_store=MemorySecretStore())
        self.addCleanup(server.shutdown)
        server._dispatch("POST", "/api/project/open", {"project_root": str(self.project)})
        python_path = os.pathsep.join([str(self.tmp), os.environ.get("PYTHONPATH", "")])
        spec = worker_spec(self.engine)
        assert spec
        with (
            patch.dict(os.environ, {"PYTHONPATH": python_path}),
            patch(
                "wow_voice_remaker.workers.local_models.NvidiaSmiGpuProbe",
                return_value=MockGpuProbe(),
            ),
            patch.object(
                LocalWorkerSpec,
                "command",
                return_value=[
                    sys.executable, "-m", spec.default_module, "--worker-id", spec.worker_id,
                    *spec.args,
                ],
            ),
        ):
            _, response = server._dispatch("POST", "/api/queue/run", {})
        self.assertEqual(response["report"]["succeeded"], 1, self.svc.list_render_jobs())
        (job,) = self.svc.list_render_jobs()
        art = self.svc.db.fetchone(
            "SELECT * FROM artifact WHERE id=?", (job["master_artifact_id"],)
        )
        self.assertEqual((art["sample_rate_hz"], art["duration_ms"]), (44100, 1000))
        self.assertEqual(art["approval_status"], "draft")
        self.assertTrue(self.svc.artifact_store.verify(art["rel_path"], art["sha256"]))
