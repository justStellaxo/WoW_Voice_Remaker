"""Model identity across project settings, API, CLI and queue requests."""

from __future__ import annotations

import unittest

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.domain import ConfigError, SecurityError
from wow_voice_remaker.queue import RenderQueueManager
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService


class TestModelRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_routing_"))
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
