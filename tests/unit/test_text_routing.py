"""Opt-in local text requests through the app facade, CLI and loopback Studio API."""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.domain import ConfigError, SecurityError
from wow_voice_remaker.providers.mock_text import LoopbackMockLLMServer
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService


class TestTextRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tmp = self.enterContext(temp_dir("wvr_localtext_"))
        csv = tmp / "line.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        csv.write_text("\n".join(lines.splitlines()[:3]) + "\n", encoding="utf-8")
        self.svc = self.enterContext(StudioService.init_project(tmp / "project"))
        self.svc.apply_corpus(
            "voiceover_csv",
            csv,
            source_name="one",
            upstream_revision="v1",
            license_notes="Fictional test fixture",
        )
        self.server = self.enterContext(
            LoopbackMockLLMServer(
                model_id="glimmer-local",
                expected_project="wowvoice",
                require_strict_json_schema=True,
            )
        )
        self.enterContext(patch.dict(os.environ, {"WOW_VR_GLIMMER_BASE_URL": self.server.base_url}))
        self.args = ["text", "prepare", "--project", str(self.svc.paths.root), "--json"]

    def test_cli_opt_in_and_review_gate(self) -> None:
        code, result, err = run_cli_capture(self.args)
        self.assertEqual(code, 0, err)
        self.assertFalse(json.loads(result)["used_llm"])
        self.assertFalse(self.server.recorded_requests)
        code, result, err = run_cli_capture(self.args + ["--use-llm", "--auto-approve"])
        self.assertEqual(code, 0, err)
        data = json.loads(result)
        self.assertEqual(data["llm_applied"], 2)
        self.assertEqual(data["approved_count"], 0)
        self.assertEqual(len(self.server.recorded_requests), 2)
        for req in self.server.recorded_requests:
            self.assertEqual(req.json_body["model"], "glimmer-local")
            self.assertEqual(req.headers["x-project"], "wowvoice")
            self.assertNotIn("authorization", req.headers)
            self.assertEqual(req.path, "/v1/chat/completions")
            self.assertNotIn(str(self.tmp), req.raw_body)
        for row in self.svc.list_utterances():
            self.assertEqual(row["revision_approval_status"], "draft")

    def test_api_opt_in_only_applies_to_selected_line(self) -> None:
        api = StudioAPIServer(models_root=self.tmp / "models", secret_store=MemorySecretStore())
        self.addCleanup(api.shutdown)
        api._dispatch("POST", "/api/project/open", {"project_root": str(self.svc.paths.root)})
        with self.assertRaises(ConfigError):
            api._dispatch("POST", "/api/text/prepare", {"use_llm": "false"})
        selected = self.svc.list_utterances()[0]["id"]
        _, reply = api._dispatch(
            "POST",
            "/api/text/prepare",
            {"use_llm": True, "utterance_ids": [selected], "auto_approve_deterministic": True},
        )
        result = reply["result"]
        self.assertEqual((result["llm_applied"], result["approved_count"]), (1, 0))
        self.assertEqual(len(self.server.recorded_requests), 1)

    def test_service_unavailable_does_not_repeat_the_request_on_all_lines(self) -> None:
        self.server.set_mode("http_503_then_ok", fail_503_count=10)
        result = self.svc.prepare_text(use_llm=True)
        self.assertEqual(len(self.server.recorded_requests), 1)
        self.assertEqual(result["fallback_count"], 2)
        self.assertFalse(result["used_llm"])
        self.assertEqual(result["llm_error_code"], "model_unavailable")
        self.assertEqual(result["approved_count"], 0)
        self.assertTrue(all(row["latest_spoken_text"] for row in self.svc.list_utterances()))

    def test_non_loopback_endpoint_and_non_boolean_consent_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.prepare_text(use_llm="false")
        with patch.dict(os.environ, {"WOW_VR_GLIMMER_BASE_URL": "https://example.invalid/v1"}):
            with self.assertRaises(SecurityError):
                self.svc.prepare_text(use_llm=True)
        self.assertFalse(self.server.recorded_requests)
        self.assertTrue(all(not row["latest_revision_id"] for row in self.svc.list_utterances()))
