"""Workspace switching, provisioning and request validation without external services."""

from __future__ import annotations

import http.client
import json
import threading
import unittest
from unittest.mock import patch

from tests.helpers import temp_dir
from wow_voice_remaker.cookbook.downloader import HuggingFaceProvisioner, load_cookbook_state
from wow_voice_remaker.domain import ConfigError, RemakerError
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService


class TestProjectAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.root = self.enterContext(temp_dir("wvr_project_api_"))
        self.server = StudioAPIServer(
            models_root=self.root / "models", secret_store=MemorySecretStore()
        )
        self.addCleanup(self.server.shutdown)
        self._create("first")
        self.cpu = {"preset_id": "cpu-dev-synthetic", "license_accepted": True}

    def _create(self, name: str, flavor: str = "classic_era") -> None:
        self.server._dispatch("POST", "/api/project/init", {
            "project_root": str(self.root / name), "game_flavor": flavor,
        })

    def _job(self, **args):
        _, queued = self.server._dispatch("POST", "/api/cookbook/install", {**self.cpu, **args})
        return self.server._jobs[queued["job_id"]]

    def _finish(self, job) -> None:
        job.thread.join(timeout=5)
        self.assertFalse(job.thread.is_alive())
        self.assertEqual(job.status, "completed", job.error)

    def test_catalog_approval_requires_explicit_opt_in(self) -> None:
        _, seeded = self.server._dispatch("POST", "/api/voices/seed", {})
        self.assertGreater(seeded["seeded_count"], 0)
        self.assertEqual({row["status"] for row in seeded["profiles"]}, {"draft"})
        _, approved = self.server._dispatch(
            "POST", "/api/voices/seed", {"auto_approve": True, "reviewed_by": "reviewer"}
        )
        self.assertEqual(
            {row["id"] for row in approved["profiles"]},
            {row["id"] for row in seeded["profiles"]},
        )
        self.assertEqual({row["status"] for row in approved["profiles"]}, {"approved"})
        self.assertEqual({row["reviewed_by"] for row in approved["profiles"]}, {"reviewer"})

    def test_preset_is_scoped_to_workspace(self) -> None:
        self.server._dispatch("POST", "/api/cookbook/activate", self.cpu)
        self._create("second")
        self.assertIsNone(self.server._active_cookbook_state)
        for name, active in (("first", True), ("second", False)):
            _, payload = self.server._dispatch(
                "POST", "/api/project/open", {"project_root": str(self.root / name)}
            )
            self.assertEqual(bool(payload["cookbook_state"]), active)

    def test_edit_requires_the_displayed_revision_and_only_saves_a_draft(self) -> None:
        csv = self.root / "lines.csv"
        csv.write_text("source,quest,text,id,name\naccept,1,Look for $Z.,2,Guard\n")
        with StudioService.open(self.root / "first") as svc:
            svc.apply_corpus("voiceover_csv", csv)
            svc.prepare_text()
            row, = svc.list_utterances()
        endpoint = "/api/utterances/edit"
        body = {
            "utterance_id": row["id"], "revision_id": row["latest_revision_id"],
            "spoken_text": "Look for the bridge.", "approve": True,
        }
        for field in ("utterance_id", "revision_id", "spoken_text"):
            for value in (None, {}, " "):
                with self.subTest(field=field, value=value), self.assertRaises(ConfigError):
                    self.server._dispatch("POST", endpoint, {**body, field: value})
        _, response = self.server._dispatch("POST", endpoint, body)
        self.assertEqual(response["approval_status"], "draft")
        with self.assertRaisesRegex(RemakerError, "Script changed"):
            self.server._dispatch("POST", endpoint, body)
        with StudioService.open(self.root / "first") as svc:
            result, = svc.list_utterances()
            self.assertEqual(result["latest_revision_id"], response["revision_id"])
            self.assertEqual(result["latest_revision_number"], 2)
            self.assertEqual(result["source_text"], "Look for $Z.")

    def test_install_without_activation_leaves_state_untouched(self) -> None:
        self._finish(self._job(activate=False))
        self.assertIsNone(load_cookbook_state(self.root / "first"))
        self.assertIsNone(self.server._active_cookbook_state)

    def test_project_switch_during_download_cannot_activate_in_wrong_workspace(self) -> None:
        started, allow_finish = threading.Event(), threading.Event()
        provision = HuggingFaceProvisioner.provision_cookbook_preset

        def delayed(*args, **kwargs):
            started.set()
            if not allow_finish.wait(5):
                raise TimeoutError("Test did not release provisioner")
            return provision(*args, **kwargs)

        with patch.object(HuggingFaceProvisioner, "provision_cookbook_preset", delayed):
            job = self._job()
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaisesRegex(ConfigError, "already running"):
                    self._job()
                self._create("second")
            finally:
                allow_finish.set()
            self._finish(job)
        self.assertIsNone(load_cookbook_state(self.root / "second"))
        self.assertIsNone(self.server._active_cookbook_state)
        self.assertIn("activation_skipped", job.result)

    def test_activation_preserves_client_and_provision_receipt(self) -> None:
        self._create("legacy", "legacy_1_12_1")
        self._finish(self._job())
        with StudioService.open(self.root / "legacy") as svc:
            self.assertEqual(svc.config.default_mastering_preset, "legacy_112_mp3_cbr")
        state = load_cookbook_state(self.root / "legacy")
        assert state
        self.assertEqual(state["mastering_preset_id"], "legacy_112_mp3_cbr")
        self.assertIn("synthetic-tts-local", state["provisioned_recipes"])

    def test_failed_activation_preserves_previous_project_settings(self) -> None:
        project = self.root / "first"
        with StudioService.open(project) as svc:
            original = svc.config
        with (
            patch("wow_voice_remaker.server.api.save_cookbook_state", side_effect=OSError("full")),
            self.assertRaises(OSError),
        ):
            self.server._dispatch("POST", "/api/cookbook/activate", {"provider_id": "voxcpm2"})
        self.assertIsNone(self.server._active_cookbook_state)
        with StudioService.open(project) as svc:
            self.assertEqual(svc.config, original)

    def test_activation_rejects_non_tts_and_conflicting_selection(self) -> None:
        for payload in (
            {"provider_id": "faster-whisper-large-v3-turbo"},
            {"preset_id": "cpu-dev-synthetic", "provider_id": "voxcpm2"},
        ):
            with self.subTest(payload=payload), self.assertRaises(ConfigError):
                self.server._dispatch("POST", "/api/cookbook/activate", payload)
        self.assertIsNone(load_cookbook_state(self.root / "first"))

    def test_boolean_fields_cannot_turn_false_text_into_consent(self) -> None:
        for key in ("license_accepted", "remote_code_acknowledged", "activate", "dry_run"):
            with self.subTest(key=key), self.assertRaises(ConfigError):
                self._job(**{key: "false"})
        with self.assertRaises(ConfigError):
            self.server._dispatch("POST", "/api/cookbook/hf-token", {"clear": "false"})
        self.assertFalse(self.server._jobs)

    def test_invalid_selection_or_reviewer_cannot_expand_to_the_whole_project(self) -> None:
        csv = self.root / "lines.csv"
        csv.write_text("source,quest,text,id,name\naccept,1,Look for the bridge.,2,Guard\n")
        with StudioService.open(self.root / "first") as svc:
            svc.apply_corpus("voiceover_csv", csv)
            svc.prepare_text()
        for endpoint, body in (
            ("text/prepare", {"utterance_ids": None, "auto_approve_deterministic": True}),
            ("utterances/approve", {"reviewed_by": None}),
            ("qc/approve-passing", {"reviewed_by": False}),
            ("audio/master", {"job_ids": None, "force_remaster": True}),
            ("qc/run", {"artifact_ids": None}),
            ("qc/run", {"watchlist": "bridge"}),
            ("qc/run", {"use_local_asr": "false"}),
            ("queue/build", {"max_attempts": True}),
            ("queue/build", {"generation_params": []}),
            ("queue/build", {"skip_progress": "false"}),
            ("queue/run", {"batch_size": 1.5}),
            ("queue/run", {"max_jobs": False}),
            ("export/build", {"known_limitations": "unfinished"}),
            ("export/install", {"addons_dir": [], "build_id": "test"}),
            ("export/install", {"addons_dir": "folder", "build_id": "id", "max_package_bytes": -1}),
        ):
            with self.subTest(endpoint=endpoint, body=body), self.assertRaises(ConfigError):
                self.server._dispatch("POST", f"/api/{endpoint}", body)
        with StudioService.open(self.root / "first") as svc:
            line, = svc.list_utterances()
            self.assertEqual(line["latest_revision_number"], 1)
            self.assertEqual(line["revision_approval_status"], "draft")

    def test_numeric_query_fields_reject_invalid_previews_and_limits(self) -> None:
        for endpoint in (
            "cookbook?disk_gb=nan", "cookbook?cpu_only=no&vram_gb=inf",
            "cookbook?cpu_only=unknown", "cookbook?disk_gb=-1",
            "utterances?limit=-1", "utterances?offset=999999999999999999999",
        ):
            with self.subTest(endpoint=endpoint), self.assertRaises(ConfigError):
                self.server._dispatch("GET", f"/api/{endpoint}", {})

    def test_ambiguous_request_json_cannot_change_a_workspace(self) -> None:
        self.server.start()
        for value in (
            b'{"auto_approve":false,"auto_approve":true}',
            b'{"settings":{"seed":1,"seed":2}}',
            b'{"unused":NaN}', b'{"unused":1e999}',
        ):
            with self.subTest(value=value):
                conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5)
                try:
                    conn.request("POST", "/api/voices/seed", value, {
                        "Authorization": f"Bearer {self.server.token}",
                        "Content-Type": "application/json",
                    })
                    response = conn.getresponse()
                    result = json.loads(response.read())
                    self.assertEqual(response.status, 400)
                    self.assertEqual(result["code"], "BAD_REQUEST")
                finally:
                    conn.close()
        with StudioService.open(self.root / "first") as svc:
            self.assertEqual(svc.list_voice_profiles(), [])

    def test_partial_or_empty_preset_cannot_be_activated(self) -> None:
        for choices in (None, [], ["  "], ["synthetic-tts-local"], ["ming-3.0-tts-0.5b"]):
            with self.subTest(choices=choices), self.assertRaises(ConfigError):
                self._job(preset_id="rtx4090-balanced-fantasy", recipe_ids=choices)
        self.assertFalse(self.server._jobs)
