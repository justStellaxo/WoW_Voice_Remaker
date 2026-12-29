"""Unit & loopback integration tests for Model Cookbook, HF Provisioner, API Server & Desktop."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from tests.helpers import REPO_ROOT, fixture_path, recipe_path, temp_dir
from wow_voice_remaker.audio.presets import get_preset
from wow_voice_remaker.cookbook.downloader import (
    HF_TOKEN_SECRET_KEY,
    DownloadCancelledError,
    DownloadProgress,
    HuggingFaceProvisioner,
    LoopbackMockHFServer,
    load_cookbook_state,
)
from wow_voice_remaker.cookbook.matcher import (
    FitStatus,
    HardwareProfile,
    evaluate_cookbook_fit,
    evaluate_presets_fit,
    load_cookbook_presets,
)
from wow_voice_remaker.domain import (
    CapabilitySet,
    DoctorReport,
    ModelRecipe,
    ModelTask,
    ModelTier,
    ProvenanceError,
    RecipeValidationError,
    SecurityError,
    sha256_bytes,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    body: dict[str, Any] | None = None,
    origin: str | None = None,
) -> tuple[int, dict[str, Any], str]:
    headers = {"Accept": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if origin is not None:
        headers["Origin"] = origin
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw), raw
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read().decode("utf-8")
            code = exc.code
        finally:
            exc.close()
        return code, json.loads(raw), raw


def _make_doctor_report(
    *,
    gpu_name: str | None,
    vram_total_mb: int | None,
    vram_free_mb: int | None,
    disk_free_gb: float,
    ffmpeg_ok: bool = True,
) -> DoctorReport:
    return DoctorReport(
        platform_name="Linux-test",
        python_version="3.12.0",
        python_supported=True,
        sqlite_version="3.45.0",
        ffmpeg_path="/usr/bin/ffmpeg" if ffmpeg_ok else None,
        ffprobe_path="/usr/bin/ffprobe" if ffmpeg_ok else None,
        ffmpeg_encoders=("pcm_s16le", "flac", "libmp3lame", "libvorbis") if ffmpeg_ok else (),
        gpu_status="gpu_detected" if gpu_name else "no_gpu_detected (CPU/mock mode ready)",
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        disk_free_gb=disk_free_gb,
        pyside6_available=False,
        keyring_available=False,
        wow_install_candidates=(),
        warnings=(),
    )


class TestCookbookPresetsAndMatcher(unittest.TestCase):
    """Validate `recipes/cookbook_presets.json` and hardware-aware matching across 4 profiles."""

    def test_cookbook_presets_valid_and_all_references_exist(self) -> None:
        registry = RecipeRegistry.load_default()
        presets = load_cookbook_presets(recipe_path("cookbook_presets.json"), registry=registry)
        self.assertGreaterEqual(len(presets), 7)

        ids = {p.id for p in presets}
        expected_ids = {
            "rtx4090-balanced-fantasy",
            "rtx4090-studio-48khz-fast",
            "rtx4090-classic-voicedesign",
            "rtx4090-high-capacity-moe",
            "rtx4090-dramatic-acting-heavy",
            "midrange-8gb-compact",
            "cpu-dev-synthetic",
        }
        self.assertTrue(
            expected_ids.issubset(ids),
            f"Missing expected presets: {expected_ids - ids}",
        )

        for preset in presets:
            for rid in preset.recipe_ids():
                self.assertIn(rid, registry, f"Preset {preset.id} references unknown recipe {rid}")
            self.assertIsNotNone(get_preset(preset.mastering_preset_id))
            self.assertTrue(preset.one_click_ready)

    def test_invalid_preset_referencing_unknown_model_raises(self) -> None:
        registry = RecipeRegistry.load_default()
        with temp_dir("wvr_bad_preset_") as tmp:
            bad_file = tmp / "cookbook_presets.json"
            bad_file.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "presets": [
                            {
                                "id": "broken-preset",
                                "title": "Broken",
                                "tagline": "References missing recipe",
                                "recommended_for": "Tests",
                                "min_vram_gb": 4.0,
                                "recommended_vram_gb": 8.0,
                                "estimated_disk_gb": 5.0,
                                "tts_recipe_id": "nonexistent-model-xyz",
                                "mastering_preset_id": "classic_voiceover_mp3_64k",
                                "worker_packages": [],
                                "tags": ["broken"],
                                "one_click_ready": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RecipeValidationError):
                load_cookbook_presets(bad_file, registry=registry)

    def test_hardware_fit_rtx_4090_24gb(self) -> None:
        hw = HardwareProfile.from_doctor_report(
            _make_doctor_report(
                gpu_name="NVIDIA GeForce RTX 4090",
                vram_total_mb=24576,
                vram_free_mb=23500,
                disk_free_gb=120.0,
            )
        )
        self.assertFalse(hw.cpu_only)
        self.assertEqual(hw.vram_total_gb, 24.0)

        all_matches = evaluate_cookbook_fit(hw)
        by_preset = {m.id: m for m in all_matches if m.kind == "preset"}
        by_model = {m.id: m for m in all_matches if m.kind == "model"}

        self.assertEqual(by_preset["rtx4090-balanced-fantasy"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(by_preset["rtx4090-studio-48khz-fast"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(by_preset["rtx4090-classic-voicedesign"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(by_preset["rtx4090-high-capacity-moe"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(
            by_preset["rtx4090-dramatic-acting-heavy"].fit_status,
            FitStatus.NEEDS_MORE_VRAM,
        )
        self.assertIn(
            "fish_community_attribution",
            by_preset["rtx4090-dramatic-acting-heavy"].license_summary.disclosures,
        )
        self.assertEqual(by_preset["cpu-dev-synthetic"].fit_status, FitStatus.CPU_READY)
        self.assertGreater(by_preset["rtx4090-balanced-fantasy"].vram_headroom_gb, 15.0)
        self.assertIn("ming-3.0-tts-0.5b", by_model)
        self.assertEqual(by_model["ming-3.0-tts-0.5b"].fit_status, FitStatus.RECOMMENDED)

    def test_hardware_fit_midrange_8gb_gpu(self) -> None:
        hw = HardwareProfile(
            gpu_name="NVIDIA GeForce RTX 4060",
            vram_total_mb=8192,
            vram_free_mb=7600,
            disk_free_gb=60.0,
            ffmpeg_available=True,
            cpu_only=False,
        )
        by_preset = {m.id: m for m in evaluate_presets_fit(hw)}

        self.assertEqual(by_preset["midrange-8gb-compact"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(by_preset["rtx4090-balanced-fantasy"].fit_status, FitStatus.RECOMMENDED)
        self.assertEqual(by_preset["rtx4090-classic-voicedesign"].fit_status, FitStatus.COMPATIBLE)
        self.assertEqual(
            by_preset["rtx4090-studio-48khz-fast"].fit_status,
            FitStatus.NEEDS_MORE_VRAM,
        )
        self.assertLess(by_preset["rtx4090-studio-48khz-fast"].vram_headroom_gb, 0.0)
        self.assertEqual(
            by_preset["rtx4090-dramatic-acting-heavy"].fit_status,
            FitStatus.NEEDS_MORE_VRAM,
        )
        self.assertEqual(by_preset["cpu-dev-synthetic"].fit_status, FitStatus.CPU_READY)

    def test_hardware_fit_cpu_only_dev_host(self) -> None:
        hw = HardwareProfile.from_doctor_report(
            _make_doctor_report(
                gpu_name=None,
                vram_total_mb=None,
                vram_free_mb=None,
                disk_free_gb=50.0,
            )
        )
        self.assertTrue(hw.cpu_only)
        all_matches = evaluate_cookbook_fit(hw)
        by_preset = {m.id: m for m in all_matches if m.kind == "preset"}
        by_model = {m.id: m for m in all_matches if m.kind == "model"}

        self.assertEqual(by_preset["cpu-dev-synthetic"].fit_status, FitStatus.CPU_READY)
        for pid, match in by_preset.items():
            if pid != "cpu-dev-synthetic":
                self.assertEqual(match.fit_status, FitStatus.NEEDS_MORE_VRAM)
                self.assertIn("Needs GPU", match.badge_text)

        self.assertEqual(by_model["synthetic-tts-local"].fit_status, FitStatus.CPU_READY)
        self.assertEqual(by_model["ming-3.0-tts-0.5b"].fit_status, FitStatus.NEEDS_MORE_VRAM)

    def test_hardware_fit_low_disk_host(self) -> None:
        hw = HardwareProfile(
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24576,
            vram_free_mb=23500,
            disk_free_gb=2.0,
            ffmpeg_available=True,
            cpu_only=False,
        )
        by_preset = {m.id: m for m in evaluate_presets_fit(hw)}
        self.assertEqual(by_preset["cpu-dev-synthetic"].fit_status, FitStatus.CPU_READY)
        for pid, match in by_preset.items():
            if pid != "cpu-dev-synthetic":
                self.assertEqual(match.fit_status, FitStatus.INSUFFICIENT_DISK)
                self.assertIn("Insufficient Disk", match.badge_text)


class TestHuggingFaceProvisioner(unittest.TestCase):
    """End-to-end offline tests for `HuggingFaceProvisioner` using `LoopbackMockHFServer`."""

    def test_license_gate_and_remote_code_enforcement(self) -> None:
        with temp_dir("wvr_prov_lic_") as tmp:
            provisioner = HuggingFaceProvisioner(
                models_root=tmp / "models",
                secret_store=MemorySecretStore(),
            )
            with self.assertRaises(ProvenanceError):
                provisioner.provision_recipe("ming-3.0-tts-0.5b", license_accepted=False)

            remote_recipe = ModelRecipe(
                id="custom-remote-model",
                display_name="Custom Remote",
                task=ModelTask.TTS,
                default_tier=ModelTier.ALTERNATIVE,
                upstream_project="Test",
                upstream_repo="https://huggingface.co/test/remote",
                model_identifier="test/remote",
                license_id="MIT",
                license_url="https://opensource.org/licenses/MIT",
                commercial_allowed=True,
                recommended_dtype="fp16",
                recommended_runtime="pytorch-worker-venv",
                vram_estimate_gb=2.0,
                requires_remote_code=True,
                requires_auth=False,
                capabilities=CapabilitySet(),
            )
            with self.assertRaises(ProvenanceError):
                provisioner.provision_recipe(
                    remote_recipe,
                    license_accepted=True,
                    remote_code_acknowledged=False,
                )

    def test_download_verify_receipt_skip_rerun_and_redact_token(self) -> None:
        secret_token = "hf_super_secret_test_token_987654321"
        repo_files = {
            "config.json": b'{"architectures":["MingTTS"],"sample_rate":44100}',
            "weights/model.safetensors": b"SAFETENSORS_MOCK_WEIGHT_PAYLOAD_" * 512,
            "LICENSE": b"MIT License\n",
            "ignore_script.sh": b"#!/bin/sh\necho unsafe\n",
        }
        repos = {"inclusionAI/Ming-3.0-tts-0.5B": repo_files}

        with (
            temp_dir("wvr_prov_ok_") as tmp,
            LoopbackMockHFServer(repos) as mock_hf,
        ):
            secret_store = MemorySecretStore({HF_TOKEN_SECRET_KEY: secret_token})
            logger = logging.getLogger("test.cookbook.redaction")
            logger.setLevel(logging.DEBUG)
            handler = _ListLogHandler()
            logger.addHandler(handler)
            try:
                provisioner = HuggingFaceProvisioner(
                    models_root=tmp / "models",
                    hf_hub_base_url=mock_hf.base_url,
                    secret_store=secret_store,
                    logger=logger,
                )
                # Ensure redactor catches explicit attempts to log the token
                logger.info("Auth check Authorization: Bearer %s", secret_token)

                progress_events: list[DownloadProgress] = []
                res = provisioner.provision_recipe(
                    "ming-3.0-tts-0.5b",
                    revision="rev-pin-001",
                    license_accepted=True,
                    progress_callback=progress_events.append,
                )

                self.assertEqual(res.status, "completed")
                self.assertEqual(res.downloaded_files, 3)
                self.assertEqual(res.skipped_files, 0)
                self.assertIsNotNone(res.receipt_path)
                assert res.receipt_path is not None
                self.assertTrue(res.receipt_path.is_file())

                # Unsafe .sh file must NOT be downloaded
                self.assertFalse((res.target_dir / "ignore_script.sh").exists())
                self.assertTrue((res.target_dir / "config.json").is_file())
                self.assertTrue((res.target_dir / "weights" / "model.safetensors").is_file())

                # Verify Bearer token was sent to mock HF server
                self.assertGreaterEqual(len(mock_hf.requests), 4)
                for req in mock_hf.requests:
                    self.assertEqual(req.authorization, f"Bearer {secret_token}")

                # Verify provision_receipt.json contents and absence of token
                receipt_text = res.receipt_path.read_text(encoding="utf-8")
                self.assertNotIn(secret_token, receipt_text)
                receipt = json.loads(receipt_text)
                self.assertEqual(receipt["status"], "verified")
                self.assertEqual(receipt["revision"], "rev-pin-001")
                self.assertEqual(len(receipt["files"]), 3)
                by_path = {f["path"]: f["sha256"] for f in receipt["files"]}
                self.assertEqual(by_path["config.json"], sha256_bytes(repo_files["config.json"]))
                self.assertEqual(
                    by_path["weights/model.safetensors"],
                    sha256_bytes(repo_files["weights/model.safetensors"]),
                )

                # Progress events emitted and finish at 100%
                self.assertTrue(progress_events)
                self.assertEqual(progress_events[-1].status, "completed")
                self.assertEqual(progress_events[-1].percent, 100.0)

                # Re-run skips all already-verified files with ZERO new /resolve/ requests
                resolves_before = mock_hf.count_resolve_requests()
                res2 = provisioner.provision_recipe(
                    "ming-3.0-tts-0.5b",
                    revision="rev-pin-001",
                    license_accepted=True,
                )
                self.assertEqual(res2.downloaded_files, 0)
                self.assertEqual(res2.skipped_files, 3)
                self.assertEqual(mock_hf.count_resolve_requests(), resolves_before)

                # Verify secret token NEVER leaked into any log message
                joined_logs = "\n".join(handler.messages)
                self.assertNotIn(secret_token, joined_logs)
            finally:
                logger.removeHandler(handler)

    def test_sha256_mismatch_raises_security_error(self) -> None:
        model_id = "inclusionAI/Ming-3.0-tts-0.5B"
        repos = {model_id: {"config.json": b'{"ok":true}', "model.safetensors": b"test"}}
        corrupt = {(model_id, "config.json"): b'{"xx":true}'}

        with (
            temp_dir("wvr_prov_sha_") as tmp,
            LoopbackMockHFServer(repos, corrupt_files=corrupt) as mock_hf,
        ):
            provisioner = HuggingFaceProvisioner(
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=MemorySecretStore(),
            )
            with self.assertRaises(SecurityError):
                provisioner.provision_recipe("ming-3.0-tts-0.5b", license_accepted=True)
            cfg_path = tmp / "models" / "ming-3.0-tts-0.5b" / "main" / "config.json"
            self.assertFalse(cfg_path.exists())

    def test_path_traversal_entry_rejected(self) -> None:
        model_id = "inclusionAI/Ming-3.0-tts-0.5B"
        repos = {model_id: {"config.json": b"{}", "model.safetensors": b"test"}}
        malicious = {
            model_id: [
                {
                    "type": "file",
                    "path": "../../escape.json",
                    "size": 2,
                    "sha256": sha256_bytes(b"{}"),
                }
            ]
        }

        with (
            temp_dir("wvr_prov_trav_") as tmp,
            LoopbackMockHFServer(repos, extra_tree_entries=malicious) as mock_hf,
        ):
            provisioner = HuggingFaceProvisioner(
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=MemorySecretStore(),
            )
            with self.assertRaises(SecurityError):
                provisioner.provision_recipe("ming-3.0-tts-0.5b", license_accepted=True)
            self.assertFalse((tmp / "escape.json").exists())

    def test_cancellation_stops_download_cleanly(self) -> None:
        model_id = "inclusionAI/Ming-3.0-tts-0.5B"
        repos = {model_id: {"weights.safetensors": b"X" * 65536}}

        with (
            temp_dir("wvr_prov_cancel_") as tmp,
            LoopbackMockHFServer(repos, chunk_delay_s=0.02, stream_chunk_bytes=2048) as mock_hf,
        ):
            provisioner = HuggingFaceProvisioner(
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=MemorySecretStore(),
                chunk_size=2048,
            )
            cancel_event = threading.Event()

            def _on_progress(prog: DownloadProgress) -> None:
                if prog.status == "downloading" and prog.bytes_done > 0:
                    cancel_event.set()

            with self.assertRaises(DownloadCancelledError):
                provisioner.provision_recipe(
                    "ming-3.0-tts-0.5b",
                    license_accepted=True,
                    progress_callback=_on_progress,
                    cancel_event=cancel_event,
                )

    def test_provision_cookbook_preset_and_state_file(self) -> None:
        repos = {
            "inclusionAI/Ming-3.0-tts-0.5B": {
                "config.json": b'{"tts":"ming"}', "model.safetensors": b"mock",
            },
            "dropbox-dash/faster-whisper-large-v3-turbo": {
                "config.json": b'{"asr":"whisper"}', "model.bin": b"mock",
                "preprocessor_config.json": b"{}", "tokenizer.json": b"{}",
                "vocabulary.json": b"[]",
            },
        }
        with (
            temp_dir("wvr_prov_preset_") as tmp,
            LoopbackMockHFServer(repos) as mock_hf,
        ):
            project_root = tmp / "project"
            project_root.mkdir()
            provisioner = HuggingFaceProvisioner(
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=MemorySecretStore(),
            )

            dry = provisioner.provision_cookbook_preset(
                "rtx4090-balanced-fantasy",
                project_root=project_root,
                license_accepted=True,
                dry_run=True,
            )
            self.assertTrue(dry.dry_run)
            self.assertIsNone(dry.cookbook_state_path)
            self.assertIsNone(load_cookbook_state(project_root))

            real = provisioner.provision_cookbook_preset(
                "rtx4090-balanced-fantasy",
                project_root=project_root,
                license_accepted=True,
                dry_run=False,
            )
            self.assertFalse(real.dry_run)
            self.assertEqual(len(real.results), 2)
            state = load_cookbook_state(project_root)
            self.assertIsNotNone(state)
            assert state is not None
            self.assertEqual(state["active_preset_id"], "rtx4090-balanced-fantasy")
            self.assertIn("ming-3.0-tts-0.5b", state["provisioned_recipes"])
            self.assertIn("faster-whisper-large-v3-turbo", state["provisioned_recipes"])


class TestStudioAPIServer(unittest.TestCase):
    """End-to-end loopback HTTP tests for `StudioAPIServer`."""

    def test_auth_cookbook_provisioning_and_studio_endpoints(self) -> None:
        repos = {
            "inclusionAI/Ming-3.0-tts-0.5B": {
                "config.json": b'{"model":"ming"}',
                "model.safetensors": b"MOCK_MODEL_BYTES" * 128,
            },
            "dropbox-dash/faster-whisper-large-v3-turbo": {
                "config.json": b'{"model":"whisper"}', "model.bin": b"mock",
                "preprocessor_config.json": b"{}", "tokenizer.json": b"{}",
                "vocabulary.json": b"[]",
            },
        }
        fake_doctor = _make_doctor_report(
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24576,
            vram_free_mb=23000,
            disk_free_gb=250.0,
        )

        with (
            temp_dir("wvr_api_e2e_") as tmp,
            LoopbackMockHFServer(repos) as mock_hf,
        ):
            secret_store = MemorySecretStore()
            with StudioAPIServer(
                host="127.0.0.1",
                port=0,
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=secret_store,
                doctor_fn=lambda _root: fake_doctor,
            ) as server:
                base = server.base_url
                tok = server.token

                # 1. Health endpoint works without auth
                code, health, _ = _http_json(f"{base}/api/health")
                self.assertEqual(code, 200)
                self.assertTrue(health["ok"])
                self.assertEqual(health["status"], "ok")

                # 2. Missing / wrong Bearer token returns 401
                code_missing, _, _ = _http_json(f"{base}/api/cookbook")
                self.assertEqual(code_missing, 401)
                code_wrong, _, _ = _http_json(f"{base}/api/cookbook", token="wrong-token")
                self.assertEqual(code_wrong, 401)

                # 3. Non-loopback cross-origin blocked with 403
                code_cors, _, _ = _http_json(
                    f"{base}/api/doctor",
                    token=tok,
                    origin="https://evil.example.com",
                )
                self.assertEqual(code_cors, 403)

                # 4. Doctor & Cookbook endpoints
                code, doc_res, _ = _http_json(f"{base}/api/doctor", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(doc_res["hardware"]["gpu_name"], "NVIDIA GeForce RTX 4090")

                code, cb_res, _ = _http_json(f"{base}/api/cookbook", token=tok)
                self.assertEqual(code, 200)
                self.assertFalse(cb_res["hf_token_configured"])
                self.assertGreaterEqual(len(cb_res["presets"]), 7)
                self.assertGreaterEqual(len(cb_res["models"]), 10)

                # 5. Store HF token securely (never echoed back!)
                hf_secret = "hf_api_secret_never_echo_9999"
                code, tok_res, raw_tok_res = _http_json(
                    f"{base}/api/cookbook/hf-token",
                    method="POST",
                    token=tok,
                    body={"token": hf_secret},
                )
                self.assertEqual(code, 200)
                self.assertTrue(tok_res["configured"])
                self.assertNotIn(hf_secret, raw_tok_res)
                self.assertEqual(secret_store.get_secret(HF_TOKEN_SECRET_KEY), hf_secret)

                # 6. Project init & open
                proj_dir = tmp / "my_voice_pack"
                code, init_res, _ = _http_json(
                    f"{base}/api/project/init",
                    method="POST",
                    token=tok,
                    body={
                        "project_root": str(proj_dir),
                        "name": "Elwynn Studio",
                        "game_flavor": "classic_era",
                        "locale": "enUS",
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(init_res["project"]["name"], "Elwynn Studio")

                code, open_res, _ = _http_json(
                    f"{base}/api/project/open",
                    method="POST",
                    token=tok,
                    body={"project_root": str(proj_dir)},
                )
                self.assertEqual(code, 200)
                self.assertEqual(open_res["project"]["name"], "Elwynn Studio")

                # 7. Cookbook install refuses without license_accepted=True (403)
                code, denied, _ = _http_json(
                    f"{base}/api/cookbook/install",
                    method="POST",
                    token=tok,
                    body={"preset_id": "rtx4090-balanced-fantasy", "license_accepted": False},
                )
                self.assertEqual(code, 403)
                self.assertEqual(denied["code"], "LICENSE_NOT_ACCEPTED")

                # 8. One-click cookbook install against LoopbackMockHFServer -> poll until done
                code, queued, _ = _http_json(
                    f"{base}/api/cookbook/install",
                    method="POST",
                    token=tok,
                    body={
                        "preset_id": "rtx4090-balanced-fantasy",
                        "license_accepted": True,
                        "activate": True,
                    },
                )
                self.assertEqual(code, 202)
                job_id = queued["job_id"]

                final_job: dict[str, Any] = {}
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    jcode, jres, _ = _http_json(
                        f"{base}/api/cookbook/jobs/{job_id}",
                        token=tok,
                    )
                    self.assertEqual(jcode, 200)
                    final_job = jres["job"]
                    if final_job["status"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.05)

                self.assertEqual(final_job.get("status"), "completed", f"Job failed: {final_job}")
                self.assertTrue((proj_dir / "cookbook_state.json").is_file())

                # Verify cookbook now reports preset installed & active
                code, cb_after, _ = _http_json(f"{base}/api/cookbook", token=tok)
                self.assertEqual(code, 200)
                by_id = {p["id"]: p for p in cb_after["presets"]}
                self.assertTrue(by_id["rtx4090-balanced-fantasy"]["installed"])
                self.assertEqual(
                    cb_after["active_state"]["active_preset_id"],
                    "rtx4090-balanced-fantasy",
                )

                # Switch active preset to CPU synthetic for model-free queue execution
                code, act_res, _ = _http_json(
                    f"{base}/api/cookbook/activate",
                    method="POST",
                    token=tok,
                    body={"preset_id": "cpu-dev-synthetic"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(act_res["project"]["default_tts_provider"], "synthetic-tts-local")

                # 9. Studio workflow endpoints: voices, corpus, text, queue, exports
                code, seed_res, _ = _http_json(
                    f"{base}/api/voices/seed",
                    method="POST",
                    token=tok,
                    body={"auto_approve": True},
                )
                self.assertEqual(code, 200)
                self.assertGreater(seed_res["seeded_count"], 0)

                code, prof_res, _ = _http_json(f"{base}/api/voices/profiles", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(prof_res["count"], seed_res["seeded_count"])

                sample_csv = fixture_path("vertical_slice", "voiceover_sample.csv")
                code, insp_res, _ = _http_json(
                    f"{base}/api/corpus/inspect",
                    method="POST",
                    token=tok,
                    body={"adapter_id": "voiceover_csv", "source_path": str(sample_csv)},
                )
                self.assertEqual(code, 200)
                self.assertGreater(insp_res["report"]["utterance_total"], 0)

                code, apply_res, _ = _http_json(
                    f"{base}/api/corpus/apply",
                    method="POST",
                    token=tok,
                    body={"adapter_id": "voiceover_csv", "source_path": str(sample_csv)},
                )
                self.assertEqual(code, 200)
                self.assertGreater(apply_res["report"]["utterances_inserted"], 0)

                code, cov_res, _ = _http_json(f"{base}/api/corpus/coverage", token=tok)
                self.assertEqual(code, 200)
                self.assertGreater(cov_res["coverage"]["total_utterances"], 0)

                code, assign_res, _ = _http_json(
                    f"{base}/api/voices/assign",
                    method="POST",
                    token=tok,
                    body={},
                )
                self.assertEqual(code, 200)
                self.assertGreater(assign_res["assigned_count"], 0)

                code, prep_res, _ = _http_json(
                    f"{base}/api/text/prepare",
                    method="POST",
                    token=tok,
                    body={"auto_approve_deterministic": True},
                )
                self.assertEqual(code, 200)
                self.assertGreater(prep_res["result"]["prepared_count"], 0)

                code, utt_res, _ = _http_json(f"{base}/api/utterances", token=tok)
                self.assertEqual(code, 200)
                self.assertGreater(utt_res["count"], 0)

                code, qb_res, _ = _http_json(
                    f"{base}/api/queue/build",
                    method="POST",
                    token=tok,
                    body={},
                )
                self.assertEqual(code, 200)
                self.assertGreater(qb_res["report"]["created"], 0)

                code, qr_res, _ = _http_json(
                    f"{base}/api/queue/run",
                    method="POST",
                    token=tok,
                    body={"batch_size": 8, "max_jobs": 2, "max_workers": 2},
                )
                self.assertEqual(code, 200)
                self.assertEqual(qr_res["report"]["succeeded"], 2)

                code, qs_res, _ = _http_json(f"{base}/api/queue/status", token=tok)
                self.assertEqual(code, 200)
                self.assertGreaterEqual(qs_res["status"]["counts_by_state"]["succeeded"], 2)

                code, exp_res, _ = _http_json(f"{base}/api/exports", token=tok)
                self.assertEqual(code, 200)
                self.assertEqual(exp_res["count"], 0)

    def test_job_cancel_endpoint_and_cli_bootstrap_json(self) -> None:
        repos = {"inclusionAI/Ming-3.0-tts-0.5B": {"weights.safetensors": b"Z" * 131072}}
        with (
            temp_dir("wvr_api_cancel_") as tmp,
            LoopbackMockHFServer(repos, chunk_delay_s=0.03, stream_chunk_bytes=2048) as mock_hf,
        ):
            with StudioAPIServer(
                host="127.0.0.1",
                port=0,
                models_root=tmp / "models",
                hf_hub_base_url=mock_hf.base_url,
                secret_store=MemorySecretStore(),
            ) as server:
                code, queued, _ = _http_json(
                    f"{server.base_url}/api/cookbook/install",
                    method="POST",
                    token=server.token,
                    body={"recipe_id": "ming-3.0-tts-0.5b", "license_accepted": True},
                )
                self.assertEqual(code, 202)
                job_id = queued["job_id"]

                ccode, cres, _ = _http_json(
                    f"{server.base_url}/api/cookbook/jobs/{job_id}/cancel",
                    method="POST",
                    token=server.token,
                    body={},
                )
                self.assertEqual(ccode, 200)
                self.assertTrue(cres["cancel_requested"])

                deadline = time.monotonic() + 8.0
                final_status = ""
                while time.monotonic() < deadline:
                    _, jres, _ = _http_json(
                        f"{server.base_url}/api/cookbook/jobs/{job_id}",
                        token=server.token,
                    )
                    final_status = jres["job"]["status"]
                    if final_status in ("cancelled", "completed", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(final_status, "cancelled")

        # Verify `python3 -m wow_voice_remaker.server.api --port 0` emits ready JSON bootstrap
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.Popen(
            [sys.executable, "-m", "wow_voice_remaker.server.api", "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            boot = json.loads(ready_line)
            self.assertEqual(boot["status"], "ready")
            self.assertEqual(boot["host"], "127.0.0.1")
            self.assertIsInstance(boot["port"], int)
            self.assertGreater(boot["port"], 0)
            self.assertTrue(boot["token"])

            hcode, hdata, _ = _http_json(f"http://127.0.0.1:{boot['port']}/api/health")
            self.assertEqual(hcode, 200)
            self.assertTrue(hdata["ok"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def test_refuses_non_loopback_bind_host(self) -> None:
        with self.assertRaises(SecurityError):
            StudioAPIServer(host="0.0.0.0", port=0)


class TestDesktopAndReleaseConfig(unittest.TestCase):
    """Validate Electron desktop packaging, security flags, and GitHub Release workflow."""

    def _parse_yaml_optional(self, path: Path) -> Any:
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.strip())
        self.assertNotIn("\t", text, f"Tabs are forbidden in YAML: {path}")
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError:
            return None
        return yaml.safe_load(text)

    def test_desktop_package_json_and_electron_builder(self) -> None:
        pkg_path = REPO_ROOT / "desktop" / "package.json"
        self.assertTrue(pkg_path.is_file())
        pkg = json.loads(pkg_path.read_text(encoding="utf-8"))

        self.assertEqual(pkg["name"], "wow-voice-remaker-desktop")
        self.assertEqual(pkg["version"], "0.1.0")
        self.assertEqual(pkg["main"], "main.js")
        for script_key in ("start", "pack", "dist", "dist:win", "dist:linux", "dist:mac"):
            self.assertIn(script_key, pkg["scripts"])
        self.assertIn("electron", pkg["devDependencies"])
        self.assertIn("electron-builder", pkg["devDependencies"])
        lock_path = REPO_ROOT / "desktop" / "package-lock.json"
        locked = json.loads(lock_path.read_text(encoding="utf-8"))["packages"]
        self.assertEqual(locked[""]["devDependencies"], pkg["devDependencies"])
        for package, version in pkg["devDependencies"].items():
            self.assertEqual(locked[f"node_modules/{package}"]["version"], version)
        for command, script in pkg["scripts"].items():
            if command == "pack" or command.startswith("dist"):
                self.assertIn("--publish never", script)

        builder_path = REPO_ROOT / "desktop" / "electron-builder.yml"
        self.assertTrue(builder_path.is_file())
        builder_text = builder_path.read_text(encoding="utf-8")
        self.assertIn('appId: "dev.wowvoiceremaker.studio"', builder_text)
        self.assertIn('productName: "WOW Voice Remaker"', builder_text)
        self.assertIn("extraResources:", builder_text)
        self.assertIn("backend/src", builder_text)
        self.assertIn("backend/recipes", builder_text)
        self.assertIn("oneClick: false", builder_text)
        self.assertIn("allowToChangeInstallationDirectory: true", builder_text)
        self.assertIn("AppImage", builder_text)
        self.assertIn("dmg", builder_text)

        parsed = self._parse_yaml_optional(builder_path)
        if parsed is not None:
            self.assertEqual(parsed["appId"], "dev.wowvoiceremaker.studio")
            self.assertEqual(parsed["productName"], "WOW Voice Remaker")
            self.assertFalse(parsed["nsis"]["oneClick"])
            self.assertTrue(parsed["nsis"]["allowToChangeInstallationDirectory"])
            self.assertEqual(parsed["appImage"]["executableArgs"], [])
            self.assertIn("ffmpeg", parsed["deb"]["depends"])
            self.assertIn("python3 (>= 3.11)", parsed["deb"]["depends"])
            resources = {r["to"]: r["filter"] for r in parsed["extraResources"]}
            self.assertEqual(resources["backend/src"], ["wow_voice_remaker/**/*.py"])
            self.assertCountEqual(resources["backend/recipes"], [
                "models.json", "archetypes.json", "sample_pronunciations.json",
                "cookbook_presets.json", "speech_cultures.json",
            ])
            self.assertCountEqual(resources["backend/fixtures"], [
                "bakeoff_eval/eval_corpus.json", "bakeoff_eval/entity_watchlist.json",
            ])

    def test_desktop_js_security_invariants(self) -> None:
        main_js = (REPO_ROOT / "desktop" / "main.js").read_text(encoding="utf-8")
        preload_js = (REPO_ROOT / "desktop" / "preload.js").read_text(encoding="utf-8")
        app_js = (REPO_ROOT / "desktop" / "renderer" / "app.js").read_text(encoding="utf-8")
        index_html = (REPO_ROOT / "desktop" / "renderer" / "index.html").read_text(encoding="utf-8")
        styles_css = (REPO_ROOT / "desktop" / "renderer" / "styles.css").read_text(encoding="utf-8")
        readme_md = (REPO_ROOT / "desktop" / "README.md").read_text(encoding="utf-8")

        self.assertIn("contextIsolation: true", main_js)
        self.assertIn("nodeIntegration: false", main_js)
        self.assertIn("sandbox: true", main_js)
        self.assertIn("wow_voice_remaker.server.api", main_js)
        self.assertIn('parsed.protocol === "https:"', main_js)
        self.assertIn("before-quit", main_js)
        self.assertIn("api:request", main_js)
        self.assertIn("dialog:pickDirectory", main_js)
        self.assertIn("dialog:pickFile", main_js)
        self.assertIn("shell:openExternal", main_js)

        self.assertIn('contextBridge.exposeInMainWorld("wvrApi"', preload_js)
        self.assertIn("window.wvrApi", app_js)
        self.assertIn("/api/cookbook", app_js)
        self.assertIn("/api/cookbook/install", app_js)
        self.assertIn("Content-Security-Policy", index_html)
        self.assertIn("view-cookbook", index_html)
        self.assertIn(".preset-grid", styles_css)
        self.assertIn("npm run dist:win", readme_md)

    def test_every_workflow_job_has_a_time_limit(self) -> None:
        for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
            jobs = re.split(r"(?m)^  (?=[\w-]+:$)", path.read_text("utf-8").split("\njobs:\n")[1])
            for job in filter(str.strip, jobs):
                with self.subTest(workflow=path.name, job=job.split(":")[0]):
                    self.assertRegex(job, r"(?m)^    timeout-minutes: \d+$")

    def test_release_workflow_yaml_and_jobs(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
        self.assertTrue(wf_path.is_file())
        wf_text = wf_path.read_text(encoding="utf-8")

        for expected_token in (
            "v*",
            "workflow_dispatch",
            "verify-core:",
            "build-python:",
            "build-electron:",
            "publish-release:",
            "ubuntu-latest",
            "windows-latest",
            "macos-15",
            "dist:linux",
            "dist:win",
            "dist:mac",
            "SHA256SUMS.txt",
            "softprops/action-gh-release@v2",
        ):
            self.assertIn(expected_token, wf_text)

        parsed = self._parse_yaml_optional(wf_path)
        if parsed is not None:
            jobs = parsed["jobs"]
            self.assertIn("verify-core", jobs)
            self.assertIn("build-python", jobs)
            self.assertIn("build-electron", jobs)
            self.assertIn("publish-release", jobs)
            self.assertIn("verify-core", jobs["build-python"]["needs"])
            self.assertIn("verify-core", jobs["build-electron"]["needs"])
            self.assertEqual(parsed["permissions"]["contents"], "read")
            publish = jobs["publish-release"]
            self.assertEqual(publish["permissions"]["contents"], "write")
            self.assertEqual(publish["if"], "needs.verify-core.outputs.tag != ''")
            self.assertIn("tests/packaging/check_wheel.py", wf_text)
            for name in ("build-python", "build-electron"):
                checkout = jobs[name]["steps"][0]
                self.assertIn("needs.verify-core.outputs.revision", checkout["with"]["ref"])
            self.assertIn("build-python", jobs["publish-release"]["needs"])
            self.assertIn("build-electron", jobs["publish-release"]["needs"])


if __name__ == "__main__":
    unittest.main()
