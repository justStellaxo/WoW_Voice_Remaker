"""Layer 7 sequential text-LLM -> unload -> TTS VRAM handoff conformance tests."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

from tests.gpu_conformance import (
    DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
    GPU_WORKER_SPECS,
    RTX_4090_TOTAL_VRAM_MB,
    configured_gpu_workers,
    gpu_skip_reason,
    gpu_tests_enabled,
    mark_gpu,
    resolve_worker_command,
)
from wow_voice_remaker.domain import (
    CastingBrief,
    DeliveryPlan,
    InsufficientVramError,
    sha256_file,
)
from wow_voice_remaker.providers.contracts import (
    SynthesisRequest,
    SynthesisResult,
    TextProvider,
)
from wow_voice_remaker.providers.mock_text import LoopbackMockLLMServer
from wow_voice_remaker.providers.text_openai import OpenAICompatibleTextProvider
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.gpu_probe import (
    GpuProbe,
    GpuTelemetry,
    MockGpuProbe,
    NvidiaSmiGpuProbe,
)
from wow_voice_remaker.workers.local_models import worker_spec
from wow_voice_remaker.workers.supervisor import WorkerSupervisor
from wow_voice_remaker.workers.vram_scheduler import (
    DEFAULT_SAFETY_MARGIN_MB,
    GpuWorkloadKind,
    SchedulerEvent,
    VramScheduler,
)

SAMPLE_NPC_FACTS: dict[str, object] = {
    "entity_type": "creature",
    "entity_id": 1001,
    "game_flavor": "classic_era",
    "locale": "enUS",
    "name": "Marshal Aldric Stonehelm",
    "subname": "Garrison Commander",
    "race": "Human",
    "sex": "Male",
    "faction": "Alliance",
    "rank": "Boss",
    "zones": ["Osthaven"],
}

HANDOFF_LINE = (
    "Stand ready at the north gate, adventurer. The scouts report movement beyond Kaelthar."
)


@dataclass(frozen=True, slots=True)
class VramHandoffResult:
    """Captured telemetry and outputs from a sequential Text -> unload -> TTS handoff."""

    casting_brief: CastingBrief
    synthesis_result: SynthesisResult
    scheduler_events: tuple[SchedulerEvent, ...]
    baseline_vram: GpuTelemetry
    post_unload_vram: GpuTelemetry
    post_tts_vram: GpuTelemetry
    tts_shutdown_returncode: int | None


def run_text_to_tts_vram_handoff(
    *,
    gpu_probe: GpuProbe,
    text_provider: TextProvider,
    unload_text_callback: Callable[[], None],
    tts_command: Sequence[str],
    work_dir: Path,
    text_workload_id: str = "qwen3.8-27b-q4",
    tts_workload_id: str = "ming3-tts-tiny",
    text_vram_mb: int = 18_432,
    tts_vram_mb: int = 18_432,
    safety_margin_mb: int = DEFAULT_SAFETY_MARGIN_MB,
    on_text_loaded: Callable[[], None] | None = None,
    cleanup_wait_s: float = 0.0,
    cleanup_tolerance_mb: int = DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
    tts_timeout_s: float = 120.0,
) -> VramHandoffResult:
    """Execute a verified sequential Qwen3.8-27B -> unload -> TTS handoff via VramScheduler."""
    baseline = gpu_probe.sample()
    scheduler = VramScheduler(gpu_probe, safety_margin_mb=safety_margin_mb)

    # Phase 1: Acquire exclusive GPU lease for text LLM and execute 1 structured NPC brief
    with scheduler.gpu_lease(
        GpuWorkloadKind.TEXT,
        workload_id=text_workload_id,
        required_vram_mb=text_vram_mb,
        unload_callback=unload_text_callback,
    ):
        if on_text_loaded is not None:
            on_text_loaded()
        casting_brief = text_provider.infer_casting_brief(dict(SAMPLE_NPC_FACTS))

    # Probe after text shutdown. Release the TTS lease even if worker startup fails.
    with scheduler.gpu_lease(
        GpuWorkloadKind.TTS,
        workload_id=tts_workload_id,
        required_vram_mb=tts_vram_mb,
    ):
        post_unload = gpu_probe.sample()
        supervisor = WorkerSupervisor(tts_command, default_timeout_s=tts_timeout_s)
        try:
            supervisor.start()
            supervisor.handshake()
            caps = supervisor.capabilities()
            locale = "enUS" if "enUS" in caps.supported_languages else caps.supported_languages[0]
            wav_path = work_dir / "handoff_tts.wav"
            synth_res = supervisor.synthesize(
                SynthesisRequest(
                    job_id="handoff-tts-01",
                    text=HANDOFF_LINE,
                    locale=locale,
                    voice_profile_id="handoff-marshal-aldric",
                    output_wav_path=wav_path,
                    delivery=DeliveryPlan(instruction="Calm and deliberate delivery."),
                    seed=42,
                )
            )
        finally:
            shutdown_rc = supervisor.shutdown(timeout_s=10.0)

    if cleanup_wait_s > 0.0:
        time.sleep(cleanup_wait_s)
    post_tts = gpu_probe.sample()

    if baseline.available and post_tts.available:
        max_allowed = baseline.vram_used_mb + cleanup_tolerance_mb
        if post_tts.vram_used_mb > max_allowed:
            raise AssertionError(
                f"GPU VRAM did not recover after handoff: baseline={baseline.vram_used_mb} MB, "
                f"post_tts={post_tts.vram_used_mb} MB (tolerance={cleanup_tolerance_mb} MB)"
            )

    return VramHandoffResult(
        casting_brief=casting_brief,
        synthesis_result=synth_res,
        scheduler_events=scheduler.events,
        baseline_vram=baseline,
        post_unload_vram=post_unload,
        post_tts_vram=post_tts,
        tts_shutdown_returncode=shutdown_rc,
    )


def _unload_ollama_model_and_wait(
    *,
    base_url: str,
    model_id: str,
    gpu_probe: GpuProbe,
    required_free_mb: int,
    wait_timeout_s: float = 30.0,
) -> None:
    """Request Ollama to unload a loaded text model (keep_alive=0) and wait for VRAM recovery."""
    custom_unload = os.environ.get("WOW_VR_TEXT_UNLOAD_CMD", "").strip()
    if custom_unload:
        subprocess.run(shlex.split(custom_unload), check=True, shell=False, timeout=30.0)
    else:
        unload_url = os.environ.get(
            "WOW_VR_OLLAMA_UNLOAD_URL",
            f"{base_url.rstrip('/')}/api/generate",
        )
        payload = json.dumps({"model": model_id, "prompt": "", "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            unload_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("Could not request text-model unload") from exc

    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        sample = gpu_probe.sample()
        if sample.available and sample.vram_free_mb >= required_free_mb:
            return
        time.sleep(0.5)
    raise TimeoutError("VRAM did not recover after the text-model unload request")


class TestVramHandoffHarnessCPU(unittest.TestCase):
    """Non-GPU sanity tests verifying the sequential VRAM handoff harness on CPU."""

    def test_failed_text_request_releases_its_gpu_lease(self) -> None:
        provider = Mock()
        provider.infer_casting_brief.side_effect = ValueError("Invalid response")
        probe = MockGpuProbe(vram_used_mb=500)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "Invalid"):
            run_text_to_tts_vram_handoff(
                text_provider=provider,
                gpu_probe=probe,
                on_text_loaded=lambda: probe.allocate_mb(18432),
                unload_text_callback=lambda: probe.release_mb(18432),
                tts_command=["unused"],
                work_dir=Path(tmp),
            )
        self.assertEqual(probe.sample().vram_used_mb, 500)

    @patch.dict(os.environ, {"WOW_VR_TEXT_UNLOAD_CMD": ""})
    def test_unload_requires_a_successful_request_and_vram_recovery(self) -> None:
        options = dict(
            base_url="http://127.0.0.1",
            model_id="test",
            gpu_probe=MockGpuProbe(vram_used_mb=20000),
            required_free_mb=18432,
            wait_timeout_s=0.0,
        )
        with patch("urllib.request.urlopen", side_effect=OSError), self.assertRaises(RuntimeError):
            _unload_ollama_model_and_wait(**options)
        with patch("urllib.request.urlopen"), self.assertRaises(TimeoutError):
            _unload_ollama_model_and_wait(**options)

    def test_sequential_text_unload_then_tts_handoff_succeeds(self) -> None:
        mock_probe = MockGpuProbe(vram_total_mb=RTX_4090_TOTAL_VRAM_MB, vram_used_mb=512)
        text_vram_mb = 18_432
        tts_vram_mb = 18_432
        unloaded = {"called": False}

        def _on_text_loaded() -> None:
            mock_probe.allocate_mb(text_vram_mb)

        def _unload_text() -> None:
            unloaded["called"] = True
            mock_probe.release_mb(text_vram_mb)

        tts_cmd = [
            sys.executable,
            "-m",
            "wow_voice_remaker.workers.synthetic_tts_worker",
            "--sample-rate",
            "44100",
        ]
        with LoopbackMockLLMServer(mode="valid", model_id="qwen3.8:27b-q4") as server:
            text_provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="qwen3.8:27b-q4",
            )
            with tempfile.TemporaryDirectory(prefix="wvr_handoff_cpu_") as raw_tmp:
                result = run_text_to_tts_vram_handoff(
                    gpu_probe=mock_probe,
                    text_provider=text_provider,
                    unload_text_callback=_unload_text,
                    on_text_loaded=_on_text_loaded,
                    tts_command=tts_cmd,
                    work_dir=Path(raw_tmp),
                    text_vram_mb=text_vram_mb,
                    tts_vram_mb=tts_vram_mb,
                    tts_timeout_s=15.0,
                )
                self.assertTrue(unloaded["called"])
                self.assertIsInstance(result.casting_brief, CastingBrief)
                self.assertTrue(result.casting_brief.evidence)
                self.assertTrue(result.synthesis_result.output_wav_path.is_file())
                self.assertEqual(
                    result.synthesis_result.sha256,
                    sha256_file(result.synthesis_result.output_wav_path),
                )
                self.assertEqual(result.tts_shutdown_returncode, 0)

                actions = [(ev.action, ev.owner) for ev in result.scheduler_events]
                self.assertIn(("acquire", "text"), actions)
                self.assertIn(("drain", "text"), actions)
                self.assertIn(("unload", "text"), actions)
                self.assertIn(("acquire", "tts"), actions)
                self.assertLess(
                    actions.index(("unload", "text")),
                    actions.index(("acquire", "tts")),
                )

    def test_handoff_refuses_tts_when_text_fails_to_release_vram(self) -> None:
        mock_probe = MockGpuProbe(vram_total_mb=RTX_4090_TOTAL_VRAM_MB, vram_used_mb=512)
        tts_cmd = [
            sys.executable,
            "-m",
            "wow_voice_remaker.workers.synthetic_tts_worker",
        ]
        with LoopbackMockLLMServer(mode="valid", model_id="qwen3.8:27b-q4") as server:
            text_provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="qwen3.8:27b-q4",
            )
            with tempfile.TemporaryDirectory(prefix="wvr_handoff_fail_") as raw_tmp:
                with self.assertRaises(InsufficientVramError):
                    run_text_to_tts_vram_handoff(
                        gpu_probe=mock_probe,
                        text_provider=text_provider,
                        unload_text_callback=lambda: None,  # Simulates stuck VRAM
                        on_text_loaded=lambda: mock_probe.allocate_mb(18_432),
                        tts_command=tts_cmd,
                        work_dir=Path(raw_tmp),
                        text_vram_mb=18_432,
                        tts_vram_mb=18_432,
                    )


@mark_gpu
@unittest.skipUnless(gpu_tests_enabled(), gpu_skip_reason())
class TestRealGpuVramHandoff(unittest.TestCase):
    """Real RTX 4090 sequential Qwen3.8-27B -> unload -> TTS handoff conformance test."""

    def test_qwen38_27b_unload_to_tts_handoff_on_rtx4090(self) -> None:
        probe = NvidiaSmiGpuProbe()
        initial = probe.sample()
        if not initial.available:
            self.skipTest("nvidia-smi reported no available NVIDIA GPU on this host.")

        registry = RecipeRegistry.load_default()
        text_recipe = registry.get("qwen3.8-27b-q4")

        preferred = os.environ.get("WOW_VR_HANDOFF_TTS_WORKER", "").strip()
        candidates = (preferred,) if preferred else configured_gpu_workers()
        tts_worker_id: str | None = None
        tts_cmd: list[str] | None = None
        for candidate in candidates:
            spec = worker_spec(candidate)
            if spec is not None:
                candidate = spec.worker_id
            resolved = resolve_worker_command(candidate)
            if resolved is not None:
                tts_worker_id = candidate
                tts_cmd = resolved
                break

        if tts_worker_id is None or tts_cmd is None:
            self.skipTest(
                "No configured GPU TTS worker command found for VRAM handoff test. "
                "Set WOW_VR_GPU_WORKER_COMMANDS or WOW_VR_HANDOFF_TTS_WORKER."
            )

        tts_recipe = registry.get(GPU_WORKER_SPECS[tts_worker_id].recipe_id)
        text_vram_mb = int(text_recipe.vram_estimate_gb * 1024)
        tts_vram_mb = int(tts_recipe.vram_estimate_gb * 1024)

        text_base_url = os.environ.get("WOW_VR_TEXT_BASE_URL", "http://127.0.0.1:11434").strip()
        text_model = os.environ.get("WOW_VR_TEXT_MODEL", text_recipe.model_identifier).strip()
        text_provider = OpenAICompatibleTextProvider(
            base_url=text_base_url,
            model_id=text_model,
            timeout_s=120.0,
        )

        with tempfile.TemporaryDirectory(prefix="wvr_gpu_handoff_") as raw_tmp:
            result = run_text_to_tts_vram_handoff(
                gpu_probe=probe,
                text_provider=text_provider,
                unload_text_callback=lambda: _unload_ollama_model_and_wait(
                    base_url=text_base_url,
                    model_id=text_model,
                    gpu_probe=probe,
                    required_free_mb=tts_vram_mb + DEFAULT_SAFETY_MARGIN_MB,
                ),
                tts_command=tts_cmd,
                work_dir=Path(raw_tmp),
                text_workload_id=text_recipe.id,
                tts_workload_id=tts_worker_id,
                text_vram_mb=text_vram_mb,
                tts_vram_mb=tts_vram_mb,
                cleanup_wait_s=5.0,
                cleanup_tolerance_mb=DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
                tts_timeout_s=180.0,
            )
            self.assertEqual(result.tts_shutdown_returncode, 0)
            self.assertTrue(result.synthesis_result.output_wav_path.is_file())


if __name__ == "__main__":
    unittest.main()
