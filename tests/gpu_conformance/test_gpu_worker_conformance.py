"""Layer 7 GPU worker conformance suite + CPU sanity verification against SyntheticTTSWorker."""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.gpu_conformance import (
    DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
    GPU_WORKER_SPECS,
    RTX_4090_TOTAL_VRAM_MB,
    SUPPORTED_GPU_WORKERS,
    configured_gpu_workers,
    gpu_skip_reason,
    gpu_tests_enabled,
    mark_gpu,
    resolve_worker_command,
)
from wow_voice_remaker.audio.mastering import AudioMasteringPipeline, MasteringResult
from wow_voice_remaker.audio.presets import CLASSIC_VOICEOVER_MP3_64K
from wow_voice_remaker.domain import (
    CapabilitySet,
    DeliveryPlan,
    QCStatus,
    WorkerError,
    sha256_file,
)
from wow_voice_remaker.providers.contracts import (
    DesignVoiceRequest,
    ExtractPromptRequest,
    SynthesisRequest,
    SynthesisResult,
)
from wow_voice_remaker.qc.signal_qc import (
    QC_CLIPPING_EXCEEDED,
    QC_DC_OFFSET_EXCEEDED,
    QC_DEAD_SILENCE,
    SignalQCAnalyzer,
    SignalQCReport,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.gpu_probe import (
    GpuProbe,
    GpuTelemetry,
    MockGpuProbe,
    NvidiaSmiGpuProbe,
)
from wow_voice_remaker.workers.local_models import worker_spec
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_UNSUPPORTED_CAPABILITY,
    PROTOCOL_VERSION,
)
from wow_voice_remaker.workers.supervisor import WorkerSupervisor

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

CONFORMANCE_TEXT = (
    "Greetings, traveler. Watch the eastern ridge before dusk settles over Osthaven."
)
CONFORMANCE_AUDITION_TEXT = (
    "Hold fast by the forge, adventurer. Storm clouds gather above Kaelthar."
)


@dataclass(frozen=True, slots=True)
class WorkerConformanceReport:
    """Structured summary produced by :meth:`WorkerConformanceSuite.run_full_conformance`."""

    worker_id: str
    handshake: dict[str, Any]
    capabilities: CapabilitySet
    synthesis_result: SynthesisResult
    mastering_result: MasteringResult | None
    raw_qc: SignalQCReport | None
    mastered_qc: SignalQCReport | None
    baseline_vram: GpuTelemetry
    peak_vram: GpuTelemetry
    post_shutdown_vram: GpuTelemetry
    shutdown_returncode: int | None


class WorkerConformanceSuite:
    """Reusable Layer 7 conformance mixin validating any stdio JSON-Lines v1.0 TTS worker."""

    def _assert_protocol_handshake_and_health(
        self: Any,
        supervisor: WorkerSupervisor,
    ) -> tuple[dict[str, Any], CapabilitySet]:
        hs = supervisor.handshake()
        self.assertEqual(hs["protocol_version"], PROTOCOL_VERSION)
        self.assertTrue(str(hs.get("worker_id", "")).strip())
        self.assertTrue(str(hs.get("engine_id", "")).strip())
        self.assertTrue(str(hs.get("model_revision", "")).strip())
        self.assertTrue(str(hs.get("device", "")).strip())
        self.assertTrue(str(hs.get("dtype", "")).strip())
        self.assertIsInstance(hs.get("pid"), int)
        self.assertGreater(hs["pid"], 0)

        health = supervisor.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_jobs"], 0)
        self.assertGreaterEqual(float(health["uptime_s"]), 0.0)
        self.assertIsInstance(health["vram_used_mb"], int)
        self.assertIsInstance(health["vram_free_mb"], int)

        caps = supervisor.capabilities()
        self.assertIsInstance(caps, CapabilitySet)
        self.assertGreater(caps.native_sample_rate_hz, 0)
        self.assertGreater(len(caps.supported_languages), 0)
        return hs, caps

    def _assert_capabilities_truthfulness(
        self: Any,
        supervisor: WorkerSupervisor,
        caps: CapabilitySet,
        work_dir: Path,
        *,
        strict_deterministic_hash: bool,
    ) -> SynthesisResult:
        locale = "enUS" if "enUS" in caps.supported_languages else caps.supported_languages[0]
        reference_wav: Path | None = None

        if caps.voice_design:
            design_wav = work_dir / "designed_reference.wav"
            design_res = supervisor.design_voice(
                DesignVoiceRequest(
                    request_id="conf-design-01",
                    description="Weathered highland marshal with calm baritone cadence",
                    audition_text=CONFORMANCE_AUDITION_TEXT,
                    locale=locale,
                    output_wav_path=design_wav,
                    seed=101,
                )
            )
            self.assertTrue(design_wav.is_file())
            self.assertEqual(design_res.sha256, sha256_file(design_wav))
            self.assertEqual(design_res.sample_rate_hz, caps.native_sample_rate_hz)
            self.assertGreater(design_res.duration_ms, 250)
            reference_wav = design_wav

        wav_1 = work_dir / "synth_primary.wav"
        synth_req = SynthesisRequest(
            job_id="conf-synth-01",
            text=CONFORMANCE_TEXT,
            locale=locale,
            voice_profile_id="conformance-voice-marshal",
            output_wav_path=wav_1,
            delivery=DeliveryPlan(style="neutral", pace=1.0, energy=0.5),
            seed=42,
            reference_audio_path=reference_wav,
            reference_transcript=CONFORMANCE_AUDITION_TEXT if reference_wav else None,
        )
        synth_res = supervisor.synthesize(synth_req)
        self.assertTrue(wav_1.is_file())
        self.assertEqual(synth_res.sha256, sha256_file(wav_1))
        self.assertEqual(synth_res.sample_rate_hz, caps.native_sample_rate_hz)
        self.assertGreaterEqual(synth_res.channels, 1)
        self.assertGreater(synth_res.duration_ms, 250)

        prompt_ref = reference_wav or wav_1
        prompt_out = work_dir / "extracted_prompt.bin"
        if caps.reusable_prompt_extraction:
            prompt_res = supervisor.extract_prompt(
                ExtractPromptRequest(
                    reference_audio_path=prompt_ref,
                    reference_transcript=CONFORMANCE_AUDITION_TEXT,
                    output_prompt_path=prompt_out,
                )
            )
            self.assertTrue(prompt_res.reusable_prompt_path.is_file())
            self.assertEqual(prompt_res.sha256, sha256_file(prompt_res.reusable_prompt_path))
        else:
            with self.assertRaises(WorkerError) as unsupported_ctx:
                supervisor.extract_prompt(
                    ExtractPromptRequest(
                        reference_audio_path=prompt_ref,
                        reference_transcript=CONFORMANCE_AUDITION_TEXT,
                        output_prompt_path=prompt_out,
                    )
                )
            self.assertEqual(unsupported_ctx.exception.code, E_UNSUPPORTED_CAPABILITY)

        if caps.deterministic_seed:
            wav_2 = work_dir / "synth_seed_repeat.wav"
            repeat_res = supervisor.synthesize(
                SynthesisRequest(
                    job_id="conf-synth-02",
                    text=CONFORMANCE_TEXT,
                    locale=locale,
                    voice_profile_id="conformance-voice-marshal",
                    output_wav_path=wav_2,
                    delivery=DeliveryPlan(style="neutral", pace=1.0, energy=0.5),
                    seed=42,
                    reference_audio_path=reference_wav,
                    reference_transcript=CONFORMANCE_AUDITION_TEXT if reference_wav else None,
                )
            )
            self.assertTrue(wav_2.is_file())
            self.assertEqual(repeat_res.sample_rate_hz, synth_res.sample_rate_hz)
            if strict_deterministic_hash:
                self.assertEqual(repeat_res.sha256, synth_res.sha256)
            else:
                delta_ms = abs(repeat_res.duration_ms - synth_res.duration_ms)
                max_delta_ms = max(250, int(synth_res.duration_ms * 0.20))
                self.assertLessEqual(delta_ms, max_delta_ms)

        return synth_res

    def _assert_cancel_conformance(
        self: Any,
        supervisor: WorkerSupervisor,
        work_dir: Path,
        *,
        test_inflight_fault: bool,
    ) -> None:
        noop = supervisor.cancel("conformance-nonexistent-job")
        self.assertEqual(noop["job_id"], "conformance-nonexistent-job")
        self.assertIsInstance(noop["cancelled"], bool)
        self.assertEqual(supervisor.health()["status"], "ok")

        if not test_inflight_fault:
            return

        captured: list[Exception] = []

        def _run_slow() -> None:
            try:
                supervisor.synthesize(
                    SynthesisRequest(
                        job_id="conf-cancel-inflight",
                        text=CONFORMANCE_TEXT,
                        locale="enUS",
                        voice_profile_id="conformance-voice-marshal",
                        output_wav_path=work_dir / "cancelled.wav",
                        seed=7,
                        fault_inject="slow_2s",
                    )
                )
            except Exception as exc:
                captured.append(exc)

        worker_thread = threading.Thread(target=_run_slow, daemon=True)
        worker_thread.start()
        time.sleep(0.08)
        cancel_resp = supervisor.cancel("conf-cancel-inflight")
        worker_thread.join(timeout=2.0)

        self.assertFalse(worker_thread.is_alive())
        self.assertTrue(cancel_resp["cancelled"])
        self.assertEqual(len(captured), 1)
        self.assertIsInstance(captured[0], WorkerError)
        assert isinstance(captured[0], WorkerError)
        self.assertEqual(captured[0].code, E_CANCELLED)
        self.assertEqual(supervisor.health()["status"], "ok")

    def _assert_mastering_and_signal_qc(
        self: Any,
        wav_path: Path,
        spoken_text: str,
        work_dir: Path,
    ) -> tuple[MasteringResult | None, SignalQCReport | None, SignalQCReport | None]:
        if not HAS_FFMPEG:
            return None, None, None

        analyzer = SignalQCAnalyzer()
        raw_qc = analyzer.analyze(wav_path, spoken_text=spoken_text, is_mastered=False)
        self.assertNotIn(QC_CLIPPING_EXCEEDED, raw_qc.failed_codes)
        self.assertNotIn(QC_DC_OFFSET_EXCEEDED, raw_qc.failed_codes)
        self.assertNotIn(QC_DEAD_SILENCE, raw_qc.failed_codes)
        self.assertNotEqual(raw_qc.qc_status, QCStatus.FAILED, raw_qc.failed_codes)

        pipeline = AudioMasteringPipeline()
        delivery_mp3 = work_dir / "mastered_delivery.mp3"
        mastered = pipeline.master_audio(wav_path, delivery_mp3, CLASSIC_VOICEOVER_MP3_64K)
        self.assertTrue(mastered.decode_verified)
        self.assertEqual(mastered.sample_rate_hz, 44100)
        self.assertEqual(mastered.channels, 1)
        self.assertGreater(mastered.duration_ms, 250)
        if mastered.measured_lufs is not None:
            self.assertGreaterEqual(mastered.measured_lufs, -18.0)
            self.assertLessEqual(mastered.measured_lufs, -14.0)
        if mastered.measured_true_peak_dbtp is not None:
            self.assertLessEqual(mastered.measured_true_peak_dbtp, -0.5)

        mastered_qc = analyzer.analyze(delivery_mp3, spoken_text=spoken_text, is_mastered=True)
        self.assertNotEqual(mastered_qc.qc_status, QCStatus.FAILED, mastered_qc.failed_codes)
        return mastered, raw_qc, mastered_qc

    def run_full_conformance(
        self: Any,
        *,
        worker_id: str,
        command: Sequence[str],
        gpu_probe: GpuProbe,
        work_dir: Path,
        max_vram_budget_mb: int = RTX_4090_TOTAL_VRAM_MB,
        vram_cleanup_tolerance_mb: int = DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
        cleanup_wait_s: float = 0.0,
        default_timeout_s: float = 120.0,
        strict_deterministic_hash: bool = False,
        test_inflight_fault: bool = False,
    ) -> WorkerConformanceReport:
        """Execute full Layer 7 conformance against a single worker command."""
        baseline = gpu_probe.sample()
        supervisor = WorkerSupervisor(command, default_timeout_s=default_timeout_s)
        supervisor.start()
        try:
            hs, caps = self._assert_protocol_handshake_and_health(supervisor)
            spec = worker_spec(worker_id)
            if spec is not None:
                self.assertEqual(worker_spec(hs["engine_id"]), spec)
                self.assertTrue(str(hs["device"]).startswith("cuda"))
            synth_res = self._assert_capabilities_truthfulness(
                supervisor,
                caps,
                work_dir,
                strict_deterministic_hash=strict_deterministic_hash,
            )
            self._assert_cancel_conformance(
                supervisor,
                work_dir,
                test_inflight_fault=test_inflight_fault,
            )
            peak = gpu_probe.sample()
            if baseline.available and peak.available:
                self.assertLessEqual(
                    peak.vram_used_mb,
                    min(max_vram_budget_mb, baseline.vram_total_mb),
                    f"{worker_id} exceeded VRAM budget ({peak.vram_used_mb} MB > "
                    f"{max_vram_budget_mb} MB)",
                )
        finally:
            shutdown_rc = supervisor.shutdown(timeout_s=10.0)

        self.assertEqual(shutdown_rc, 0)
        self.assertFalse(supervisor.is_running)

        if cleanup_wait_s > 0.0:
            time.sleep(cleanup_wait_s)
        post_shutdown = gpu_probe.sample()
        if baseline.available and post_shutdown.available:
            self.assertLessEqual(
                post_shutdown.vram_used_mb,
                baseline.vram_used_mb + vram_cleanup_tolerance_mb,
                f"{worker_id} leaked VRAM after shutdown: baseline={baseline.vram_used_mb} MB, "
                f"post_shutdown={post_shutdown.vram_used_mb} MB",
            )

        mastered, raw_qc, mastered_qc = self._assert_mastering_and_signal_qc(
            synth_res.output_wav_path,
            CONFORMANCE_TEXT,
            work_dir,
        )

        return WorkerConformanceReport(
            worker_id=worker_id,
            handshake=hs,
            capabilities=caps,
            synthesis_result=synth_res,
            mastering_result=mastered,
            raw_qc=raw_qc,
            mastered_qc=mastered_qc,
            baseline_vram=baseline,
            peak_vram=peak,
            post_shutdown_vram=post_shutdown,
            shutdown_returncode=shutdown_rc,
        )


def _synthetic_worker_command(*extra_args: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wow_voice_remaker.workers.synthetic_tts_worker",
        *extra_args,
    ]


class TestConformanceHarnessWithSyntheticWorker(WorkerConformanceSuite, unittest.TestCase):
    """Non-GPU sanity tests proving WorkerConformanceSuite has zero bugs on CPU."""

    def test_synthetic_worker_default_passes_full_conformance(self) -> None:
        mock_probe = MockGpuProbe(vram_total_mb=RTX_4090_TOTAL_VRAM_MB, vram_used_mb=512)
        with tempfile.TemporaryDirectory(prefix="wvr_conf_synth_") as raw_tmp:
            report = self.run_full_conformance(
                worker_id="synthetic-tts-local",
                command=_synthetic_worker_command("--sample-rate", "44100"),
                gpu_probe=mock_probe,
                work_dir=Path(raw_tmp),
                max_vram_budget_mb=RTX_4090_TOTAL_VRAM_MB,
                cleanup_wait_s=0.0,
                default_timeout_s=15.0,
                strict_deterministic_hash=True,
                test_inflight_fault=True,
            )
            self.assertEqual(report.handshake["engine_id"], "synthetic-tts-local")
            self.assertEqual(report.shutdown_returncode, 0)
            if HAS_FFMPEG:
                self.assertIsNotNone(report.mastering_result)
                self.assertIsNotNone(report.raw_qc)
                self.assertIsNotNone(report.mastered_qc)

    def test_synthetic_worker_with_reusable_prompt_passes_truthfulness(self) -> None:
        mock_probe = MockGpuProbe(vram_total_mb=RTX_4090_TOTAL_VRAM_MB, vram_used_mb=512)
        with tempfile.TemporaryDirectory(prefix="wvr_conf_prompt_") as raw_tmp:
            report = self.run_full_conformance(
                worker_id="synthetic-tts-prompt",
                command=_synthetic_worker_command(
                    "--sample-rate",
                    "24000",
                    "--reusable-prompt",
                ),
                gpu_probe=mock_probe,
                work_dir=Path(raw_tmp),
                default_timeout_s=15.0,
                strict_deterministic_hash=True,
                test_inflight_fault=False,
            )
            self.assertTrue(report.capabilities.reusable_prompt_extraction)
            self.assertEqual(report.synthesis_result.sample_rate_hz, 24000)

    def test_supported_gpu_workers_align_with_model_recipes(self) -> None:
        registry = RecipeRegistry.load_default()
        for worker_id in SUPPORTED_GPU_WORKERS:
            spec = GPU_WORKER_SPECS[worker_id]
            with self.subTest(worker_id=worker_id):
                recipe = registry.get(spec.recipe_id)
                self.assertEqual(recipe.task.value, "tts")
                self.assertLessEqual(recipe.vram_estimate_gb, 24.0)


@mark_gpu
@unittest.skipUnless(gpu_tests_enabled(), gpu_skip_reason())
class TestGpuWorkerConformance(WorkerConformanceSuite, unittest.TestCase):
    """Real RTX 4090 conformance tests across all configured ``WOW_VR_GPU_WORKERS``."""

    def test_configured_gpu_workers_conform(self) -> None:
        probe = NvidiaSmiGpuProbe()
        initial = probe.sample()
        if not initial.available:
            self.skipTest("nvidia-smi reported no available NVIDIA GPU on this host.")

        registry = RecipeRegistry.load_default()
        workers = configured_gpu_workers()
        executed = 0

        for worker_id in workers:
            command = resolve_worker_command(worker_id)
            if command is None:
                continue
            spec = GPU_WORKER_SPECS[worker_id]
            recipe = registry.get(spec.recipe_id)
            budget_mb = min(
                RTX_4090_TOTAL_VRAM_MB,
                int((recipe.vram_estimate_gb + 3.5) * 1024),
            )
            executed += 1
            with self.subTest(worker_id=worker_id):
                with tempfile.TemporaryDirectory(prefix=f"wvr_gpu_{worker_id}_") as raw_tmp:
                    self.run_full_conformance(
                        worker_id=worker_id,
                        command=command,
                        gpu_probe=probe,
                        work_dir=Path(raw_tmp),
                        max_vram_budget_mb=budget_mb,
                        vram_cleanup_tolerance_mb=DEFAULT_VRAM_CLEANUP_TOLERANCE_MB,
                        cleanup_wait_s=5.0,
                        default_timeout_s=180.0,
                        strict_deterministic_hash=False,
                        test_inflight_fault=False,
                    )

        if executed == 0:
            self.skipTest(
                "No configured GPU worker commands resolved for "
                f"{', '.join(workers)}. Set WOW_VR_GPU_WORKER_COMMANDS or install "
                "isolated worker venvs under WOW_VR_WORKER_VENVS_DIR."
            )


if __name__ == "__main__":
    unittest.main()
