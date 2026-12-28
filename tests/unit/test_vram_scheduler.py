"""Layer 1 unit tests for GpuProbe and exclusive-GPU VramScheduler."""

from __future__ import annotations

import threading
import unittest

from wow_voice_remaker.domain import InsufficientVramError, WorkerError
from wow_voice_remaker.workers.gpu_probe import (
    GpuProbe,
    MockGpuProbe,
    NvidiaSmiGpuProbe,
)
from wow_voice_remaker.workers.vram_scheduler import (
    DEFAULT_SAFETY_MARGIN_MB,
    GpuWorkloadKind,
    VramScheduler,
)


class TestGpuProbeAndVramScheduler(unittest.TestCase):
    def test_mock_gpu_probe_protocol_and_mutations(self) -> None:
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=512)
        self.assertIsInstance(probe, GpuProbe)

        snap = probe.sample()
        self.assertTrue(snap.available)
        self.assertEqual(snap.vram_total_mb, 24576)
        self.assertEqual(snap.vram_used_mb, 512)
        self.assertEqual(snap.vram_free_mb, 24064)
        self.assertEqual(probe.sample_count, 1)

        probe.allocate_mb(18432)
        snap2 = probe.sample()
        self.assertEqual(snap2.vram_used_mb, 18944)
        self.assertEqual(snap2.vram_free_mb, 5632)

        probe.release_mb(18432)
        snap3 = probe.sample()
        self.assertEqual(snap3.vram_used_mb, 512)
        self.assertEqual(snap3.vram_free_mb, 24064)

    def test_nvidia_smi_probe_graceful_when_missing(self) -> None:
        probe = NvidiaSmiGpuProbe(nvidia_smi_path="/nonexistent/path/nvidia-smi")
        telemetry = probe.sample()
        self.assertFalse(telemetry.available)
        self.assertIsNone(telemetry.gpu_name)
        self.assertEqual(telemetry.vram_total_mb, 0)
        self.assertEqual(telemetry.vram_free_mb, 0)

    def test_exclusive_gpu_handoff_text_to_tts_enforces_drain_unload_probe_acquire(self) -> None:
        probe = MockGpuProbe(
            gpu_name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24576,
            vram_used_mb=512,
        )
        scheduler = VramScheduler(probe, safety_margin_mb=DEFAULT_SAFETY_MARGIN_MB)
        order: list[str] = []

        def drain_text() -> None:
            order.append("drain_text")

        def unload_text() -> None:
            order.append("unload_text")
            probe.release_mb(18432)

        # 1. Acquire exclusive GPU for Qwen3.8-27B (18,432 MB)
        text_lease = scheduler.acquire_gpu(
            GpuWorkloadKind.TEXT,
            workload_id="qwen3.8-27b",
            required_vram_mb=18432,
            drain_callback=drain_text,
            unload_callback=unload_text,
        )
        probe.allocate_mb(18432)
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.TEXT)
        self.assertEqual(text_lease.owner, GpuWorkloadKind.TEXT)
        self.assertEqual(probe.sample().vram_free_mb, 5632)
        samples_before_switch = probe.sample_count

        # 2. Request Ming-3.0-tts-tiny (18,432 MB): must drain -> unload -> re-probe -> acquire
        tts_lease = scheduler.acquire_gpu(
            GpuWorkloadKind.TTS,
            workload_id="ming3-tts-tiny",
            required_vram_mb=18432,
        )
        self.assertEqual(order, ["drain_text", "unload_text"])
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.TTS)
        self.assertEqual(tts_lease.workload_id, "ming3-tts-tiny")
        self.assertGreaterEqual(tts_lease.measured_free_before_mb, 18432 + DEFAULT_SAFETY_MARGIN_MB)
        self.assertEqual(probe.sample_count, samples_before_switch + 1)

        # Verify event audit ordering for the switch
        actions = [(ev.action, ev.owner) for ev in scheduler.events[-4:]]
        self.assertEqual(
            actions,
            [
                ("drain", "text"),
                ("unload", "text"),
                ("probe", "tts"),
                ("acquire", "tts"),
            ],
        )

        # 3. Release GPU back to none
        scheduler.release_gpu(tts_lease.lease_id)
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.NONE)
        self.assertIsNone(scheduler.current_lease)

    def test_insufficient_vram_refuses_launch_when_external_process_holds_memory(self) -> None:
        # Simulate external process holding 12 GB (12,288 MB) on a 24 GB RTX 4090
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=12288)
        scheduler = VramScheduler(probe, safety_margin_mb=1536)

        with self.assertRaises(InsufficientVramError) as ctx:
            scheduler.acquire_gpu(
                GpuWorkloadKind.TTS,
                workload_id="ming3-tts-tiny",
                required_vram_mb=18432,
            )

        err = ctx.exception
        self.assertEqual(err.code, "E_INSUFFICIENT_VRAM")
        self.assertTrue(err.retryable)
        self.assertEqual(err.details["measured_free_mb"], 12288)
        self.assertEqual(err.details["required_mb"], 18432)
        self.assertEqual(err.details["safety_margin_mb"], 1536)
        self.assertIn("12288 MB free", err.message)
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.NONE)

    def test_gpu_unavailable_raises_insufficient_vram_error(self) -> None:
        probe = MockGpuProbe(available=False)
        scheduler = VramScheduler(probe, safety_margin_mb=1536)

        with self.assertRaises(InsufficientVramError) as ctx:
            scheduler.acquire_gpu(
                GpuWorkloadKind.ASR,
                workload_id="faster-whisper",
                required_vram_mb=3500,
            )
        self.assertEqual(ctx.exception.details["measured_free_mb"], 0)
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.NONE)

    def test_registered_unload_callbacks_and_context_manager(self) -> None:
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=512)
        scheduler = VramScheduler(probe, safety_margin_mb=1536)
        unloaded: list[str] = []

        scheduler.register_unload_callback(
            GpuWorkloadKind.TTS,
            unload_callback=lambda: (unloaded.append("tts_unloaded"), probe.release_mb(8192)),
            drain_callback=lambda: unloaded.append("tts_drained"),
        )

        with scheduler.gpu_lease(
            GpuWorkloadKind.TTS,
            workload_id="voxcpm2",
            required_vram_mb=8192,
        ) as lease:
            probe.allocate_mb(8192)
            self.assertEqual(scheduler.current_owner, GpuWorkloadKind.TTS)
            self.assertEqual(lease.workload_id, "voxcpm2")

        self.assertEqual(unloaded, ["tts_drained", "tts_unloaded"])
        self.assertEqual(scheduler.current_owner, GpuWorkloadKind.NONE)
        self.assertEqual(probe.sample().vram_used_mb, 512)

    def test_concurrent_cpu_slots_run_while_gpu_lease_is_held(self) -> None:
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=512)
        scheduler = VramScheduler(probe, safety_margin_mb=1536, max_cpu_slots=3)

        with scheduler.gpu_lease(
            GpuWorkloadKind.TTS,
            workload_id="qwen3-tts-1.7b",
            required_vram_mb=4608,
        ):
            self.assertEqual(scheduler.current_owner, GpuWorkloadKind.TTS)

            barrier = threading.Barrier(3)
            observed_counts: list[int] = []
            errors: list[Exception] = []
            lock = threading.Lock()

            def run_ffmpeg_task(idx: int) -> None:
                try:
                    with scheduler.cpu_slot(f"ffmpeg-master-{idx}"):
                        barrier.wait(timeout=2.0)
                        with lock:
                            observed_counts.append(len(scheduler.active_cpu_slots))
                        barrier.wait(timeout=2.0)
                except Exception as exc:  # pragma: no cover
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=run_ffmpeg_task, args=(i,)) for i in range(3)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=3.0)

            self.assertEqual(errors, [])
            self.assertEqual(observed_counts, [3, 3, 3])
            self.assertEqual(len(scheduler.active_cpu_slots), 0)

            # Verify slot ceiling enforcement
            s1 = scheduler.acquire_cpu_slot("m1")
            s2 = scheduler.acquire_cpu_slot("m2")
            s3 = scheduler.acquire_cpu_slot("m3")
            try:
                with self.assertRaises(WorkerError) as ctx:
                    scheduler.acquire_cpu_slot("m4")
                self.assertTrue(ctx.exception.retryable)
                snap = scheduler.status_snapshot()
                self.assertEqual(snap["gpu_owner"], "tts")
                self.assertEqual(snap["active_cpu_slots"], 3)
            finally:
                scheduler.release_cpu_slot(s1.slot_id)
                scheduler.release_cpu_slot(s2.slot_id)
                scheduler.release_cpu_slot(s3.slot_id)


if __name__ == "__main__":
    unittest.main()
