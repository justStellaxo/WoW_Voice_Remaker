"""Layer 2 IPC & WorkerSupervisor tests against real SyntheticTTSWorker subprocesses."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

from wow_voice_remaker.domain import DeliveryPlan, WorkerError, sha256_file
from wow_voice_remaker.providers.contracts import (
    DesignVoiceRequest,
    ExtractPromptRequest,
    SynthesisRequest,
    TTSProvider,
)
from wow_voice_remaker.security.secrets import LogRedactor
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MALFORMED_FRAME,
    E_PROTOCOL_VERSION,
    E_SYNTHESIS_FAILED,
    E_TIMEOUT,
    E_UNSUPPORTED_CAPABILITY,
    E_WORKER_CRASHED,
    PROTOCOL_VERSION,
    decode_frame,
    encode_frame,
    is_progress_event,
    make_error,
    make_progress,
    make_request,
    make_success,
)
from wow_voice_remaker.workers.supervisor import SubprocessTTSProvider, WorkerSupervisor


def _synthetic_worker_cmd(*extra_args: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wow_voice_remaker.workers.synthetic_tts_worker",
        *extra_args,
    ]


def _is_pid_alive_windows(pid: int) -> bool:
    """Return True if a Windows process PID is still active (never sends signals)."""
    import ctypes
    from ctypes import wintypes

    process_query_limited_info = 0x1000
    still_active = 259
    error_access_denied = 5

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(process_query_limited_info, False, pid)
    if not handle:
        return ctypes.get_last_error() == error_access_denied
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return False
        return int(exit_code.value) == still_active
    finally:
        kernel32.CloseHandle(handle)


def _assert_process_reaped(test_case: unittest.TestCase, pid: int) -> None:
    """Verify OS process is completely gone and not lingering as a zombie."""
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if sys.platform == "win32":
            if not _is_pid_alive_windows(pid):
                return
        else:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:  # pragma: no cover
                return
        time.sleep(0.02)
    test_case.fail(f"Child process PID {pid} is still alive or un-reaped after termination")


class TestProtocolFraming(unittest.TestCase):
    def test_encode_decode_roundtrip_and_errors(self) -> None:
        req = make_request("req-1", "health", {})
        raw = encode_frame(req)
        self.assertTrue(raw.endswith(b"\n"))
        self.assertEqual(decode_frame(raw), req)

        ok = make_success("req-1", {"status": "ok"})
        self.assertEqual(decode_frame(encode_frame(ok)), ok)

        err = make_error("req-1", E_CUDA_OOM, "oom", retryable=True, details={"vram_free_mb": 128})
        self.assertEqual(decode_frame(encode_frame(err)), err)

        prog = make_progress("job-9", 50, "vocoder")
        decoded_prog = decode_frame(encode_frame(prog))
        self.assertTrue(is_progress_event(decoded_prog))
        self.assertEqual(decoded_prog["data"]["percent"], 50)

        with self.assertRaises(WorkerError) as bad_json:
            decode_frame(b"<<<NOT JSON>>>\n")
        self.assertEqual(bad_json.exception.code, E_MALFORMED_FRAME)

        with self.assertRaises(WorkerError) as bad_ver:
            decode_frame(b'{"protocol_version":"2.0","id":"1","ok":true}\n')
        self.assertEqual(bad_ver.exception.code, E_PROTOCOL_VERSION)

        with self.assertRaises(WorkerError) as too_big:
            encode_frame({"protocol_version": PROTOCOL_VERSION, "blob": "x" * 200}, max_bytes=64)
        self.assertEqual(too_big.exception.code, E_MALFORMED_FRAME)


class TestWorkerSupervisorIPC(unittest.TestCase):
    def test_bad_controls_rejected_before_authoring_a_clip(self) -> None:
        sup = WorkerSupervisor(_synthetic_worker_cmd())
        self.addCleanup(sup.shutdown)
        sup.start_and_handshake()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "clip.wav"
            params = {
                "job_id": "j", "text": "Test.", "locale": "enUS",
                "voice_profile_id": "v", "output_wav_path": str(output),
            }
            for invalid in (
                {"seed": "0"}, {"seed": False}, {"seed": 2**64},
                {"delivery": "calm"}, {"delivery": {"tags": "slow"}},
            ):
                with self.subTest(params=invalid), self.assertRaises(WorkerError) as raised:
                    sup._call("synthesize", {**params, **invalid})
                self.assertEqual(raised.exception.code, E_INVALID_PARAMS)
                self.assertFalse(output.exists())
            sup._call("synthesize", {**params, "seed": -42})
            self.assertTrue(output.exists())

    def test_1_full_happy_path_and_subprocess_provider(self) -> None:
        progress_seen: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sup = WorkerSupervisor(
                _synthetic_worker_cmd(),
                default_timeout_s=10.0,
                progress_callback=progress_seen.append,
            )
            sup.start()
            try:
                hs = sup.handshake()
                self.assertEqual(hs["protocol_version"], PROTOCOL_VERSION)
                self.assertEqual(hs["engine_id"], "synthetic-tts-local")
                self.assertEqual(hs["device"], "cpu")
                self.assertEqual(hs["dtype"], "pcm16")
                self.assertEqual(hs["pid"], sup.pid)

                caps = sup.capabilities()
                self.assertTrue(caps.voice_cloning)
                self.assertTrue(caps.voice_design)
                self.assertFalse(caps.reusable_prompt_extraction)
                self.assertEqual(caps.native_sample_rate_hz, 44100)

                health = sup.health()
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_jobs"], 0)

                # design_voice
                design_wav = root / "designed.wav"
                design_res = sup.design_voice(
                    DesignVoiceRequest(
                        request_id="design-01",
                        description="Gravelly elderly highland smith",
                        audition_text="Strike the anvil while the steel glows bright.",
                        locale="enUS",
                        output_wav_path=design_wav,
                        seed=42,
                    )
                )
                self.assertTrue(design_wav.is_file())
                self.assertEqual(design_res.sha256, sha256_file(design_wav))
                self.assertEqual(design_res.sample_rate_hz, 44100)
                self.assertGreater(design_res.duration_ms, 500)

                # extract_prompt is unsupported on default worker
                with self.assertRaises(WorkerError) as ep_err:
                    sup.extract_prompt(
                        ExtractPromptRequest(
                            reference_audio_path=design_wav,
                            reference_transcript="Strike the anvil.",
                            output_prompt_path=root / "prompt.json",
                        )
                    )
                self.assertEqual(ep_err.exception.code, E_UNSUPPORTED_CAPABILITY)

                # synthesize 3 jobs
                for idx in range(3):
                    wav_path = root / f"line_{idx}.wav"
                    res = sup.synthesize(
                        SynthesisRequest(
                            job_id=f"job-{idx}",
                            text=f"Traveler, bring three iron ingots to ridge post {idx + 1}.",
                            locale="enUS",
                            voice_profile_id=f"profile-{idx}",
                            output_wav_path=wav_path,
                            delivery=DeliveryPlan(style="neutral", pace=1.0, energy=0.55),
                            seed=100 + idx,
                        )
                    )
                    self.assertTrue(wav_path.is_file())
                    self.assertEqual(res.sha256, sha256_file(wav_path))
                    self.assertEqual(res.channels, 1)
                    self.assertEqual(res.sample_rate_hz, 44100)
                    with wave.open(str(wav_path), "rb") as w:
                        self.assertEqual(w.getnchannels(), 1)
                        self.assertEqual(w.getframerate(), 44100)

                self.assertTrue(len(progress_seen) >= 3)
                worker_pid = sup.pid
                assert worker_pid is not None
            finally:
                exit_code = sup.shutdown(timeout_s=5.0)

            self.assertEqual(exit_code, 0)
            _assert_process_reaped(self, worker_pid)

            # Verify SubprocessTTSProvider with capability variations
            # (--sample-rate 48000 --reusable-prompt)
            with SubprocessTTSProvider.for_synthetic_worker(
                sample_rate_hz=48000,
                engine_id="synthetic-voxcpm-48k",
                reusable_prompt=True,
            ) as provider:
                self.assertIsInstance(provider, TTSProvider)
                self.assertEqual(provider.provider_id, "synthetic-voxcpm-48k")
                self.assertEqual(provider.capabilities().native_sample_rate_hz, 48000)
                self.assertTrue(provider.capabilities().reusable_prompt_extraction)

                prompt_out = root / "speaker_prompt.json"
                ep_res = provider.extract_prompt(
                    ExtractPromptRequest(
                        reference_audio_path=design_wav,
                        reference_transcript="Strike the anvil.",
                        output_prompt_path=prompt_out,
                    )
                )
                self.assertTrue(prompt_out.is_file())
                self.assertEqual(ep_res.sha256, sha256_file(prompt_out))

    def test_2_hard_crash_sigkill_reaps_and_respawns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with WorkerSupervisor(_synthetic_worker_cmd(), default_timeout_s=5.0) as sup:
                crashed_pid = sup.pid
                assert crashed_pid is not None

                with self.assertRaises(WorkerError) as ctx:
                    sup.synthesize(
                        SynthesisRequest(
                            job_id="job-crash",
                            text="This job triggers a hard worker crash.",
                            locale="enUS",
                            voice_profile_id="vp-crash",
                            output_wav_path=root / "crash.wav",
                            fault_inject="crash_sigkill",
                        )
                    )

                self.assertEqual(ctx.exception.code, E_WORKER_CRASHED)
                self.assertTrue(ctx.exception.retryable)
                self.assertEqual(ctx.exception.details.get("returncode"), 137)
                _assert_process_reaped(self, crashed_pid)

                # Respawn a healthy replacement worker
                new_hs = sup.respawn()
                self.assertNotEqual(new_hs["pid"], crashed_pid)
                self.assertEqual(sup.respawn_count, 1)

                ok_wav = root / "recovered.wav"
                res = sup.synthesize(
                    SynthesisRequest(
                        job_id="job-after-crash",
                        text="Replacement worker is healthy and ready.",
                        locale="enUS",
                        voice_profile_id="vp-ok",
                        output_wav_path=ok_wav,
                    )
                )
                self.assertTrue(ok_wav.is_file())
                self.assertEqual(res.sha256, sha256_file(ok_wav))

    def test_3_hang_forever_timeout_escalation_cancel_sigterm_sigkill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sup = WorkerSupervisor(
                _synthetic_worker_cmd(),
                default_timeout_s=0.4,
                cancel_grace_s=0.15,
                sigterm_grace_s=0.20,
            )
            sup.start()
            sup.handshake()
            hung_pid = sup.pid
            assert hung_pid is not None

            try:
                started = time.monotonic()
                with self.assertRaises(WorkerError) as ctx:
                    sup.synthesize(
                        SynthesisRequest(
                            job_id="job-hang",
                            text="This call will hang forever.",
                            locale="enUS",
                            voice_profile_id="vp-hang",
                            output_wav_path=root / "hang.wav",
                            fault_inject="hang_forever",
                        ),
                        timeout_s=0.4,
                    )
                elapsed = time.monotonic() - started

                self.assertEqual(ctx.exception.code, E_TIMEOUT)
                self.assertTrue(ctx.exception.retryable)
                escalation = ctx.exception.details.get("escalation")
                if os.name == "nt":
                    # On Windows, Popen.terminate() invokes TerminateProcess() which cannot
                    # be caught by SIGTERM handlers, so escalation completes at 'sigterm'.
                    self.assertIn(
                        escalation,
                        (["cancel", "sigterm"], ["cancel", "sigterm", "sigkill"]),
                    )
                    self.assertEqual(sup.last_termination_steps, tuple(escalation))
                else:
                    self.assertEqual(escalation, ["cancel", "sigterm", "sigkill"])
                    self.assertEqual(
                        sup.last_termination_steps, ("cancel", "sigterm", "sigkill")
                    )
                self.assertLess(elapsed, 3.0)
                _assert_process_reaped(self, hung_pid)
            finally:
                sup.shutdown()

    def test_4_corrupted_stdout_fails_with_malformed_frame_and_stderr_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            redactor = LogRedactor(secrets=("sk-secret-worker-leak-1234",))
            sup = WorkerSupervisor(
                _synthetic_worker_cmd(),
                default_timeout_s=5.0,
                redactor=redactor,
            )
            sup.start()
            sup.handshake()
            bad_pid = sup.pid
            assert bad_pid is not None

            try:
                with self.assertRaises(WorkerError) as ctx:
                    sup.synthesize(
                        SynthesisRequest(
                            job_id="job-corrupt",
                            text="Corrupt stdout frame test.",
                            locale="enUS",
                            voice_profile_id="vp-corrupt",
                            output_wav_path=root / "corrupt.wav",
                            fault_inject="corrupt_stdout",
                        )
                    )

                self.assertEqual(ctx.exception.code, E_MALFORMED_FRAME)
                self.assertFalse(ctx.exception.retryable)
                stderr_lines = ctx.exception.details.get("stderr_tail", [])
                self.assertTrue(
                    any("corrupt_stdout" in line for line in stderr_lines),
                    f"Expected corrupt_stdout diagnostic in stderr_tail, got: {stderr_lines}",
                )
                _assert_process_reaped(self, bad_pid)
            finally:
                sup.shutdown()

    def test_5_partial_batch_failure_isolates_failed_item(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with WorkerSupervisor(_synthetic_worker_cmd(), default_timeout_s=10.0) as sup:
                initial_pid = sup.pid
                succeeded: list[int] = []
                failed: dict[int, str] = {}

                for idx in range(1, 6):
                    wav_path = root / f"batch_{idx}.wav"
                    fault = "synthesis_error" if idx == 3 else None
                    try:
                        res = sup.synthesize(
                            SynthesisRequest(
                                job_id=f"batch-job-{idx}",
                                text=f"Batch line number {idx} for Ironridge watch.",
                                locale="enUS",
                                voice_profile_id="vp-batch",
                                output_wav_path=wav_path,
                                fault_inject=fault,
                            )
                        )
                        self.assertTrue(wav_path.is_file())
                        self.assertEqual(res.sha256, sha256_file(wav_path))
                        succeeded.append(idx)
                    except WorkerError as err:
                        failed[idx] = err.code

                self.assertEqual(succeeded, [1, 2, 4, 5])
                self.assertEqual(failed, {3: E_SYNTHESIS_FAILED})
                # Worker remained healthy throughout without restarting
                self.assertEqual(sup.pid, initial_pid)
                self.assertEqual(sup.health()["status"], "ok")

    def test_6_simulated_cuda_oom_backoff_recycle_and_retry(self) -> None:
        oom_callbacks: list[WorkerError] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with WorkerSupervisor(
                _synthetic_worker_cmd(),
                default_timeout_s=10.0,
                initial_batch_size=16,
                auto_recycle_on_oom=True,
                oom_callback=oom_callbacks.append,
            ) as sup:
                pid_before = sup.pid
                assert pid_before is not None

                with self.assertRaises(WorkerError) as ctx:
                    sup.synthesize(
                        SynthesisRequest(
                            job_id="job-oom",
                            text="Trigger simulated VRAM OOM.",
                            locale="enUS",
                            voice_profile_id="vp-oom",
                            output_wav_path=root / "oom.wav",
                            fault_inject="cuda_oom",
                        )
                    )

                self.assertEqual(ctx.exception.code, E_CUDA_OOM)
                self.assertTrue(ctx.exception.retryable)
                self.assertEqual(ctx.exception.details.get("vram_free_mb"), 256)
                self.assertEqual(len(oom_callbacks), 1)
                self.assertEqual(len(sup.oom_events), 1)
                self.assertEqual(sup.recommended_batch_size, 8)
                self.assertNotEqual(sup.pid, pid_before)
                _assert_process_reaped(self, pid_before)

                # Retry cleanly once fault clears
                retry_wav = root / "oom_retry_ok.wav"
                res = sup.synthesize(
                    SynthesisRequest(
                        job_id="job-oom-retry",
                        text="Retry after OOM backoff succeeds cleanly.",
                        locale="enUS",
                        voice_profile_id="vp-oom",
                        output_wav_path=retry_wav,
                    )
                )
                self.assertTrue(retry_wav.is_file())
                self.assertEqual(res.sha256, sha256_file(retry_wav))

    def test_7_inflight_cancellation_keeps_worker_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with WorkerSupervisor(_synthetic_worker_cmd(), default_timeout_s=10.0) as sup:
                worker_pid = sup.pid
                captured: list[BaseException] = []
                started_at = time.monotonic()

                def run_slow() -> None:
                    try:
                        sup.synthesize(
                            SynthesisRequest(
                                job_id="job-slow-cancel",
                                text="This slow job will be cancelled in flight.",
                                locale="enUS",
                                voice_profile_id="vp-slow",
                                output_wav_path=root / "cancelled.wav",
                                fault_inject="slow_2s",
                            )
                        )
                    except BaseException as exc:
                        captured.append(exc)

                th = threading.Thread(target=run_slow)
                th.start()

                time.sleep(0.10)
                cancel_res = sup.cancel("job-slow-cancel")
                self.assertTrue(cancel_res["cancelled"])

                th.join(timeout=2.0)
                elapsed = time.monotonic() - started_at

                self.assertFalse(th.is_alive())
                self.assertEqual(len(captured), 1)
                self.assertIsInstance(captured[0], WorkerError)
                assert isinstance(captured[0], WorkerError)
                self.assertEqual(captured[0].code, E_CANCELLED)
                self.assertLess(elapsed, 0.75)

                # Same worker stays alive and healthy for the next request
                self.assertEqual(sup.pid, worker_pid)
                self.assertEqual(sup.health()["status"], "ok")

                next_wav = root / "after_cancel.wav"
                res = sup.synthesize(
                    SynthesisRequest(
                        job_id="job-post-cancel",
                        text="Next synthesis request runs immediately after cancellation.",
                        locale="enUS",
                        voice_profile_id="vp-slow",
                        output_wav_path=next_wav,
                    )
                )
                self.assertTrue(next_wav.is_file())
                self.assertEqual(res.sha256, sha256_file(next_wav))


if __name__ == "__main__":
    unittest.main()
