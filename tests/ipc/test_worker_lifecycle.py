"""Regression cases for stdio backpressure, protocol errors and process ownership."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from wow_voice_remaker.domain import WorkerError
from wow_voice_remaker.workers.protocol import (
    E_MALFORMED_FRAME,
    E_TIMEOUT,
    MAX_FRAME_BYTES,
    decode_frame,
    encode_frame,
)
from wow_voice_remaker.workers.supervisor import SubprocessTTSProvider, WorkerSupervisor

_SYNTHETIC = [sys.executable, "-m", "wow_voice_remaker.workers.synthetic_tts_worker"]
_REJECT = """
import json, sys
for line in sys.stdin:
    obj = json.loads(line)
    response = dict(protocol_version="1.0", id=obj["id"], ok=False,
                    error=dict(code="E_PROTOCOL_VERSION", message="no"))
    print(json.dumps(response), flush=True)
    if obj["method"] == "shutdown":
        break
"""


class WorkerLifecycleTests(unittest.TestCase):
    def test_unread_stdin_is_covered_by_deadline(self) -> None:
        blocked = WorkerSupervisor([sys.executable, "-c", "import time; time.sleep(3)"])
        self.addCleanup(blocked.shutdown)
        blocked.start()
        started = time.monotonic()
        with self.assertRaises(WorkerError) as failure:
            blocked._call("synthesize", {"text": "a" * 1_000_000}, timeout_s=0.25, job_id="a")
        self.assertEqual(failure.exception.code, E_TIMEOUT)
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertFalse(blocked.is_running)
        self.assertFalse(blocked._pending)

    def test_rejected_handshake_closes_process_on_all_automatic_starts(self) -> None:
        for entry in ("supervisor", "provider", "respawn"):
            with self.subTest(entry=entry):
                supervisor = WorkerSupervisor([sys.executable, "-c", _REJECT])
                try:
                    with self.assertRaises(WorkerError):
                        if entry == "respawn":
                            supervisor.respawn()
                        elif entry == "supervisor":
                            with supervisor:
                                self.fail("handshake should fail")
                        else:
                            with SubprocessTTSProvider(supervisor):
                                self.fail("handshake should fail")
                    self.assertFalse(supervisor.is_running)
                    self.assertIsNotNone(supervisor.last_returncode)
                finally:
                    supervisor.shutdown(timeout_s=0.5)

    def test_unencodable_payload_does_not_leak_pending_request(self) -> None:
        with WorkerSupervisor(_SYNTHETIC) as supervisor:
            for bad in (object(), "a" * MAX_FRAME_BYTES, float("nan"), "\ud800"):
                with self.assertRaises(WorkerError) as raised:
                    supervisor._call("health", {"bad": bad})
                self.assertEqual(raised.exception.code, E_MALFORMED_FRAME)
                self.assertEqual(supervisor._pending, {})
            self.assertEqual(supervisor.health()["status"], "ok")

    def test_malformed_stdout_exposes_no_raw_data(self) -> None:
        program = 'input(); print("invalid voice-reference-text", flush=True)'
        supervisor = WorkerSupervisor([sys.executable, "-c", program])
        self.addCleanup(supervisor.shutdown)
        supervisor.start()
        with self.assertRaises(WorkerError) as failure:
            supervisor.handshake()
        self.assertEqual(failure.exception.code, E_MALFORMED_FRAME)
        self.assertNotIn("voice-reference-text", str(failure.exception))
        self.assertNotIn("voice-reference-text", str(failure.exception.details))

    def test_strict_json_and_boolean_response(self) -> None:
        for bad in (
            b'{"protocol_version":"1.0","value":NaN}',
            b'{"protocol_version":"1.0","value":1e999}',
            b'{"protocol_version":"1.0","params":{"seed":10,"seed":20}}',
            b"[" * 1500 + b"]" * 1500,
        ):
            with self.assertRaises(WorkerError):
                decode_frame(bad)
        with self.assertRaises(WorkerError):
            encode_frame({"value": float("inf")})
        program = _REJECT.replace("ok=False", 'ok="false", result={}')
        supervisor = WorkerSupervisor([sys.executable, "-c", program])
        self.addCleanup(supervisor.shutdown)
        supervisor.start()
        with self.assertRaises(WorkerError) as failure:
            supervisor.health()
        self.assertEqual(failure.exception.code, E_MALFORMED_FRAME)

    def test_parallel_control_requests_return_matching_ids_across_restarts(self) -> None:
        with WorkerSupervisor(_SYNTHETIC) as supervisor, ThreadPoolExecutor(8) as pool:
            for _ in range(3):
                job_ids = [str(n) for n in range(48)]
                replies = list(pool.map(supervisor.cancel, job_ids))
                self.assertEqual([reply["job_id"] for reply in replies], job_ids)
                self.assertEqual(supervisor._pending, {})
                supervisor.respawn()

    def test_still_running_job_cannot_be_replaced_and_cancel_remains_responsive(self) -> None:
        output = tempfile.TemporaryDirectory()
        self.addCleanup(output.cleanup)
        payload = {
            "job_id": "original",
            "text": "test",
            "locale": "enUS",
            "voice_profile_id": "vp",
            "output_wav_path": output.name + "/unused.wav",
            "fault_inject": "slow_2s",
        }
        with WorkerSupervisor(_SYNTHETIC) as supervisor, ThreadPoolExecutor(1) as pool:
            running = pool.submit(supervisor._call, "synthesize", payload)
            deadline = time.monotonic() + 1.0
            while supervisor.health()["active_jobs"] != 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            try:
                for job_id in ("original", "new"):
                    with self.assertRaises(WorkerError) as failure:
                        supervisor._call("synthesize", dict(payload, job_id=job_id))
                    self.assertEqual(failure.exception.retryable, job_id == "new")
            finally:
                cancelled = supervisor.cancel("original")
            self.assertTrue(cancelled["cancelled"])
            with self.assertRaises(WorkerError) as failure:
                running.result(timeout=1)
            self.assertEqual(failure.exception.code, "E_CANCELLED")
            self.assertEqual(supervisor.health()["active_jobs"], 0)

    def test_worker_unloads_only_once(self) -> None:
        import io
        from unittest.mock import patch

        from wow_voice_remaker.workers.protocol import make_request
        from wow_voice_remaker.workers.synthetic_tts_worker import SyntheticTTSWorker

        worker = SyntheticTTSWorker()
        worker._stdin = io.BytesIO(encode_frame(make_request("one", "shutdown")))
        worker._stdout = io.BytesIO()
        worker._stderr = io.StringIO()
        with (
            patch.object(worker, "_install_signal_handlers"),
            patch.object(worker, "on_shutdown") as unload,
        ):
            self.assertEqual(worker.run(), 0)
        unload.assert_called_once_with()
