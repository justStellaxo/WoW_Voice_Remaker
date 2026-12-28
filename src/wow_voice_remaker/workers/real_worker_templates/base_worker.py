"""Reusable JSON-Lines stdio RPC v1.0 worker base class.

Inherited by both `SyntheticTTSWorker` (CPU/CI) and real isolated RTX 4090 engine
workers (`Ming-3.0-tts`, `VoxCPM2`, `Qwen3-TTS`, `MOSS-TTS`, `OmniVoice`, etc.)
to guarantee strict protocol parity across the subprocess boundary.
"""

from __future__ import annotations

import math
import os
import signal
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from contextlib import redirect_stdout
from typing import Any, BinaryIO, TextIO

from wow_voice_remaker.domain import CapabilitySet, WorkerError
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_INVALID_PARAMS,
    E_MALFORMED_FRAME,
    E_PROTOCOL_VERSION,
    E_SYNTHESIS_FAILED,
    E_UNSUPPORTED_CAPABILITY,
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    decode_frame,
    encode_frame,
    is_request,
    make_error,
    make_progress,
    make_success,
)


class _SuppressResponse(Exception):
    """Internal control-flow signal when a fault intentionally wrote raw stdout directly."""


class BaseStdioWorker(ABC):
    """Stdio JSON-Lines v1.0 RPC server loop with threaded in-flight job cancellation.

    - Reads JSON-Lines frames from `stdin`.
    - Writes JSON-Lines frames strictly to `stdout` under a write lock.
    - Writes all human-readable logs strictly to `stderr`.
    - Dispatches control methods (`handshake`, `health`, `capabilities`, `cancel`,
      `shutdown`) synchronously on the reader loop while running inference
      tasks on worker threads so `cancel(job_id)` can interrupt an in-flight job promptly.
    """

    def __init__(
        self,
        *,
        worker_id: str,
        engine_id: str,
        model_revision: str,
        device: str = "cpu",
        dtype: str = "pcm16",
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.engine_id = engine_id
        self.model_revision = model_revision
        self.device = device
        self.dtype = dtype

        self._stdin: BinaryIO = stdin if stdin is not None else sys.stdin.buffer
        self._stdout: BinaryIO = stdout if stdout is not None else sys.stdout.buffer
        self._stderr: TextIO = stderr if stderr is not None else sys.stderr

        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_threads: list[threading.Thread] = []
        self._active_jobs: int = 0
        self._started_at: float = time.monotonic()
        self._shutdown_requested = threading.Event()
        self._ignore_sigterm: bool = False

    def log(self, message: str) -> None:
        """Write diagnostic log message strictly to stderr (never stdout)."""
        try:
            self._stderr.write(f"[{self.worker_id}] {message}\n")
            self._stderr.flush()
        except OSError:
            pass

    def send_frame(self, frame: dict[str, Any]) -> None:
        """Encode and write a single JSON-Lines frame to stdout atomically."""
        encoded = encode_frame(frame)
        with self._write_lock:
            view = memoryview(encoded)
            while view:
                written = self._stdout.write(view)
                if not written:
                    raise BrokenPipeError("Worker stdout closed")
                view = view[written:]
            self._stdout.flush()

    def write_raw_stdout(self, raw_bytes: bytes) -> None:
        """Write raw bytes to stdout under lock (reserved for fault-injection tests)."""
        with self._write_lock:
            self._stdout.write(raw_bytes)
            self._stdout.flush()

    def emit_progress(
        self,
        job_id: str,
        percent: int | float,
        stage: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Send an asynchronous progress notification frame."""
        try:
            self.send_frame(make_progress(job_id, percent, stage, extra=extra))
        except OSError:
            pass

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    @abstractmethod
    def get_capabilities(self) -> CapabilitySet:
        """Return this worker's truthful CapabilitySet."""

    def handle_synthesize(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        raise WorkerError(
            E_UNSUPPORTED_CAPABILITY, f"Worker {self.engine_id!r} does not implement synthesize"
        )

    def handle_transcribe(
        self, params: dict[str, Any], cancel_event: threading.Event
    ) -> dict[str, Any]:
        raise WorkerError(
            E_UNSUPPORTED_CAPABILITY, f"Worker {self.engine_id!r} does not implement transcribe"
        )

    def handle_design_voice(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        raise WorkerError(
            E_UNSUPPORTED_CAPABILITY,
            f"Worker {self.engine_id!r} does not implement design_voice",
            retryable=False,
        )

    def handle_extract_prompt(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        raise WorkerError(
            E_UNSUPPORTED_CAPABILITY,
            f"Worker {self.engine_id!r} does not implement extract_prompt",
            retryable=False,
        )

    def get_vram_usage_mb(self) -> tuple[int, int]:
        """Return `(vram_used_mb, vram_free_mb)`. Override in GPU workers."""
        return (0, 0)

    def on_shutdown(self) -> None:  # noqa: B027
        """Optional subclass cleanup hook invoked during clean shutdown."""

    # ------------------------------------------------------------------
    # Control method handlers
    # ------------------------------------------------------------------

    def _handle_handshake(self, params: dict[str, Any]) -> dict[str, Any]:
        expected = params.get("expected_protocol", PROTOCOL_VERSION)
        if expected != PROTOCOL_VERSION:
            raise WorkerError(
                E_PROTOCOL_VERSION,
                f"Client expected protocol {expected!r}, worker speaks {PROTOCOL_VERSION!r}",
                retryable=False,
                details={"expected_protocol": expected, "worker_protocol": PROTOCOL_VERSION},
            )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "worker_id": self.worker_id,
            "engine_id": self.engine_id,
            "model_revision": self.model_revision,
            "device": self.device,
            "dtype": self.dtype,
            "pid": os.getpid(),
        }

    def _handle_health(self) -> dict[str, Any]:
        vram_used, vram_free = self.get_vram_usage_mb()
        with self._state_lock:
            active_jobs = self._active_jobs
        status = "unloading" if self._shutdown_requested.is_set() else "ok"
        return {
            "status": status,
            "uptime_s": round(time.monotonic() - self._started_at, 3),
            "vram_used_mb": vram_used,
            "vram_free_mb": vram_free,
            "active_jobs": active_jobs,
        }

    def _handle_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        job_id = params.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise WorkerError(E_INVALID_PARAMS, "cancel requires non-empty string 'job_id'")
        with self._state_lock:
            event = self._cancel_events.get(job_id)
        if event is not None:
            event.set()
            self.log(f"Signalled cancellation for job_id={job_id}")
            return {"job_id": job_id, "cancelled": True}
        return {"job_id": job_id, "cancelled": False}

    def _cancel_all_jobs(self) -> None:
        with self._state_lock:
            events = list(self._cancel_events.values())
        for ev in events:
            ev.set()

    def _reap_finished_threads(self) -> None:
        with self._state_lock:
            alive: list[threading.Thread] = []
            for th in self._active_threads:
                if th.is_alive():
                    alive.append(th)
                else:
                    th.join(timeout=0.0)
            self._active_threads = alive

    def _spawn_job(
        self,
        req_id: str,
        job_id: str,
        handler_name: str,
        params: dict[str, Any],
    ) -> None:
        cancel_event = threading.Event()
        with self._state_lock:
            duplicate = job_id in self._cancel_events
            busy = bool(self._active_jobs)
            if not busy:
                self._cancel_events[job_id] = cancel_event
                self._active_jobs += 1
        if busy:
            # One model per worker. The reader must stay available for cancel
            # and health requests while inference owns the model.
            self.send_frame(
                make_error(
                    req_id,
                    E_INVALID_PARAMS if duplicate else E_SYNTHESIS_FAILED,
                    "Duplicate active job ID" if duplicate else "Worker is busy",
                    retryable=not duplicate,
                )
            )
            return

        def _runner() -> None:
            try:
                if handler_name == "synthesize":
                    result = self.handle_synthesize(params, cancel_event)
                elif handler_name == "transcribe":
                    result = self.handle_transcribe(params, cancel_event)
                elif handler_name == "design_voice":
                    result = self.handle_design_voice(params, cancel_event)
                elif handler_name == "extract_prompt":
                    result = self.handle_extract_prompt(params, cancel_event)
                else:  # pragma: no cover
                    raise WorkerError(E_INVALID_PARAMS, f"Unsupported job method: {handler_name}")
                if cancel_event.is_set():
                    raise WorkerError(E_CANCELLED, "Worker job cancelled")
                response = make_success(req_id, result)
            except _SuppressResponse:
                return
            except WorkerError as err:
                response = make_error(
                    req_id, err.code, err.message, retryable=err.retryable, details=err.details
                )
            except Exception as exc:
                self.log(f"Unhandled error in {handler_name} ({job_id}): {traceback.format_exc()}")
                response = make_error(req_id, E_SYNTHESIS_FAILED, f"Unhandled worker error: {exc}")
            finally:
                # A client may submit the next job as soon as it sees the response.
                with self._state_lock:
                    self._cancel_events.pop(job_id, None)
                    self._active_jobs -= 1
            try:
                try:
                    self.send_frame(response)
                except WorkerError as err:
                    self.send_frame(make_error(req_id, err.code, err.message))
            except OSError:
                pass

        thread = threading.Thread(
            target=_runner,
            name=f"worker-job-{job_id}",
            daemon=True,
        )
        with self._state_lock:
            self._active_threads.append(thread)
        thread.start()

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if hasattr(signal, "SIGTERM"):
            def _handle_sigterm(_signum: int, _frame: Any) -> None:
                if self._ignore_sigterm:
                    self.log("Ignoring SIGTERM (fault_inject=hang_forever)")
                    return
                self._shutdown_requested.set()
                self._cancel_all_jobs()
                raise SystemExit(143)

            signal.signal(signal.SIGTERM, _handle_sigterm)

    def run_stdio(self) -> int:
        """Reserve stdout for RPC in the standalone subprocess.

        Model libraries sometimes print diagnostics during lazy imports. The
        protocol stream has already been saved in the worker constructor.
        """
        with redirect_stdout(self._stderr):
            return self.run()

    def run(self) -> int:
        """Execute the main stdio JSON-Lines RPC loop until `shutdown` or stdin EOF."""
        self._install_signal_handlers()
        self.log(f"Worker started (engine={self.engine_id}, pid={os.getpid()})")

        try:
            while not self._shutdown_requested.is_set():
                self._reap_finished_threads()
                raw_line = self._stdin.readline(MAX_FRAME_BYTES + 1)
                if not raw_line:
                    # Parent closed stdin -> graceful exit
                    break
                if len(raw_line) <= MAX_FRAME_BYTES and not raw_line.strip():
                    continue

                try:
                    frame = decode_frame(raw_line, max_bytes=MAX_FRAME_BYTES, validate_version=True)
                except WorkerError as err:
                    self.send_frame(
                        make_error(
                            None,
                            err.code,
                            err.message,
                            retryable=err.retryable,
                            details=err.details,
                        )
                    )
                    continue

                if not is_request(frame):
                    self.send_frame(
                        make_error(
                            frame.get("id") if isinstance(frame.get("id"), str) else None,
                            E_MALFORMED_FRAME,
                            "Expected request frame with string 'id' and 'method'",
                            retryable=False,
                        )
                    )
                    continue

                req_id = str(frame["id"])
                method = str(frame["method"])
                params = frame.get("params")
                if not isinstance(params, dict):
                    self.send_frame(
                        make_error(req_id, E_INVALID_PARAMS, "'params' must be a JSON object")
                    )
                    continue

                if method == "handshake":
                    try:
                        self.send_frame(make_success(req_id, self._handle_handshake(params)))
                    except WorkerError as err:
                        self.send_frame(
                            make_error(
                                req_id,
                                err.code,
                                err.message,
                                retryable=err.retryable,
                                details=err.details,
                            )
                        )
                elif method == "health":
                    self.send_frame(make_success(req_id, self._handle_health()))
                elif method == "capabilities":
                    self.send_frame(make_success(req_id, self.get_capabilities().to_dict()))
                elif method == "cancel":
                    try:
                        self.send_frame(make_success(req_id, self._handle_cancel(params)))
                    except WorkerError as err:
                        self.send_frame(
                            make_error(
                                req_id,
                                err.code,
                                err.message,
                                retryable=err.retryable,
                                details=err.details,
                            )
                        )
                elif method == "shutdown":
                    timeout_s = params.get("timeout_s", 5.0)
                    if type(timeout_s) not in (int, float) or not 0 <= timeout_s < math.inf:
                        self.send_frame(
                            make_error(req_id, E_INVALID_PARAMS, "Invalid shutdown timeout")
                        )
                        continue
                    self._shutdown_requested.set()
                    self._cancel_all_jobs()
                    deadline = time.monotonic() + min(max(timeout_s, 0.1), 3.0)
                    with self._state_lock:
                        threads = list(self._active_threads)
                    for th in threads:
                        rem = max(0.0, deadline - time.monotonic())
                        if rem > 0.0:
                            th.join(timeout=rem)
                    self.send_frame(make_success(req_id, {"status": "shutting_down"}))
                    return 0
                elif method in ("synthesize", "transcribe"):
                    job_id = str(params.get("job_id") or req_id)
                    self._spawn_job(req_id, job_id, method, params)
                elif method == "design_voice":
                    job_id = str(params.get("request_id") or req_id)
                    self._spawn_job(req_id, job_id, "design_voice", params)
                elif method == "extract_prompt":
                    self._spawn_job(req_id, req_id, "extract_prompt", params)
                else:
                    self.send_frame(
                        make_error(
                            req_id,
                            E_INVALID_PARAMS,
                            f"Unknown RPC method: {method!r}",
                            retryable=False,
                        )
                    )
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 0
            return code
        except BrokenPipeError:
            return 0
        finally:
            self._cancel_all_jobs()
            with self._state_lock:
                threads = list(self._active_threads)
            for th in threads:
                th.join(timeout=0.5)
            if not any(th.is_alive() for th in threads):
                self.on_shutdown()
            self.log("Worker exiting")

        return 0
