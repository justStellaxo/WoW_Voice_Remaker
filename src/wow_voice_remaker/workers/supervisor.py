"""Managed subprocess WorkerSupervisor and isolated speech providers."""

from __future__ import annotations

import collections
import os
import queue
import secrets
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker import __version__
from wow_voice_remaker.domain import CapabilitySet, WorkerError, utc_now_iso
from wow_voice_remaker.providers.contracts import (
    ASRTranscript,
    DesignVoiceRequest,
    DesignVoiceResult,
    ExtractPromptRequest,
    ExtractPromptResult,
    SynthesisRequest,
    SynthesisResult,
)
from wow_voice_remaker.security.secrets import LogRedactor
from wow_voice_remaker.workers.protocol import (
    E_CUDA_OOM,
    E_MALFORMED_FRAME,
    E_MODEL_LOAD,
    E_TIMEOUT,
    E_WORKER_CRASHED,
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    decode_frame,
    encode_frame,
    error_from_response,
    is_progress_event,
    is_response,
    make_request,
)


@dataclass
class _PendingCall:
    request_id: str
    method: str
    event: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] | None = None
    error: WorkerError | None = None


class WorkerSupervisor:
    """Supervises a JSON-Lines stdio v1.0 worker subprocess with strict lifecycle control.

    Features:
    - Always spawns with `shell=False` and `stdin=PIPE, stdout=PIPE, stderr=PIPE`.
    - Captures `stderr` in a bounded, optionally redacted ring buffer.
    - Enforces per-request timeouts with `cancel` -> `SIGTERM` -> `SIGKILL` escalation.
    - Reaps child processes cleanly (zero zombies, zero unclosed pipe warnings).
    - Records VRAM OOM telemetry, applies batch-size backoff, and supports clean respawn/recycle.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        default_timeout_s: float = 30.0,
        cancel_grace_s: float = 0.25,
        sigterm_grace_s: float = 0.35,
        stderr_max_lines: int = 200,
        client_version: str = __version__,
        redactor: LogRedactor | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        oom_callback: Callable[[WorkerError], None] | None = None,
        initial_batch_size: int = 16,
        auto_recycle_on_oom: bool = False,
        expected_handshake: Mapping[str, str] | None = None,
    ) -> None:
        if not command:
            raise ValueError("WorkerSupervisor requires a non-empty command sequence")
        self._command: list[str] = [str(part) for part in command]
        self._expected_handshake = dict(expected_handshake or {})
        self._cwd = Path(cwd) if cwd is not None else None
        self._env = dict(env) if env is not None else None
        self._default_timeout_s = float(default_timeout_s)
        self._cancel_grace_s = float(cancel_grace_s)
        self._sigterm_grace_s = float(sigterm_grace_s)
        self._stderr_max_lines = max(10, int(stderr_max_lines))
        self._client_version = client_version
        self._redactor = redactor or LogRedactor()
        self._progress_callback = progress_callback
        self._oom_callback = oom_callback
        self._recommended_batch_size = max(1, int(initial_batch_size))
        self._auto_recycle_on_oom = bool(auto_recycle_on_oom)

        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._outgoing: queue.Queue[bytes | None] | None = None
        self._stdin_thread: threading.Thread | None = None
        self._stderr_lock = threading.Lock()

        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._pending: dict[str, _PendingCall] = {}
        self._req_seq: int = 0

        self._stderr_ring: collections.deque[str] = collections.deque(maxlen=self._stderr_max_lines)
        self._progress_events: collections.deque[dict[str, Any]] = collections.deque(maxlen=256)
        self._handshake_info: dict[str, Any] | None = None
        self._capabilities_cache: CapabilitySet | None = None

        self._last_pid: int | None = None
        self._last_returncode: int | None = None
        self._last_termination_steps: tuple[str, ...] = ()
        self._respawn_count: int = 0
        self._oom_events: list[dict[str, Any]] = []

    @property
    def command(self) -> tuple[str, ...]:
        return tuple(self._command)

    @property
    def pid(self) -> int | None:
        with self._lock:
            if self._proc is not None:
                return self._proc.pid
            return None

    @property
    def last_pid(self) -> int | None:
        return self._last_pid

    @property
    def last_returncode(self) -> int | None:
        return self._last_returncode

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def handshake_info(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._handshake_info) if self._handshake_info is not None else None

    @property
    def last_termination_steps(self) -> tuple[str, ...]:
        return self._last_termination_steps

    @property
    def respawn_count(self) -> int:
        return self._respawn_count

    @property
    def oom_events(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._oom_events)

    @property
    def recommended_batch_size(self) -> int:
        with self._lock:
            return self._recommended_batch_size

    @property
    def progress_events(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            return tuple(self._progress_events)

    def stderr_tail(self, n: int = 50) -> list[str]:
        with self._stderr_lock:
            lines = list(self._stderr_ring)
        return lines[-n:] if n > 0 else []

    def _build_env(self) -> dict[str, str]:
        child_env = {
            k: v for k, v in os.environ.items() if not k.upper().startswith("WOW_VR_SECRET_")
        }
        # Local workers consume installed weights. Downloads are a separate,
        # explicit step in the studio, including auxiliary model components.
        child_env["HF_HUB_OFFLINE"] = "1"
        child_env["TRANSFORMERS_OFFLINE"] = "1"
        if self._env:
            child_env.update(self._env)
        child_env.setdefault("PYTHONUNBUFFERED", "1")
        return child_env

    def start(self) -> None:
        """Spawn the worker subprocess and start background stdout/stderr readers."""
        with self._lifecycle_lock:
            if self.is_running:
                return
            self._cleanup_dead_process()
            self._start_process()

    def _start_process(self) -> None:
        with self._lock:
            with self._stderr_lock:
                self._stderr_ring.clear()
            self._progress_events.clear()
            self._handshake_info = None
            self._capabilities_cache = None

            proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self._cwd) if self._cwd is not None else None,
                env=self._build_env(),
                shell=False,
            )
            self._proc = proc
            self._last_pid = proc.pid
            self._last_returncode = None

            outgoing: queue.Queue[bytes | None] = queue.Queue(maxsize=16)
            self._outgoing = outgoing
            self._stdin_thread = threading.Thread(
                target=self._stdin_writer_loop,
                args=(proc, outgoing),
                name=f"worker-stdin-{proc.pid}",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._stderr_reader_loop,
                args=(proc,),
                name=f"worker-stderr-{proc.pid}",
                daemon=True,
            )
            stdout_thread = threading.Thread(
                target=self._stdout_reader_loop,
                args=(proc, stderr_thread),
                name=f"worker-stdout-{proc.pid}",
                daemon=True,
            )
            self._stderr_thread = stderr_thread
            self._stdout_thread = stdout_thread
            self._stdin_thread.start()
            stderr_thread.start()
            stdout_thread.start()

    def respawn(self, *, session_token: str | None = None) -> dict[str, Any]:
        """Cleanly terminate any current process, spawn a fresh worker, and complete handshake."""
        with self._lifecycle_lock:
            self.shutdown(timeout_s=2.0)
            info = self.start_and_handshake(session_token=session_token)
            self._respawn_count += 1
            return info

    def start_and_handshake(self, *, session_token: str | None = None) -> dict[str, Any]:
        """Own cleanup even if entering the supervisor or provider context fails."""
        with self._lifecycle_lock:
            self.start()
            info = self.handshake_info
            if info is not None and session_token is None:
                return info
            try:
                return self.handshake(session_token=session_token)
            except BaseException:
                self.shutdown(timeout_s=0.5)
                raise

    def recycle(self, *, session_token: str | None = None) -> dict[str, Any]:
        """Alias for `respawn()` used after OOM or capability resets."""
        return self.respawn(session_token=session_token)

    def _stderr_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            while True:
                raw = stream.readline(16 * 1024)
                if not raw:
                    break
                if not raw.endswith(b"\n") and len(raw) >= 16 * 1024:
                    # Do not keep fragments of an oversized line or split a secret.
                    while raw and not raw.endswith(b"\n"):
                        raw = stream.readline(16 * 1024)
                    raw = b"[oversized stderr line omitted]"
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                line = self._redactor.redact_text(line)
                with self._stderr_lock:
                    self._stderr_ring.append(line)
        except (OSError, ValueError):
            pass

    def _fail_all_pending(self, proc: subprocess.Popen[bytes], error: WorkerError) -> None:
        with self._lock:
            if self._proc is not proc:
                return
            pending_list = list(self._pending.values())
            self._pending.clear()
        for pending in pending_list:
            pending.error = error
            pending.event.set()

    def _terminate_and_reap(
        self,
        proc: subprocess.Popen[bytes],
        *,
        escalation: list[str],
    ) -> int | None:
        if proc.poll() is None:
            escalation.append("sigterm")
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=self._sigterm_grace_s)
            except subprocess.TimeoutExpired:
                escalation.append("sigkill")
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        else:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        self._last_returncode = proc.returncode
        return proc.returncode

    def _stdout_reader_loop(
        self,
        proc: subprocess.Popen[bytes],
        stderr_thread: threading.Thread,
    ) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            while True:
                raw = stream.readline(MAX_FRAME_BYTES + 1)
                if not raw:
                    # EOF: child exited or crashed
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._terminate_and_reap(proc, escalation=[])
                    self._last_returncode = proc.returncode
                    stderr_thread.join(timeout=0.35)
                    err = WorkerError(
                        E_WORKER_CRASHED,
                        f"Worker subprocess exited unexpectedly (returncode={proc.returncode})",
                        retryable=True,
                        details={
                            "pid": proc.pid,
                            "returncode": proc.returncode,
                            "stderr_tail": self.stderr_tail(20),
                        },
                    )
                    self._fail_all_pending(proc, err)
                    return

                if len(raw) <= MAX_FRAME_BYTES and not raw.strip():
                    continue

                try:
                    frame = decode_frame(raw, max_bytes=MAX_FRAME_BYTES, validate_version=True)
                except WorkerError as err:
                    # Corrupted stdout poisons the stream: terminate & reap worker immediately
                    escalation: list[str] = []
                    self._terminate_and_reap(proc, escalation=escalation)
                    stderr_thread.join(timeout=0.5)
                    self._last_termination_steps = tuple(escalation)
                    enriched = WorkerError(
                        err.code,
                        self._redactor.redact_text(err.message),
                        retryable=False,
                        details={
                            **self._redactor.redact_fields(err.details),
                            "pid": proc.pid,
                            "returncode": proc.returncode,
                            "stderr_tail": self.stderr_tail(20),
                        },
                    )
                    self._fail_all_pending(proc, enriched)
                    return

                if is_progress_event(frame):
                    data = self._redactor.redact_fields(frame.get("data"))
                    if isinstance(data, dict):
                        with self._lock:
                            self._progress_events.append(data)
                        if self._progress_callback is not None:
                            try:
                                self._progress_callback(data)
                            except Exception:
                                pass
                    continue

                if is_response(frame):
                    req_id = str(frame["id"])
                    with self._lock:
                        pending = self._pending.pop(req_id, None)
                    if pending is not None:
                        pending.response = frame
                        pending.event.set()
                    continue

                # Unexpected non-response frame on stdout
                escalation = []
                self._terminate_and_reap(proc, escalation=escalation)
                stderr_thread.join(timeout=0.5)
                self._last_termination_steps = tuple(escalation)
                self._fail_all_pending(
                    proc,
                    WorkerError(
                        E_MALFORMED_FRAME,
                        "Received unexpected non-response frame from worker stdout",
                        retryable=False,
                        details={
                            "frame_keys": sorted(frame.keys()),
                            "stderr_tail": self.stderr_tail(20),
                        },
                    ),
                )
                return
        except (OSError, ValueError):
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
            self._last_returncode = proc.returncode
            self._fail_all_pending(
                proc,
                WorkerError(
                    E_WORKER_CRASHED,
                    "Worker stdout stream failed unexpectedly",
                    retryable=True,
                    details={"returncode": proc.returncode, "stderr_tail": self.stderr_tail(20)},
                ),
            )

    def _cleanup_dead_process(self) -> None:
        # Never wait for a reader while holding _lock. It needs that lock to
        # deliver the final response or wake callers whose worker exited.
        with self._lifecycle_lock:
            proc = self._proc
            if proc is None or proc.poll() is None:
                return
            self._last_returncode = proc.returncode
            if self._outgoing is not None:
                try:
                    self._outgoing.put_nowait(None)
                except queue.Full:
                    pass  # The writer checks for process exit before every write.
            for thread in (self._stdin_thread, self._stdout_thread, self._stderr_thread):
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=1.0)

            self._fail_all_pending(
                proc, WorkerError(E_WORKER_CRASHED, "Worker process exited", retryable=True)
            )
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            with self._lock:
                self._proc = None
                self._stdin_thread = self._stdout_thread = self._stderr_thread = None
                self._outgoing = None
                self._handshake_info = None
                self._capabilities_cache = None

    def _next_req_id(self) -> str:
        with self._lock:
            self._req_seq += 1
            return f"req-{self._req_seq:06d}"

    def _stdin_writer_loop(
        self, proc: subprocess.Popen[bytes], outgoing: queue.Queue[bytes | None]
    ) -> None:
        # A child can stop reading before a request (or a cancellation) fits
        # into its OS pipe. Keep the deadline and escalation on the caller.
        assert proc.stdin is not None
        try:
            while proc.poll() is None:
                try:
                    encoded = outgoing.get(timeout=0.5)
                except queue.Empty:
                    continue
                if encoded is None or proc.poll() is not None:
                    return
                proc.stdin.write(encoded)
                proc.stdin.flush()
        except (OSError, ValueError):
            self._terminate_and_reap(proc, escalation=[])
            self._fail_all_pending(
                proc,
                WorkerError(
                    E_WORKER_CRASHED,
                    "Worker stdin pipe failed",
                    retryable=True,
                    details={"returncode": proc.returncode, "stderr_tail": self.stderr_tail(20)},
                ),
            )

    def _enqueue_locked(self, proc: subprocess.Popen[bytes], payload: dict[str, Any]) -> None:
        if self._proc is not proc or self._outgoing is None:
            raise WorkerError(E_WORKER_CRASHED, "Worker stdin pipe is closed", retryable=True)
        try:
            self._outgoing.put_nowait(encode_frame(payload))
        except queue.Full as exc:
            raise WorkerError(E_TIMEOUT, "Worker input queue is full", retryable=True) from exc

    def _call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                raise WorkerError(
                    E_WORKER_CRASHED,
                    f"Cannot invoke {method!r}: worker subprocess is not running",
                    retryable=True,
                    details={"stderr_tail": self.stderr_tail(20)},
                )
            req_id = self._next_req_id()
            pending = _PendingCall(request_id=req_id, method=method)
            effective_timeout = self._default_timeout_s if timeout_s is None else float(timeout_s)
            self._enqueue_locked(proc, make_request(req_id, method, params))
            self._pending[req_id] = pending

        signaled = pending.event.wait(effective_timeout)

        if not signaled:
            escalation = []
            # Step 1: best-effort in-band cancel RPC if a job_id is associated
            if job_id is not None and proc.poll() is None:
                escalation.append("cancel")
                cancel_id = self._next_req_id()
                try:
                    cancel_frame = make_request(cancel_id, "cancel", {"job_id": job_id})
                    with self._lock:
                        self._enqueue_locked(proc, cancel_frame)
                except WorkerError:
                    pass
                pending.event.wait(self._cancel_grace_s)

            # Remove our request from pending BEFORE killing the child so EOF won't race it
            with self._lock:
                self._pending.pop(req_id, None)

            # Step 2 & 3: SIGTERM -> SIGKILL -> reap
            self._terminate_and_reap(proc, escalation=escalation)
            self._last_termination_steps = tuple(escalation)
            self._cleanup_dead_process()

            raise WorkerError(
                E_TIMEOUT,
                f"Worker request {method!r} timed out after {effective_timeout:.2f}s",
                retryable=True,
                details={
                    "method": method,
                    "job_id": job_id,
                    "timeout_s": effective_timeout,
                    "escalation": escalation,
                    "stderr_tail": self.stderr_tail(20),
                },
            )

        if pending.error is not None:
            self._cleanup_dead_process()
            raise pending.error

        resp = pending.response
        if resp is None:
            raise WorkerError(E_MALFORMED_FRAME, f"Missing response payload for {method!r}")

        if not resp.get("ok"):
            err = error_from_response(self._redactor.redact_fields(resp))
            if err.code == E_CUDA_OOM:
                self._handle_oom_telemetry(err, job_id=job_id)
            raise err

        result = resp.get("result")
        if not isinstance(result, dict):
            raise WorkerError(
                E_MALFORMED_FRAME,
                f"Success response for {method!r} missing dict 'result'",
            )
        return result

    def _handle_oom_telemetry(self, err: WorkerError, *, job_id: str | None) -> None:
        with self._lock:
            self._recommended_batch_size = max(1, self._recommended_batch_size // 2)
            event = {
                "timestamp": utc_now_iso(),
                "job_id": job_id,
                "message": err.message,
                "details": dict(err.details),
                "recommended_batch_size": self._recommended_batch_size,
            }
            self._oom_events.append(event)
        if self._oom_callback is not None:
            try:
                self._oom_callback(err)
            except Exception:
                pass
        if self._auto_recycle_on_oom:
            self.recycle()

    # ------------------------------------------------------------------
    # Typed RPC methods
    # ------------------------------------------------------------------

    def handshake(
        self,
        *,
        session_token: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        token = session_token or secrets.token_hex(16)
        self._redactor.register_secret(token)
        result = self._call(
            "handshake",
            {
                "client_version": self._client_version,
                "expected_protocol": PROTOCOL_VERSION,
                "session_token": token,
            },
            timeout_s=timeout_s if timeout_s is not None else min(self._default_timeout_s, 10.0),
        )
        if (
            result.get("protocol_version") != PROTOCOL_VERSION
            or any(
                not isinstance(result.get(key), str) or not result[key].strip()
                for key in ("worker_id", "engine_id", "model_revision", "device", "dtype")
            )
            or type(result.get("pid")) is not int
            or result["pid"] <= 0
        ):
            raise WorkerError(E_MALFORMED_FRAME, "Invalid worker handshake")
        if any(result.get(key) != value for key, value in self._expected_handshake.items()):
            raise WorkerError(
                E_MODEL_LOAD, "The installed worker reported a different model, worker ID or device"
            )
        with self._lock:
            self._handshake_info = dict(result)
        return result

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        return self._call(
            "health",
            {},
            timeout_s=timeout_s if timeout_s is not None else min(self._default_timeout_s, 5.0),
        )

    def capabilities(self, *, timeout_s: float | None = None) -> CapabilitySet:
        result = self._call(
            "capabilities",
            {},
            timeout_s=timeout_s if timeout_s is not None else min(self._default_timeout_s, 5.0),
        )
        caps = CapabilitySet.from_dict(result)
        with self._lock:
            self._capabilities_cache = caps
        return caps

    def synthesize(
        self,
        request: SynthesisRequest,
        *,
        timeout_s: float | None = None,
    ) -> SynthesisResult:
        params: dict[str, Any] = {
            "job_id": request.job_id,
            "text": request.text,
            "locale": request.locale,
            "voice_profile_id": request.voice_profile_id,
            "reference_audio_path": (
                str(request.reference_audio_path)
                if request.reference_audio_path is not None
                else None
            ),
            "reference_transcript": request.reference_transcript,
            "reusable_prompt_path": (
                str(request.reusable_prompt_path)
                if request.reusable_prompt_path is not None
                else None
            ),
            "delivery": request.delivery.to_dict(),
            "seed": request.seed,
            "output_wav_path": str(request.output_wav_path),
            "archetype_hints": dict(request.archetype_hints),
            "extra_params": dict(request.extra_params),
            "fault_inject": request.fault_inject,
        }
        result = self._call("synthesize", params, timeout_s=timeout_s, job_id=request.job_id)
        return SynthesisResult(
            output_wav_path=Path(result["output_wav_path"]),
            sha256=str(result["sha256"]),
            sample_rate_hz=int(result["sample_rate_hz"]),
            channels=int(result["channels"]),
            duration_ms=int(result["duration_ms"]),
            rtf=float(result.get("rtf", 0.0)),
            peak_vram_mb=int(result.get("peak_vram_mb", 0)),
            warnings=tuple(str(w) for w in result.get("warnings", ())),
        )

    def design_voice(
        self,
        request: DesignVoiceRequest,
        *,
        timeout_s: float | None = None,
    ) -> DesignVoiceResult:
        params: dict[str, Any] = {
            "request_id": request.request_id,
            "description": request.description,
            "audition_text": request.audition_text,
            "locale": request.locale,
            "seed": request.seed,
            "output_wav_path": str(request.output_wav_path),
            "archetype_hints": dict(request.archetype_hints),
        }
        result = self._call("design_voice", params, timeout_s=timeout_s, job_id=request.request_id)
        raw_prompt = result.get("reusable_prompt_path")
        return DesignVoiceResult(
            output_wav_path=Path(result["output_wav_path"]),
            sha256=str(result["sha256"]),
            sample_rate_hz=int(result["sample_rate_hz"]),
            duration_ms=int(result["duration_ms"]),
            reusable_prompt_path=Path(raw_prompt) if raw_prompt else None,
        )

    def extract_prompt(
        self,
        request: ExtractPromptRequest,
        *,
        timeout_s: float | None = None,
    ) -> ExtractPromptResult:
        params: dict[str, Any] = {
            "reference_audio_path": str(request.reference_audio_path),
            "reference_transcript": request.reference_transcript,
            "output_prompt_path": str(request.output_prompt_path),
        }
        result = self._call("extract_prompt", params, timeout_s=timeout_s)
        return ExtractPromptResult(
            reusable_prompt_path=Path(result["reusable_prompt_path"]),
            sha256=str(result["sha256"]),
            format_version=str(result.get("format_version", "1")),
        )

    def cancel(self, job_id: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
        return self._call("cancel", {"job_id": job_id}, timeout_s=timeout_s)

    def shutdown(self, *, timeout_s: float = 5.0) -> int | None:
        """Gracefully shut down the worker subprocess, escalating if needed, and reap cleanly."""
        with self._lifecycle_lock:
            return self._shutdown(timeout_s)

    def _shutdown(self, timeout_s: float) -> int | None:
        proc = self._proc
        if proc is None:
            return self._last_returncode

        if proc.poll() is None:
            try:
                self._call("shutdown", {"timeout_s": timeout_s}, timeout_s=min(timeout_s, 3.0))
            except WorkerError:
                pass

            try:
                proc.wait(timeout=min(timeout_s, 3.0))
            except subprocess.TimeoutExpired:
                escalation: list[str] = []
                self._terminate_and_reap(proc, escalation=escalation)
                self._last_termination_steps = tuple(escalation)
        else:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

        self._last_returncode = proc.returncode
        self._cleanup_dead_process()
        return self._last_returncode

    def __enter__(self) -> WorkerSupervisor:
        self.start_and_handshake()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()


class SubprocessASRProvider:
    """Transcribe through an open supervisor without sending the expected answer."""

    def __init__(self, supervisor: WorkerSupervisor) -> None:
        info = supervisor.handshake_info
        if info is None:
            raise WorkerError(E_WORKER_CRASHED, "ASR worker has not completed its handshake")
        self._supervisor = supervisor
        self.provider_id: str = info["engine_id"]
        self.model_revision: str = info["model_revision"]

    def transcribe(
        self, audio_path: Path, locale: str, *, reference_text_hint: str | None = None
    ) -> ASRTranscript:
        if reference_text_hint is not None:
            raise ValueError("Independent ASR does not accept a script hint")
        job_id = f"asr-{secrets.token_hex(8)}"
        result = self._supervisor._call(
            "transcribe",
            {"job_id": job_id, "audio_path": str(audio_path.resolve()), "locale": locale},
            job_id=job_id,
        )
        confidence = result.get("confidence")
        segments = result.get("segments")
        if (
            result.get("model_id") != self.model_revision
            or result.get("locale") != locale
            or not isinstance(result.get("text"), str)
            or type(confidence) not in (int, float)
            or not 0 <= confidence <= 1
            or not isinstance(segments, list)
            or any(not isinstance(segment, dict) for segment in segments)
        ):
            raise WorkerError(E_MALFORMED_FRAME, "ASR result does not match the requested model")
        return ASRTranscript(
            text=result["text"], locale=locale, model_id=self.model_revision,
            confidence=float(confidence), segments=tuple(segments),
        )


class SubprocessTTSProvider:
    """TTSProvider implementation backed by a supervised stdio JSON-Lines v1.0 worker."""

    def __init__(
        self,
        supervisor: WorkerSupervisor,
        *,
        auto_start: bool = True,
        provider_id: str | None = None,
        model_revision: str | None = None,
    ) -> None:
        self._supervisor = supervisor
        self._provider_id_override = provider_id
        self._model_revision_override = model_revision
        self._auto_start = auto_start
        self._cached_capabilities: CapabilitySet | None = None

    @classmethod
    def for_synthetic_worker(
        cls,
        *,
        sample_rate_hz: int = 44100,
        engine_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        reusable_prompt: bool = False,
        default_timeout_s: float = 30.0,
        auto_recycle_on_oom: bool = False,
    ) -> SubprocessTTSProvider:
        cmd = [
            sys.executable,
            "-m",
            "wow_voice_remaker.workers.synthetic_tts_worker",
            "--sample-rate",
            str(sample_rate_hz),
            "--engine-id",
            engine_id,
            "--model-revision",
            model_revision,
        ]
        if reusable_prompt:
            cmd.append("--reusable-prompt")
        supervisor = WorkerSupervisor(
            cmd,
            default_timeout_s=default_timeout_s,
            auto_recycle_on_oom=auto_recycle_on_oom,
        )
        # The command fixes both values. Filtering jobs must not start idle workers.
        return cls(
            supervisor, auto_start=True, provider_id=engine_id, model_revision=model_revision
        )

    @property
    def supervisor(self) -> WorkerSupervisor:
        return self._supervisor

    def _ensure_ready(self) -> None:
        running = self._supervisor.is_running
        if not running and not self._auto_start:
            raise WorkerError(
                E_WORKER_CRASHED,
                "WorkerSupervisor is not running and auto_start is False",
                retryable=True,
            )
        if not running or self._supervisor.handshake_info is None:
            self._supervisor.start_and_handshake()
            self._cached_capabilities = None

    @property
    def provider_id(self) -> str:
        if self._provider_id_override is not None:
            return self._provider_id_override
        self._ensure_ready()
        info = self._supervisor.handshake_info or {}
        return str(info.get("engine_id", "subprocess-tts"))

    @property
    def model_revision(self) -> str:
        if self._model_revision_override is not None:
            return self._model_revision_override
        self._ensure_ready()
        info = self._supervisor.handshake_info or {}
        return str(info.get("model_revision", "unknown"))

    def capabilities(self) -> CapabilitySet:
        self._ensure_ready()
        if self._cached_capabilities is None:
            self._cached_capabilities = self._supervisor.capabilities()
        return self._cached_capabilities

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        self._ensure_ready()
        return self._supervisor.synthesize(request)

    def design_voice(self, request: DesignVoiceRequest) -> DesignVoiceResult:
        self._ensure_ready()
        return self._supervisor.design_voice(request)

    def extract_prompt(self, request: ExtractPromptRequest) -> ExtractPromptResult:
        self._ensure_ready()
        return self._supervisor.extract_prompt(request)

    def close(self) -> int | None:
        self._cached_capabilities = None
        return self._supervisor.shutdown()

    def __enter__(self) -> SubprocessTTSProvider:
        self._ensure_ready()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
