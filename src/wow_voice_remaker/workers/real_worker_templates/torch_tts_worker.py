"""Shared request handling for single-model PyTorch TTS workers.

Strictly Python-stdlib at import time. Engine modules supply a backend that turns one
`SpeechRequest` into a WAV file. Validation, cancellation, typed errors, output checks
and unloading are the same for each of them.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from wow_voice_remaker.audio.worker_wav import inspect_wav_file
from wow_voice_remaker.domain import CapabilitySet, DeliveryPlan, WorkerError
from wow_voice_remaker.workers.generation import request_delivery, request_seed
from wow_voice_remaker.workers.gpu_probe import GpuProbe, NvidiaSmiGpuProbe
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_SYNTHESIS_FAILED,
    E_UNSUPPORTED_CAPABILITY,
)
from wow_voice_remaker.workers.real_worker_templates.base_worker import BaseStdioWorker


def is_cuda_oom(exc: BaseException) -> bool:
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    oom_type = getattr(cuda, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(exc, oom_type):
        return True
    message = str(exc).lower()
    return "outofmemory" in type(exc).__name__.lower() or any(
        marker in message
        for marker in (
            "out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
        )
    )


def release_cuda_memory() -> None:
    gc.collect()
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
            cuda.ipc_collect()
    except Exception:
        # Cleanup must not hide the inference error or stop a shutdown.
        pass


def peak_vram_mb() -> int:
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    try:
        if cuda is not None and cuda.is_available():
            return int(cuda.max_memory_allocated() // (1024 * 1024))
    except Exception:
        pass
    return 0


def check_cancelled(cancel_event: threading.Event) -> None:
    if cancel_event.is_set():
        raise WorkerError(E_CANCELLED, "Inference cancelled")


@contextmanager
def cancellable_forward(module: Any, cancel_event: threading.Event) -> Iterator[None]:
    """Stop `generate` at its next step. `module` is the one it calls on each step."""

    def _before_forward(_module: Any, _args: Any) -> None:
        check_cancelled(cancel_event)

    handle = module.register_forward_pre_hook(_before_forward)
    try:
        yield
    finally:
        handle.remove()


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    text: str
    locale: str
    seed: int
    output_wav_path: Path
    # A voice description for design_voice, otherwise the delivery instruction.
    instruction: str = ""
    reference_audio_path: Path | None = None
    reference_transcript: str = ""
    delivery: DeliveryPlan = field(default_factory=DeliveryPlan)
    is_design: bool = False


class SpeechBackend(Protocol):
    """Injectable inference contract. Returns warnings about ignored or reduced controls."""

    def generate(
        self, request: SpeechRequest, cancel_event: threading.Event
    ) -> list[str]: ...

    def unload(self) -> None: ...


class TorchTTSWorker(BaseStdioWorker):
    """Common RPC handling. Subclasses declare capabilities and engine-specific limits."""

    label = "TTS"

    def __init__(
        self,
        *,
        backend: SpeechBackend,
        device: str,
        gpu_probe: GpuProbe | None = None,
        **base_options: Any,
    ) -> None:
        super().__init__(device=device, **base_options)
        self._backend = backend
        self._gpu_probe = gpu_probe if gpu_probe is not None else NvidiaSmiGpuProbe(device=device)
        self._unloaded = False

    @abstractmethod
    def get_capabilities(self) -> CapabilitySet: ...

    def check_request(self, request: SpeechRequest) -> None:  # noqa: B027
        """Reject what the engine cannot do before its model is loaded."""

    def get_vram_usage_mb(self) -> tuple[int, int]:
        sample = self._gpu_probe.sample()
        return (sample.vram_used_mb, sample.vram_free_mb) if sample.available else (0, 0)

    @staticmethod
    def _require_str(params: dict[str, Any], key: str) -> str:
        value = params.get(key)
        if not isinstance(value, str) or not value.strip():
            raise WorkerError(
                E_INVALID_PARAMS, f"Missing or empty required string parameter {key!r}"
            )
        return value

    @staticmethod
    def _optional_str(params: dict[str, Any], key: str) -> str:
        value = params.get(key)
        if value is not None and not isinstance(value, str):
            raise WorkerError(E_INVALID_PARAMS, f"Parameter {key!r} must be text")
        return (value or "").strip()

    def _translate_exception(self, exc: Exception, job_id: str) -> WorkerError:
        if isinstance(exc, WorkerError):
            return exc
        details: dict[str, Any] = {"job_id": job_id}
        if is_cuda_oom(exc):
            release_cuda_memory()
            details["vram_used_mb"], details["vram_free_mb"] = self.get_vram_usage_mb()
            return WorkerError(
                E_CUDA_OOM, f"CUDA out of memory in {self.label} ({job_id}): {exc}",
                retryable=True, details=details,
            )
        if isinstance(exc, ImportError):
            return WorkerError(
                E_MODEL_LOAD, f"{self.label} dependency missing ({job_id}): {exc}", details=details
            )
        return WorkerError(
            E_SYNTHESIS_FAILED, f"{self.label} inference error ({job_id}): {exc}", details=details
        )

    def _run_request(
        self, request: SpeechRequest, job_id: str, stage: str, cancel_event: threading.Event
    ) -> dict[str, Any]:
        self.check_request(request)
        check_cancelled(cancel_event)
        self._unloaded = False
        started = time.monotonic()
        vram_before, _ = self.get_vram_usage_mb()
        self.emit_progress(job_id, 15, stage)
        try:
            warnings = self._backend.generate(request, cancel_event)
        except Exception as exc:
            raise self._translate_exception(exc, job_id) from exc
        check_cancelled(cancel_event)

        path = request.output_wav_path
        if not path.is_file():
            raise WorkerError(E_SYNTHESIS_FAILED, f"{self.label} did not create {path}")
        digest, rate, channels, duration_ms = inspect_wav_file(path)
        if rate != self.get_capabilities().native_sample_rate_hz or channels != 1:
            raise WorkerError(
                E_SYNTHESIS_FAILED, f"{self.label} wrote {channels} channels at {rate} Hz"
            )
        elapsed = time.monotonic() - started
        vram_after, _ = self.get_vram_usage_mb()
        self.emit_progress(job_id, 100, "complete")
        return {
            "output_wav_path": str(path),
            "sha256": digest,
            "sample_rate_hz": rate,
            "channels": channels,
            "duration_ms": duration_ms,
            "rtf": round(elapsed / max(duration_ms / 1000.0, 0.001), 4),
            "peak_vram_mb": max(vram_before, vram_after, peak_vram_mb()),
            "warnings": list(warnings),
        }

    def handle_design_voice(
        self, params: dict[str, Any], cancel_event: threading.Event
    ) -> dict[str, Any]:
        if not self.get_capabilities().voice_design:
            raise WorkerError(
                E_UNSUPPORTED_CAPABILITY, f"{self.label} does not design voices from text"
            )
        request_id = self._require_str(params, "request_id")
        request = SpeechRequest(
            text=self._require_str(params, "audition_text"),
            locale=self._require_str(params, "locale"),
            seed=request_seed(params),
            output_wav_path=Path(self._require_str(params, "output_wav_path")),
            instruction=self._require_str(params, "description").strip(),
            is_design=True,
        )
        result = self._run_request(request, request_id, "designing_voice", cancel_event)
        # The design result has no warnings field. Keep them in the worker log.
        for warning in result["warnings"]:
            self.log(f"design_voice {request_id}: {warning}")
        return {
            **{key: result[key] for key in (
                "output_wav_path", "sha256", "sample_rate_hz", "duration_ms",
            )},
            "reusable_prompt_path": None,
        }

    def handle_synthesize(
        self, params: dict[str, Any], cancel_event: threading.Event
    ) -> dict[str, Any]:
        job_id = self._require_str(params, "job_id")
        self._require_str(params, "voice_profile_id")
        delivery = request_delivery(params)
        style = delivery.style.strip()
        reference = self._optional_str(params, "reference_audio_path")
        request = SpeechRequest(
            text=self._require_str(params, "text"),
            locale=self._require_str(params, "locale"),
            seed=request_seed(params),
            output_wav_path=Path(self._require_str(params, "output_wav_path")),
            instruction=delivery.instruction.strip()
            or ("" if style.lower() in ("", "neutral") else style),
            reference_audio_path=Path(reference) if reference else None,
            reference_transcript=self._optional_str(params, "reference_transcript"),
            delivery=delivery,
        )
        if self._optional_str(params, "reusable_prompt_path"):
            raise WorkerError(
                E_UNSUPPORTED_CAPABILITY, f"{self.label} has no reusable voice prompts"
            )
        path = request.reference_audio_path
        if path is not None:
            if not self.get_capabilities().voice_cloning:
                raise WorkerError(
                    E_UNSUPPORTED_CAPABILITY, f"{self.label} does not clone reference audio"
                )
            if not path.is_file():
                raise WorkerError(
                    E_INVALID_PARAMS, f"Reference audio file does not exist: {path}"
                )
        stage = "synthesizing:cloning" if path is not None else "synthesizing"
        return self._run_request(request, job_id, stage, cancel_event)

    def on_shutdown(self) -> None:
        if self._unloaded:
            return
        self._unloaded = True
        try:
            self._backend.unload()
        except Exception as exc:
            self.log(f"Error while unloading {self.label}: {exc}")
        release_cuda_memory()


def base_language(locale: str, languages: dict[str, str], label: str) -> str:
    """Map a client locale such as deDE to the upstream language name."""
    language = languages.get(locale.strip()[:2].lower())
    if language is None:
        raise WorkerError(E_INVALID_PARAMS, f"{label} has no language mapping for {locale!r}")
    return language
