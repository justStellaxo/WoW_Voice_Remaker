"""Concrete local GPU stdio worker adapter for Qwen3-TTS 1.7B (Base + VoiceDesign).

Strictly Python-stdlib at import time: `torch`, `qwen_tts`, and `soundfile` are imported
lazily inside `Qwen3TTSBackend` only when invoked inside an isolated GPU worker venv.
"""

from __future__ import annotations

import argparse
import array
import gc
import math
import os
import random
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, BinaryIO, Protocol, TextIO, runtime_checkable

from wow_voice_remaker.domain import CapabilitySet, DeliveryPlan, WorkerError, sha256_file
from wow_voice_remaker.workers.gpu_probe import GpuProbe, NvidiaSmiGpuProbe
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_SYNTHESIS_FAILED,
)
from wow_voice_remaker.workers.real_worker_templates.base_worker import BaseStdioWorker

QWEN3_ENGINE_ID: str = "qwen3-tts-1.7b"
QWEN3_BASE_CHECKPOINT: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN3_VOICEDESIGN_CHECKPOINT: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
QWEN3_SAMPLE_RATE_HZ: int = 24000
QWEN3_SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "enUS",
    "zhCN",
    "deDE",
    "frFR",
    "esES",
    "itIT",
    "ptBR",
    "ruRU",
    "koKR",
    "jaJP",
)

_LOCALE_TO_QWEN_LANGUAGE: dict[str, str] = {
    "enus": "English",
    "engb": "English",
    "en": "English",
    "zhcn": "Chinese",
    "zhtw": "Chinese",
    "zh": "Chinese",
    "dede": "German",
    "de": "German",
    "frfr": "French",
    "fr": "French",
    "eses": "Spanish",
    "esmx": "Spanish",
    "es": "Spanish",
    "itit": "Italian",
    "it": "Italian",
    "ptbr": "Portuguese",
    "pt": "Portuguese",
    "ruru": "Russian",
    "ru": "Russian",
    "kokr": "Korean",
    "ko": "Korean",
    "jajp": "Japanese",
    "ja": "Japanese",
}


def map_locale_to_qwen_language(locale: str) -> str:
    """Map a WoW/BCP-47 locale tag to a Qwen3-TTS language identifier."""
    cleaned = locale.strip().replace("-", "").replace("_", "").lower()
    if cleaned in _LOCALE_TO_QWEN_LANGUAGE:
        return _LOCALE_TO_QWEN_LANGUAGE[cleaned]
    prefix = cleaned[:2]
    return _LOCALE_TO_QWEN_LANGUAGE.get(prefix, "Auto")


def _is_cuda_oom(exc: BaseException) -> bool:
    """Detect PyTorch/CUDA/ROCm out-of-memory exceptions without importing torch eagerly."""
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name:
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        oom_cls = getattr(cuda_mod, "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    oom_markers = (
        "cuda out of memory",
        "cuda error: out of memory",
        "hip out of memory",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "out of memory",
    )
    return any(marker in msg for marker in oom_markers)


def _best_effort_cuda_empty_cache() -> None:
    """Release cached CUDA blocks if PyTorch is loaded in the current process."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return
    is_available = getattr(cuda_mod, "is_available", None)
    try:
        if callable(is_available) and is_available():
            empty_cache = getattr(cuda_mod, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
            ipc_collect = getattr(cuda_mod, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()
    except Exception:
        pass


def _peak_torch_vram_mb() -> int:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return 0
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return 0
    try:
        if cuda_mod.is_available():
            return int(cuda_mod.max_memory_allocated() // (1024 * 1024))
    except Exception:
        return 0
    return 0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        try:
            np_mod.random.seed(seed % (2**32))
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.manual_seed(seed)
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and cuda_mod.is_available():
                cuda_mod.manual_seed_all(seed)
        except Exception:
            pass


def _to_pcm16_samples(raw_samples: Any) -> array.array:
    """Convert a float/int tensor, ndarray, or Python sequence to mono 16-bit PCM array."""
    obj = raw_samples
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach()
    if hasattr(obj, "cpu") and callable(obj.cpu):
        obj = obj.cpu()
    if hasattr(obj, "float") and callable(obj.float) and not isinstance(obj, float):
        obj = obj.float()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        obj = obj.tolist()

    # Flatten nested single-channel lists like [[...]]
    while isinstance(obj, list) and obj and isinstance(obj[0], list):
        obj = obj[0]

    if isinstance(obj, array.array) and obj.typecode == "h":
        return obj

    pcm = array.array("h")
    for val in obj:
        fval = float(val)
        if not math.isfinite(fval):
            fval = 0.0
        if -1.0 <= fval <= 1.0:
            scaled = int(round(fval * 32767.0))
        else:
            scaled = int(round(fval))
        if scaled > 32767:
            scaled = 32767
        elif scaled < -32768:
            scaled = -32768
        pcm.append(scaled)
    return pcm


def _write_wav_atomic(path: Path, samples: Any, sample_rate_hz: int) -> tuple[str, int, int, int]:
    """Write mono 16-bit PCM WAV atomically and return (sha256, sr, channels, duration_ms)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = _to_pcm16_samples(samples)
    if sys.byteorder == "big":
        pcm = array.array("h", pcm)
        pcm.byteswap()
    tmp_path = path.parent / f".tmp-{uuid.uuid4().hex}-{path.name}"
    try:
        with wave.open(str(tmp_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate_hz))
            wav.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    duration_ms = int(round((len(pcm) / float(sample_rate_hz)) * 1000.0))
    return sha256_file(path), int(sample_rate_hz), 1, duration_ms


def _inspect_wav_file(path: Path) -> tuple[str, int, int, int]:
    """Inspect an existing WAV file and return (sha256, sample_rate_hz, channels, duration_ms)."""
    with wave.open(str(path), "rb") as wav:
        sr = int(wav.getframerate())
        channels = int(wav.getnchannels())
        nframes = int(wav.getnframes())
    duration_ms = int(round((nframes / float(sr)) * 1000.0)) if sr > 0 else 0
    return sha256_file(path), sr, channels, duration_ms


@runtime_checkable
class Qwen3TTSBackendProtocol(Protocol):
    """Injectable inference backend contract for `Qwen3TTSWorker`."""

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]: ...

    def extract_prompt(
        self,
        *,
        reference_audio_path: Path,
        reference_transcript: str,
        output_prompt_path: Path,
    ) -> dict[str, Any]: ...

    def synthesize(
        self,
        *,
        text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
        reusable_prompt_path: Path | None = None,
        reference_audio_path: Path | None = None,
        reference_transcript: str | None = None,
        delivery: DeliveryPlan | None = None,
    ) -> dict[str, Any]: ...

    def unload(self) -> None: ...


class Qwen3TTSBackend:
    """Lazy-loading GPU backend wrapping official `qwen_tts.Qwen3TTSModel` checkpoints."""

    def __init__(
        self,
        *,
        base_checkpoint: str = QWEN3_BASE_CHECKPOINT,
        voicedesign_checkpoint: str = QWEN3_VOICEDESIGN_CHECKPOINT,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        keep_single_model_loaded: bool = True,
    ) -> None:
        self.base_checkpoint = base_checkpoint
        self.voicedesign_checkpoint = voicedesign_checkpoint
        self.device = device
        self.dtype = dtype
        self.keep_single_model_loaded = keep_single_model_loaded

        self._base_model: Any = None
        self._design_model: Any = None
        self._prompt_cache: dict[str, Any] = {}

    def _resolve_torch_dtype(self, torch_mod: Any) -> Any:
        mapping = {
            "bf16": torch_mod.bfloat16,
            "bfloat16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "float16": torch_mod.float16,
            "fp32": torch_mod.float32,
            "float32": torch_mod.float32,
        }
        return mapping.get(self.dtype.strip().lower(), torch_mod.bfloat16)

    def _load_model(self, checkpoint: str) -> Any:
        try:
            import torch  # type: ignore[import-not-found]
            from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise WorkerError(
                E_MODEL_LOAD,
                f"Qwen3-TTS backend dependencies missing ({exc}); install torch and qwen-tts.",
                retryable=False,
            ) from exc

        torch_dtype = self._resolve_torch_dtype(torch)
        return Qwen3TTSModel.from_pretrained(
            checkpoint,
            device_map=self.device,
            dtype=torch_dtype,
        )

    def _ensure_base_model(self) -> Any:
        if self._base_model is None:
            if self.keep_single_model_loaded and self._design_model is not None:
                del self._design_model
                self._design_model = None
                _best_effort_cuda_empty_cache()
            self._base_model = self._load_model(self.base_checkpoint)
        return self._base_model

    def _ensure_design_model(self) -> Any:
        if self._design_model is None:
            if self.keep_single_model_loaded and self._base_model is not None:
                del self._base_model
                self._base_model = None
                _best_effort_cuda_empty_cache()
            self._design_model = self._load_model(self.voicedesign_checkpoint)
        return self._design_model

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]:
        model = self._ensure_design_model()
        _set_seed(seed)
        language = map_locale_to_qwen_language(locale)
        wavs, sr = model.generate_voice_design(
            text=audition_text,
            language=language,
            instruct=description,
        )
        waveform = wavs[0] if isinstance(wavs, list | tuple) else wavs
        digest, out_sr, _ch, duration_ms = _write_wav_atomic(
            output_wav_path, waveform, int(sr or QWEN3_SAMPLE_RATE_HZ)
        )
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": digest,
            "sample_rate_hz": out_sr,
            "duration_ms": duration_ms,
            "reusable_prompt_path": None,
            "peak_vram_mb": _peak_torch_vram_mb(),
        }

    def extract_prompt(
        self,
        *,
        reference_audio_path: Path,
        reference_transcript: str,
        output_prompt_path: Path,
    ) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]

        model = self._ensure_base_model()
        x_vector_only = not bool(reference_transcript.strip())
        prompt_items = model.create_voice_clone_prompt(
            ref_audio=str(reference_audio_path),
            ref_text=reference_transcript if not x_vector_only else None,
            x_vector_only_mode=x_vector_only,
        )
        output_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_prompt_path.parent / f".tmp-{uuid.uuid4().hex}-{output_prompt_path.name}"
        try:
            torch.save(
                {
                    "format_version": "1",
                    "checkpoint": self.base_checkpoint,
                    "reference_transcript": reference_transcript,
                    "prompt_items": prompt_items,
                },
                str(tmp_path),
            )
            os.replace(tmp_path, output_prompt_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        digest = sha256_file(output_prompt_path)
        self._prompt_cache[str(output_prompt_path.resolve())] = prompt_items
        return {
            "reusable_prompt_path": str(output_prompt_path),
            "sha256": digest,
            "format_version": "1",
        }

    def _load_saved_prompt(self, prompt_path: Path) -> Any:
        key = str(prompt_path.resolve())
        if key in self._prompt_cache:
            return self._prompt_cache[key]
        import torch  # type: ignore[import-not-found]

        payload = torch.load(str(prompt_path), map_location="cpu", weights_only=False)
        prompt_items = (
            payload["prompt_items"]
            if isinstance(payload, dict) and "prompt_items" in payload
            else payload
        )
        self._prompt_cache[key] = prompt_items
        return prompt_items

    def synthesize(
        self,
        *,
        text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
        reusable_prompt_path: Path | None = None,
        reference_audio_path: Path | None = None,
        reference_transcript: str | None = None,
        delivery: DeliveryPlan | None = None,
    ) -> dict[str, Any]:
        _set_seed(seed)
        language = map_locale_to_qwen_language(locale)

        if reusable_prompt_path is not None:
            model = self._ensure_base_model()
            prompt_items = self._load_saved_prompt(reusable_prompt_path)
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=language,
                voice_clone_prompt=prompt_items,
            )
        elif reference_audio_path is not None:
            model = self._ensure_base_model()
            ref_text = (reference_transcript or "").strip()
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=language,
                ref_audio=str(reference_audio_path),
                ref_text=ref_text or None,
                x_vector_only_mode=not bool(ref_text),
            )
        else:
            instruction = delivery.instruction.strip() if delivery is not None else ""
            if not instruction:
                raise WorkerError(
                    E_INVALID_PARAMS,
                    "Qwen3-TTS synthesize requires reusable_prompt_path, reference_audio_path, "
                    "or delivery.instruction",
                    retryable=False,
                )
            model = self._ensure_design_model()
            wavs, sr = model.generate_voice_design(
                text=text,
                language=language,
                instruct=instruction,
            )

        waveform = wavs[0] if isinstance(wavs, list | tuple) else wavs
        digest, out_sr, channels, duration_ms = _write_wav_atomic(
            output_wav_path, waveform, int(sr or QWEN3_SAMPLE_RATE_HZ)
        )
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": digest,
            "sample_rate_hz": out_sr,
            "channels": channels,
            "duration_ms": duration_ms,
            "peak_vram_mb": _peak_torch_vram_mb(),
            "warnings": [],
        }

    def unload(self) -> None:
        self._prompt_cache.clear()
        if self._base_model is not None:
            del self._base_model
            self._base_model = None
        if self._design_model is not None:
            del self._design_model
            self._design_model = None
        _best_effort_cuda_empty_cache()


class Qwen3TTSWorker(BaseStdioWorker):
    """Stdio JSON-Lines v1.0 worker adapter for Qwen3-TTS 1.7B (Base + VoiceDesign)."""

    def __init__(
        self,
        *,
        worker_id: str | None = None,
        engine_id: str = QWEN3_ENGINE_ID,
        model_revision: str = QWEN3_BASE_CHECKPOINT,
        base_checkpoint: str = QWEN3_BASE_CHECKPOINT,
        voicedesign_checkpoint: str = QWEN3_VOICEDESIGN_CHECKPOINT,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        backend: Qwen3TTSBackendProtocol | None = None,
        gpu_probe: GpuProbe | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        resolved_worker_id = worker_id or f"{engine_id}-{os.getpid()}"
        super().__init__(
            worker_id=resolved_worker_id,
            engine_id=engine_id,
            model_revision=model_revision,
            device=device,
            dtype=dtype,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        self.base_checkpoint = base_checkpoint
        self.voicedesign_checkpoint = voicedesign_checkpoint
        self._backend: Qwen3TTSBackendProtocol = (
            backend
            if backend is not None
            else Qwen3TTSBackend(
                base_checkpoint=base_checkpoint,
                voicedesign_checkpoint=voicedesign_checkpoint,
                device=device,
                dtype=dtype,
            )
        )
        self._gpu_probe: GpuProbe = gpu_probe if gpu_probe is not None else NvidiaSmiGpuProbe()
        self._unloaded: bool = False

    def get_capabilities(self) -> CapabilitySet:
        return CapabilitySet(
            voice_cloning=True,
            voice_design=True,
            reusable_prompt_extraction=True,
            instruction_style_control=True,
            multilingual_synthesis=True,
            batch_generation=True,
            streaming=False,
            pronunciation_controls=False,
            deterministic_seed=True,
            inline_paralinguistic_tags=False,
            pause_markup=False,
            multi_speaker=False,
            supported_languages=QWEN3_SUPPORTED_LANGUAGES,
            native_sample_rate_hz=QWEN3_SAMPLE_RATE_HZ,
            disclosures=(),
        )

    def get_vram_usage_mb(self) -> tuple[int, int]:
        sample = self._gpu_probe.sample()
        if not sample.available:
            return (0, 0)
        return (sample.vram_used_mb, sample.vram_free_mb)

    @staticmethod
    def _require_str(params: dict[str, Any], key: str) -> str:
        val = params.get(key)
        if not isinstance(val, str) or not val.strip():
            raise WorkerError(
                E_INVALID_PARAMS,
                f"Missing or empty required string parameter {key!r}",
                retryable=False,
            )
        return val

    def _translate_exception(self, exc: Exception, *, job_id: str) -> WorkerError:
        if isinstance(exc, WorkerError):
            return exc
        if _is_cuda_oom(exc):
            _best_effort_cuda_empty_cache()
            vram_used, vram_free = self.get_vram_usage_mb()
            return WorkerError(
                E_CUDA_OOM,
                f"CUDA out of memory in Qwen3-TTS ({job_id}): {exc}",
                retryable=True,
                details={
                    "job_id": job_id,
                    "vram_used_mb": vram_used,
                    "vram_free_mb": vram_free,
                },
            )
        if isinstance(exc, ImportError):
            return WorkerError(
                E_MODEL_LOAD,
                f"Qwen3-TTS dependency missing ({job_id}): {exc}",
                retryable=False,
                details={"job_id": job_id},
            )
        return WorkerError(
            E_SYNTHESIS_FAILED,
            f"Qwen3-TTS inference error ({job_id}): {exc}",
            retryable=False,
            details={"job_id": job_id},
        )

    def handle_design_voice(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        request_id = self._require_str(params, "request_id")
        description = self._require_str(params, "description")
        audition_text = self._require_str(params, "audition_text")
        locale = self._require_str(params, "locale")
        output_wav_path = Path(self._require_str(params, "output_wav_path"))
        seed = int(params.get("seed", 0))

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"design_voice {request_id} cancelled")

        self._unloaded = False
        self.emit_progress(request_id, 15, "designing_voice")
        try:
            raw = self._backend.design_voice(
                description=description,
                audition_text=audition_text,
                locale=locale,
                seed=seed,
                output_wav_path=output_wav_path,
            )
        except Exception as exc:
            raise self._translate_exception(exc, job_id=request_id) from exc

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"design_voice {request_id} cancelled")

        out_path = Path(raw.get("output_wav_path", output_wav_path))
        if not out_path.is_file():
            raise WorkerError(
                E_SYNTHESIS_FAILED,
                f"Qwen3-TTS design_voice did not create output WAV: {out_path}",
            )
        sha_hex, sr_hz, _ch, dur_ms = _inspect_wav_file(out_path)
        self.emit_progress(request_id, 100, "complete")
        return {
            "output_wav_path": str(out_path),
            "sha256": str(raw.get("sha256") or sha_hex),
            "sample_rate_hz": int(raw.get("sample_rate_hz") or sr_hz),
            "duration_ms": int(raw.get("duration_ms") or dur_ms),
            "reusable_prompt_path": raw.get("reusable_prompt_path"),
        }

    def handle_extract_prompt(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        ref_audio_path = Path(self._require_str(params, "reference_audio_path"))
        ref_transcript = str(params.get("reference_transcript", ""))
        output_prompt_path = Path(self._require_str(params, "output_prompt_path"))

        if not ref_audio_path.is_file():
            raise WorkerError(
                E_INVALID_PARAMS,
                f"Reference audio file does not exist: {ref_audio_path}",
                retryable=False,
            )
        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, "extract_prompt cancelled")

        self._unloaded = False
        try:
            raw = self._backend.extract_prompt(
                reference_audio_path=ref_audio_path,
                reference_transcript=ref_transcript,
                output_prompt_path=output_prompt_path,
            )
        except Exception as exc:
            raise self._translate_exception(exc, job_id="extract_prompt") from exc

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, "extract_prompt cancelled")

        out_path = Path(raw.get("reusable_prompt_path", output_prompt_path))
        if not out_path.is_file():
            raise WorkerError(
                E_SYNTHESIS_FAILED,
                f"Qwen3-TTS extract_prompt did not create prompt file: {out_path}",
            )
        return {
            "reusable_prompt_path": str(out_path),
            "sha256": str(raw.get("sha256") or sha256_file(out_path)),
            "format_version": str(raw.get("format_version") or "1"),
        }

    def handle_synthesize(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        job_id = self._require_str(params, "job_id")
        text = self._require_str(params, "text")
        locale = self._require_str(params, "locale")
        self._require_str(params, "voice_profile_id")
        output_wav_path = Path(self._require_str(params, "output_wav_path"))
        seed = int(params.get("seed", 0))

        raw_delivery = params.get("delivery")
        delivery = (
            DeliveryPlan.from_dict(raw_delivery)
            if isinstance(raw_delivery, dict)
            else DeliveryPlan()
        )
        raw_prompt = params.get("reusable_prompt_path")
        prompt_path = Path(raw_prompt) if raw_prompt else None
        raw_ref = params.get("reference_audio_path")
        ref_path = Path(raw_ref) if raw_ref else None
        ref_transcript = params.get("reference_transcript")
        ref_text = str(ref_transcript) if ref_transcript is not None else None

        if prompt_path is not None and not prompt_path.is_file():
            raise WorkerError(
                E_INVALID_PARAMS,
                f"Reusable prompt file does not exist: {prompt_path}",
                retryable=False,
            )
        if ref_path is not None and not ref_path.is_file():
            raise WorkerError(
                E_INVALID_PARAMS,
                f"Reference audio file does not exist: {ref_path}",
                retryable=False,
            )
        if prompt_path is None and ref_path is None and not delivery.instruction.strip():
            raise WorkerError(
                E_INVALID_PARAMS,
                "Qwen3-TTS synthesize requires reusable_prompt_path, reference_audio_path, "
                "or delivery.instruction",
                retryable=False,
            )
        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"Job {job_id} cancelled before synthesis")

        self._unloaded = False
        started = time.monotonic()
        vram_before, _ = self.get_vram_usage_mb()
        self.emit_progress(job_id, 15, "synthesizing")

        try:
            raw = self._backend.synthesize(
                text=text,
                locale=locale,
                seed=seed,
                output_wav_path=output_wav_path,
                reusable_prompt_path=prompt_path,
                reference_audio_path=ref_path,
                reference_transcript=ref_text,
                delivery=delivery,
            )
        except Exception as exc:
            raise self._translate_exception(exc, job_id=job_id) from exc

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"Job {job_id} cancelled during synthesis")

        out_path = Path(raw.get("output_wav_path", output_wav_path))
        if not out_path.is_file():
            raise WorkerError(
                E_SYNTHESIS_FAILED,
                f"Qwen3-TTS synthesize did not create output WAV: {out_path}",
            )

        sha_hex, sr_hz, channels, duration_ms = _inspect_wav_file(out_path)
        vram_after, _ = self.get_vram_usage_mb()
        elapsed = max(0.0, time.monotonic() - started)
        final_dur_ms = int(raw.get("duration_ms") or duration_ms)
        rtf = float(
            raw.get("rtf")
            if raw.get("rtf") is not None
            else round(elapsed / max(final_dur_ms / 1000.0, 0.001), 4)
        )
        peak_vram_mb = max(
            vram_before,
            vram_after,
            int(raw.get("peak_vram_mb") or 0),
        )
        self.emit_progress(job_id, 100, "complete")
        return {
            "output_wav_path": str(out_path),
            "sha256": str(raw.get("sha256") or sha_hex),
            "sample_rate_hz": int(raw.get("sample_rate_hz") or sr_hz),
            "channels": int(raw.get("channels") or channels),
            "duration_ms": final_dur_ms,
            "rtf": rtf,
            "peak_vram_mb": peak_vram_mb,
            "warnings": [str(w) for w in raw.get("warnings", ())],
        }

    def on_shutdown(self) -> None:
        if self._unloaded:
            return
        self._unloaded = True
        try:
            self._backend.unload()
        except Exception as exc:
            self.log(f"Error while unloading Qwen3-TTS backend: {exc}")
        _best_effort_cuda_empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen3_tts_worker",
        description="Stdio JSON-Lines v1.0 worker for Qwen3-TTS 1.7B (Base + VoiceDesign)",
    )
    parser.add_argument("--worker-id", type=str, default=None)
    parser.add_argument("--engine-id", type=str, default=QWEN3_ENGINE_ID)
    parser.add_argument("--base-checkpoint", type=str, default=QWEN3_BASE_CHECKPOINT)
    parser.add_argument(
        "--voicedesign-checkpoint",
        type=str,
        default=QWEN3_VOICEDESIGN_CHECKPOINT,
    )
    parser.add_argument("--model-revision", type=str, default=QWEN3_BASE_CHECKPOINT)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    worker = Qwen3TTSWorker(
        worker_id=args.worker_id,
        engine_id=args.engine_id,
        model_revision=args.model_revision,
        base_checkpoint=args.base_checkpoint,
        voicedesign_checkpoint=args.voicedesign_checkpoint,
        device=args.device,
        dtype=args.dtype,
    )
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
