"""Concrete local GPU stdio worker adapter for VoxCPM2 (48 kHz).

Strictly Python-stdlib at import time: `torch` and `voxcpm` are imported lazily inside
`VoxCPM2Backend` only when invoked inside an isolated GPU worker venv.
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

VOXCPM2_ENGINE_ID: str = "voxcpm2"
VOXCPM2_DEFAULT_CHECKPOINT: str = "openbmb/VoxCPM2"
VOXCPM2_SAMPLE_RATE_HZ: int = 48000
VOXCPM2_SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "enUS",
    "deDE",
    "frFR",
    "esES",
    "esMX",
    "itIT",
    "ptBR",
    "ruRU",
    "zhCN",
    "zhTW",
    "koKR",
    "jaJP",
)


def _is_cuda_oom(exc: BaseException) -> bool:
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
    return any(
        marker in msg
        for marker in (
            "cuda out of memory",
            "cuda error: out of memory",
            "hip out of memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "out of memory",
        )
    )


def _best_effort_cuda_empty_cache() -> None:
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
    obj = raw_samples
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach()
    if hasattr(obj, "cpu") and callable(obj.cpu):
        obj = obj.cpu()
    if hasattr(obj, "float") and callable(obj.float) and not isinstance(obj, float):
        obj = obj.float()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        obj = obj.tolist()
    while isinstance(obj, list) and obj and isinstance(obj[0], list):
        obj = obj[0]
    if isinstance(obj, array.array) and obj.typecode == "h":
        return obj
    pcm = array.array("h")
    for val in obj:
        fval = float(val)
        if not math.isfinite(fval):
            fval = 0.0
        scaled = int(round(fval * 32767.0)) if -1.0 <= fval <= 1.0 else int(round(fval))
        pcm.append(max(-32768, min(32767, scaled)))
    return pcm


def _write_wav_atomic(path: Path, samples: Any, sample_rate_hz: int) -> tuple[str, int, int, int]:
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
    with wave.open(str(path), "rb") as wav:
        sr = int(wav.getframerate())
        channels = int(wav.getnchannels())
        nframes = int(wav.getnframes())
    duration_ms = int(round((nframes / float(sr)) * 1000.0)) if sr > 0 else 0
    return sha256_file(path), sr, channels, duration_ms


def _format_voxcpm_prompt(text: str, style_instruction: str) -> str:
    clean_inst = style_instruction.strip()
    if not clean_inst:
        return text
    return f"({clean_inst}){text}"


@runtime_checkable
class VoxCPM2BackendProtocol(Protocol):
    """Injectable inference backend contract for `VoxCPM2Worker`."""

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]: ...

    def synthesize(
        self,
        *,
        text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
        reference_audio_path: Path | None = None,
        reference_transcript: str | None = None,
        style_instruction: str = "",
        cloning_mode: str = "controllable_cloning",
        delivery: DeliveryPlan | None = None,
    ) -> dict[str, Any]: ...

    def unload(self) -> None: ...


class VoxCPM2Backend:
    """Lazy-loading GPU backend wrapping `openbmb/VoxCPM2` (48 kHz native AudioVAE V2)."""

    def __init__(
        self,
        *,
        checkpoint: str = VOXCPM2_DEFAULT_CHECKPOINT,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.cfg_value = float(cfg_value)
        self.inference_timesteps = int(inference_timesteps)
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import torch  # type: ignore[import-not-found]
            from voxcpm import VoxCPM  # type: ignore[import-not-found]
        except ImportError as exc:
            raise WorkerError(
                E_MODEL_LOAD,
                f"VoxCPM2 backend dependencies missing ({exc}); install torch and voxcpm.",
                retryable=False,
            ) from exc

        _ = torch
        self._model = VoxCPM.from_pretrained(self.checkpoint)
        return self._model

    def _sample_rate(self, model: Any) -> int:
        tts_model = getattr(model, "tts_model", None)
        sr = getattr(tts_model, "sample_rate", None)
        return int(sr) if sr else VOXCPM2_SAMPLE_RATE_HZ

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]:
        _ = locale
        model = self._ensure_loaded()
        _set_seed(seed)
        prompt_text = _format_voxcpm_prompt(audition_text, description)
        wav = model.generate(
            text=prompt_text,
            cfg_value=self.cfg_value,
            inference_timesteps=self.inference_timesteps,
        )
        sr = self._sample_rate(model)
        digest, out_sr, _ch, dur_ms = _write_wav_atomic(output_wav_path, wav, sr)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": digest,
            "sample_rate_hz": out_sr,
            "duration_ms": dur_ms,
            "reusable_prompt_path": None,
            "peak_vram_mb": _peak_torch_vram_mb(),
        }

    def synthesize(
        self,
        *,
        text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
        reference_audio_path: Path | None = None,
        reference_transcript: str | None = None,
        style_instruction: str = "",
        cloning_mode: str = "controllable_cloning",
        delivery: DeliveryPlan | None = None,
    ) -> dict[str, Any]:
        _ = (locale, delivery)
        model = self._ensure_loaded()
        _set_seed(seed)

        kwargs: dict[str, Any] = {
            "cfg_value": self.cfg_value,
            "inference_timesteps": self.inference_timesteps,
        }
        ref_text = (reference_transcript or "").strip()
        if cloning_mode == "ultimate_cloning" and reference_audio_path is not None and ref_text:
            # Ultimate Cloning: exact transcript-matched continuation
            kwargs["text"] = text
            kwargs["prompt_wav_path"] = str(reference_audio_path)
            kwargs["prompt_text"] = ref_text
            kwargs["reference_wav_path"] = str(reference_audio_path)
        elif reference_audio_path is not None:
            # Controllable Cloning: reference voice identity + optional natural style control
            kwargs["text"] = _format_voxcpm_prompt(text, style_instruction)
            kwargs["reference_wav_path"] = str(reference_audio_path)
        else:
            # Pure Voice Design synthesis from delivery instruction
            kwargs["text"] = _format_voxcpm_prompt(text, style_instruction)

        wav = model.generate(**kwargs)
        sr = self._sample_rate(model)
        digest, out_sr, channels, dur_ms = _write_wav_atomic(output_wav_path, wav, sr)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": digest,
            "sample_rate_hz": out_sr,
            "channels": channels,
            "duration_ms": dur_ms,
            "peak_vram_mb": _peak_torch_vram_mb(),
            "warnings": [],
        }

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        _best_effort_cuda_empty_cache()


class VoxCPM2Worker(BaseStdioWorker):
    """Stdio JSON-Lines v1.0 worker adapter for OpenBMB VoxCPM2 (48 kHz)."""

    def __init__(
        self,
        *,
        worker_id: str | None = None,
        engine_id: str = VOXCPM2_ENGINE_ID,
        checkpoint: str = VOXCPM2_DEFAULT_CHECKPOINT,
        model_revision: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        backend: VoxCPM2BackendProtocol | None = None,
        gpu_probe: GpuProbe | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        resolved_worker_id = worker_id or f"{engine_id}-{os.getpid()}"
        super().__init__(
            worker_id=resolved_worker_id,
            engine_id=engine_id,
            model_revision=model_revision or checkpoint,
            device=device,
            dtype=dtype,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        self.checkpoint = checkpoint
        self._backend: VoxCPM2BackendProtocol = (
            backend
            if backend is not None
            else VoxCPM2Backend(checkpoint=checkpoint, device=device, dtype=dtype)
        )
        self._gpu_probe: GpuProbe = gpu_probe if gpu_probe is not None else NvidiaSmiGpuProbe()
        self._unloaded: bool = False

    def get_capabilities(self) -> CapabilitySet:
        return CapabilitySet(
            voice_cloning=True,
            voice_design=True,
            reusable_prompt_extraction=False,
            instruction_style_control=True,
            multilingual_synthesis=True,
            batch_generation=True,
            streaming=False,
            pronunciation_controls=False,
            deterministic_seed=True,
            inline_paralinguistic_tags=False,
            pause_markup=False,
            multi_speaker=False,
            supported_languages=VOXCPM2_SUPPORTED_LANGUAGES,
            native_sample_rate_hz=VOXCPM2_SAMPLE_RATE_HZ,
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
                f"CUDA out of memory in VoxCPM2 ({job_id}): {exc}",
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
                f"VoxCPM2 dependency missing ({job_id}): {exc}",
                retryable=False,
                details={"job_id": job_id},
            )
        return WorkerError(
            E_SYNTHESIS_FAILED,
            f"VoxCPM2 inference error ({job_id}): {exc}",
            retryable=False,
            details={"job_id": job_id},
        )

    @staticmethod
    def _compose_style_instruction(delivery: DeliveryPlan) -> str:
        parts: list[str] = []
        if delivery.instruction.strip():
            parts.append(delivery.instruction.strip())
        elif delivery.style.strip() and delivery.style.strip().lower() != "neutral":
            parts.append(f"{delivery.style.strip()} tone")
        if delivery.pace < 0.85:
            parts.append("slow deliberate pace")
        elif delivery.pace > 1.15:
            parts.append("brisk pace")
        return ", ".join(parts)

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
                f"VoxCPM2 design_voice did not create output WAV: {out_path}",
            )
        sha_hex, sr_hz, _ch, dur_ms = _inspect_wav_file(out_path)
        self.emit_progress(request_id, 100, "complete")
        return {
            "output_wav_path": str(out_path),
            "sha256": str(raw.get("sha256") or sha_hex),
            "sample_rate_hz": int(raw.get("sample_rate_hz") or sr_hz),
            "duration_ms": int(raw.get("duration_ms") or dur_ms),
            "reusable_prompt_path": None,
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
        raw_ref = params.get("reference_audio_path")
        ref_path = Path(raw_ref) if raw_ref else None
        raw_ref_text = params.get("reference_transcript")
        ref_text = str(raw_ref_text) if raw_ref_text is not None else None

        if ref_path is not None and not ref_path.is_file():
            raise WorkerError(
                E_INVALID_PARAMS,
                f"Reference audio file does not exist: {ref_path}",
                retryable=False,
            )

        style_instruction = self._compose_style_instruction(delivery)
        if ref_path is not None and ref_text and ref_text.strip() and not style_instruction:
            cloning_mode = "ultimate_cloning"
        elif ref_path is not None:
            cloning_mode = "controllable_cloning"
        else:
            cloning_mode = "voice_design"

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"Job {job_id} cancelled before synthesis")

        self._unloaded = False
        started = time.monotonic()
        vram_before, _ = self.get_vram_usage_mb()
        self.emit_progress(job_id, 15, f"synthesizing:{cloning_mode}")

        try:
            raw = self._backend.synthesize(
                text=text,
                locale=locale,
                seed=seed,
                output_wav_path=output_wav_path,
                reference_audio_path=ref_path,
                reference_transcript=ref_text,
                style_instruction=style_instruction,
                cloning_mode=cloning_mode,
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
                f"VoxCPM2 synthesize did not create output WAV: {out_path}",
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
            self.log(f"Error while unloading VoxCPM2 backend: {exc}")
        _best_effort_cuda_empty_cache()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voxcpm2_worker",
        description="Stdio JSON-Lines v1.0 worker for OpenBMB VoxCPM2 (48 kHz)",
    )
    parser.add_argument("--worker-id", type=str, default=None)
    parser.add_argument("--engine-id", type=str, default=VOXCPM2_ENGINE_ID)
    parser.add_argument("--checkpoint", type=str, default=VOXCPM2_DEFAULT_CHECKPOINT)
    parser.add_argument("--model-revision", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    worker = VoxCPM2Worker(
        worker_id=args.worker_id,
        engine_id=args.engine_id,
        checkpoint=args.checkpoint,
        model_revision=args.model_revision,
        device=args.device,
        dtype=args.dtype,
    )
    return worker.run()


if __name__ == "__main__":
    sys.exit(main())
