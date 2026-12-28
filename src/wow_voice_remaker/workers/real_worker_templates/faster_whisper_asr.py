"""Concrete local Faster-Whisper ASR provider with lazy loading and explicit VRAM unload.

Strictly Python-stdlib at import time: `faster_whisper` and `torch` are never imported
until transcription runs inside an environment where those packages are installed.
"""

from __future__ import annotations

import gc
import math
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from wow_voice_remaker.domain import ProviderError, WorkerError
from wow_voice_remaker.providers.contracts import ASRTranscript
from wow_voice_remaker.workers.protocol import E_CUDA_OOM

FASTER_WHISPER_DEFAULT_PROVIDER_ID: str = "faster-whisper-large-v3-turbo"
FASTER_WHISPER_DEFAULT_MODEL_ID: str = "dropbox-dash/faster-whisper-large-v3-turbo"

_LOCALE_TO_WHISPER_LANG: dict[str, str] = {
    "enus": "en",
    "engb": "en",
    "en": "en",
    "dede": "de",
    "de": "de",
    "frfr": "fr",
    "fr": "fr",
    "eses": "es",
    "esmx": "es",
    "es": "es",
    "itit": "it",
    "it": "it",
    "ptbr": "pt",
    "pt": "pt",
    "ruru": "ru",
    "ru": "ru",
    "zhcn": "zh",
    "zhtw": "zh",
    "zh": "zh",
    "kokr": "ko",
    "ko": "ko",
    "jajp": "ja",
    "ja": "ja",
}


def map_locale_to_whisper_language(locale: str) -> str | None:
    cleaned = locale.strip().replace("-", "").replace("_", "").lower()
    if not cleaned:
        return None
    if cleaned in _LOCALE_TO_WHISPER_LANG:
        return _LOCALE_TO_WHISPER_LANG[cleaned]
    return _LOCALE_TO_WHISPER_LANG.get(cleaned[:2], cleaned[:2] if len(cleaned) >= 2 else None)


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
            "out of memory",
            "cublas_status_alloc_failed",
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


def _segment_field(seg: Any, key: str, default: Any = None) -> Any:
    if isinstance(seg, dict):
        return seg.get(key, default)
    return getattr(seg, key, default)


def _segment_confidence(seg: Any) -> float:
    explicit = _segment_field(seg, "confidence", None)
    if explicit is not None:
        try:
            val = float(explicit)
            if math.isfinite(val):
                return max(0.0, min(1.0, val))
        except (TypeError, ValueError):
            pass

    avg_logprob = _segment_field(seg, "avg_logprob", None)
    if avg_logprob is not None:
        try:
            lp = float(avg_logprob)
            if math.isfinite(lp):
                return max(0.0, min(1.0, math.exp(max(-10.0, min(0.0, lp)))))
        except (TypeError, ValueError):
            pass
    return 1.0


@runtime_checkable
class FasterWhisperBackendProtocol(Protocol):
    """Injectable backend contract for `FasterWhisperASRProvider`."""

    @property
    def is_loaded(self) -> bool: ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = False,
    ) -> tuple[Iterable[Any], Any]: ...

    def unload(self) -> None: ...


def whisper_audio_input(model: Any, audio_path: Path) -> Any:
    """Supply mono samples when PyAV no longer accepts Whisper's metadata_errors."""
    # Also embedded in the portable runner. Custom backends can take paths.
    rate = getattr(getattr(model, "feature_extractor", None), "sampling_rate", None)
    if not isinstance(rate, int):
        return str(audio_path)
    import av

    if int(av.__version__.split(".", 1)[0]) < 19:
        return str(audio_path)

    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    pcm = bytearray()
    with av.open(str(audio_path), mode="r") as container:
        for frame in container.decode(audio=0):
            frame.pts = None
            for block in resampler.resample(frame):
                pcm.extend(block.to_ndarray().tobytes())
        for block in resampler.resample(None):
            pcm.extend(block.to_ndarray().tobytes())
    if not pcm:
        raise ValueError("No audio samples for transcription")
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


class FasterWhisperBackend:
    """Lazy-loading backend wrapping `faster_whisper.WhisperModel`."""

    def __init__(
        self,
        *,
        model_id: str = FASTER_WHISPER_DEFAULT_MODEL_ID,
        device: str = "cuda",
        compute_type: str = "float16",
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.compute_type = compute_type
        self._model_factory = model_factory
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_factory is not None:
            self._model = self._model_factory(
                self.model_id,
                device=self.device,
                compute_type=self.compute_type,
            )
            return self._model

        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError(
                f"faster-whisper is not installed ({exc}); install faster-whisper in the ASR venv."
            ) from exc

        self._model = WhisperModel(
            self.model_id,
            device=self.device,
            compute_type=self.compute_type,
            local_files_only=True,
        )
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = False,
    ) -> tuple[Iterable[Any], Any]:
        model = self._ensure_loaded()
        return model.transcribe(
            whisper_audio_input(model, audio_path),
            language=language,
            initial_prompt=initial_prompt,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        _best_effort_cuda_empty_cache()


class FasterWhisperASRProvider:
    """`ASRProvider` implementation backed by lazy-loaded Faster-Whisper with explicit unload."""

    def __init__(
        self,
        *,
        provider_id: str = FASTER_WHISPER_DEFAULT_PROVIDER_ID,
        model_id: str = FASTER_WHISPER_DEFAULT_MODEL_ID,
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 5,
        # The speech detector can drop clear sentences. QC must see all of the audio.
        vad_filter: bool = False,
        backend: FasterWhisperBackendProtocol | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._model_id = model_id
        self._beam_size = max(1, int(beam_size))
        self._vad_filter = bool(vad_filter)
        self._backend: FasterWhisperBackendProtocol = (
            backend
            if backend is not None
            else FasterWhisperBackend(
                model_id=model_id,
                device=device,
                compute_type=compute_type,
                model_factory=model_factory,
            )
        )

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_loaded(self) -> bool:
        return self._backend.is_loaded

    def __enter__(self) -> FasterWhisperASRProvider:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.unload()

    def unload(self) -> None:
        """Unload model weights and free GPU VRAM via gc.collect() + torch.cuda.empty_cache()."""
        self._backend.unload()
        _best_effort_cuda_empty_cache()

    def transcribe(
        self,
        audio_path: Path,
        locale: str,
        *,
        reference_text_hint: str | None = None,
    ) -> ASRTranscript:
        path = Path(audio_path)
        if not path.is_file():
            raise ProviderError(f"Audio file not found for ASR transcription: {path}")

        language = map_locale_to_whisper_language(locale)
        try:
            raw_segments, _info = self._backend.transcribe(
                path,
                language=language,
                initial_prompt=reference_text_hint,
                beam_size=self._beam_size,
                vad_filter=self._vad_filter,
            )
            materialized = list(raw_segments)
        except ProviderError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                _best_effort_cuda_empty_cache()
                raise WorkerError(
                    E_CUDA_OOM,
                    f"CUDA out of memory during Faster-Whisper transcription: {exc}",
                    retryable=True,
                ) from exc
            raise ProviderError(f"Faster-Whisper transcription failed: {exc}") from exc

        structured_segments: list[dict[str, Any]] = []
        text_parts: list[str] = []
        confidences: list[float] = []

        for seg in materialized:
            seg_text = str(_segment_field(seg, "text", "")).strip()
            raw_start = _segment_field(seg, "start", None)
            raw_end = _segment_field(seg, "end", None)
            if raw_start is not None:
                start_ms = int(round(float(raw_start) * 1000.0))
            else:
                start_ms = int(_segment_field(seg, "start_ms", 0))
            if raw_end is not None:
                end_ms = int(round(float(raw_end) * 1000.0))
            else:
                end_ms = int(_segment_field(seg, "end_ms", start_ms))

            conf = round(_segment_confidence(seg), 4)
            confidences.append(conf)
            if seg_text:
                text_parts.append(seg_text)

            entry: dict[str, Any] = {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": seg_text,
                "confidence": conf,
            }
            avg_logprob = _segment_field(seg, "avg_logprob", None)
            if avg_logprob is not None:
                entry["avg_logprob"] = round(float(avg_logprob), 4)
            no_speech_prob = _segment_field(seg, "no_speech_prob", None)
            if no_speech_prob is not None:
                entry["no_speech_prob"] = round(float(no_speech_prob), 4)
            structured_segments.append(entry)

        full_text = " ".join(text_parts).strip()
        avg_confidence = (
            round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        )
        return ASRTranscript(
            text=full_text,
            locale=locale,
            confidence=avg_confidence,
            model_id=self._model_id,
            segments=tuple(structured_segments),
        )


__all__ = [
    "FASTER_WHISPER_DEFAULT_MODEL_ID",
    "FASTER_WHISPER_DEFAULT_PROVIDER_ID",
    "FasterWhisperASRProvider",
    "FasterWhisperBackend",
    "FasterWhisperBackendProtocol",
    "map_locale_to_whisper_language",
]
