"""Local GPU stdio worker for k2-fsa OmniVoice (24 kHz).

Strictly Python-stdlib at import time: `torch` and `omnivoice` are imported lazily.

Upstream interface: github.com/k2-fsa/OmniVoice at e3c7218c3b4ed7271d712a47f88085bda802bada
(PyPI omnivoice 0.2.1). The weights are CC-BY-NC, unlike the Apache-2.0 source code.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from wow_voice_remaker.audio.worker_wav import write_wav_atomic
from wow_voice_remaker.domain import CapabilitySet, WorkerError
from wow_voice_remaker.workers.generation import set_seed
from wow_voice_remaker.workers.gpu_probe import GpuProbe
from wow_voice_remaker.workers.protocol import (
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_SYNTHESIS_FAILED,
)
from wow_voice_remaker.workers.real_worker_templates.torch_tts_worker import (
    SpeechBackend,
    SpeechRequest,
    TorchTTSWorker,
    base_language,
    cancellable_forward,
    check_cancelled,
    is_cuda_oom,
    release_cuda_memory,
)

OMNIVOICE_ENGINE_ID = "omnivoice"
OMNIVOICE_CHECKPOINT = "k2-fsa/OmniVoice"
OMNIVOICE_SAMPLE_RATE_HZ = 24000
OMNIVOICE_LANGUAGES: dict[str, str] = {
    code: code for code in ("en", "de", "fr", "es", "it", "pt", "ru", "zh", "ko", "ja")
}
OMNIVOICE_LOCALES = (
    "enUS", "deDE", "frFR", "esES", "esMX", "itIT", "ptBR", "ruRU", "zhCN", "zhTW", "koKR",
    "jaJP",
)

# Upstream accepts only this vocabulary, one attribute per category, and raises otherwise.
# The patterns recognize clear wording in English voice descriptions.
_ATTRIBUTES: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ("female", r"female|woman"),
        ("male", r"male|man"),
    ),
    (
        ("child", r"child"),
        ("teenager", r"teenager|teenage|adolescent"),
        ("young adult", r"young"),
        ("middle-aged", r"middle[- ]aged"),
        ("elderly", r"elderly|old (?:man|woman)"),
    ),
    (
        ("very low pitch", r"very low[- ]pitch(?:ed)?"),
        ("very high pitch", r"very high[- ]pitch(?:ed)?"),
        ("moderate pitch", r"(?:moderate|medium)[- ]pitch(?:ed)?"),
        ("low pitch", r"low[- ]pitch(?:ed)?|low voice|deep|bass|baritone|contralto"),
        ("high pitch", r"high[- ]pitch(?:ed)?|high voice|(?<!mezzo )soprano"),
    ),
    (("whisper", r"whisper(?:s|ed|ing)?"),),
)
_ACCENTS = tuple(
    (f"{name} accent", rf"{name}(?: english)?[- ]accent(?:ed)?")
    for name in (
        "american", "british", "australian", "chinese", "canadian", "indian", "korean",
        "portuguese", "russian", "japanese",
    )
)
_NEGATED = re.compile(r"\b(?:no|not|never|without)(?: an?| any)? $")


def voice_attributes(description: str, locale: str) -> list[str]:
    """Reduce a description to supported attributes, keeping the first of each category."""
    text = " ".join(description.lower().split())
    found: list[str] = []
    # Upstream applies accents only to English speech.
    categories = (*_ATTRIBUTES, _ACCENTS) if locale[:2].lower() == "en" else _ATTRIBUTES
    for category in categories:
        hits = [
            (match.start(), order, name)
            for order, (name, pattern) in enumerate(category)
            for match in re.finditer(rf"(?<![\w-])(?:{pattern})(?!\w)", text)
            if not _NEGATED.search(text[: match.start()])
        ]
        if hits:
            found.append(min(hits)[2])
    return found


class OmniVoiceBackend:
    """Lazy-loading wrapper around the upstream `OmniVoice` class."""

    def __init__(
        self,
        *,
        checkpoint: str = OMNIVOICE_CHECKPOINT,
        device: str = "cuda:0",
        dtype: str = "float16",
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self._model: Any = None

    def _load(self) -> Any:
        folder = Path(self.checkpoint)
        if folder.is_dir() and not (folder / "audio_tokenizer" / "model.safetensors").is_file():
            # Upstream would otherwise try to download another tokenizer.
            raise ValueError("audio_tokenizer files are missing")
        import torch  # type: ignore[import-not-found]
        from omnivoice import OmniVoice  # type: ignore[import-not-found]

        on_cuda = self.device.startswith("cuda")
        model = OmniVoice.from_pretrained(
            self.checkpoint,
            device_map=self.device,
            dtype=getattr(torch, self.dtype) if on_cuda else torch.float32,
        )
        rate = int(model.sampling_rate)
        if rate != OMNIVOICE_SAMPLE_RATE_HZ:
            raise ValueError(f"unexpected sample rate {rate}")
        return model

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            self._model = self._load()
        except ImportError as exc:
            raise WorkerError(
                E_MODEL_LOAD,
                f"OmniVoice dependencies missing ({exc}); install torch and omnivoice.",
            ) from exc
        except Exception as exc:
            if is_cuda_oom(exc):
                raise
            raise WorkerError(E_MODEL_LOAD, f"Cannot load OmniVoice: {exc}") from exc
        return self._model

    def generate(self, request: SpeechRequest, cancel_event: threading.Event) -> list[str]:
        model = self._ensure_loaded()
        check_cancelled(cancel_event)
        warnings: list[str] = []
        options: dict[str, Any] = {
            "language": base_language(request.locale, OMNIVOICE_LANGUAGES, "OmniVoice")
        }
        attributes = voice_attributes(request.instruction, request.locale)
        if request.reference_audio_path is not None:
            # The recording sets the identity. Only a speaking style may be added to it.
            attributes = [name for name in attributes if name == "whisper"]
            options["ref_audio"] = str(request.reference_audio_path)
            options["ref_text"] = request.reference_transcript
        elif not attributes:
            warnings.append(
                "OmniVoice chose a voice from the seed because neither reference audio nor a "
                "supported voice attribute was given"
            )
        if attributes:
            options["instruct"] = ", ".join(attributes)
        if request.instruction:
            warnings.append(
                "OmniVoice reduced the instruction to these attributes: "
                + (", ".join(attributes) or "none")
            )
        if request.delivery.pace != 1.0:
            options["speed"] = request.delivery.pace

        # Loading may consume random numbers. Sampling uses the global generators.
        set_seed(request.seed)
        with cancellable_forward(model, cancel_event):
            clips = model.generate(text=request.text, **options)
        check_cancelled(cancel_event)
        if len(clips) != 1:
            raise WorkerError(
                E_SYNTHESIS_FAILED, f"OmniVoice returned {len(clips)} clips for one line"
            )
        write_wav_atomic(request.output_wav_path, clips[0], OMNIVOICE_SAMPLE_RATE_HZ)
        return warnings

    def unload(self) -> None:
        self._model = None
        release_cuda_memory()


class OmniVoiceWorker(TorchTTSWorker):
    """Stdio JSON-Lines v1.0 worker for OmniVoice."""

    label = "OmniVoice"

    def __init__(
        self,
        *,
        worker_id: str | None = None,
        engine_id: str = OMNIVOICE_ENGINE_ID,
        checkpoint: str = OMNIVOICE_CHECKPOINT,
        model_revision: str | None = None,
        device: str = "cuda:0",
        dtype: str = "float16",
        backend: SpeechBackend | None = None,
        gpu_probe: GpuProbe | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        super().__init__(
            worker_id=worker_id or f"{engine_id}-{os.getpid()}",
            engine_id=engine_id,
            model_revision=model_revision or checkpoint,
            device=device,
            dtype=dtype,
            backend=backend if backend is not None else OmniVoiceBackend(
                checkpoint=checkpoint, device=device, dtype=dtype
            ),
            gpu_probe=gpu_probe,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )

    def get_capabilities(self) -> CapabilitySet:
        return CapabilitySet(
            voice_cloning=True,
            voice_design=True,
            multilingual_synthesis=True,
            batch_generation=True,
            pronunciation_controls=True,
            deterministic_seed=True,
            inline_paralinguistic_tags=True,
            supported_languages=OMNIVOICE_LOCALES,
            native_sample_rate_hz=OMNIVOICE_SAMPLE_RATE_HZ,
            disclosures=("non_commercial_weights", "higgs_audio_tokenizer_terms"),
        )

    def check_request(self, request: SpeechRequest) -> None:
        base_language(request.locale, OMNIVOICE_LANGUAGES, self.label)
        if request.reference_audio_path is not None and not request.reference_transcript:
            # Upstream would load a hosted Whisper model to transcribe it.
            raise WorkerError(
                E_INVALID_PARAMS, "OmniVoice needs the transcript of the reference audio"
            )
        if request.is_design and not voice_attributes(request.instruction, request.locale):
            names = [name for category in _ATTRIBUTES for name, _ in category]
            raise WorkerError(
                E_INVALID_PARAMS,
                "OmniVoice cannot design a voice from free prose. Mention at least one of: "
                f"{', '.join(names)}, or for English text an accent such as british accent.",
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice_worker", description="Stdio JSON-Lines v1.0 worker for OmniVoice"
    )
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--engine-id", default=OMNIVOICE_ENGINE_ID)
    parser.add_argument("--checkpoint", default=OMNIVOICE_CHECKPOINT)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    # Set these before the lazy imports read them.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return OmniVoiceWorker(**vars(args)).run_stdio()


if __name__ == "__main__":
    sys.exit(main())
