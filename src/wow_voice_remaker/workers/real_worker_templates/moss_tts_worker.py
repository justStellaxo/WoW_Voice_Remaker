"""Local GPU stdio worker for MOSS-TTS v1.5 (Local-Transformer, 8B) and MOSS-VoiceGenerator.

Strictly Python-stdlib at import time: `torch` and `transformers` are imported lazily.
The checkpoints ship their own model code, so loading needs `trust_remote_code=True`.
Each one also needs a separate MOSS-Audio-Tokenizer checkpoint, passed as `codec_path`.

Upstream interface: github.com/OpenMOSS/MOSS-TTS at 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0
and the processing/modeling files of the checkpoint revisions pinned in the recipes.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import threading
from dataclasses import dataclass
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

# 12.5 audio tokens per second, so this is roughly five and a half minutes.
MOSS_MAX_NEW_TOKENS = 4096

MOSS_LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ko": "Korean",
    "ja": "Japanese",
}
_MOSS_LOCALES = (
    "enUS", "zhCN", "deDE", "frFR", "esES", "itIT", "ptBR", "ruRU", "koKR", "jaJP",
)


@dataclass(frozen=True, slots=True)
class MossVariant:
    engine_id: str
    label: str
    checkpoint: str
    codec_checkpoint: str
    sample_rate_hz: int
    # Upstream model card values for audio temperature, top-p, top-k, repetition penalty.
    sampling: tuple[float, float, int, float]
    locales: tuple[str, ...] = _MOSS_LOCALES
    codec_device: str | None = None
    is_local_transformer: bool = False
    is_voice_generator: bool = False


MOSS_VARIANTS: dict[str, MossVariant] = {
    "local": MossVariant(
        engine_id="moss-tts-local-v1.5",
        label="MOSS-TTS Local v1.5",
        checkpoint="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        codec_checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer-v2",
        sample_rate_hz=48000,
        sampling=(1.7, 0.8, 25, 1.0),
        is_local_transformer=True,
    ),
    "8b": MossVariant(
        engine_id="moss-tts-8b-v1.5",
        label="MOSS-TTS 8B v1.5",
        checkpoint="OpenMOSS-Team/MOSS-TTS-v1.5",
        codec_checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer",
        sample_rate_hz=24000,
        sampling=(1.7, 0.8, 25, 1.0),
        # Model and codec weights together are about 22.4 GiB, too close to a 24 GB card.
        codec_device="cpu",
    ),
    "voice-generator": MossVariant(
        engine_id="moss-voice-generator",
        label="MOSS-VoiceGenerator",
        checkpoint="OpenMOSS-Team/MOSS-VoiceGenerator",
        codec_checkpoint="OpenMOSS-Team/MOSS-Audio-Tokenizer",
        sample_rate_hz=24000,
        sampling=(1.5, 0.6, 50, 1.1),
        locales=("enUS", "zhCN"),
        is_voice_generator=True,
    ),
}


class MossTTSBackend:
    """Lazy-loading wrapper around the upstream processor, model and audio tokenizer."""

    def __init__(
        self,
        variant: MossVariant,
        *,
        checkpoint: str,
        codec_checkpoint: str,
        device: str = "cuda:0",
        codec_device: str | None = None,
        dtype: str = "bfloat16",
        max_new_tokens: int = MOSS_MAX_NEW_TOKENS,
    ) -> None:
        self.variant = variant
        self.checkpoint = checkpoint
        self.codec_checkpoint = codec_checkpoint
        self.device = device
        self.codec_device = codec_device or variant.codec_device or device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._processor: Any = None

    def _attention(self, torch: Any) -> str:
        """Follow upstream: Flash Attention when it can run, otherwise SDPA or eager."""
        if not self.device.startswith("cuda"):
            return "eager"
        if (
            self.dtype in ("bfloat16", "float16")
            and importlib.util.find_spec("flash_attn") is not None
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        ):
            return "flash_attention_2"
        return "sdpa"

    def _load(self) -> tuple[Any, Any]:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

        on_cuda = self.device.startswith("cuda")
        if on_cuda:
            # Upstream disables this kernel because of a cuDNN attention bug.
            torch.backends.cuda.enable_cudnn_sdp(False)
        attention = self._attention(torch)
        options: dict[str, Any] = {"codec_path": self.codec_checkpoint}
        if self.variant.is_local_transformer:
            # Only this processor accepts codec options. The codec has no eager mode.
            codec_on_cuda = self.codec_device.startswith("cuda")
            options["codec_weight_dtype"] = "bf16" if codec_on_cuda else "fp32"
            options["codec_attention_implementation"] = (
                "flash_attention_2"
                if codec_on_cuda and attention == "flash_attention_2" else "sdpa"
            )
        processor = AutoProcessor.from_pretrained(
            self.checkpoint, trust_remote_code=True, **options
        )
        processor.audio_tokenizer = processor.audio_tokenizer.to(self.codec_device)
        model = AutoModel.from_pretrained(
            self.checkpoint,
            trust_remote_code=True,
            attn_implementation=attention,
            torch_dtype=getattr(torch, self.dtype) if on_cuda else torch.float32,
        ).to(self.device)
        model.eval()
        rate = int(processor.model_config.sampling_rate)
        if rate != self.variant.sample_rate_hz:
            raise ValueError(f"unexpected sample rate {rate}")
        return model, processor

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            self._model, self._processor = self._load()
        except ImportError as exc:
            raise WorkerError(
                E_MODEL_LOAD,
                f"{self.variant.label} dependencies missing ({exc}); install the moss-tts "
                "environment described in docs/MODELS.md.",
            ) from exc
        except Exception as exc:
            if is_cuda_oom(exc):
                raise
            raise WorkerError(
                E_MODEL_LOAD, f"Cannot load {self.variant.label}: {exc}"
            ) from exc

    def _message(self, request: SpeechRequest) -> tuple[Any, list[str]]:
        warnings: list[str] = []
        if request.delivery.pace != 1.0:
            warnings.append(f"{self.variant.label} did not apply the delivery pace")
        if self.variant.is_voice_generator:
            return self._processor.build_user_message(
                text=request.text, instruction=request.instruction, normalize=True
            ), warnings

        fields: dict[str, Any] = {
            "text": request.text,
            "language": base_language(request.locale, MOSS_LANGUAGES, self.variant.label),
        }
        if request.instruction:
            warnings.append(
                f"{self.variant.label} did not apply the voice or style instruction"
            )
        if request.reference_audio_path is not None:
            fields["reference"] = [str(request.reference_audio_path)]
        else:
            warnings.append(
                f"{self.variant.label} chose a voice from the seed because no reference "
                "audio was given"
            )
        return self._processor.build_user_message(**fields), warnings

    def _decode(self, outputs: Any) -> tuple[Any, list[str]]:
        start_length, token_ids = outputs[0]
        # The Local-Transformer output has one extra row for the audio start token.
        prompt_rows = int(start_length) + int(self.variant.is_local_transformer)
        if int(token_ids.shape[0]) - prompt_rows >= self.max_new_tokens:
            raise WorkerError(
                E_SYNTHESIS_FAILED,
                f"{self.variant.label} reached the limit of {self.max_new_tokens} audio tokens "
                "before the end of the line. Shorten the text or change the seed.",
            )
        messages = self._processor.decode(outputs)
        segments = messages[0].audio_codes_list if messages and messages[0] is not None else []
        if not segments:
            raise WorkerError(E_SYNTHESIS_FAILED, f"{self.variant.label} returned no audio")
        audio = segments[0]
        if audio.ndim == 2:
            if int(audio.shape[0]) not in (1, 2):
                raise WorkerError(
                    E_SYNTHESIS_FAILED,
                    f"{self.variant.label} returned audio shaped {tuple(audio.shape)}",
                )
            # The 48 kHz codec is stereo [channels, samples]. Dialogue masters are mono.
            audio = audio.mean(dim=0)
        warnings = []
        if len(segments) > 1:
            warnings.append(
                f"{self.variant.label} returned {len(segments)} segments and only the first "
                "was kept"
            )
        return audio, warnings

    def generate(self, request: SpeechRequest, cancel_event: threading.Event) -> list[str]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        check_cancelled(cancel_event)
        model, processor = self._model, self._processor
        message, warnings = self._message(request)
        temperature, top_p, top_k, repetition_penalty = self.variant.sampling
        options: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "audio_temperature": temperature,
            "audio_top_p": top_p,
            "audio_top_k": top_k,
            "audio_repetition_penalty": repetition_penalty,
        }
        step_module = model
        if self.variant.is_local_transformer:
            options["do_sample"] = True
            step_module = model.transformer
        # Loading may consume random numbers. Sampling uses the global generators.
        set_seed(request.seed)
        with torch.no_grad(), cancellable_forward(step_module, cancel_event):
            batch = processor([[message]], mode="generation")
            outputs = model.generate(
                input_ids=batch["input_ids"].to(self.device),
                attention_mask=batch["attention_mask"].to(self.device),
                **options,
            )
            check_cancelled(cancel_event)
            audio, decode_warnings = self._decode(outputs)
        check_cancelled(cancel_event)
        write_wav_atomic(request.output_wav_path, audio, self.variant.sample_rate_hz)
        return warnings + decode_warnings

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_cuda_memory()


class MossTTSWorker(TorchTTSWorker):
    """Stdio JSON-Lines v1.0 worker for one MOSS-TTS family checkpoint."""

    def __init__(
        self,
        *,
        variant: str = "local",
        worker_id: str | None = None,
        engine_id: str | None = None,
        checkpoint: str | None = None,
        codec_checkpoint: str | None = None,
        codec_device: str | None = None,
        model_revision: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        backend: SpeechBackend | None = None,
        gpu_probe: GpuProbe | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        if variant not in MOSS_VARIANTS:
            raise ValueError(f"Unknown MOSS-TTS variant: {variant!r}")
        self.variant = MOSS_VARIANTS[variant]
        self.label = self.variant.label
        engine = engine_id or self.variant.engine_id
        resolved_checkpoint = checkpoint or self.variant.checkpoint
        super().__init__(
            worker_id=worker_id or f"{engine}-{os.getpid()}",
            engine_id=engine,
            model_revision=model_revision or resolved_checkpoint,
            device=device,
            dtype=dtype,
            backend=backend if backend is not None else MossTTSBackend(
                self.variant,
                checkpoint=resolved_checkpoint,
                codec_checkpoint=codec_checkpoint or self.variant.codec_checkpoint,
                device=device,
                codec_device=codec_device,
                dtype=dtype,
            ),
            gpu_probe=gpu_probe,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )

    def get_capabilities(self) -> CapabilitySet:
        designs = self.variant.is_voice_generator
        return CapabilitySet(
            voice_cloning=not designs,
            voice_design=designs,
            instruction_style_control=designs,
            multilingual_synthesis=True,
            batch_generation=True,
            pronunciation_controls=not designs,
            deterministic_seed=True,
            pause_markup=not designs,
            supported_languages=self.variant.locales,
            native_sample_rate_hz=self.variant.sample_rate_hz,
        )

    def check_request(self, request: SpeechRequest) -> None:
        if not self.variant.is_voice_generator:
            base_language(request.locale, MOSS_LANGUAGES, self.label)
            return
        base_language(request.locale, {"en": "English", "zh": "Chinese"}, self.label)
        if not request.instruction:
            raise WorkerError(
                E_INVALID_PARAMS, f"{self.label} needs a voice description for each line"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moss_tts_worker",
        description="Stdio JSON-Lines v1.0 worker for MOSS-TTS v1.5 and MOSS-VoiceGenerator",
    )
    parser.add_argument("--variant", choices=tuple(MOSS_VARIANTS), default="local")
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--engine-id", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--codec-checkpoint", default=None)
    parser.add_argument(
        "--codec-device", default=None, help="Defaults to cpu for 8b, otherwise to --device"
    )
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    # Upstream has no local-only option for the codec. Set these before the lazy imports.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return MossTTSWorker(**vars(args)).run_stdio()


if __name__ == "__main__":
    sys.exit(main())
