"""Runnable synthetic TTS stdio worker (`wow_voice_remaker.workers.synthetic_tts_worker`)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import CapabilitySet, DeliveryPlan, WorkerError
from wow_voice_remaker.providers.contracts import (
    DesignVoiceRequest,
    ExtractPromptRequest,
    SynthesisRequest,
)
from wow_voice_remaker.providers.synthetic_tts import (
    DEFAULT_SAMPLE_RATE_HZ,
    SUPPORTED_SAMPLE_RATES,
    SyntheticTTSProvider,
)
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_SYNTHESIS_FAILED,
)
from wow_voice_remaker.workers.real_worker_templates.base_worker import (
    BaseStdioWorker,
    _SuppressResponse,
)

RPC_FAULTS: frozenset[str] = frozenset(
    {
        "crash_sigkill",
        "hang_forever",
        "corrupt_stdout",
        "synthesis_error",
        "cuda_oom",
        "slow_2s",
    }
)


class SyntheticTTSWorker(BaseStdioWorker):
    """Subprocess stdio JSON-Lines v1.0 worker backed by SyntheticTTSProvider."""

    def __init__(
        self,
        *,
        worker_id: str | None = None,
        engine_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        reusable_prompt_extraction: bool = False,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
    ) -> None:
        resolved_worker_id = worker_id or f"{engine_id}-{os.getpid()}"
        super().__init__(
            worker_id=resolved_worker_id,
            engine_id=engine_id,
            model_revision=model_revision,
            device="cpu",
            dtype="pcm16",
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        self._provider = SyntheticTTSProvider(
            provider_id=engine_id,
            model_revision=model_revision,
            sample_rate_hz=sample_rate_hz,
            reusable_prompt_extraction=reusable_prompt_extraction,
        )

    def get_capabilities(self) -> CapabilitySet:
        return self._provider.capabilities()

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

    def handle_synthesize(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        job_id = self._require_str(params, "job_id")
        text = self._require_str(params, "text")
        locale = self._require_str(params, "locale")
        voice_profile_id = self._require_str(params, "voice_profile_id")
        output_wav_path = Path(self._require_str(params, "output_wav_path"))

        fault = params.get("fault_inject")
        if fault is not None and not isinstance(fault, str):
            raise WorkerError(E_INVALID_PARAMS, "'fault_inject' must be a string or null")

        if fault == "crash_sigkill":
            self.log(
                f"Fault injection crash_sigkill triggered on job_id={job_id}; calling os._exit(137)"
            )
            os._exit(137)

        if fault == "hang_forever":
            self.log(f"Fault injection hang_forever triggered on job_id={job_id}; blocking forever")
            self._ignore_sigterm = True
            while True:
                time.sleep(1.0)

        if fault == "corrupt_stdout":
            self.log(
                f"Fault injection corrupt_stdout diagnostic for job_id={job_id}: emitting garbage"
            )
            self.write_raw_stdout(b"<<<NOT JSON>>>\n")
            raise _SuppressResponse()

        if fault == "synthesis_error":
            self.log(f"Fault injection synthesis_error triggered on job_id={job_id}")
            raise WorkerError(
                E_SYNTHESIS_FAILED,
                f"Injected synthesis failure on job {job_id}",
                retryable=False,
                details={"job_id": job_id, "fault_inject": "synthesis_error"},
            )

        if fault == "cuda_oom":
            self.log(f"Fault injection cuda_oom triggered on job_id={job_id}")
            raise WorkerError(
                E_CUDA_OOM,
                "Simulated VRAM allocation failure",
                retryable=True,
                details={"vram_free_mb": 256, "job_id": job_id, "fault_inject": "cuda_oom"},
            )

        provider_fault: str | None = fault
        if fault == "slow_2s":
            self.log(f"Fault injection slow_2s started on job_id={job_id}")
            provider_fault = None
            total_steps = 100
            for step in range(total_steps):
                if cancel_event.wait(0.02):
                    self.log(f"Job {job_id} cancelled during slow_2s at step {step}")
                    raise WorkerError(
                        E_CANCELLED,
                        f"Job {job_id} cancelled in flight",
                        retryable=False,
                        details={"job_id": job_id},
                    )
                if step in (25, 50, 75):
                    self.emit_progress(job_id, step, "synthesizing_slow")

        if cancel_event.is_set():
            raise WorkerError(
                E_CANCELLED,
                f"Job {job_id} cancelled before synthesis",
                retryable=False,
                details={"job_id": job_id},
            )

        raw_delivery = params.get("delivery")
        delivery = (
            DeliveryPlan.from_dict(raw_delivery)
            if isinstance(raw_delivery, dict)
            else DeliveryPlan()
        )
        seed = int(params.get("seed", 0))
        ref_audio = params.get("reference_audio_path")
        ref_transcript = params.get("reference_transcript")
        prompt_path = params.get("reusable_prompt_path")
        raw_hints = params.get("archetype_hints")
        archetype_hints = (
            {str(k): str(v) for k, v in raw_hints.items()} if isinstance(raw_hints, dict) else {}
        )
        raw_extra = params.get("extra_params")
        extra_params = dict(raw_extra) if isinstance(raw_extra, dict) else {}

        request = SynthesisRequest(
            job_id=job_id,
            text=text,
            locale=locale,
            voice_profile_id=voice_profile_id,
            output_wav_path=output_wav_path,
            delivery=delivery,
            seed=seed,
            reference_audio_path=Path(ref_audio) if ref_audio else None,
            reference_transcript=str(ref_transcript) if ref_transcript is not None else None,
            reusable_prompt_path=Path(prompt_path) if prompt_path else None,
            archetype_hints=archetype_hints,
            extra_params=extra_params,
            fault_inject=provider_fault,
        )

        result = self._provider.synthesize(
            request,
            progress_callback=lambda pct, stage: self.emit_progress(job_id, pct, stage),
        )

        if cancel_event.is_set():
            raise WorkerError(
                E_CANCELLED,
                f"Job {job_id} cancelled before completion",
                retryable=False,
                details={"job_id": job_id},
            )

        return {
            "output_wav_path": str(result.output_wav_path),
            "sha256": result.sha256,
            "sample_rate_hz": result.sample_rate_hz,
            "channels": result.channels,
            "duration_ms": result.duration_ms,
            "rtf": result.rtf,
            "peak_vram_mb": result.peak_vram_mb,
            "warnings": list(result.warnings),
        }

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
        raw_hints = params.get("archetype_hints")
        archetype_hints = (
            {str(k): str(v) for k, v in raw_hints.items()} if isinstance(raw_hints, dict) else {}
        )

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, f"Design voice request {request_id} cancelled")

        result = self._provider.design_voice(
            DesignVoiceRequest(
                request_id=request_id,
                description=description,
                audition_text=audition_text,
                locale=locale,
                output_wav_path=output_wav_path,
                seed=seed,
                archetype_hints=archetype_hints,
            )
        )
        return {
            "output_wav_path": str(result.output_wav_path),
            "sha256": result.sha256,
            "sample_rate_hz": result.sample_rate_hz,
            "duration_ms": result.duration_ms,
            "reusable_prompt_path": (
                str(result.reusable_prompt_path)
                if result.reusable_prompt_path is not None
                else None
            ),
        }

    def handle_extract_prompt(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        ref_path = Path(self._require_str(params, "reference_audio_path"))
        ref_transcript = str(params.get("reference_transcript", ""))
        out_path = Path(self._require_str(params, "output_prompt_path"))

        if cancel_event.is_set():
            raise WorkerError(E_CANCELLED, "extract_prompt cancelled")

        result = self._provider.extract_prompt(
            ExtractPromptRequest(
                reference_audio_path=ref_path,
                reference_transcript=ref_transcript,
                output_prompt_path=out_path,
            )
        )
        return {
            "reusable_prompt_path": str(result.reusable_prompt_path),
            "sha256": result.sha256,
            "format_version": result.format_version,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synthetic_tts_worker",
        description="Model-free stdio JSON-Lines v1.0 SyntheticTTSWorker",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=list(SUPPORTED_SAMPLE_RATES),
        default=DEFAULT_SAMPLE_RATE_HZ,
        help="Native WAV output sample rate in Hz (24000, 44100, or 48000).",
    )
    parser.add_argument(
        "--engine-id",
        type=str,
        default="synthetic-tts-local",
        help="Advertised engine_id in handshake responses.",
    )
    parser.add_argument(
        "--model-revision",
        type=str,
        default="synthetic-v1",
        help="Advertised model_revision in handshake responses.",
    )
    parser.add_argument(
        "--reusable-prompt",
        action="store_true",
        default=False,
        help="Enable reusable_prompt_extraction capability.",
    )
    parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Optional explicit worker_id.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    worker = SyntheticTTSWorker(
        worker_id=args.worker_id,
        engine_id=args.engine_id,
        model_revision=args.model_revision,
        sample_rate_hz=args.sample_rate,
        reusable_prompt_extraction=bool(args.reusable_prompt),
    )
    return worker.run_stdio()


if __name__ == "__main__":
    sys.exit(main())
