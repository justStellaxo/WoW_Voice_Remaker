"""Layer 1 unit tests for concrete local GPU TTS & ASR worker adapters (CPU-only)."""

from __future__ import annotations

import array
import io
import math
import os
import sys
import tempfile
import threading
import types
import unittest
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

from wow_voice_remaker.domain import DeliveryPlan, ProviderError, WorkerError, sha256_file
from wow_voice_remaker.providers.contracts import (
    ASRProvider,
    DesignVoiceRequest,
    ExtractPromptRequest,
    SynthesisRequest,
)
from wow_voice_remaker.qc.text_qc import TextQCAnalyzer
from wow_voice_remaker.workers.gpu_probe import MockGpuProbe
from wow_voice_remaker.workers.protocol import (
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_UNSUPPORTED_CAPABILITY,
    PROTOCOL_VERSION,
    decode_frame,
    encode_frame,
    is_progress_event,
    make_request,
)
from wow_voice_remaker.workers.real_worker_templates import (
    faster_whisper_asr,
    ming3_tts_worker,
    qwen3_tts_worker,
    voxcpm2_worker,
)
from wow_voice_remaker.workers.real_worker_templates.faster_whisper_asr import (
    FasterWhisperASRProvider,
)
from wow_voice_remaker.workers.real_worker_templates.ming3_tts_worker import (
    MING3_0_5B_CHECKPOINT,
    MING3_SAMPLE_RATE_HZ,
    MING3_TINY_CHECKPOINT,
    Ming3TTSBackend,
    Ming3TTSWorker,
)
from wow_voice_remaker.workers.real_worker_templates.qwen3_tts_worker import (
    QWEN3_BASE_CHECKPOINT,
    QWEN3_SAMPLE_RATE_HZ,
    QWEN3_VOICEDESIGN_CHECKPOINT,
    Qwen3TTSBackend,
    Qwen3TTSWorker,
)
from wow_voice_remaker.workers.real_worker_templates.voxcpm2_worker import (
    VOXCPM2_DEFAULT_CHECKPOINT,
    VOXCPM2_SAMPLE_RATE_HZ,
    VoxCPM2Backend,
    VoxCPM2Worker,
)
from wow_voice_remaker.workers.supervisor import WorkerSupervisor


def _write_test_wav(path: Path, sample_rate_hz: int, duration_s: float = 0.5) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(sample_rate_hz * duration_s))
    pcm = array.array("h", [0]) * n_samples
    two_pi = 2.0 * math.pi
    for i in range(n_samples):
        pcm[i] = int(round(math.sin(two_pi * 220.0 * (i / sample_rate_hz)) * 12000.0))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate_hz)
        wav.writeframes(pcm.tobytes())
    return sha256_file(path)


class _FakeCudaOomError(RuntimeError):
    """Simulated CUDA out-of-memory error for CPU unit tests."""


class _InProcessRpcClient:
    """Drives a `BaseStdioWorker` over real OS pipes using stdio JSON-Lines v1.0 framing."""

    def __init__(self, worker_cls: type[Any], **worker_kwargs: Any) -> None:
        self._in_r_fd, self._in_w_fd = os.pipe()
        self._out_r_fd, self._out_w_fd = os.pipe()
        self._worker_stdin = os.fdopen(self._in_r_fd, "rb", buffering=0)
        self._client_stdin = os.fdopen(self._in_w_fd, "wb", buffering=0)
        self._client_stdout = os.fdopen(self._out_r_fd, "rb")
        self._worker_stdout = os.fdopen(self._out_w_fd, "wb", buffering=0)
        self._stderr = io.StringIO()

        self.worker = worker_cls(
            stdin=self._worker_stdin,
            stdout=self._worker_stdout,
            stderr=self._stderr,
            **worker_kwargs,
        )
        self._thread = threading.Thread(target=self.worker.run, daemon=True)
        self._req_seq = 0
        self._shutdown_sent = False
        self.progress_events: list[dict[str, Any]] = []

    def __enter__(self) -> _InProcessRpcClient:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if not self._shutdown_sent and self._thread.is_alive():
                try:
                    self.call("shutdown", {"timeout_s": 1.0})
                except Exception:
                    pass
        finally:
            try:
                self._client_stdin.close()
            except OSError:
                pass
            self._thread.join(timeout=3.0)
            for handle in (self._worker_stdout, self._client_stdout, self._worker_stdin):
                try:
                    handle.close()
                except OSError:
                    pass

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_seq += 1
        req_id = f"rpc-{self._req_seq:04d}"
        if method == "shutdown":
            self._shutdown_sent = True
        self._client_stdin.write(encode_frame(make_request(req_id, method, params or {})))
        self._client_stdin.flush()

        while True:
            raw = self._client_stdout.readline()
            if not raw:
                raise AssertionError(f"Worker EOF waiting for response to {method!r}")
            frame = decode_frame(raw)
            if is_progress_event(frame):
                data = frame.get("data")
                if isinstance(data, dict):
                    self.progress_events.append(data)
                continue
            return frame


class _FakeTorchContext:
    """Temporarily injects a lightweight fake `torch` module into `sys.modules`."""

    def __init__(self) -> None:
        self.empty_cache_calls: int = 0
        self.ipc_collect_calls: int = 0
        self._saved: Any = None

    def __enter__(self) -> _FakeTorchContext:
        self._saved = sys.modules.get("torch")
        fake_torch = types.ModuleType("torch")
        fake_cuda = types.ModuleType("torch.cuda")

        def _empty_cache() -> None:
            self.empty_cache_calls += 1

        def _ipc_collect() -> None:
            self.ipc_collect_calls += 1

        fake_cuda.is_available = lambda: True  # type: ignore[attr-defined]
        fake_cuda.empty_cache = _empty_cache  # type: ignore[attr-defined]
        fake_cuda.ipc_collect = _ipc_collect  # type: ignore[attr-defined]
        fake_cuda.manual_seed_all = lambda _seed: None  # type: ignore[attr-defined]
        fake_cuda.max_memory_allocated = lambda: 4096 * 1024 * 1024  # type: ignore[attr-defined]
        fake_cuda.OutOfMemoryError = _FakeCudaOomError  # type: ignore[attr-defined]
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
        fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
        fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
        fake_torch.manual_seed = lambda _seed: None  # type: ignore[attr-defined]
        sys.modules["torch"] = fake_torch
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._saved is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = self._saved


class _MockQwen3Backend:
    def __init__(self, *, fail_oom: bool = False) -> None:
        self.fail_oom = fail_oom
        self.design_calls: list[dict[str, Any]] = []
        self.extract_calls: list[dict[str, Any]] = []
        self.synth_calls: list[dict[str, Any]] = []
        self.unload_count: int = 0

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]:
        self.design_calls.append(
            {"description": description, "audition_text": audition_text, "locale": locale,
             "seed": seed}
        )
        if self.fail_oom:
            raise _FakeCudaOomError("CUDA out of memory while designing voice")
        sha = _write_test_wav(output_wav_path, QWEN3_SAMPLE_RATE_HZ, 0.5)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": QWEN3_SAMPLE_RATE_HZ,
            "duration_ms": 500,
            "reusable_prompt_path": None,
            "peak_vram_mb": 4600,
        }

    def extract_prompt(
        self,
        *,
        reference_audio_path: Path,
        reference_transcript: str,
        output_prompt_path: Path,
    ) -> dict[str, Any]:
        self.extract_calls.append(
            {
                "reference_audio_path": reference_audio_path,
                "reference_transcript": reference_transcript,
            }
        )
        output_prompt_path.parent.mkdir(parents=True, exist_ok=True)
        output_prompt_path.write_bytes(b"QWEN3-PROMPT-V1:" + reference_transcript.encode("utf-8"))
        return {
            "reusable_prompt_path": str(output_prompt_path),
            "sha256": sha256_file(output_prompt_path),
            "format_version": "1",
        }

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
        self.synth_calls.append(
            {
                "text": text,
                "locale": locale,
                "seed": seed,
                "reusable_prompt_path": reusable_prompt_path,
                "reference_audio_path": reference_audio_path,
                "reference_transcript": reference_transcript,
                "delivery": delivery,
            }
        )
        if self.fail_oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        sha = _write_test_wav(output_wav_path, QWEN3_SAMPLE_RATE_HZ, 0.6)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": QWEN3_SAMPLE_RATE_HZ,
            "channels": 1,
            "duration_ms": 600,
            "peak_vram_mb": 4800,
            "warnings": [],
        }

    def unload(self) -> None:
        self.unload_count += 1


class _MockVoxCPM2Backend:
    def __init__(self, *, fail_oom: bool = False) -> None:
        self.fail_oom = fail_oom
        self.design_calls: list[dict[str, Any]] = []
        self.synth_calls: list[dict[str, Any]] = []
        self.unload_count: int = 0

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]:
        self.design_calls.append(
            {"description": description, "audition_text": audition_text, "locale": locale,
             "seed": seed}
        )
        sha = _write_test_wav(output_wav_path, VOXCPM2_SAMPLE_RATE_HZ, 0.5)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": VOXCPM2_SAMPLE_RATE_HZ,
            "duration_ms": 500,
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
        self.synth_calls.append(
            {
                "text": text,
                "locale": locale,
                "seed": seed,
                "reference_audio_path": reference_audio_path,
                "reference_transcript": reference_transcript,
                "style_instruction": style_instruction,
                "cloning_mode": cloning_mode,
                "delivery": delivery,
            }
        )
        if self.fail_oom:
            raise _FakeCudaOomError("CUDA out of memory in VoxCPM2 diffusion step")
        sha = _write_test_wav(output_wav_path, VOXCPM2_SAMPLE_RATE_HZ, 0.55)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": VOXCPM2_SAMPLE_RATE_HZ,
            "channels": 1,
            "duration_ms": 550,
            "peak_vram_mb": 8100,
        }

    def unload(self) -> None:
        self.unload_count += 1


class _MockMing3Backend:
    def __init__(self, *, fail_oom: bool = False) -> None:
        self.fail_oom = fail_oom
        self.design_calls: list[dict[str, Any]] = []
        self.synth_calls: list[dict[str, Any]] = []
        self.unload_count: int = 0

    def design_voice(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str,
        seed: int,
        output_wav_path: Path,
    ) -> dict[str, Any]:
        self.design_calls.append(
            {"description": description, "audition_text": audition_text, "locale": locale,
             "seed": seed}
        )
        sha = _write_test_wav(output_wav_path, MING3_SAMPLE_RATE_HZ, 0.5)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": MING3_SAMPLE_RATE_HZ,
            "duration_ms": 500,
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
        delivery: DeliveryPlan | None = None,
    ) -> dict[str, Any]:
        self.synth_calls.append(
            {
                "text": text,
                "locale": locale,
                "seed": seed,
                "reference_audio_path": reference_audio_path,
                "reference_transcript": reference_transcript,
                "delivery": delivery,
            }
        )
        if self.fail_oom:
            raise RuntimeError("CUDA error: out of memory in Ming-3.0-tts")
        sha = _write_test_wav(output_wav_path, MING3_SAMPLE_RATE_HZ, 0.5)
        return {
            "output_wav_path": str(output_wav_path),
            "sha256": sha,
            "sample_rate_hz": MING3_SAMPLE_RATE_HZ,
            "channels": 1,
            "duration_ms": 500,
            "peak_vram_mb": 3600,
        }

    def unload(self) -> None:
        self.unload_count += 1


class _FakeWhisperSegment:
    def __init__(
        self,
        start: float,
        end: float,
        text: str,
        avg_logprob: float,
        no_speech_prob: float = 0.02,
    ) -> None:
        self.start = start
        self.end = end
        self.text = text
        self.avg_logprob = avg_logprob
        self.no_speech_prob = no_speech_prob


class _MockWhisperModel:
    def __init__(self, *, fail_oom: bool = False) -> None:
        self.fail_oom = fail_oom
        self.calls: list[dict[str, Any]] = []

    def transcribe(
        self,
        audio_path: str,
        *,
        language: str | None = None,
        initial_prompt: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> tuple[list[_FakeWhisperSegment], dict[str, Any]]:
        self.calls.append(
            {
                "audio_path": audio_path,
                "language": language,
                "initial_prompt": initial_prompt,
                "beam_size": beam_size,
                "vad_filter": vad_filter,
            }
        )
        if self.fail_oom:
            raise _FakeCudaOomError("CUDA out of memory during Whisper decode")
        segs = [
            _FakeWhisperSegment(0.0, 1.25, " Greetings, traveler. ", -0.10, 0.01),
            _FakeWhisperSegment(1.25, 2.80, " Watch the eastern ridge. ", -0.20, 0.03),
        ]
        return segs, {"language": language or "en"}


class TestStdlibImportPurity(unittest.TestCase):
    def test_no_ml_packages_imported_at_module_load(self) -> None:
        _ = (qwen3_tts_worker, voxcpm2_worker, ming3_tts_worker, faster_whisper_asr)
        for forbidden in (
            "torch",
            "qwen_tts",
            "voxcpm",
            "transformers",
            "soundfile",
            "faster_whisper",
        ):
            self.assertNotIn(
                forbidden,
                sys.modules,
                f"ML dependency {forbidden!r} must NOT be imported at module load time",
            )


class TestQwen3TTSWorkerAdapter(unittest.TestCase):
    def test_seed_is_set_after_cold_model_load_and_before_inference(self) -> None:
        backend = Qwen3TTSBackend()
        calls = []

        def generate(**_kwargs: Any) -> tuple[list[list[float]], int]:
            calls.append("generate")
            return [[0.1, -0.1] * 1200], 24000

        def load(_checkpoint: str) -> Any:
            calls.append("load")
            return types.SimpleNamespace(
                generate_voice_design=generate, generate_voice_clone=generate
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            _FakeTorchContext(),
            patch.object(sys.modules["torch"], "manual_seed", side_effect=calls.append),
            patch.object(backend, "_load_model", side_effect=load),
        ):
            for idx, ref in enumerate((None, Path(tmp) / "0.wav", Path(tmp) / "0.wav")):
                backend.synthesize(
                    text="Test.", locale="enUS", seed=idx, output_wav_path=Path(tmp) / f"{idx}.wav",
                    delivery=DeliveryPlan(instruction="Calm"), reference_audio_path=ref,
                )
            backend.unload()
        self.assertEqual(calls, ["load", 0, "generate", "load", 1, "generate", 2, "generate"])

    def test_rpc_lifecycle_design_extract_synthesize_and_shutdown(self) -> None:
        backend = _MockQwen3Backend()
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=4600)

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            root = Path(tmp)
            with _InProcessRpcClient(
                Qwen3TTSWorker,
                backend=backend,
                gpu_probe=probe,
            ) as client:
                hs = client.call("handshake", {"expected_protocol": PROTOCOL_VERSION})
                self.assertTrue(hs["ok"])
                self.assertEqual(hs["result"]["engine_id"], "qwen3-tts-1.7b")
                self.assertEqual(hs["result"]["model_revision"], QWEN3_BASE_CHECKPOINT)

                health = client.call("health")
                self.assertTrue(health["ok"])
                self.assertEqual(health["result"]["vram_used_mb"], 4600)
                self.assertEqual(health["result"]["vram_free_mb"], 24576 - 4600)

                caps = client.call("capabilities")
                self.assertTrue(caps["ok"])
                c = caps["result"]
                self.assertEqual(c["native_sample_rate_hz"], 24000)
                self.assertTrue(c["voice_cloning"])
                self.assertTrue(c["voice_design"])
                self.assertTrue(c["reusable_prompt_extraction"])
                self.assertTrue(c["instruction_style_control"])
                self.assertTrue(c["multilingual_synthesis"])
                self.assertTrue(c["deterministic_seed"])

                # 1. design_voice
                design_wav = root / "audition.wav"
                d_resp = client.call(
                    "design_voice",
                    {
                        "request_id": "d-01",
                        "description": "Weathered highland sentinel with steady baritone",
                        "audition_text": "Stand watch along the northern ridge.",
                        "locale": "enUS",
                        "output_wav_path": str(design_wav),
                        "seed": 77,
                    },
                )
                self.assertTrue(d_resp["ok"])
                self.assertTrue(design_wav.is_file())
                self.assertEqual(d_resp["result"]["sample_rate_hz"], 24000)
                self.assertEqual(d_resp["result"]["sha256"], sha256_file(design_wav))

                # 2. extract_prompt
                prompt_path = root / "sentinel.prompt.pt"
                e_resp = client.call(
                    "extract_prompt",
                    {
                        "reference_audio_path": str(design_wav),
                        "reference_transcript": "Stand watch along the northern ridge.",
                        "output_prompt_path": str(prompt_path),
                    },
                )
                self.assertTrue(e_resp["ok"])
                self.assertTrue(prompt_path.is_file())
                self.assertEqual(e_resp["result"]["sha256"], sha256_file(prompt_path))
                self.assertEqual(e_resp["result"]["format_version"], "1")

                # 3. synthesize via reusable_prompt_path
                out_wav_1 = root / "line_1.wav"
                s1 = client.call(
                    "synthesize",
                    {
                        "job_id": "j-01",
                        "text": "The beacon fires must stay lit until dawn.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-sentinel",
                        "output_wav_path": str(out_wav_1),
                        "reusable_prompt_path": str(prompt_path),
                        "seed": 42,
                    },
                )
                self.assertTrue(s1["ok"])
                self.assertTrue(out_wav_1.is_file())
                self.assertEqual(s1["result"]["sample_rate_hz"], 24000)
                self.assertEqual(s1["result"]["peak_vram_mb"], 4800)
                self.assertEqual(backend.synth_calls[0]["reusable_prompt_path"], prompt_path)
                self.assertEqual(backend.synth_calls[0]["seed"], 42)

                # 4. synthesize via reference_audio_path + transcript
                out_wav_2 = root / "line_2.wav"
                s2 = client.call(
                    "synthesize",
                    {
                        "job_id": "j-02",
                        "text": "Report any movement beyond Osthaven.",
                        "locale": "deDE",
                        "voice_profile_id": "vp-sentinel",
                        "output_wav_path": str(out_wav_2),
                        "reference_audio_path": str(design_wav),
                        "reference_transcript": "Stand watch along the northern ridge.",
                        "seed": 99,
                    },
                )
                self.assertTrue(s2["ok"])
                self.assertEqual(backend.synth_calls[1]["reference_audio_path"], design_wav)
                self.assertEqual(backend.synth_calls[1]["locale"], "deDE")

                # 5. missing prompt/ref/instruction -> E_INVALID_PARAMS
                bad = client.call(
                    "synthesize",
                    {
                        "job_id": "j-bad",
                        "text": "Missing reference.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-sentinel",
                        "output_wav_path": str(root / "bad.wav"),
                    },
                )
                self.assertFalse(bad["ok"])
                self.assertEqual(bad["error"]["code"], E_INVALID_PARAMS)

                # 6. shutdown cleans up model & CUDA cache once
                sh = client.call("shutdown", {"timeout_s": 1.0})
                self.assertTrue(sh["ok"])

            self.assertEqual(backend.unload_count, 1)
            self.assertGreaterEqual(fake_torch.empty_cache_calls, 1)
            self.assertEqual(
                client.worker.voicedesign_checkpoint, QWEN3_VOICEDESIGN_CHECKPOINT
            )

    def test_cuda_oom_mapped_to_retryable_e_cuda_oom(self) -> None:
        backend = _MockQwen3Backend(fail_oom=True)
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=24200)

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            root = Path(tmp)
            ref_wav = root / "ref.wav"
            _write_test_wav(ref_wav, QWEN3_SAMPLE_RATE_HZ, 0.4)

            with _InProcessRpcClient(
                Qwen3TTSWorker,
                backend=backend,
                gpu_probe=probe,
            ) as client:
                resp = client.call(
                    "synthesize",
                    {
                        "job_id": "j-oom",
                        "text": "Trigger OOM.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-1",
                        "reference_audio_path": str(ref_wav),
                        "output_wav_path": str(root / "oom.wav"),
                    },
                )
                self.assertFalse(resp["ok"])
                self.assertEqual(resp["error"]["code"], E_CUDA_OOM)
                self.assertTrue(resp["error"]["retryable"])
                self.assertEqual(resp["error"]["details"]["vram_used_mb"], 24200)
                self.assertGreaterEqual(fake_torch.empty_cache_calls, 1)


class TestVoxCPM2WorkerAdapter(unittest.TestCase):
    def test_48khz_cloning_modes_unsupported_extract_and_oom(self) -> None:
        backend = _MockVoxCPM2Backend()
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=8000)

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            root = Path(tmp)
            with _InProcessRpcClient(
                VoxCPM2Worker,
                backend=backend,
                gpu_probe=probe,
            ) as client:
                hs = client.call("handshake", {"expected_protocol": PROTOCOL_VERSION})
                self.assertTrue(hs["ok"])
                self.assertEqual(hs["result"]["engine_id"], "voxcpm2")
                self.assertEqual(hs["result"]["model_revision"], VOXCPM2_DEFAULT_CHECKPOINT)

                caps = client.call("capabilities")["result"]
                self.assertEqual(caps["native_sample_rate_hz"], 48000)
                self.assertTrue(caps["voice_design"])
                self.assertTrue(caps["voice_cloning"])
                self.assertTrue(caps["instruction_style_control"])
                self.assertTrue(caps["multilingual_synthesis"])
                self.assertTrue(caps["deterministic_seed"])
                self.assertFalse(caps["reusable_prompt_extraction"])

                design_wav = root / "vox_design.wav"
                d_resp = client.call(
                    "design_voice",
                    {
                        "request_id": "vd-1",
                        "description": "Calm resonant scholar",
                        "audition_text": "Ancient runes glow along the archway.",
                        "locale": "enUS",
                        "output_wav_path": str(design_wav),
                        "seed": 12,
                    },
                )
                self.assertTrue(d_resp["ok"])
                self.assertEqual(d_resp["result"]["sample_rate_hz"], 48000)

                # Ultimate Cloning (reference + transcript, neutral delivery)
                s_ult = client.call(
                    "synthesize",
                    {
                        "job_id": "v-ult",
                        "text": "Read the inscription carefully.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-scholar",
                        "reference_audio_path": str(design_wav),
                        "reference_transcript": "Ancient runes glow along the archway.",
                        "output_wav_path": str(root / "ult.wav"),
                    },
                )
                self.assertTrue(s_ult["ok"])
                self.assertEqual(s_ult["result"]["sample_rate_hz"], 48000)
                self.assertEqual(backend.synth_calls[0]["cloning_mode"], "ultimate_cloning")

                # Controllable Cloning (reference + style instruction)
                s_ctrl = client.call(
                    "synthesize",
                    {
                        "job_id": "v-ctrl",
                        "text": "Stand back from the brazier!",
                        "locale": "enUS",
                        "voice_profile_id": "vp-scholar",
                        "reference_audio_path": str(design_wav),
                        "delivery": {"style": "urgent", "instruction": "urgent warning tone"},
                        "output_wav_path": str(root / "ctrl.wav"),
                    },
                )
                self.assertTrue(s_ctrl["ok"])
                self.assertEqual(backend.synth_calls[1]["cloning_mode"], "controllable_cloning")
                self.assertIn("urgent warning tone", backend.synth_calls[1]["style_instruction"])

                # extract_prompt must truthfully return E_UNSUPPORTED_CAPABILITY
                ep = client.call(
                    "extract_prompt",
                    {
                        "reference_audio_path": str(design_wav),
                        "reference_transcript": "Ancient runes.",
                        "output_prompt_path": str(root / "nope.bin"),
                    },
                )
                self.assertFalse(ep["ok"])
                self.assertEqual(ep["error"]["code"], E_UNSUPPORTED_CAPABILITY)

                # CUDA OOM
                backend.fail_oom = True
                oom_resp = client.call(
                    "synthesize",
                    {
                        "job_id": "v-oom",
                        "text": "OOM line.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-scholar",
                        "output_wav_path": str(root / "oom.wav"),
                    },
                )
                self.assertFalse(oom_resp["ok"])
                self.assertEqual(oom_resp["error"]["code"], E_CUDA_OOM)
                self.assertTrue(oom_resp["error"]["retryable"])

                client.call("shutdown", {"timeout_s": 1.0})

            self.assertEqual(backend.unload_count, 1)
            self.assertGreaterEqual(fake_torch.empty_cache_calls, 2)


class TestMing3TTSWorkerAdapter(unittest.TestCase):
    def test_variants_44100_paralinguistic_tags_and_cleanup(self) -> None:
        backend_05b = _MockMing3Backend()
        probe = MockGpuProbe(vram_total_mb=24576, vram_used_mb=3500)

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            root = Path(tmp)
            with _InProcessRpcClient(
                Ming3TTSWorker,
                variant="0.5b",
                backend=backend_05b,
                gpu_probe=probe,
            ) as client:
                hs = client.call("handshake", {"expected_protocol": PROTOCOL_VERSION})["result"]
                self.assertEqual(hs["engine_id"], "ming-3.0-tts-0.5b")
                self.assertEqual(hs["model_revision"], MING3_0_5B_CHECKPOINT)
                self.assertEqual(hs["dtype"], "bfloat16")

                caps = client.call("capabilities")["result"]
                self.assertEqual(caps["native_sample_rate_hz"], 44100)
                self.assertTrue(caps["voice_design"])
                self.assertTrue(caps["voice_cloning"])
                self.assertTrue(caps["instruction_style_control"])
                self.assertTrue(caps["inline_paralinguistic_tags"])
                self.assertTrue(caps["deterministic_seed"])
                self.assertFalse(caps["reusable_prompt_extraction"])
                self.assertFalse(caps["multi_speaker"])

                design_wav = root / "ming_design.wav"
                d_resp = client.call(
                    "design_voice",
                    {
                        "request_id": "m-d1",
                        "description": "Warm tavern keeper with lively cadence",
                        "audition_text": "[Chuckle] Pull up a chair by the hearth.",
                        "locale": "enUS",
                        "output_wav_path": str(design_wav),
                        "seed": 5,
                    },
                )
                self.assertTrue(d_resp["ok"])
                self.assertEqual(d_resp["result"]["sample_rate_hz"], 44100)

                s_resp = client.call(
                    "synthesize",
                    {
                        "job_id": "m-1",
                        "text": "[Sigh] Winter came early to the highlands.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-keeper",
                        "reference_audio_path": str(design_wav),
                        "delivery": {"style": "sad", "pace": 0.9, "energy": 0.4},
                        "output_wav_path": str(root / "ming_line.wav"),
                        "seed": 9,
                    },
                )
                self.assertTrue(s_resp["ok"])
                self.assertEqual(s_resp["result"]["sample_rate_hz"], 44100)
                self.assertIn("[Sigh]", backend_05b.synth_calls[0]["text"])
                self.assertEqual(backend_05b.synth_calls[0]["delivery"].style, "sad")

                # OOM check
                backend_05b.fail_oom = True
                oom = client.call(
                    "synthesize",
                    {
                        "job_id": "m-oom",
                        "text": "Out of memory.",
                        "locale": "enUS",
                        "voice_profile_id": "vp-keeper",
                        "output_wav_path": str(root / "oom.wav"),
                    },
                )
                self.assertFalse(oom["ok"])
                self.assertEqual(oom["error"]["code"], E_CUDA_OOM)
                self.assertTrue(oom["error"]["retryable"])

                client.call("shutdown", {"timeout_s": 1.0})

            self.assertEqual(backend_05b.unload_count, 1)
            self.assertGreaterEqual(fake_torch.empty_cache_calls, 2)

        # Tiny BF16 MoE variant checks
        backend_tiny = _MockMing3Backend()
        tiny_worker = Ming3TTSWorker(variant="tiny", backend=backend_tiny, gpu_probe=probe)
        self.assertEqual(tiny_worker.engine_id, "ming-3.0-tts-tiny")
        self.assertEqual(tiny_worker.model_revision, MING3_TINY_CHECKPOINT)
        self.assertEqual(tiny_worker.dtype, "bfloat16")
        tiny_caps = tiny_worker.get_capabilities()
        self.assertTrue(tiny_caps.multi_speaker)
        self.assertTrue(tiny_caps.inline_paralinguistic_tags)
        self.assertEqual(tiny_caps.native_sample_rate_hz, 44100)


class TestWorkerSupervisorRealSubprocessProtocol(unittest.TestCase):
    """Spawns each concrete adapter module via WorkerSupervisor to verify protocol parity."""

    def test_supervisor_handshake_capabilities_and_shutdown_all_three_workers(self) -> None:
        specs = (
            (
                "wow_voice_remaker.workers.real_worker_templates.qwen3_tts_worker",
                "qwen3-tts-1.7b",
                24000,
                True,
            ),
            (
                "wow_voice_remaker.workers.real_worker_templates.voxcpm2_worker",
                "voxcpm2",
                48000,
                False,
            ),
            (
                "wow_voice_remaker.workers.real_worker_templates.ming3_tts_worker",
                "ming-3.0-tts-0.5b",
                44100,
                False,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            dummy_wav = Path(tmp) / "ref.wav"
            _write_test_wav(dummy_wav, 24000, 0.25)

            for module_name, expected_engine, expected_sr, supports_prompt in specs:
                with self.subTest(module=module_name):
                    cmd = [sys.executable, "-m", module_name, "--device", "cpu"]
                    sup = WorkerSupervisor(cmd, default_timeout_s=10.0)
                    with sup:
                        hs = sup.handshake_info
                        assert hs is not None
                        self.assertEqual(hs["protocol_version"], PROTOCOL_VERSION)
                        self.assertEqual(hs["engine_id"], expected_engine)
                        self.assertEqual(hs["device"], "cpu")

                        health = sup.health()
                        self.assertEqual(health["status"], "ok")
                        self.assertEqual(health["active_jobs"], 0)

                        caps = sup.capabilities()
                        self.assertEqual(caps.native_sample_rate_hz, expected_sr)
                        self.assertEqual(caps.reusable_prompt_extraction, supports_prompt)

                        if not supports_prompt:
                            with self.assertRaises(WorkerError) as err_ctx:
                                sup.extract_prompt(
                                    ExtractPromptRequest(
                                        reference_audio_path=dummy_wav,
                                        reference_transcript="Hello.",
                                        output_prompt_path=Path(tmp) / "out.bin",
                                    )
                                )
                            self.assertEqual(err_ctx.exception.code, E_UNSUPPORTED_CAPABILITY)

                    self.assertFalse(sup.is_running)
                    self.assertEqual(sup.last_returncode, 0)


class TestFasterWhisperASRProvider(unittest.TestCase):
    def test_qc_uses_only_installed_audio_model_and_withholds_expected_answer(self) -> None:
        model = _MockWhisperModel()

        def create(name: str, *, device: str, compute_type: str, local_files_only: bool):
            self.assertEqual(name, "dropbox-dash/faster-whisper-large-v3-turbo")
            self.assertTrue(local_files_only)
            return model

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=create)}),
            FasterWhisperASRProvider() as asr,
        ):
            wav = Path(tmp) / "test.wav"
            _write_test_wav(wav, 16000, 0.3)
            report = TextQCAnalyzer(asr).analyze(wav, "Totally different words.")
            self.assertIsNone(model.calls[0]["initial_prompt"])
            self.assertIs(model.calls[0]["vad_filter"], False)
            self.assertGreater(report.wer, 0)

    def test_lazy_load_transcribe_segments_confidence_and_unload(self) -> None:
        created_models: list[_MockWhisperModel] = []

        def _factory(model_id: str, *, device: str, compute_type: str) -> _MockWhisperModel:
            self.assertEqual(model_id, "dropbox-dash/faster-whisper-large-v3-turbo")
            self.assertEqual(device, "cuda")
            self.assertEqual(compute_type, "float16")
            m = _MockWhisperModel()
            created_models.append(m)
            return m

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            wav_path = Path(tmp) / "sample.wav"
            _write_test_wav(wav_path, 16000, 1.0)

            asr = FasterWhisperASRProvider(model_factory=_factory)
            self.assertIsInstance(asr, ASRProvider)
            self.assertFalse(asr.is_loaded)
            self.assertEqual(len(created_models), 0)

            transcript = asr.transcribe(
                wav_path,
                "enUS",
                reference_text_hint="Greetings, traveler.",
            )
            self.assertTrue(asr.is_loaded)
            self.assertEqual(len(created_models), 1)
            self.assertEqual(transcript.text, "Greetings, traveler. Watch the eastern ridge.")
            self.assertEqual(transcript.locale, "enUS")
            self.assertEqual(transcript.model_id, "dropbox-dash/faster-whisper-large-v3-turbo")
            self.assertEqual(len(transcript.segments), 2)
            self.assertEqual(transcript.segments[0]["start_ms"], 0)
            self.assertEqual(transcript.segments[0]["end_ms"], 1250)
            self.assertEqual(transcript.segments[1]["start_ms"], 1250)
            self.assertEqual(transcript.segments[1]["end_ms"], 2800)

            expected_avg = round((math.exp(-0.10) + math.exp(-0.20)) / 2.0, 4)
            self.assertAlmostEqual(transcript.confidence, expected_avg, places=3)
            self.assertEqual(created_models[0].calls[0]["language"], "en")
            self.assertEqual(
                created_models[0].calls[0]["initial_prompt"], "Greetings, traveler."
            )

            # Unload frees model and invokes torch.cuda.empty_cache()
            asr.unload()
            self.assertFalse(asr.is_loaded)
            self.assertGreaterEqual(fake_torch.empty_cache_calls, 1)

    def test_missing_file_and_cuda_oom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext():
            asr_ok = FasterWhisperASRProvider(
                model_factory=lambda *a, **kw: _MockWhisperModel()
            )
            with self.assertRaises(ProviderError):
                asr_ok.transcribe(Path(tmp) / "missing.wav", "enUS")

            wav_path = Path(tmp) / "oom.wav"
            _write_test_wav(wav_path, 16000, 0.5)
            asr_oom = FasterWhisperASRProvider(
                model_factory=lambda *a, **kw: _MockWhisperModel(fail_oom=True)
            )
            with self.assertRaises(WorkerError) as err_ctx:
                asr_oom.transcribe(wav_path, "deDE")
            self.assertEqual(err_ctx.exception.code, E_CUDA_OOM)
            self.assertTrue(err_ctx.exception.retryable)

    def test_context_manager_unloads_on_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ctx.wav"
            _write_test_wav(wav_path, 16000, 0.4)
            with FasterWhisperASRProvider(
                model_factory=lambda *a, **kw: _MockWhisperModel()
            ) as asr:
                asr.transcribe(wav_path, "frFR")
                self.assertTrue(asr.is_loaded)
            self.assertFalse(asr.is_loaded)


class TestLazyProductionBackendsWithStubbedModules(unittest.TestCase):
    """Verifies real backend adapters lazily bind upstream APIs and release GPU memory."""

    @patch.dict(sys.modules, {
        "torch": None, "faster_whisper": None, "qwen_tts": None, "ming_tts": None,
        "ming_tiny": None, "voxcpm": None,
    })
    def test_missing_ml_packages_raise_clean_load_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_wav = Path(tmp) / "missing.wav"
            with self.assertRaises(WorkerError) as q_err:
                Qwen3TTSBackend().design_voice(
                    description="calm",
                    audition_text="Hello.",
                    locale="enUS",
                    seed=1,
                    output_wav_path=out_wav,
                )
            self.assertEqual(q_err.exception.code, E_MODEL_LOAD)

            with self.assertRaises(WorkerError) as v_err:
                VoxCPM2Backend().design_voice(
                    description="calm",
                    audition_text="Hello.",
                    locale="enUS",
                    seed=1,
                    output_wav_path=out_wav,
                )
            self.assertEqual(v_err.exception.code, E_MODEL_LOAD)

            with self.assertRaises(WorkerError) as m_err:
                Ming3TTSBackend().design_voice(
                    description="calm",
                    audition_text="Hello.",
                    locale="enUS",
                    seed=1,
                    output_wav_path=out_wav,
                )
            self.assertEqual(m_err.exception.code, E_MODEL_LOAD)

            dummy_wav = Path(tmp) / "in.wav"
            _write_test_wav(dummy_wav, 16000, 0.2)
            with self.assertRaises(ProviderError):
                FasterWhisperASRProvider().transcribe(dummy_wav, "enUS")

    def test_qwen3_voxcpm2_ming3_lazy_backends_roundtrip_and_unload(self) -> None:
        loaded_checkpoints: list[str] = []
        samples_24k = [0.25 * math.sin(2.0 * math.pi * 220.0 * (i / 24000)) for i in range(6000)]
        samples_48k = [0.25 * math.sin(2.0 * math.pi * 220.0 * (i / 48000)) for i in range(12000)]
        samples_44k = [0.25 * math.sin(2.0 * math.pi * 220.0 * (i / 44100)) for i in range(11025)]

        class _FakeQwenModel:
            @classmethod
            def from_pretrained(cls, ckpt: str, **_kw: Any) -> _FakeQwenModel:
                if _kw.get("local_files_only") is not True:
                    raise AssertionError("Qwen should use the existing weights")
                loaded_checkpoints.append(ckpt)
                return cls()

            def generate_voice_design(self, **_kw: Any) -> tuple[list[list[float]], int]:
                return ([samples_24k], 24000)

            def create_voice_clone_prompt(self, **_kw: Any) -> dict[str, str]:
                return {"spk": "vec"}

            def generate_voice_clone(self, **_kw: Any) -> tuple[list[list[float]], int]:
                return ([samples_24k], 24000)

        class _FakeVoxModel:
            tts_model = types.SimpleNamespace(sample_rate=48000)

            @classmethod
            def from_pretrained(
                cls, ckpt: str, *, device: str, load_denoiser: bool, local_files_only: bool
            ) -> _FakeVoxModel:
                if device != "cuda:0" or load_denoiser or not local_files_only:
                    raise AssertionError("Unexpected device or auxiliary model download")
                loaded_checkpoints.append(ckpt)
                return cls()

            def generate(self, **_kw: Any) -> list[float]:
                return samples_48k

        class _FakeMingModel:
            sample_rate = 44100

            def __init__(self, ckpt: str, *, device: str, text_normalization: bool) -> None:
                loaded_checkpoints.append(ckpt)

            def synthesize(
                self, *, task: str, text: str, instruction: str, prompt_wav_path: str | None,
                use_spk_emb: bool, use_zero_spk_emb: bool,
            ) -> list[float]:
                return samples_44k

        fake_qwen_mod = types.ModuleType("qwen_tts")
        fake_qwen_mod.Qwen3TTSModel = _FakeQwenModel  # type: ignore[attr-defined]
        fake_vox_mod = types.ModuleType("voxcpm")
        fake_vox_mod.VoxCPM = _FakeVoxModel  # type: ignore[attr-defined]
        fake_ming_mod = types.ModuleType("ming_tts")
        fake_ming_mod.MingTTS = _FakeMingModel  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp, _FakeTorchContext() as fake_torch:
            root = Path(tmp)
            sys.modules["qwen_tts"] = fake_qwen_mod
            sys.modules["voxcpm"] = fake_vox_mod
            sys.modules["ming_tts"] = fake_ming_mod
            try:
                qb = Qwen3TTSBackend()
                q_wav = root / "q_design.wav"
                q_d = qb.design_voice(
                    description="calm",
                    audition_text="Hold fast.",
                    locale="enUS",
                    seed=1,
                    output_wav_path=q_wav,
                )
                self.assertEqual(q_d["sample_rate_hz"], 24000)
                q_out = root / "q_line.wav"
                q_s = qb.synthesize(
                    text="March at dawn.",
                    locale="enUS",
                    seed=2,
                    output_wav_path=q_out,
                    reference_audio_path=q_wav,
                    reference_transcript="Hold fast.",
                )
                self.assertEqual(q_s["sample_rate_hz"], 24000)
                qb.unload()

                vb = VoxCPM2Backend()
                v_out = root / "v_line.wav"
                v_s = vb.synthesize(
                    text="Stand ready.",
                    locale="enUS",
                    seed=3,
                    output_wav_path=v_out,
                    reference_audio_path=q_wav,
                    reference_transcript="Hold fast.",
                    cloning_mode="ultimate_cloning",
                )
                self.assertEqual(v_s["sample_rate_hz"], 48000)
                vb.unload()

                mb = Ming3TTSBackend(checkpoint=MING3_0_5B_CHECKPOINT, dtype="bfloat16")
                m_out = root / "m_line.wav"
                m_s = mb.synthesize(
                    text="[Sigh] Watch the ridge.",
                    locale="enUS",
                    seed=4,
                    output_wav_path=m_out,
                )
                self.assertEqual(m_s["sample_rate_hz"], 44100)
                mb.unload()
            finally:
                for mod_name in ("qwen_tts", "voxcpm", "ming_tts"):
                    sys.modules.pop(mod_name, None)

            self.assertIn(QWEN3_VOICEDESIGN_CHECKPOINT, loaded_checkpoints)
            self.assertIn(QWEN3_BASE_CHECKPOINT, loaded_checkpoints)
            self.assertIn(VOXCPM2_DEFAULT_CHECKPOINT, loaded_checkpoints)
            self.assertIn(MING3_0_5B_CHECKPOINT, loaded_checkpoints)
            self.assertGreaterEqual(fake_torch.empty_cache_calls, 4)


# Ensure DesignVoiceRequest / SynthesisRequest contracts remain importable & usable
_CONTRACT_SMOKE = (DesignVoiceRequest, SynthesisRequest)


if __name__ == "__main__":
    unittest.main()
