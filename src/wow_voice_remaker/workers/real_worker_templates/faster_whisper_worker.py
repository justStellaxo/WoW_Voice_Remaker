"""Isolated Faster-Whisper recognition for a verified local checkpoint."""

from __future__ import annotations

import argparse
import threading
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from wow_voice_remaker.cookbook.model_files import WHISPER_FILES
from wow_voice_remaker.domain import CapabilitySet, ProviderError, WorkerError
from wow_voice_remaker.workers.protocol import (
    E_INVALID_PARAMS,
    E_MODEL_LOAD,
    E_TRANSCRIPTION_FAILED,
)
from wow_voice_remaker.workers.real_worker_templates.base_worker import BaseStdioWorker
from wow_voice_remaker.workers.real_worker_templates.faster_whisper_asr import (
    FASTER_WHISPER_DEFAULT_MODEL_ID,
    FASTER_WHISPER_DEFAULT_PROVIDER_ID,
    FasterWhisperASRProvider,
    FasterWhisperBackend,
)


class FasterWhisperWorker(BaseStdioWorker):
    def __init__(self, checkpoint: Path, *, worker_id: str) -> None:
        super().__init__(
            worker_id=worker_id,
            engine_id=FASTER_WHISPER_DEFAULT_PROVIDER_ID,
            model_revision=FASTER_WHISPER_DEFAULT_MODEL_ID,
            device="cuda",
            dtype="float16",
        )
        self.checkpoint = checkpoint.resolve()
        self.provider = FasterWhisperASRProvider(
            backend=FasterWhisperBackend(
                model_id=str(self.checkpoint), device=self.device, compute_type=self.dtype
            )
        )

    def get_capabilities(self) -> CapabilitySet:
        return CapabilitySet(
            native_sample_rate_hz=16000,
            supported_languages=(
                "enUS", "deDE", "frFR", "esES", "esMX", "itIT", "ptBR", "ruRU",
                "zhCN", "zhTW", "koKR", "jaJP",
            ),
        )

    def handle_transcribe(
        self, params: dict[str, Any], cancel_event: threading.Event
    ) -> dict[str, Any]:
        path, locale = params.get("audio_path"), params.get("locale")
        if (
            set(params) - {"audio_path", "locale", "job_id"}
            or not isinstance(path, str) or not path or not Path(path).is_file()
            or not isinstance(locale, str) or not locale.strip()
        ):
            raise WorkerError(E_INVALID_PARAMS, "ASR requires a local audio file and locale")
        if any(not (self.checkpoint / name).is_file() for name in WHISPER_FILES):
            raise WorkerError(E_MODEL_LOAD, "The offline Whisper checkpoint is incomplete")
        try:
            return asdict(self.provider.transcribe(Path(path), locale))
        except WorkerError:
            raise
        except ProviderError as exc:
            code = E_TRANSCRIPTION_FAILED if self.provider.is_loaded else E_MODEL_LOAD
            raise WorkerError(code, str(exc)) from exc

    def on_shutdown(self) -> None:
        self.provider.unload()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", default="faster-whisper-asr")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    worker = FasterWhisperWorker(args.checkpoint, worker_id=args.worker_id)
    return worker.run_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
