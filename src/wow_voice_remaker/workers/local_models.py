"""Entrypoints for the isolated model environments shipped with the studio."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from wow_voice_remaker.cookbook.downloader import default_models_root
from wow_voice_remaker.cookbook.model_files import (
    WHISPER_RECIPE_ID,
    has_verified_receipt,
    model_directory,
)
from wow_voice_remaker.domain import ConfigError, ModelRecipe
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.gpu_probe import NvidiaSmiGpuProbe
from wow_voice_remaker.workers.supervisor import (
    SubprocessASRProvider,
    SubprocessTTSProvider,
    WorkerSupervisor,
)
from wow_voice_remaker.workers.vram_scheduler import GpuWorkloadKind, VramScheduler

_MODEL_SLOT = Lock()

WORKER_VENVS_DIR_ENV_VAR = "WOW_VR_WORKER_VENVS_DIR"
_MODULES = "wow_voice_remaker.workers.real_worker_templates"


@dataclass(frozen=True, slots=True)
class LocalWorkerSpec:
    worker_id: str
    recipe_id: str
    venv_dir_name: str
    default_module: str
    args: tuple[str, ...] = ()

    def command(self) -> list[str] | None:
        """Locate a worker Python, keeping the venv path even when it is a link."""
        root = os.environ.get(WORKER_VENVS_DIR_ENV_VAR, "").strip()
        parent = (
            Path(root).expanduser().absolute()
            if root
            else Path.home() / ".local" / "share" / "wow-voice-remaker" / "worker-venvs"
        )
        venv = parent / self.venv_dir_name
        for python in (venv / "bin" / "python", venv / "Scripts" / "python.exe"):
            if python.is_file():
                return [
                    str(python),
                    "-m",
                    self.default_module,
                    "--worker-id",
                    self.worker_id,
                    *self.args,
                ]
        return None


ASR_WORKER = LocalWorkerSpec(
    "faster-whisper-asr", WHISPER_RECIPE_ID, "asr-whisper", f"{_MODULES}.faster_whisper_worker"
)

BUNDLED_WORKERS = (
    LocalWorkerSpec(
        "ming3-tts-0.5b",
        "ming-3.0-tts-0.5b",
        "ming3-tts",
        f"{_MODULES}.ming3_tts_worker",
        ("--variant", "0.5b"),
    ),
    LocalWorkerSpec(
        "ming3-tts-tiny",
        "ming-3.0-tts-tiny",
        "ming3-tts-tiny",
        f"{_MODULES}.ming3_tts_worker",
        ("--variant", "tiny"),
    ),
    LocalWorkerSpec("voxcpm2", "voxcpm2", "voxcpm2", f"{_MODULES}.voxcpm2_worker"),
    LocalWorkerSpec(
        "qwen3-tts-1.7b",
        "qwen3-tts-1.7b-base",
        "qwen3-tts",
        f"{_MODULES}.qwen3_tts_worker",
    ),
)


def worker_spec(provider_id: str) -> LocalWorkerSpec | None:
    for spec in BUNDLED_WORKERS:
        if provider_id in (spec.worker_id, spec.recipe_id):
            return spec
    return None


def _installed_folder(root: Path, recipe: ModelRecipe) -> Path:
    if not has_verified_receipt(recipe, root):
        raise ConfigError(f"Install and verify {recipe.id} in the model catalog before use")
    return model_directory(root, recipe, recipe.download_revision or "main")


def _worker_command(spec: LocalWorkerSpec) -> list[str]:
    command = spec.command()
    if not command:
        raise ConfigError(
            f"Missing {spec.venv_dir_name} worker environment. "
            f"Install the studio and its runtime under {WORKER_VENVS_DIR_ENV_VAR}."
        )
    return command


@contextmanager
def local_asr_session(
    registry: RecipeRegistry, *, models_root: Path | None = None, timeout_s: float = 180.0
) -> Iterator[SubprocessASRProvider]:
    """Keep recognition in its own verified environment, after TTS has exited."""
    spec = ASR_WORKER
    recipe = registry.get(spec.recipe_id)
    root = models_root.resolve() if models_root else default_models_root()
    checkpoint = _installed_folder(root, recipe)
    command = [*_worker_command(spec), "--checkpoint", str(checkpoint)]
    with _MODEL_SLOT:
        scheduler = VramScheduler(NvidiaSmiGpuProbe())
        with scheduler.gpu_lease(
            GpuWorkloadKind.ASR,
            workload_id=spec.recipe_id,
            required_vram_mb=math.ceil(recipe.vram_estimate_gb * 1024),
        ), WorkerSupervisor(command, default_timeout_s=timeout_s) as supervisor:
            provider = SubprocessASRProvider(supervisor)
            info = supervisor.handshake_info or {}
            if (
                info.get("worker_id") != spec.worker_id or info.get("device") != "cuda"
                or provider.provider_id != recipe.id
                or provider.model_revision != recipe.model_identifier
            ):
                raise ConfigError("The installed ASR worker reported a different model or device")
            yield provider


@contextmanager
def local_tts_session(
    registry: RecipeRegistry,
    provider_id: str,
    *,
    models_root: Path | None = None,
    timeout_s: float = 180.0,
    needs_voice_design: bool = False,
) -> Iterator[SubprocessTTSProvider]:
    """Start an explicitly requested installed engine and close it on every exit path."""
    spec = worker_spec(provider_id)
    if spec is None:
        raise ConfigError(f"No bundled local worker for {provider_id!r}. Supply a custom worker.")
    recipe = registry.get(spec.recipe_id)
    root = models_root.resolve() if models_root else default_models_root()
    checkpoint = _installed_folder(root, recipe)
    command = _worker_command(spec)
    required_gb = recipe.vram_estimate_gb
    if spec.recipe_id == "qwen3-tts-1.7b-base":
        command.extend(["--base-checkpoint", str(checkpoint)])
        design = registry.get("qwen3-tts-1.7b-voicedesign")
        if needs_voice_design or has_verified_receipt(design, root):
            command.extend(["--voicedesign-checkpoint", str(_installed_folder(root, design))])
            required_gb = max(required_gb, design.vram_estimate_gb)
    else:
        command.extend(["--checkpoint", str(checkpoint)])
    command.extend(["--engine-id", spec.recipe_id, "--model-revision", recipe.model_identifier])

    # The desktop and service may run on different threads in the same process.
    # Hold the slot until the subprocess has exited, including failed handshakes.
    with _MODEL_SLOT:
        scheduler = VramScheduler(NvidiaSmiGpuProbe())
        with scheduler.gpu_lease(
            GpuWorkloadKind.TTS,
            workload_id=spec.recipe_id,
            required_vram_mb=math.ceil(required_gb * 1024),
        ):
            supervisor = WorkerSupervisor(command, default_timeout_s=timeout_s)
            with closing(SubprocessTTSProvider(supervisor)) as provider:
                if (provider.provider_id, provider.model_revision) != (
                    spec.recipe_id,
                    recipe.model_identifier,
                ):
                    raise ConfigError("The installed TTS worker reported a different model")
                yield provider
