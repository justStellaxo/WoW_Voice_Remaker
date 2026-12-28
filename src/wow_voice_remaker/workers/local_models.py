"""Entrypoints for the isolated model environments shipped with the studio."""

from __future__ import annotations

import math
import os
import sqlite3
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from wow_voice_remaker.cookbook.downloader import default_models_root
from wow_voice_remaker.cookbook.model_files import (
    WHISPER_RECIPE_ID,
    has_verified_receipt,
    model_directory,
    model_installation_lock,
)
from wow_voice_remaker.domain import ConfigError, ModelRecipe, WorkerError
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.gpu_probe import NvidiaSmiGpuProbe
from wow_voice_remaker.workers.protocol import E_MODEL_LOAD
from wow_voice_remaker.workers.supervisor import (
    SubprocessASRProvider,
    SubprocessTTSProvider,
    WorkerSupervisor,
)
from wow_voice_remaker.workers.vram_scheduler import GpuWorkloadKind, VramScheduler

WORKER_VENVS_DIR_ENV_VAR = "WOW_VR_WORKER_VENVS_DIR"
_MODULES = "wow_voice_remaker.workers.real_worker_templates"


@dataclass(frozen=True, slots=True)
class LocalWorkerSpec:
    worker_id: str
    recipe_id: str
    venv_dir_name: str
    default_module: str
    args: tuple[str, ...] = ()
    codec_recipe_id: str | None = None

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
    LocalWorkerSpec(
        "moss-tts-local-v1.5",
        "moss-tts-local-v1.5",
        "moss-tts",
        f"{_MODULES}.moss_tts_worker",
        ("--variant", "local"),
        codec_recipe_id="moss-audio-tokenizer-v2",
    ),
    LocalWorkerSpec(
        "moss-tts-8b-v1.5",
        "moss-tts-8b-v1.5",
        "moss-tts",
        f"{_MODULES}.moss_tts_worker",
        ("--variant", "8b"),
        codec_recipe_id="moss-audio-tokenizer",
    ),
    LocalWorkerSpec(
        "moss-voice-generator",
        "moss-voice-generator",
        "moss-tts",
        f"{_MODULES}.moss_tts_worker",
        ("--variant", "voice-generator"),
        codec_recipe_id="moss-audio-tokenizer",
    ),
    LocalWorkerSpec("omnivoice", "omnivoice", "omnivoice", f"{_MODULES}.omnivoice_worker"),
)


def worker_spec(provider_id: str) -> LocalWorkerSpec | None:
    for spec in BUNDLED_WORKERS:
        if provider_id in (spec.worker_id, spec.recipe_id):
            return spec
    return None


def _installed_folder(root: Path, recipe: ModelRecipe, locks: ExitStack) -> Path:
    folder = model_directory(root, recipe, recipe.download_revision or "main")
    if folder.is_dir():
        locks.enter_context(model_installation_lock(folder, reading=True))
    if not has_verified_receipt(recipe, root):
        raise ConfigError(f"Install and verify {recipe.id} in the model catalog before use")
    return folder


def _worker_command(spec: LocalWorkerSpec) -> list[str]:
    command = spec.command()
    if not command:
        raise ConfigError(
            f"Missing {spec.venv_dir_name} worker environment. "
            f"Install the studio and its runtime under {WORKER_VENVS_DIR_ENV_VAR}."
        )
    return command


@contextmanager
def _local_model_slot() -> Iterator[None]:
    """Reserve one slot across Studio and CLI processes, including other projects."""
    # Separate from both project and model directories, which can vary by invocation.
    # SQLite's file lock survives until close and the OS releases it on process exit.
    path = Path.home() / ".cache" / "wow-voice-remaker" / "local-model.sqlite3"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = sqlite3.connect(path, timeout=0, isolation_level=None)
    except (OSError, sqlite3.Error) as exc:
        raise ConfigError("Cannot open the local model lock in the user cache") from exc
    with closing(handle):
        try:
            handle.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise ConfigError(
                    "Local model slot already in use by another Studio or CLI job"
                ) from exc
            raise ConfigError("Cannot reserve the local model slot") from exc
        yield


@contextmanager
def _local_supervisor(
    spec: LocalWorkerSpec, recipe: ModelRecipe, command: list[str],
    *, kind: GpuWorkloadKind, required_gb: float, timeout_s: float,
) -> Iterator[WorkerSupervisor]:
    """Hold the slot from preflight through shutdown, including failed handshakes."""
    expected = {
        "worker_id": spec.worker_id,
        "engine_id": recipe.id,
        "model_revision": recipe.model_identifier,
        "device": "cuda" if kind == GpuWorkloadKind.ASR else "cuda:0",
    }
    with _local_model_slot():
        scheduler = VramScheduler(NvidiaSmiGpuProbe())
        with scheduler.gpu_lease(
            kind, workload_id=spec.recipe_id, required_vram_mb=math.ceil(required_gb * 1024),
        ):
            supervisor = WorkerSupervisor(
                command, default_timeout_s=timeout_s, expected_handshake=expected,
            )
            try:
                supervisor.start_and_handshake()
            except WorkerError as exc:
                if exc.code != E_MODEL_LOAD:
                    raise
                raise ConfigError(exc.message) from exc
            try:
                yield supervisor
            finally:
                supervisor.shutdown()


@contextmanager
def local_asr_session(
    registry: RecipeRegistry, *, models_root: Path | None = None, timeout_s: float = 180.0
) -> Iterator[SubprocessASRProvider]:
    """Keep recognition in its own verified environment, after TTS has exited."""
    spec = ASR_WORKER
    recipe = registry.get(spec.recipe_id)
    root = models_root.resolve() if models_root else default_models_root()
    with ExitStack() as locks:
        checkpoint = _installed_folder(root, recipe, locks)
        command = [*_worker_command(spec), "--checkpoint", str(checkpoint)]
        with _local_supervisor(
            spec, recipe, command, kind=GpuWorkloadKind.ASR,
            required_gb=recipe.vram_estimate_gb, timeout_s=timeout_s,
        ) as supervisor:
            yield SubprocessASRProvider(supervisor)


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
    with ExitStack() as locks:
        checkpoint = _installed_folder(root, recipe, locks)
        command = _worker_command(spec)
        required_gb = recipe.vram_estimate_gb
        if spec.recipe_id == "qwen3-tts-1.7b-base":
            command.extend(["--base-checkpoint", str(checkpoint)])
            design = registry.get("qwen3-tts-1.7b-voicedesign")
            if needs_voice_design or has_verified_receipt(design, root):
                design_folder = _installed_folder(root, design, locks)
                command.extend(["--voicedesign-checkpoint", str(design_folder)])
                required_gb = max(required_gb, design.vram_estimate_gb)
        else:
            command.extend(["--checkpoint", str(checkpoint)])
        if spec.codec_recipe_id is not None:
            # The engine estimate already includes the memory of its codec.
            codec_folder = _installed_folder(root, registry.get(spec.codec_recipe_id), locks)
            command.extend(["--codec-checkpoint", str(codec_folder)])
        command.extend(["--engine-id", spec.recipe_id, "--model-revision", recipe.model_identifier])

        with _local_supervisor(
            spec, recipe, command, kind=GpuWorkloadKind.TTS,
            required_gb=required_gb, timeout_s=timeout_s,
        ) as supervisor:
            yield SubprocessTTSProvider(supervisor)
