"""Layer 7 opt-in GPU conformance and RTX 4090 VRAM handoff test suite.

GPU-requiring tests are gated behind ``WOW_VR_ENABLE_GPU_TESTS=1`` (and marked
``@pytest.mark.gpu`` when pytest is available) so CPU-only development hosts and
CI runners never fail or attempt to load neural weights.
"""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GPU_TESTS_ENV_VAR = "WOW_VR_ENABLE_GPU_TESTS"
GPU_WORKERS_ENV_VAR = "WOW_VR_GPU_WORKERS"
GPU_WORKER_COMMANDS_ENV_VAR = "WOW_VR_GPU_WORKER_COMMANDS"
WORKER_VENVS_DIR_ENV_VAR = "WOW_VR_WORKER_VENVS_DIR"

RTX_4090_TOTAL_VRAM_MB = 24_576
DEFAULT_VRAM_CLEANUP_TOLERANCE_MB = 500


@dataclass(frozen=True, slots=True)
class GpuWorkerSpec:
    """Mapping between a Layer 7 worker ID, its recipe ID, and isolated venv defaults."""

    worker_id: str
    recipe_id: str
    venv_dir_name: str
    default_module: str


GPU_WORKER_SPECS: dict[str, GpuWorkerSpec] = {
    "ming3-tts-0.5b": GpuWorkerSpec(
        worker_id="ming3-tts-0.5b",
        recipe_id="ming-3.0-tts-0.5b",
        venv_dir_name="ming3-tts",
        default_module="wow_voice_remaker_worker_ming3",
    ),
    "ming3-tts-tiny": GpuWorkerSpec(
        worker_id="ming3-tts-tiny",
        recipe_id="ming-3.0-tts-tiny",
        venv_dir_name="ming3-tts",
        default_module="wow_voice_remaker_worker_ming3",
    ),
    "voxcpm2": GpuWorkerSpec(
        worker_id="voxcpm2",
        recipe_id="voxcpm2",
        venv_dir_name="voxcpm2",
        default_module="wow_voice_remaker_worker_voxcpm2",
    ),
    "qwen3-tts-1.7b": GpuWorkerSpec(
        worker_id="qwen3-tts-1.7b",
        recipe_id="qwen3-tts-1.7b-base",
        venv_dir_name="qwen3-tts",
        default_module="wow_voice_remaker_worker_qwen3",
    ),
    "moss-tts-local-v1.5": GpuWorkerSpec(
        worker_id="moss-tts-local-v1.5",
        recipe_id="moss-tts-local-v1.5",
        venv_dir_name="moss-tts",
        default_module="wow_voice_remaker_worker_moss",
    ),
    "moss-tts-8b-v1.5": GpuWorkerSpec(
        worker_id="moss-tts-8b-v1.5",
        recipe_id="moss-tts-8b-v1.5",
        venv_dir_name="moss-tts",
        default_module="wow_voice_remaker_worker_moss",
    ),
    "omnivoice": GpuWorkerSpec(
        worker_id="omnivoice",
        recipe_id="omnivoice",
        venv_dir_name="omnivoice",
        default_module="wow_voice_remaker_worker_omnivoice",
    ),
    "fish-drama-3": GpuWorkerSpec(
        worker_id="fish-drama-3",
        recipe_id="fish-audio-drama-3",
        venv_dir_name="fish-drama3",
        default_module="wow_voice_remaker_worker_fish",
    ),
}

SUPPORTED_GPU_WORKERS: tuple[str, ...] = tuple(GPU_WORKER_SPECS.keys())
DEFAULT_GPU_WORKERS: tuple[str, ...] = (
    "ming3-tts-0.5b",
    "ming3-tts-tiny",
    "voxcpm2",
    "qwen3-tts-1.7b",
)


def gpu_tests_enabled() -> bool:
    """Return True iff the user explicitly opted into Layer 7 GPU conformance tests."""
    raw = os.environ.get(GPU_TESTS_ENV_VAR, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def gpu_skip_reason() -> str:
    return (
        f"Layer 7 GPU conformance tests are disabled (set {GPU_TESTS_ENV_VAR}=1 on an "
        "RTX 4090 host with isolated engine venvs to run)."
    )


def mark_gpu(obj: Any) -> Any:
    """Attach ``@pytest.mark.gpu`` metadata when pytest is installed; no-op otherwise."""
    try:
        import pytest  # type: ignore[import-not-found]
    except ImportError:
        return obj
    return pytest.mark.gpu(obj)


def configured_gpu_workers() -> tuple[str, ...]:
    """Return requested GPU worker IDs from ``WOW_VR_GPU_WORKERS`` (validated)."""
    raw = os.environ.get(GPU_WORKERS_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_GPU_WORKERS
    workers: list[str] = []
    for item in raw.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        if cleaned not in GPU_WORKER_SPECS:
            supported = ", ".join(SUPPORTED_GPU_WORKERS)
            raise ValueError(
                f"Unknown GPU worker id {cleaned!r} in {GPU_WORKERS_ENV_VAR}; "
                f"supported: {supported}"
            )
        if cleaned not in workers:
            workers.append(cleaned)
    return tuple(workers)


def _load_worker_command_overrides() -> dict[str, list[str]]:
    raw = os.environ.get(GPU_WORKER_COMMANDS_ENV_VAR, "").strip()
    if not raw:
        return {}
    path_candidate = Path(raw).expanduser()
    if path_candidate.is_file():
        payload = json.loads(path_candidate.read_text(encoding="utf-8"))
    else:
        payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f"{GPU_WORKER_COMMANDS_ENV_VAR} must decode to a JSON object")
    out: dict[str, list[str]] = {}
    for key, val in payload.items():
        if isinstance(val, list) and all(isinstance(part, str) for part in val) and val:
            out[str(key)] = list(val)
        elif isinstance(val, str) and val.strip():
            out[str(key)] = shlex.split(val)
    return out


def resolve_worker_command(worker_id: str) -> list[str] | None:
    """Resolve the subprocess argv command for a configured real GPU worker, if present."""
    if worker_id not in GPU_WORKER_SPECS:
        raise KeyError(f"Unsupported GPU worker id: {worker_id!r}")

    overrides = _load_worker_command_overrides()
    if worker_id in overrides:
        return overrides[worker_id]

    env_suffix = "".join(ch if ch.isalnum() else "_" for ch in worker_id).upper()
    per_worker_cmd = os.environ.get(f"WOW_VR_WORKER_CMD_{env_suffix}", "").strip()
    if per_worker_cmd:
        return shlex.split(per_worker_cmd)

    spec = GPU_WORKER_SPECS[worker_id]
    venvs_root = Path(
        os.environ.get(
            WORKER_VENVS_DIR_ENV_VAR,
            str(Path.home() / ".local" / "share" / "wow-voice-remaker" / "worker-venvs"),
        )
    ).expanduser()
    venv_dir = venvs_root / spec.venv_dir_name
    for rel_python in (Path("bin") / "python", Path("Scripts") / "python.exe"):
        candidate = venv_dir / rel_python
        if candidate.is_file():
            return [str(candidate), "-m", spec.default_module, "--worker-id", worker_id]
    return None


__all__ = [
    "DEFAULT_GPU_WORKERS",
    "DEFAULT_VRAM_CLEANUP_TOLERANCE_MB",
    "GPU_TESTS_ENV_VAR",
    "GPU_WORKERS_ENV_VAR",
    "GPU_WORKER_COMMANDS_ENV_VAR",
    "GPU_WORKER_SPECS",
    "GpuWorkerSpec",
    "RTX_4090_TOTAL_VRAM_MB",
    "SUPPORTED_GPU_WORKERS",
    "WORKER_VENVS_DIR_ENV_VAR",
    "configured_gpu_workers",
    "gpu_skip_reason",
    "gpu_tests_enabled",
    "mark_gpu",
    "resolve_worker_command",
]
