"""Entrypoints for the isolated model environments shipped with the studio."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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
                    str(python), "-m", self.default_module, "--worker-id", self.worker_id,
                    *self.args,
                ]
        return None


BUNDLED_WORKERS = (
    LocalWorkerSpec(
        "ming3-tts-0.5b", "ming-3.0-tts-0.5b", "ming3-tts",
        f"{_MODULES}.ming3_tts_worker", ("--variant", "0.5b"),
    ),
    LocalWorkerSpec(
        "ming3-tts-tiny", "ming-3.0-tts-tiny", "ming3-tts-tiny",
        f"{_MODULES}.ming3_tts_worker", ("--variant", "tiny"),
    ),
    LocalWorkerSpec("voxcpm2", "voxcpm2", "voxcpm2", f"{_MODULES}.voxcpm2_worker"),
    LocalWorkerSpec(
        "qwen3-tts-1.7b", "qwen3-tts-1.7b-base", "qwen3-tts", f"{_MODULES}.qwen3_tts_worker",
    ),
)


def worker_spec(provider_id: str) -> LocalWorkerSpec | None:
    for spec in BUNDLED_WORKERS:
        if provider_id in (spec.worker_id, spec.recipe_id):
            return spec
    return None
