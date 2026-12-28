"""Resolve and handshake with packaged worker entrypoints without loading a model."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.gpu_conformance import (
    GPU_WORKER_COMMANDS_ENV_VAR,
    GPU_WORKERS_ENV_VAR,
    WORKER_VENVS_DIR_ENV_VAR,
    configured_gpu_workers,
    resolve_worker_command,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry
from wow_voice_remaker.workers.local_models import BUNDLED_WORKERS, worker_spec
from wow_voice_remaker.workers.supervisor import WorkerSupervisor


class TestPackagedModelCommands(unittest.TestCase):
    def test_isolated_default_commands_start_the_requested_variant(self) -> None:
        registry = RecipeRegistry.load_default()
        with tempfile.TemporaryDirectory() as tmp:
            for spec in BUNDLED_WORKERS:
                # Variants of one engine may share an environment.
                root = Path(tmp) / spec.worker_id
                suffix = "".join(c if c.isalnum() else "_" for c in spec.worker_id).upper()
                env = {
                    WORKER_VENVS_DIR_ENV_VAR: str(root),
                    GPU_WORKER_COMMANDS_ENV_VAR: "",
                    f"WOW_VR_WORKER_CMD_{suffix}": "",
                }
                with self.subTest(worker=spec.worker_id), patch.dict(os.environ, env):
                    self.assertIsNone(resolve_worker_command(spec.worker_id))
                    candidate = root / spec.venv_dir_name / "bin" / "python"
                    candidate.parent.mkdir(parents=True)
                    candidate.touch()
                    cmd = resolve_worker_command(spec.worker_id)
                    assert cmd is not None
                    self.assertEqual(cmd, resolve_worker_command(spec.recipe_id))
                    self.assertEqual(cmd[0], str(candidate))
                    cmd[0] = sys.executable
                    with WorkerSupervisor([*cmd, "--device", "cpu"]) as supervisor:
                        info = supervisor.handshake_info
                        assert info is not None
                        self.assertEqual(worker_spec(info["engine_id"]), spec)
                        recipe = registry.get(spec.recipe_id)
                        self.assertEqual(info["model_revision"], recipe.model_identifier)
                        self.assertEqual(info["device"], "cpu")
                        self.assertEqual(supervisor.health()["active_jobs"], 0)
                    self.assertEqual(supervisor.last_returncode, 0)

    def test_long_json_override_and_recipe_alias(self) -> None:
        command = ["worker", "argument" * 100]
        with patch.dict(os.environ, {
            GPU_WORKER_COMMANDS_ENV_VAR: json.dumps({"ming-3.0-tts-tiny": command}),
            GPU_WORKERS_ENV_VAR: "ming-3.0-tts-tiny,ming3-tts-tiny",
        }):
            self.assertEqual(configured_gpu_workers(), ("ming3-tts-tiny",))
            self.assertEqual(resolve_worker_command("ming3-tts-tiny"), command)
        with patch.dict(os.environ, {GPU_WORKER_COMMANDS_ENV_VAR: '{"voxcpm2": []}'}):
            with self.assertRaises(ValueError):
                resolve_worker_command("voxcpm2")
