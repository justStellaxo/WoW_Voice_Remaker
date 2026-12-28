"""Layer 1 unit tests for config paths, system doctor, WoW discovery, and base CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import make_fake_wow_install, run_cli_capture, temp_dir, temp_workspace
from wow_voice_remaker.config import (
    NO_GPU_STATUS,
    ProjectPaths,
    discover_wow_installations,
    load_project_config,
    run_doctor,
)
from wow_voice_remaker.domain import DynamicVarPolicy, GameFlavor


class TestConfigAndDoctor(unittest.TestCase):
    def test_project_paths_ensure_directories(self) -> None:
        with temp_workspace() as paths:
            for directory in (
                paths.root,
                paths.logs_dir,
                paths.data_dir,
                paths.raw_dir,
                paths.references_dir,
                paths.cache_dir,
                paths.masters_dir,
                paths.delivery_dir,
                paths.staging_dir,
                paths.exports_dir,
            ):
                self.assertTrue(directory.is_dir(), f"Missing workspace dir: {directory}")
            self.assertEqual(paths.db_path, paths.root / "project.sqlite3")

    def test_discover_wow_installations(self) -> None:
        with temp_dir() as tmp:
            fake_wow = make_fake_wow_install(tmp, flavor_dir="_classic_era_")
            empty_dir = tmp / "not_wow"
            empty_dir.mkdir()

            found = discover_wow_installations(extra_roots=(tmp, fake_wow, empty_dir))
            self.assertIn(str(fake_wow), found)
            self.assertEqual(found.count(str(fake_wow)), 1)
            self.assertNotIn(str(empty_dir.resolve()), found)

    def test_discovery_accepts_new_client_folders_by_their_layout(self) -> None:
        with temp_dir() as tmp:
            for name, expected in (("_forever_", True), ("_someday_", True), ("backup", False)):
                with self.subTest(folder=name):
                    root = make_fake_wow_install(tmp / name, flavor_dir=name)
                    self.assertEqual(str(root) in discover_wow_installations((root,)), expected)

    def test_run_doctor_no_gpu_mocked(self) -> None:
        real_which = __import__("shutil").which

        def fake_which(cmd: str) -> str | None:
            if cmd == "nvidia-smi":
                return None
            return real_which(cmd)

        with (
            temp_dir() as tmp,
            mock.patch("wow_voice_remaker.config.shutil.which", side_effect=fake_which),
        ):
            report = run_doctor(project_root=tmp)

        self.assertTrue(report.python_supported)
        self.assertEqual(report.gpu_status, NO_GPU_STATUS)
        self.assertIsNone(report.gpu_name)
        self.assertIsNone(report.vram_total_mb)
        self.assertIsNone(report.vram_free_mb)
        self.assertGreaterEqual(report.disk_free_gb, 0.0)
        self.assertTrue(any("CPU/mock mode" in w for w in report.warnings))

    def test_run_doctor_with_simulated_rtx_4090(self) -> None:
        real_which = __import__("shutil").which
        real_run = subprocess.run

        def fake_which(cmd: str) -> str | None:
            if cmd == "nvidia-smi":
                return "/usr/bin/nvidia-smi"
            return real_which(cmd)

        def fake_run(
            cmd: list[str], *args: object, **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if cmd and cmd[0] == "/usr/bin/nvidia-smi":
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=0,
                    stdout="NVIDIA GeForce RTX 4090, 24564, 23800\n",
                    stderr="",
                )
            return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

        with (
            temp_dir() as tmp,
            mock.patch("wow_voice_remaker.config.shutil.which", side_effect=fake_which),
            mock.patch("wow_voice_remaker.config.subprocess.run", side_effect=fake_run),
        ):
            report = run_doctor(project_root=tmp)

        self.assertEqual(report.gpu_status, "gpu_detected")
        self.assertEqual(report.gpu_name, "NVIDIA GeForce RTX 4090")
        self.assertEqual(report.vram_total_mb, 24564)
        self.assertEqual(report.vram_free_mb, 23800)


class TestCLIFoundation(unittest.TestCase):
    def test_cli_doctor_json_and_text(self) -> None:
        with temp_dir() as tmp:
            code, out, err = run_cli_capture(["doctor", "--project", str(tmp), "--json"])
            self.assertEqual(code, 0, msg=err)
            payload = json.loads(out)
            self.assertTrue(payload["python_supported"])
            self.assertIn("sqlite_version", payload)
            self.assertIn("ffmpeg_encoders", payload)
            self.assertIn("gpu_status", payload)
            self.assertIn("disk_free_gb", payload)

            code_txt, out_txt, err_txt = run_cli_capture(["doctor", "--project", str(tmp)])
            self.assertEqual(code_txt, 0, msg=err_txt)
            self.assertIn("System Doctor", out_txt)
            self.assertIn("SQLite:", out_txt)

    def test_cli_list_models_filters_and_errors(self) -> None:
        code, out, err = run_cli_capture(
            ["list-models", "--task", "tts", "--tier", "primary_default", "--json"]
        )
        self.assertEqual(code, 0, msg=err)
        payload = json.loads(out)
        self.assertEqual(payload["count"], 5)
        ids = {entry["id"] for entry in payload["models"]}
        self.assertIn("ming-3.0-tts-0.5b", ids)
        self.assertIn("voxcpm2", ids)
        self.assertIn("qwen3-tts-1.7b-base", ids)

        code_text, out_text, err_text = run_cli_capture(["list-models"])
        self.assertEqual(code_text, 0, msg=err_text)
        self.assertIn("fish-audio-drama-3", out_text)
        self.assertIn("synthetic-tts-local", out_text)

        with temp_dir() as tmp:
            bad_file = tmp / "bad_models.json"
            bad_file.write_text('{"models": [{"id": "broken"}]}', encoding="utf-8")
            bad_code, _, bad_err = run_cli_capture(["list-models", "--recipes", str(bad_file)])
            self.assertEqual(bad_code, 2)
            self.assertIn("Error:", bad_err)

    def test_cli_init_project_creates_layout_and_config(self) -> None:
        with temp_dir() as tmp:
            project_dir = tmp / "my_tbc_pack"
            code, out, err = run_cli_capture(
                [
                    "init-project",
                    str(project_dir),
                    "--name",
                    "Outland Voices",
                    "--flavor",
                    "tbc_anniversary",
                    "--locale",
                    "deDE",
                    "--dynamic-var-policy",
                    "omit_dynamic",
                    "--json",
                ]
            )
            self.assertEqual(code, 0, msg=err)
            payload = json.loads(out)
            self.assertEqual(payload["project"]["name"], "Outland Voices")
            self.assertEqual(payload["project"]["game_flavor"], "tbc_anniversary")
            self.assertEqual(payload["project"]["build_family"], "classic")
            self.assertEqual(payload["project"]["expansion"], "tbc")
            self.assertEqual(payload["project"]["locale"], "deDE")
            self.assertEqual(payload["project"]["dynamic_var_policy"], "omit_dynamic")

            paths = ProjectPaths.from_root(project_dir)
            self.assertTrue(paths.masters_dir.is_dir())
            self.assertTrue(paths.exports_dir.is_dir())
            loaded = load_project_config(paths)
            self.assertEqual(loaded.name, "Outland Voices")
            self.assertEqual(loaded.game_flavor, GameFlavor.TBC_ANNIVERSARY)
            self.assertEqual(loaded.dynamic_var_policy, DynamicVarPolicy.OMIT_DYNAMIC)

    def test_cli_init_db_lazy_database_import(self) -> None:
        calls: list[tuple[str, object]] = []

        class FakeProjectDatabase:
            def __init__(self, db_path: Path) -> None:
                calls.append(("init", db_path))
                self.db_path = db_path

            def initialize(self) -> None:
                calls.append(("initialize", self.db_path))

            def ensure_project(self, config: object) -> None:
                calls.append(("ensure_project", config))

            def close(self) -> None:
                calls.append(("close", self.db_path))

        fake_mod = types.ModuleType("wow_voice_remaker.database")
        fake_mod.ProjectDatabase = FakeProjectDatabase  # type: ignore[attr-defined]

        with temp_dir() as tmp:
            project_dir = tmp / "db_project"
            with mock.patch.dict(sys.modules, {"wow_voice_remaker.database": fake_mod}):
                code, out, err = run_cli_capture(
                    [
                        "init-db",
                        "--project",
                        str(project_dir),
                        "--name",
                        "Classic Pack",
                        "--flavor",
                        "classic_era",
                        "--locale",
                        "enUS",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0, msg=err)
            payload = json.loads(out)
            self.assertEqual(payload["project"]["name"], "Classic Pack")
            self.assertEqual(
                [c[0] for c in calls], ["init", "initialize", "ensure_project", "close"]
            )

    def test_cli_init_db_handles_missing_database_module_cleanly(self) -> None:
        with (
            temp_dir() as tmp,
            mock.patch(
                "wow_voice_remaker.cli.importlib.import_module",
                side_effect=ModuleNotFoundError("No module named 'wow_voice_remaker.database'"),
            ),
        ):
            code, _, err = run_cli_capture(["init-db", "--project", str(tmp)])
        self.assertEqual(code, 2)
        self.assertIn("ProjectDatabase", err)


if __name__ == "__main__":
    unittest.main()
