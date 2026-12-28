"""Non-destructive studio, GUI and CLI workspace lifecycle."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from tests.helpers import run_cli_capture, temp_dir
from wow_voice_remaker.config import ProjectPaths, load_project_config, save_project_config
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import ConfigError, DynamicVarPolicy, GameFlavor, ProjectConfig
from wow_voice_remaker.services import StudioService


class TestWorkspaceLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.root = self.enterContext(temp_dir("wvr_lifecycle_"))
        self.paths = ProjectPaths.from_root(self.root)

    def _create(self) -> ProjectConfig:
        with StudioService.init_project(
            self.root, name="Keep me", game_flavor="legacy_2_4_3", locale="deDE",
            dynamic_var_policy=DynamicVarPolicy.OMIT_DYNAMIC,
            default_tts_provider="custom", default_mastering_preset="custom-preset",
        ) as svc:
            return svc.config

    def test_create_cannot_replace_existing_project(self) -> None:
        cfg = self._create()
        with self.assertRaises(ConfigError), StudioService.init_project(self.root):
            pass
        self.assertTrue(self.paths.config_path.is_file())
        self.assertEqual(run_cli_capture(["init-project", str(self.root)])[0], 2)
        with StudioService.open(self.root) as svc:
            self.assertEqual(svc.config, cfg)
            self.assertEqual(len(svc.db.fetchall("SELECT id FROM project")), 1)

    def test_open_unrelated_directory_is_read_only(self) -> None:
        (self.root / "file.txt").write_text("unchanged", encoding="utf-8")
        with self.assertRaises(ConfigError), StudioService.open(self.root):
            pass
        self.assertEqual([p.name for p in self.root.iterdir()], ["file.txt"])

    def test_malformed_config_does_not_create_a_database(self) -> None:
        for raw in (b"{", bytes([255]), b'{"project_id":null,"name":""}'):
            with self.subTest(raw=raw):
                self.paths.config_path.write_bytes(raw)
                with self.assertRaises(ConfigError), StudioService.open(self.root):
                    pass
                self.assertFalse(self.paths.db_path.exists())

    def test_init_db_preserves_other_settings_and_recovers_identity(self) -> None:
        cfg = self._create()
        args = ["init-db", "--project", str(self.root)]
        code, _, err = run_cli_capture([*args, "--name", "Renamed"])
        self.assertEqual(code, 0, err)
        expected = replace(cfg, name="Renamed")
        self.assertEqual(load_project_config(self.paths), expected)
        self.paths.config_path.unlink()
        self.assertEqual(run_cli_capture(["init-project", str(self.root)])[0], 2)
        code, _, err = run_cli_capture(args)
        self.assertEqual(code, 0, err)
        self.assertEqual(load_project_config(self.paths), expected)
        with StudioService.open(self.root) as svc:
            self.assertEqual(svc.config, expected)
            self.assertEqual(len(svc.db.fetchall("SELECT id FROM project")), 1)

    def test_config_id_must_match_database_and_ambiguous_recovery_stops(self) -> None:
        cfg = self._create()
        other = replace(cfg, project_id="other-project")
        save_project_config(self.paths, other)
        with self.assertRaises(ConfigError), StudioService.open(self.root):
            pass
        self.assertEqual(run_cli_capture(["init-db", "--project", str(self.root)])[0], 2)
        with ProjectDatabase(self.paths.db_path) as db:
            self.assertIsNone(db.get_project(other.project_id))
            db.ensure_project(other, self.root)
        self.paths.config_path.unlink()
        with self.assertRaises(ConfigError), StudioService.open(self.root):
            pass
        self.assertFalse(self.paths.config_path.exists())

    def test_legacy_config_uses_flavor_defaults(self) -> None:
        raw = {"project_id": "p1", "name": "Legacy", "game_flavor": "legacy_1_12_1"}
        self.paths.config_path.write_text(json.dumps(raw), encoding="utf-8")
        with StudioService.open(self.root) as svc:
            self.assertEqual(svc.config.game_flavor, GameFlavor.LEGACY_1_12_1)
            self.assertEqual(svc.config.build_family, "legacy")
            self.assertEqual(svc.config.default_mastering_preset, "legacy_112_mp3_cbr")

    def test_open_and_init_close_on_failed_migration(self) -> None:
        for action in (StudioService.init_project, StudioService.open):
            if action == StudioService.open:
                save_project_config(self.paths, ProjectConfig("p", "Test"))
            with (
                self.subTest(action=action.__name__),
                patch.object(ProjectDatabase, "migrate", side_effect=ConfigError("failed")),
                patch.object(ProjectDatabase, "close", autospec=True,
                             side_effect=ProjectDatabase.close) as closed,
            ):
                with self.assertRaisesRegex(ConfigError, "failed"):
                    action(self.root)
                closed.assert_called_once()

    def test_cli_reports_an_unreadable_sqlite_file_without_traceback(self) -> None:
        self.paths.db_path.write_bytes(b"not a database")
        code, _, err = run_cli_capture(["init-db", "--project", str(self.root)])
        self.assertEqual(code, 2)
        self.assertIn("Error", err)
        self.assertFalse(self.paths.config_path.exists())
        self.assertEqual(self.paths.db_path.read_bytes(), b"not a database")

    def test_incorrect_project_cannot_upgrade_a_v1_database(self) -> None:
        from wow_voice_remaker.migrations import MIGRATIONS

        config = ProjectConfig("p", "Baseline")
        with ProjectDatabase(self.paths.db_path) as db:
            with patch("wow_voice_remaker.database.get_migrations", return_value=MIGRATIONS[:1]):
                db.migrate()
            db.ensure_project(config, self.root)
        save_project_config(self.paths, replace(config, project_id="other"))
        with self.assertRaises(ConfigError), StudioService.open(self.root):
            pass
        self.assertEqual(run_cli_capture(["init-db", "--project", str(self.root)])[0], 2)
        with ProjectDatabase(self.paths.db_path) as db:
            self.assertEqual(db.schema_version(), 1)
        save_project_config(self.paths, config)
        with StudioService.open(self.root) as opened:
            self.assertEqual(opened.db.schema_version(), 2)

    def test_foreign_database_is_not_populated_with_project_tables(self) -> None:
        save_project_config(self.paths, ProjectConfig("p", "Existing"))
        with ProjectDatabase(self.paths.db_path) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
        with self.assertRaises(ConfigError), StudioService.open(self.root):
            pass
        self.assertEqual(run_cli_capture(["init-db", "--project", str(self.root)])[0], 2)
        with ProjectDatabase(self.paths.db_path) as db:
            self.assertEqual(db.list_tables(), {"unrelated"})
