"""Unit tests for SQLite ProjectDatabase, forward migrations, FK enforcement, and immutability."""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from wow_voice_remaker.database import LATEST_SCHEMA_VERSION, ProjectDatabase
from wow_voice_remaker.domain import (
    GameFlavor,
    IncompatibleSchemaError,
    ProjectConfig,
    SchemaError,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.migrations import Migration

EXPECTED_TABLES: frozenset[str] = frozenset(
    {
        "schema_migrations",
        "project",
        "corpus_source",
        "npc",
        "utterance",
        "utterance_revision",
        "voice_profile",
        "voice_delivery_anchor",
        "voice_assignment",
        "render_job",
        "artifact",
        "qc_result",
        "export_build",
        "pronunciation_entry",
        "reconciliation_conflict",
        "display_model_map",
    }
)

ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class TestDatabaseAndMigrations(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.db_path = self.root / "project.sqlite3"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _seed_minimal_utterance(self, db: ProjectDatabase) -> dict[str, str]:
        now = utc_now_iso()
        config = ProjectConfig(project_id="proj-1", name="Classic Slice")
        db.ensure_project(config, self.root)

        with db.transaction():
            db.execute(
                """
                INSERT INTO corpus_source (
                    id, project_id, adapter_id, source_name, upstream_revision,
                    game_flavor, locale, import_sha256, license_notes,
                    stats_json, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "src-1",
                    "proj-1",
                    "voiceover_csv",
                    "synthetic_fixture",
                    "v1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    sha256_text("fixture"),
                    "Original synthetic test fixture",
                    "{}",
                    now,
                ),
            )
            db.execute(
                """
                INSERT INTO npc (
                    id, project_id, game_flavor, entity_type, entity_id,
                    locale, name, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "npc-1",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "creature",
                    1001,
                    "enUS",
                    "Marshal Aldric Stonehelm",
                    "src-1",
                ),
            )
            source_text = "Well met, traveler. The frontier needs steady blades."
            db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "utt-1",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "accept",
                    "quest:101",
                    "npc-1",
                    "classic_era:creature:1001",
                    source_text,
                    sha256_text(source_text),
                    "{}",
                    "src-1",
                    now,
                ),
            )

        return {"project_id": "proj-1", "source_id": "src-1", "npc_id": "npc-1", "utt_id": "utt-1"}

    def test_fresh_database_pragmas_and_all_16_tables(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            self.assertEqual(db.schema_version(), 0)

            journal_mode = db.fetchone("PRAGMA journal_mode;")
            foreign_keys = db.fetchone("PRAGMA foreign_keys;")
            busy_timeout = db.fetchone("PRAGMA busy_timeout;")
            self.assertIsNotNone(journal_mode)
            self.assertIsNotNone(foreign_keys)
            self.assertIsNotNone(busy_timeout)
            assert journal_mode is not None
            assert foreign_keys is not None
            assert busy_timeout is not None
            self.assertEqual(str(journal_mode[0]).lower(), "wal")
            self.assertEqual(int(foreign_keys[0]), 1)
            self.assertEqual(int(busy_timeout[0]), 5000)

            applied = db.migrate()
            self.assertEqual(applied, [1])
            self.assertEqual(db.schema_version(), LATEST_SCHEMA_VERSION)
            self.assertEqual(db.list_tables(), EXPECTED_TABLES)

            row = db.fetchone("SELECT version, name, applied_at FROM schema_migrations")
            self.assertIsNotNone(row)
            assert row is not None
            self.assertEqual(row["version"], 1)
            self.assertEqual(row["name"], "initial_schema")
            self.assertRegex(row["applied_at"], ISO_UTC_RE)

    def test_migrate_is_strictly_idempotent(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            self.assertEqual(db.migrate(), [1])
            self.assertEqual(db.migrate(), [])
            self.assertEqual(db.schema_version(), 1)
            rows = db.fetchall("SELECT * FROM schema_migrations")
            self.assertEqual(len(rows), 1)

    def test_failed_migration_rolls_back_atomically(self) -> None:
        failing = Migration(
            version=2,
            name="broken_migration",
            sql="""
            CREATE TABLE should_not_exist (id INTEGER PRIMARY KEY, label TEXT);
            INSERT INTO should_not_exist (id, label) VALUES (1, 'partial');
            THIS IS INVALID SQL SYNTAX;
            """,
        )
        with ProjectDatabase(self.db_path) as db:
            db.migrate()
            with self.assertRaises(SchemaError):
                db.migrate(extra_migrations=[failing])

            self.assertEqual(db.schema_version(), 1)
            self.assertNotIn("should_not_exist", db.list_tables())
            self.assertEqual(db.list_tables(), EXPECTED_TABLES)
            rows = db.fetchall("SELECT version FROM schema_migrations")
            self.assertEqual([r["version"] for r in rows], [1])

    def test_valid_extra_migration_applies_forward(self) -> None:
        v2 = Migration(
            version=2,
            name="add_audit_note",
            sql="CREATE TABLE audit_note (id TEXT PRIMARY KEY, body TEXT NOT NULL);",
        )
        with ProjectDatabase(self.db_path) as db:
            self.assertEqual(db.migrate(), [1])
            self.assertEqual(db.migrate(extra_migrations=[v2]), [2])
            self.assertEqual(db.schema_version(), 2)
            self.assertIn("audit_note", db.list_tables())
            self.assertEqual(db.migrate(extra_migrations=[v2]), [])

    def test_incompatible_newer_schema_raises(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            db.migrate()
            db.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (LATEST_SCHEMA_VERSION + 10, "future_schema", utc_now_iso()),
            )
            self.assertEqual(db.schema_version(), LATEST_SCHEMA_VERSION + 10)

        with ProjectDatabase(self.db_path) as reopened:
            self.assertEqual(reopened.schema_version(), LATEST_SCHEMA_VERSION + 10)
            with self.assertRaises(IncompatibleSchemaError):
                reopened.migrate()

    def test_foreign_key_enforcement_rejects_orphan_revision(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            db.migrate()
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    """
                    INSERT INTO utterance_revision (
                        id, utterance_id, revision_number, spoken_text,
                        spoken_text_sha256, ruleset_version, delivery_plan_json,
                        transformation_log_json, dynamic_var_status,
                        approval_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "rev-orphan",
                        "nonexistent-utterance-id",
                        1,
                        "Hello there.",
                        sha256_text("Hello there."),
                        "rules-v1",
                        "{}",
                        "[]",
                        "none",
                        "draft",
                        utc_now_iso(),
                    ),
                )

    def test_utterance_source_text_immutability_trigger(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            db.migrate()
            ids = self._seed_minimal_utterance(db)

            with self.assertRaises(sqlite3.IntegrityError) as ctx_text:
                db.execute(
                    "UPDATE utterance SET source_text = ? WHERE id = ?",
                    ("Silently rewritten text", ids["utt_id"]),
                )
            self.assertIn("utterance.source_text is immutable", str(ctx_text.exception))

            with self.assertRaises(sqlite3.IntegrityError) as ctx_hash:
                db.execute(
                    "UPDATE utterance SET source_text_sha256 = ? WHERE id = ?",
                    (sha256_text("other"), ids["utt_id"]),
                )
            self.assertIn("utterance.source_text is immutable", str(ctx_hash.exception))

            # Updating non-immutable metadata columns (e.g., npc_id) remains valid.
            db.execute("UPDATE utterance SET npc_id = NULL WHERE id = ?", (ids["utt_id"],))
            row = db.fetchone(
                "SELECT npc_id, source_text FROM utterance WHERE id = ?", (ids["utt_id"],)
            )
            self.assertIsNotNone(row)
            assert row is not None
            self.assertIsNone(row["npc_id"])
            self.assertEqual(
                row["source_text"],
                "Well met, traveler. The frontier needs steady blades.",
            )

    def test_ensure_project_get_project_and_transactions(self) -> None:
        with ProjectDatabase(self.db_path) as db:
            db.migrate()
            self.assertIsNone(db.get_project())

            cfg = ProjectConfig(
                project_id="proj-alpha",
                name="Classic Alpha",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            )
            returned_id = db.ensure_project(cfg, self.root)
            self.assertEqual(returned_id, "proj-alpha")

            proj = db.get_project()
            self.assertIsNotNone(proj)
            assert proj is not None
            self.assertEqual(proj["id"], "proj-alpha")
            self.assertEqual(proj["name"], "Classic Alpha")
            self.assertEqual(proj["game_flavor"], "classic_era")
            self.assertRegex(proj["created_at"], ISO_UTC_RE)
            self.assertEqual(json.loads(proj["settings_json"])["name"], "Classic Alpha")

            # Idempotent update preserves created_at and updates settings.
            updated_cfg = ProjectConfig(
                project_id="proj-alpha",
                name="Classic Alpha Updated",
                game_flavor=GameFlavor.TBC_ANNIVERSARY,
                locale="deDE",
            )
            db.ensure_project(updated_cfg, self.root)
            proj2 = db.get_project("proj-alpha")
            self.assertIsNotNone(proj2)
            assert proj2 is not None
            self.assertEqual(proj2["name"], "Classic Alpha Updated")
            self.assertEqual(proj2["game_flavor"], "tbc_anniversary")
            self.assertEqual(proj2["created_at"], proj["created_at"])

            # Transaction rollback on exception leaves state unchanged.
            with self.assertRaises(RuntimeError):
                with db.transaction():
                    db.execute(
                        "UPDATE project SET name = ? WHERE id = ?",
                        ("Should Roll Back", "proj-alpha"),
                    )
                    raise RuntimeError("boom")
            proj3 = db.get_project("proj-alpha")
            assert proj3 is not None
            self.assertEqual(proj3["name"], "Classic Alpha Updated")

            # Nested transaction savepoint rollback preserves outer work.
            with db.transaction():
                db.execute(
                    "UPDATE project SET name = ? WHERE id = ?",
                    ("Outer Kept", "proj-alpha"),
                )
                with self.assertRaises(ValueError):
                    with db.transaction():
                        db.execute(
                            "UPDATE project SET name = ? WHERE id = ?",
                            ("Inner Reverted", "proj-alpha"),
                        )
                        raise ValueError("inner fail")
            proj4 = db.get_project("proj-alpha")
            assert proj4 is not None
            self.assertEqual(proj4["name"], "Outer Kept")


if __name__ == "__main__":
    unittest.main()
