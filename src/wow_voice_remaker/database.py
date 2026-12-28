"""SQLite project database connection manager, forward migrations, and helpers."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from wow_voice_remaker.config import parse_project_config
from wow_voice_remaker.domain import (
    ConfigError,
    IncompatibleSchemaError,
    ProjectConfig,
    RemakerError,
    SchemaError,
    canonical_json,
    utc_now_iso,
)
from wow_voice_remaker.migrations import (
    LATEST_SCHEMA_VERSION,
    Migration,
    get_migrations,
)


class ProjectDatabase:
    """Managed SQLite database for a single WOW Voice Remaker project workspace."""

    def __init__(self, db_path: Path | str) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None
        self._tx_depth: int = 0
        self._savepoint_seq: int = 0

    def __enter__(self) -> ProjectDatabase:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def connect(self) -> sqlite3.Connection:
        """Open SQLite connection with WAL, foreign keys, busy timeout, and Row factory."""
        if self._conn is not None:
            return self._conn

        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            target = str(self.db_path)
        else:
            target = ":memory:"

        conn = sqlite3.connect(target, timeout=5.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        self._tx_depth = 0
        self._savepoint_seq = 0
        return conn

    def close(self) -> None:
        """Close the active SQLite connection."""
        if self._conn is not None:
            try:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            finally:
                self._conn.close()
                self._conn = None
                self._tx_depth = 0
                self._savepoint_seq = 0

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements atomically (supports nested savepoints)."""
        conn = self.connect()
        if self._tx_depth == 0:
            conn.execute("BEGIN IMMEDIATE;")
            self._tx_depth = 1
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            finally:
                self._tx_depth = 0
        else:
            self._savepoint_seq += 1
            sp_name = f"wvr_sp_{self._savepoint_seq}"
            conn.execute(f"SAVEPOINT {sp_name};")
            self._tx_depth += 1
            try:
                yield conn
            except BaseException:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                raise
            else:
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
            finally:
                self._tx_depth -= 1

    def execute(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Cursor:
        conn = self.connect()
        return conn.execute(sql, params)

    def fetchone(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Row | None:
        return self.execute(sql, params).fetchone()

    def fetchall(
        self,
        sql: str,
        params: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[sqlite3.Row]:
        return self.execute(sql, params).fetchall()

    def list_tables(self) -> set[str]:
        rows = self.fetchall(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
        return {str(row["name"]) for row in rows}

    def schema_version(self) -> int:
        """Return the highest applied migration version, or 0 for an uninitialized DB."""
        if "schema_migrations" not in self.list_tables():
            return 0
        row = self.fetchone("SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations")
        return int(row["version"]) if row is not None else 0

    def _applied_versions(self) -> set[int]:
        if "schema_migrations" not in self.list_tables():
            return set()
        rows = self.fetchall("SELECT version FROM schema_migrations")
        return {int(row["version"]) for row in rows}

    def migrate(self, extra_migrations: Sequence[Migration] | None = None) -> list[int]:
        """Apply all pending forward migrations atomically and return newly applied versions."""
        conn = self.connect()
        if self._tx_depth > 0 or conn.in_transaction:
            raise SchemaError("Cannot run schema migrations inside an active transaction")

        migrations = get_migrations(extra_migrations)
        max_supported = max((m.version for m in migrations), default=LATEST_SCHEMA_VERSION)
        # Acquire the writer slot before reading the version. Two studio
        # instances opening one workspace must never both run an ALTER TABLE.
        applied_now: list[int] = []
        with self.transaction():
            current_version = self.schema_version()
            if current_version > max_supported:
                raise IncompatibleSchemaError(
                    f"Database schema version {current_version} is newer than supported "
                    f"version {max_supported}. Upgrade wow-voice-remaker to open this project."
                )
            applied_versions = self._applied_versions()
            for migration in migrations:
                if migration.version in applied_versions:
                    continue
                if migration.version < current_version:
                    raise SchemaError(
                        f"Cannot apply out-of-order migration v{migration.version:04d} "
                        f"({migration.name}) below current schema version {current_version}"
                    )
                try:
                    self._execute_migration(conn, migration.sql)
                    conn.execute(
                        "INSERT INTO schema_migrations (version, name, applied_at) "
                        "VALUES (?, ?, ?)",
                        (migration.version, migration.name, utc_now_iso()),
                    )
                except sqlite3.Error as exc:
                    raise SchemaError(
                        f"Migration v{migration.version:04d} ({migration.name}) failed: {exc}"
                    ) from exc
                applied_now.append(migration.version)
        return applied_now

    @staticmethod
    def _execute_migration(conn: sqlite3.Connection, sql: str) -> None:
        # executescript implicitly commits an active transaction. Let SQLite
        # identify complete statements, including strings and trigger bodies.
        start = 0
        for match in re.finditer(";", sql):
            statement = sql[start:match.end()]
            if sqlite3.complete_statement(statement):
                conn.execute(statement)
                start = match.end()
        if sql[start:].strip():
            conn.execute(sql[start:])

    def check_workspace_identity(self, config: ProjectConfig | None) -> None:
        """Reject a mismatched or unrelated database before any schema change."""
        tables = self.list_tables()
        if not tables:
            return
        if not {"schema_migrations", "project"}.issubset(tables):
            raise ConfigError("Unrecognized database. No project migrations applied.")
        self.resolve_workspace_config(config)

    def next_revision_number(self, utterance_id: str, selected_conflict_id: str | None) -> int:
        """Reserve the next number inside the write transaction after checking the source."""
        row = self.fetchone(
            """
            SELECT u.selected_conflict_id, COALESCE(MAX(r.revision_number), 0) AS highest
            FROM utterance u LEFT JOIN utterance_revision r ON u.id = r.utterance_id
            WHERE u.id = ? GROUP BY u.id
            """,
            (utterance_id,),
        )
        if row is None or row["selected_conflict_id"] != selected_conflict_id:
            raise RemakerError("Selected source changed during text preparation. Prepare it again.")
        return int(row["highest"]) + 1

    def resolve_workspace_config(self, config: ProjectConfig | None) -> ProjectConfig | None:
        """Match a workspace identity or recover one unambiguous project from SQLite."""
        if config is not None:
            if self.get_project(config.project_id) is None and self.get_project() is not None:
                raise ConfigError("project.json does not match the project database")
            return config

        rows = self.fetchall("SELECT * FROM project LIMIT 2")
        if not rows:
            return None
        if len(rows) != 1:
            raise ConfigError("Multiple projects found. Restore project.json to select one.")
        row = rows[0]
        try:
            settings = json.loads(row["settings_json"] or "{}")
        except (ValueError, TypeError) as exc:
            raise ConfigError("Invalid project settings in SQLite") from exc
        if not isinstance(settings, dict):
            raise ConfigError("Project settings in SQLite must be an object")
        return parse_project_config({
            **settings, "project_id": row["id"], "name": row["name"],
            "game_flavor": row["game_flavor"], "build_family": row["build_family"],
            "expansion": row["expansion"], "locale": row["locale"],
        })

    def ensure_project(self, config: ProjectConfig, root_path: Path) -> str:
        """Insert or update the project metadata record and return its project ID."""
        current_version = self.schema_version()
        if current_version > LATEST_SCHEMA_VERSION:
            raise IncompatibleSchemaError(
                f"Database schema version {current_version} is newer than supported "
                f"version {LATEST_SCHEMA_VERSION}"
            )

        now = utc_now_iso()
        resolved_root = str(Path(root_path).resolve())
        settings_json = canonical_json(config.to_dict())

        with self.transaction():
            existing = self.fetchone("SELECT id FROM project WHERE id = ?", (config.project_id,))
            if existing is None:
                self.execute(
                    """
                    INSERT INTO project (
                        id, name, game_flavor, build_family, expansion, locale,
                        root_path, settings_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        config.project_id,
                        config.name,
                        config.game_flavor.value,
                        config.build_family,
                        config.expansion,
                        config.locale,
                        resolved_root,
                        settings_json,
                        now,
                        now,
                    ),
                )
            else:
                self.execute(
                    """
                    UPDATE project
                    SET name = ?, game_flavor = ?, build_family = ?, expansion = ?,
                        locale = ?, root_path = ?, settings_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        config.name,
                        config.game_flavor.value,
                        config.build_family,
                        config.expansion,
                        config.locale,
                        resolved_root,
                        settings_json,
                        now,
                        config.project_id,
                    ),
                )

        return config.project_id

    def get_project(self, project_id: str | None = None) -> dict[str, Any] | None:
        """Fetch project metadata as a dict, or None if not found."""
        if project_id is not None:
            row = self.fetchone("SELECT * FROM project WHERE id = ?", (project_id,))
        else:
            row = self.fetchone("SELECT * FROM project ORDER BY created_at ASC LIMIT 1")
        return dict(row) if row is not None else None


__all__ = ["LATEST_SCHEMA_VERSION", "ProjectDatabase"]
