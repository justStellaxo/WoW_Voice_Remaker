"""Forward SQLite schema migration registry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from wow_voice_remaker.domain import SchemaError
from wow_voice_remaker.migrations import v0001_initial, v0002_selected_source


@dataclass(frozen=True, slots=True)
class Migration:
    """Single forward-only SQLite schema migration."""

    version: int
    name: str
    sql: str

    def __post_init__(self) -> None:
        if self.version <= 0:
            raise SchemaError(f"Migration version must be positive, got {self.version}")
        if not self.name.strip():
            raise SchemaError("Migration name must be non-empty")
        if not self.sql.strip():
            raise SchemaError(f"Migration {self.version} ({self.name}) must have non-empty SQL")


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=v0001_initial.VERSION,
        name=v0001_initial.NAME,
        sql=v0001_initial.SQL,
    ),
    Migration(
        version=v0002_selected_source.VERSION,
        name=v0002_selected_source.NAME,
        sql=v0002_selected_source.SQL,
    ),
)

LATEST_SCHEMA_VERSION: int = MIGRATIONS[-1].version


def get_migrations(extra_migrations: Sequence[Migration] | None = None) -> tuple[Migration, ...]:
    """Return all built-in plus optional extra migrations sorted and validated."""
    combined = list(MIGRATIONS)
    if extra_migrations:
        combined.extend(extra_migrations)
    combined.sort(key=lambda m: m.version)

    seen_versions: set[int] = set()
    for migration in combined:
        if migration.version in seen_versions:
            raise SchemaError(f"Duplicate migration version: {migration.version}")
        seen_versions.add(migration.version)

    return tuple(combined)


__all__ = [
    "LATEST_SCHEMA_VERSION",
    "MIGRATIONS",
    "Migration",
    "get_migrations",
]
