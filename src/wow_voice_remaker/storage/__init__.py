"""Content-addressed artifact storage package."""

from __future__ import annotations

from wow_voice_remaker.storage.artifact_store import (
    VALID_ARTIFACT_KINDS,
    ArtifactStore,
    StoredArtifact,
)

__all__ = [
    "ArtifactStore",
    "StoredArtifact",
    "VALID_ARTIFACT_KINDS",
]
