"""Shared application service facade consumed by both the CLI and optional PySide6 GUI."""

from wow_voice_remaker.services.studio_service import StudioService

__all__ = ["StudioService"]
