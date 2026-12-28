"""Local-only loopback JSON HTTP API server for Electron and external studio frontends."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wow_voice_remaker.server.api import StudioAPIServer, run_server

__all__ = ["StudioAPIServer", "run_server"]


def __getattr__(name: str) -> object:
    """Keep package imports available without preloading the command-line module."""
    if name in __all__:
        from wow_voice_remaker.server import api

        return getattr(api, name)
    raise AttributeError(name)
