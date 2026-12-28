"""Optional PySide6 desktop GUI package for WOW Voice Remaker.

Importing this package performs zero heavy imports (no PySide6, torch, sqlite3,
or subprocess imports). Use :func:`pyside6_available` to check whether the
optional ``.[gui]`` extra is installed.
"""

from __future__ import annotations

import importlib.util


def pyside6_available() -> bool:
    """Return True iff the optional PySide6 package is discoverable."""
    return importlib.util.find_spec("PySide6") is not None


__all__ = ["pyside6_available"]
