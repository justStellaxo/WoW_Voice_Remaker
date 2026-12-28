"""Portable names and link checks shared by file import and storage."""

from __future__ import annotations

import re
from pathlib import Path

_DEVICE = re.compile(r"(?:aux|con|nul|prn|com[1-9]|lpt[1-9])(?:\..*)?", re.IGNORECASE)


def portable_name(name: str) -> bool:
    """A single filename that can be materialized on Windows, Linux and macOS."""
    return bool(
        name and not name.endswith((" ", "."))
        and not any(ord(c) < 32 or c in '\\/:*?"<>|' for c in name)
        and not _DEVICE.fullmatch(name)
    )


def is_link(path: Path) -> bool:
    """Recognize Windows junctions when supported by the host Python version."""
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())
