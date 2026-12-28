"""Desktop application entrypoint (`wow-voice-remaker-gui`) with graceful optional PySide6."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.gui import pyside6_available

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService

MISSING_PYSIDE6_EXIT_CODE = 2
MISSING_PYSIDE6_MESSAGE = (
    "PySide6 is not installed in this environment.\n"
    "Install the GUI extra with: python -m pip install -e '.[gui]'"
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `wow-voice-remaker-gui`."""
    parser = argparse.ArgumentParser(
        prog="wow-voice-remaker-gui",
        description="Launch the WOW Voice Remaker PySide6 desktop production studio.",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Optional project workspace directory to open (or initialize with --init-if-missing).",
    )
    parser.add_argument(
        "--init-if-missing",
        action="store_true",
        help="Initialize --project as a new workspace if it does not yet exist.",
    )
    parser.add_argument(
        "--flavor",
        choices=[flavor.value for flavor in GameFlavor],
        default=GameFlavor.CLASSIC_ERA.value,
        help="Target WoW game flavor when initializing a new project workspace.",
    )
    parser.add_argument(
        "--locale",
        default="enUS",
        help="Target locale when initializing a new project workspace (default: enUS).",
    )
    parser.add_argument(
        "--offscreen",
        action="store_true",
        help="Run Qt using QT_QPA_PLATFORM=offscreen (headless testing).",
    )
    return parser


def _open_optional_service(
    project_arg: str | None,
    *,
    init_if_missing: bool,
    flavor: str,
    locale: str,
) -> StudioService | None:
    if not project_arg:
        return None
    from wow_voice_remaker.services.studio_service import StudioService

    project_root = Path(project_arg).expanduser().resolve()
    has_existing = (project_root / "project.json").is_file() or (
        project_root / "project.sqlite3"
    ).is_file()
    if has_existing:
        return StudioService.open(project_root)
    if init_if_missing:
        return StudioService.init_project(
            project_root,
            game_flavor=flavor,
            locale=locale,
        )
    return StudioService.open(project_root)


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for `wow-voice-remaker-gui`."""
    parser = build_arg_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    if not pyside6_available():
        print(MISSING_PYSIDE6_MESSAGE, file=sys.stderr)
        return MISSING_PYSIDE6_EXIT_CODE

    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    from wow_voice_remaker.gui.main_window import MainWindow

    if MainWindow is None:
        print(MISSING_PYSIDE6_MESSAGE, file=sys.stderr)
        return MISSING_PYSIDE6_EXIT_CODE

    service: StudioService | None = None
    try:
        service = _open_optional_service(
            args.project,
            init_if_missing=bool(args.init_if_missing),
            flavor=str(args.flavor),
            locale=str(args.locale),
        )
    except (RemakerError, OSError, ValueError) as exc:
        print(f"Failed to open project workspace: {exc}", file=sys.stderr)
        return 1

    try:
        qt_app = QApplication.instance() or QApplication(
            ["wow-voice-remaker-gui", *(list(argv) if argv is not None else [])]
        )
        window = MainWindow(service=service)
        window.show()
        return int(qt_app.exec())
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MISSING_PYSIDE6_EXIT_CODE",
    "MISSING_PYSIDE6_MESSAGE",
    "build_arg_parser",
    "main",
]
