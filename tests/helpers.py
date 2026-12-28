"""Shared test workspace factories, fixture path helpers, and CLI capture utilities."""

from __future__ import annotations

import contextlib
import io
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

from wow_voice_remaker.cli import main as cli_main
from wow_voice_remaker.config import ProjectPaths

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPES_DIR = REPO_ROOT / "recipes"
FIXTURES_DIR = REPO_ROOT / "fixtures"


def recipe_path(*parts: str) -> Path:
    """Return an absolute path under the repository `recipes/` directory."""
    return RECIPES_DIR.joinpath(*parts)


def fixture_path(*parts: str) -> Path:
    """Return an absolute path under the repository `fixtures/` directory."""
    return FIXTURES_DIR.joinpath(*parts)


@contextlib.contextmanager
def temp_dir(prefix: str = "wvr_tmp_") -> Iterator[Path]:
    """Yield an automatically cleaned-up temporary directory Path."""
    with tempfile.TemporaryDirectory(prefix=prefix) as raw_dir:
        yield Path(raw_dir).resolve()


@contextlib.contextmanager
def temp_workspace(prefix: str = "wvr_ws_") -> Iterator[ProjectPaths]:
    """Yield a fully initialized temporary ProjectPaths workspace."""
    with temp_dir(prefix=prefix) as root:
        paths = ProjectPaths.from_root(root)
        paths.ensure_directories()
        yield paths


def make_fake_wow_install(
    base_dir: Path,
    *,
    flavor_dir: str = "_classic_era_",
    addon_name: str | None = None,
) -> Path:
    """Create a minimal fake World of Warcraft installation tree for discovery/install tests."""
    wow_root = base_dir / "World of Warcraft"
    addons_dir = wow_root / flavor_dir / "Interface" / "AddOns"
    addons_dir.mkdir(parents=True, exist_ok=True)
    if addon_name:
        (addons_dir / addon_name).mkdir(parents=True, exist_ok=True)
    return wow_root.resolve()


def run_cli_capture(argv: Sequence[str]) -> tuple[int, str, str]:
    """Invoke the CLI in-process and return `(exit_code, stdout, stderr)`."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        exit_code = cli_main(list(argv))
    return exit_code, stdout_buf.getvalue(), stderr_buf.getvalue()
