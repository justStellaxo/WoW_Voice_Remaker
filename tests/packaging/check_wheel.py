"""Run with python -I after a non-editable install so a checkout cannot mask missing files."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from wow_voice_remaker.config import find_repo_root
from wow_voice_remaker.database import LATEST_SCHEMA_VERSION
from wow_voice_remaker.recipes.registry import load_archetypes, load_pronunciations
from wow_voice_remaker.services import StudioService


def main() -> None:
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        # A caller's current directory must never provide an implicit model catalog.
        (root / "recipes").mkdir()
        (root / "recipes" / "models.json").write_text("invalid", encoding="utf-8")
        for args in (["list-models"], ["cookbook", "list"]):
            result = subprocess.run(
                [sys.executable, "-I", "-m", "wow_voice_remaker.cli", *args, "--json"],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
                timeout=60,
            )
            assert json.loads(result.stdout), args
        with StudioService.init_project(root / "studio") as studio:
            assert studio.db.schema_version() == LATEST_SCHEMA_VERSION
            assert studio.list_utterances() == []
        assert load_archetypes()
        assert load_pronunciations()
        fixtures = find_repo_root() / "fixtures" / "bakeoff_eval"
        for name in ("eval_corpus.json", "entity_watchlist.json"):
            assert json.loads((fixtures / name).read_text(encoding="utf-8")), name


if __name__ == "__main__":
    main()
