"""Layer 6 architectural boundary AST tests (ALWAYS run — zero PySide6 required)."""

from __future__ import annotations

import ast
import contextlib
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import REPO_ROOT, temp_dir
from wow_voice_remaker.gui import app as gui_app

GUI_ROOT = REPO_ROOT / "src" / "wow_voice_remaker" / "gui"

FORBIDDEN_IMPORT_ROOTS: tuple[str, ...] = (
    "torch",
    "cuda",
    "sqlite3",
    "subprocess",
    "wow_voice_remaker.database",
    "wow_voice_remaker.audio",
    "wow_voice_remaker.workers",
    "wow_voice_remaker.export",
    "wow_voice_remaker.queue",
    "wow_voice_remaker.corpus",
    "wow_voice_remaker.text",
    "wow_voice_remaker.voices",
    "wow_voice_remaker.qc",
    "wow_voice_remaker.storage",
    "wow_voice_remaker.migrations",
    "wow_voice_remaker.recipes",
    "wow_voice_remaker.eval",
    "wow_voice_remaker.providers.synthetic_tts",
    "wow_voice_remaker.providers.text_openai",
    "wow_voice_remaker.providers.mock_text",
    "wow_voice_remaker.providers.mock_asr",
)

EXPECTED_GUI_FILES: tuple[str, ...] = (
    "__init__.py",
    "app.py",
    "capability_panel.py",
    "license_dialog.py",
    "main_window.py",
    "views/__init__.py",
    "views/first_run_view.py",
    "views/corpus_view.py",
    "views/voice_studio_view.py",
    "views/script_review_view.py",
    "views/queue_view.py",
    "views/quality_review_view.py",
    "views/export_view.py",
)


def _package_parts_for_file(py_file: Path, src_root: Path) -> list[str]:
    try:
        rel = py_file.relative_to(src_root)
    except ValueError:
        return ["wow_voice_remaker", "gui"]
    parts = list(rel.with_suffix("").parts)
    return parts[:-1] if parts else []


def _resolve_import_from(py_file: Path, node: ast.ImportFrom, src_root: Path) -> list[str]:
    """Resolve both absolute and relative `from ... import ...` targets into full module names."""
    if node.level == 0:
        base = node.module or ""
    else:
        pkg_parts = _package_parts_for_file(py_file, src_root)
        trim = node.level - 1
        prefix_parts = pkg_parts[: max(0, len(pkg_parts) - trim)]
        base = ".".join(prefix_parts)
        if node.module:
            base = f"{base}.{node.module}" if base else node.module

    targets: list[str] = []
    if base:
        targets.append(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        if base:
            targets.append(f"{base}.{alias.name}")
        else:
            targets.append(alias.name)
    return targets


def _matches_forbidden(module_name: str) -> str | None:
    for forbidden in FORBIDDEN_IMPORT_ROOTS:
        if module_name == forbidden or module_name.startswith(f"{forbidden}."):
            return forbidden
    return None


def _collect_gui_import_violations(
    gui_root: Path,
    *,
    src_root: Path = REPO_ROOT / "src",
) -> list[str]:
    violations: list[str] = []
    for py_file in sorted(gui_root.rglob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        try:
            rel_path = py_file.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_path = py_file.name

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    hit = _matches_forbidden(alias.name)
                    if hit is not None:
                        violations.append(
                            f"{rel_path}:{node.lineno} imports forbidden module "
                            f"{alias.name!r} (rule: {hit!r})"
                        )
            elif isinstance(node, ast.ImportFrom):
                for target in _resolve_import_from(py_file, node, src_root):
                    hit = _matches_forbidden(target)
                    if hit is not None:
                        violations.append(
                            f"{rel_path}:{node.lineno} imports forbidden target "
                            f"{target!r} (rule: {hit!r})"
                        )
            elif isinstance(node, ast.Call):
                func = node.func
                call_name = ""
                if isinstance(func, ast.Name):
                    call_name = func.id
                elif isinstance(func, ast.Attribute):
                    call_name = func.attr
                if call_name in {"import_module", "__import__"} and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        hit = _matches_forbidden(first.value)
                        if hit is not None:
                            violations.append(
                                f"{rel_path}:{node.lineno} dynamically imports forbidden module "
                                f"{first.value!r} (rule: {hit!r})"
                            )
    return violations


class TestGUIBoundaries(unittest.TestCase):
    """Static AST and import-isolation boundary checks for `src/wow_voice_remaker/gui/`."""

    def test_expected_gui_files_exist(self) -> None:
        self.assertTrue(GUI_ROOT.is_dir(), f"Missing GUI directory: {GUI_ROOT}")
        for rel in EXPECTED_GUI_FILES:
            with self.subTest(file=rel):
                self.assertTrue((GUI_ROOT / rel).is_file(), f"Missing GUI module: {rel}")

    def test_no_forbidden_imports_anywhere_under_gui(self) -> None:
        violations = _collect_gui_import_violations(GUI_ROOT)
        self.assertEqual(
            violations,
            [],
            "GUI architectural boundary violated:\n" + "\n".join(violations),
        )

    def test_ast_boundary_scanner_detects_direct_relative_and_dynamic_violations(self) -> None:
        with temp_dir("wvr_gui_ast_neg_") as tmp:
            fake_gui = tmp / "wow_voice_remaker" / "gui"
            fake_gui.mkdir(parents=True, exist_ok=True)
            (fake_gui / "bad_view.py").write_text(
                "import torch\n"
                "import sqlite3\n"
                "import subprocess\n"
                "from ..database import ProjectDatabase\n"
                "import importlib\n"
                "importlib.import_module('wow_voice_remaker.workers.supervisor')\n",
                encoding="utf-8",
            )
            violations = _collect_gui_import_violations(fake_gui, src_root=tmp)
            joined = "\n".join(violations)
            self.assertIn("torch", joined)
            self.assertIn("sqlite3", joined)
            self.assertIn("subprocess", joined)
            self.assertIn("wow_voice_remaker.database", joined)
            self.assertIn("wow_voice_remaker.workers", joined)

    def test_importing_gui_modules_never_loads_torch_cuda_sqlite3_or_subprocess(self) -> None:
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("cuda", sys.modules)

        # Verify in a clean subprocess so prior test imports cannot mask lazy-loading guarantees
        code = (
            "import sys\n"
            "import wow_voice_remaker.gui\n"
            "import wow_voice_remaker.gui.app\n"
            "import wow_voice_remaker.gui.capability_panel\n"
            "import wow_voice_remaker.gui.license_dialog\n"
            "import wow_voice_remaker.gui.main_window\n"
            "import wow_voice_remaker.gui.views\n"
            "bad = [m for m in ('torch', 'cuda', 'sqlite3', 'subprocess') if m in sys.modules]\n"
            "if bad:\n"
            "    raise SystemExit('Unexpected modules loaded: ' + ', '.join(bad))\n"
            "print('CLEAN_IMPORT_OK')\n"
        )
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        src_path = str(REPO_ROOT / "src")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path

        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Clean GUI import failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("CLEAN_IMPORT_OK", proc.stdout)

    def test_gui_app_help_exits_cleanly_without_traceback(self) -> None:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = gui_app.main(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("wow-voice-remaker-gui", out_buf.getvalue())
        self.assertIn("--project", out_buf.getvalue())
        self.assertEqual(err_buf.getvalue(), "")

    def test_gui_app_missing_pyside6_prints_helpful_message_and_exits_2(self) -> None:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with (
            mock.patch.object(gui_app, "pyside6_available", return_value=False),
            contextlib.redirect_stdout(out_buf),
            contextlib.redirect_stderr(err_buf),
        ):
            code = gui_app.main([])

        self.assertEqual(code, 2)
        self.assertIn(
            "Install the GUI extra with: python -m pip install -e '.[gui]'",
            err_buf.getvalue(),
        )
        self.assertNotIn("Traceback", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
