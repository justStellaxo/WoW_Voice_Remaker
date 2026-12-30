"""Layer 6 GUI shell tests: pure-Python 7-view E2E, in-memory Qt harness, and PySide6 offscreen."""

from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import fixture_path, make_fake_wow_install, recipe_path, temp_dir
from wow_voice_remaker.domain import (
    AssignmentScope,
    CreationMethod,
    DynamicVarPolicy,
    ProfileStatus,
    QCStatus,
    RemakerError,
)
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.main_window import (
    NAVIGATION_SECTIONS,
    MainWindow,
    StudioShellController,
)
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.services import StudioService


def _write_csv_slice(dest_path: Path, num_rows: int) -> Path:
    src = fixture_path("vertical_slice", "voiceover_sample.csv")
    lines = src.read_text(encoding="utf-8").splitlines()
    dest_path.write_text("\n".join(lines[: num_rows + 1]) + "\n", encoding="utf-8")
    return dest_path


def _build_in_memory_pyside6_modules() -> dict[str, types.ModuleType]:
    """Create lightweight in-memory PySide6.QtCore & QtWidgets stubs for widget-wiring tests."""
    pyside6_mod = types.ModuleType("PySide6")
    pyside6_mod.__path__ = []  # type: ignore[attr-defined]
    pyside6_mod.__spec__ = importlib.machinery.ModuleSpec("PySide6", None, is_package=True)

    qtcore_mod = types.ModuleType("PySide6.QtCore")
    qtcore_mod.__spec__ = importlib.machinery.ModuleSpec("PySide6.QtCore", None)

    qtwidgets_mod = types.ModuleType("PySide6.QtWidgets")
    qtwidgets_mod.__spec__ = importlib.machinery.ModuleSpec("PySide6.QtWidgets", None)

    class _BoundSignal:
        def __init__(self) -> None:
            self._slots: list[Any] = []

        def connect(self, slot: Any) -> None:
            self._slots.append(slot)

        def emit(self, *args: Any) -> None:
            for slot in list(self._slots):
                slot(*args)

    class Signal:
        def __init__(self, *_types: Any) -> None:
            self._name = ""

        def __set_name__(self, _owner: type, name: str) -> None:
            self._name = f"_signal_{name}"

        def __get__(self, instance: Any, _owner: type | None = None) -> Any:
            if instance is None:
                return self
            bound = getattr(instance, self._name, None)
            if bound is None:
                bound = _BoundSignal()
                setattr(instance, self._name, bound)
            return bound

    qtcore_mod.Signal = Signal  # type: ignore[attr-defined]

    class QWidget:
        def __init__(self, parent: Any = None) -> None:
            self._parent = parent
            self._object_name = ""
            self._visible = True
            self._enabled = True
            self._tooltip = ""
            self._title = ""
            self._signals_blocked = False

        def deleteLater(self) -> None:
            self._parent = None

        def setObjectName(self, name: str) -> None:
            self._object_name = name

        def objectName(self) -> str:
            return self._object_name

        def setVisible(self, visible: bool) -> None:
            self._visible = bool(visible)

        def isHidden(self) -> bool:
            return not self._visible

        def setEnabled(self, enabled: bool) -> None:
            self._enabled = bool(enabled)

        def isEnabled(self) -> bool:
            return self._enabled

        def setToolTip(self, text: str) -> None:
            self._tooltip = text

        def setMaximumHeight(self, _h: int) -> None:
            pass

        def setMaximumWidth(self, _w: int) -> None:
            pass

        def setMinimumWidth(self, _w: int) -> None:
            pass

        def setWindowTitle(self, title: str) -> None:
            self._title = title

        def windowTitle(self) -> str:
            return self._title

        def resize(self, _w: int, _h: int) -> None:
            pass

        def show(self) -> None:
            self._visible = True

        def close(self) -> None:
            self._visible = False

        def blockSignals(self, blocked: bool) -> None:
            self._signals_blocked = bool(blocked)

    class _Layout:
        def __init__(self, _parent: Any = None) -> None:
            self.items: list[Any] = []

        def setContentsMargins(self, *_args: int) -> None:
            pass

        def addWidget(self, widget: Any, *_args: Any) -> None:
            self.items.append(widget)

        def addLayout(self, layout: Any, *_args: Any) -> None:
            self.items.append(layout)

        def addStretch(self, *_args: Any) -> None:
            pass

        def addRow(self, label: Any, field: Any = None) -> None:
            self.items.append((label, field))

    class QVBoxLayout(_Layout):
        pass

    class QHBoxLayout(_Layout):
        pass

    class QFormLayout(_Layout):
        pass

    class QFrame(QWidget):
        class Shape:
            StyledPanel = 1

        def setFrameShape(self, _shape: Any) -> None:
            pass

    class QLabel(QWidget):
        def __init__(self, text: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self._text = text

        def setText(self, text: str) -> None:
            self._text = text

        def text(self) -> str:
            return self._text

        def setWordWrap(self, _wrap: bool) -> None:
            pass

    class QLineEdit(QWidget):
        textChanged = Signal(str)

        def __init__(self, text: str = "", parent: Any = None) -> None:
            if not isinstance(text, str):
                parent = text
                text = ""
            super().__init__(parent)
            self._text = text
            self._placeholder = ""

        def setText(self, text: str) -> None:
            self._text = text
            if not self._signals_blocked:
                self.textChanged.emit(self._text)

        def text(self) -> str:
            return self._text

        def setPlaceholderText(self, text: str) -> None:
            self._placeholder = text

    class QPlainTextEdit(QWidget):
        textChanged = Signal()

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._text = ""
            self._read_only = False
            self._placeholder = ""

        def setPlainText(self, text: str) -> None:
            self._text = text
            if not self._signals_blocked:
                self.textChanged.emit()

        def toPlainText(self) -> str:
            return self._text

        def setReadOnly(self, ro: bool) -> None:
            self._read_only = bool(ro)

        def isReadOnly(self) -> bool:
            return self._read_only

        def setPlaceholderText(self, text: str) -> None:
            self._placeholder = text

    class QPushButton(QWidget):
        clicked = Signal(bool)

        def __init__(self, text: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self._text = text

        def setText(self, text: str) -> None:
            self._text = text

        def text(self) -> str:
            return self._text

        def click(self) -> None:
            if self.isEnabled():
                self.clicked.emit(False)

    class QCheckBox(QWidget):
        toggled = Signal(bool)

        def __init__(self, text: str = "", parent: Any = None) -> None:
            super().__init__(parent)
            self._text = text
            self._checked = False

        def setChecked(self, checked: bool) -> None:
            val = bool(checked)
            if val != self._checked:
                self._checked = val
                if not self._signals_blocked:
                    self.toggled.emit(self._checked)

        def isChecked(self) -> bool:
            return self._checked

    class QSpinBox(QWidget):
        valueChanged = Signal(int)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._min = 0
            self._max = 100
            self._value = 0

        def setRange(self, minimum: int, maximum: int) -> None:
            self._min = minimum
            self._max = maximum

        def setValue(self, value: int) -> None:
            clamped = max(self._min, min(self._max, int(value)))
            self._value = clamped
            if not self._signals_blocked:
                self.valueChanged.emit(self._value)

        def value(self) -> int:
            return self._value

    class QComboBox(QWidget):
        currentTextChanged = Signal(str)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._items: list[str] = []
            self._index = -1

        def clear(self) -> None:
            self._items.clear()
            self._index = -1

        def addItem(self, text: str) -> None:
            self._items.append(str(text))
            if self._index == -1:
                self._index = 0

        def addItems(self, items: list[str]) -> None:
            for item in items:
                self.addItem(item)

        def count(self) -> int:
            return len(self._items)

        def findText(self, text: str) -> int:
            try:
                return self._items.index(text)
            except ValueError:
                return -1

        def currentText(self) -> str:
            if 0 <= self._index < len(self._items):
                return self._items[self._index]
            return ""

        def setCurrentIndex(self, index: int) -> None:
            if 0 <= index < len(self._items):
                self._index = index
                if not self._signals_blocked:
                    self.currentTextChanged.emit(self._items[index])

        def setCurrentText(self, text: str) -> None:
            idx = self.findText(text)
            if idx >= 0:
                self.setCurrentIndex(idx)

    class QListWidget(QWidget):
        currentRowChanged = Signal(int)

        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._items: list[str] = []
            self._row = -1

        def clear(self) -> None:
            self._items.clear()
            self._row = -1

        def addItem(self, text: str) -> None:
            self._items.append(str(text))

        def addItems(self, items: list[str]) -> None:
            self._items.extend(str(item) for item in items)

        def setWordWrap(self, _on: bool) -> None:
            pass

        def count(self) -> int:
            return len(self._items)

        def currentRow(self) -> int:
            return self._row

        def setCurrentRow(self, row: int) -> None:
            self._row = row
            if not self._signals_blocked:
                self.currentRowChanged.emit(row)

    class QStackedWidget(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._widgets: list[QWidget] = []
            self._index = -1

        def addWidget(self, widget: QWidget) -> int:
            self._widgets.append(widget)
            if self._index == -1:
                self._index = 0
            return len(self._widgets) - 1

        def removeWidget(self, widget: QWidget) -> None:
            self._widgets.remove(widget)
            self._index = min(self._index, len(self._widgets) - 1)

        def count(self) -> int:
            return len(self._widgets)

        def setCurrentIndex(self, index: int) -> None:
            self._index = index

        def currentIndex(self) -> int:
            return self._index

        def currentWidget(self) -> QWidget | None:
            if 0 <= self._index < len(self._widgets):
                return self._widgets[self._index]
            return None

    class QStatusBar(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._message = ""

        def showMessage(self, message: str) -> None:
            self._message = message

        def currentMessage(self) -> str:
            return self._message

    class QDialog(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._modal = False
            self._accepted = False

        def setModal(self, modal: bool) -> None:
            self._modal = bool(modal)

        def exec(self) -> int:
            return 1 if self._accepted else 0

        def accept(self) -> None:
            self._accepted = True

        def reject(self) -> None:
            self._accepted = False

    class QMainWindow(QWidget):
        def __init__(self, parent: Any = None) -> None:
            super().__init__(parent)
            self._central: QWidget | None = None
            self._status_bar = QStatusBar(self)

        def setCentralWidget(self, widget: QWidget) -> None:
            self._central = widget

        def centralWidget(self) -> QWidget | None:
            return self._central

        def statusBar(self) -> QStatusBar:
            return self._status_bar

        def closeEvent(self, _event: Any) -> None:
            pass

    class QApplication:
        _inst: QApplication | None = None

        def __init__(self, argv: list[str] | None = None) -> None:
            self.argv = list(argv or [])
            QApplication._inst = self

        @classmethod
        def instance(cls) -> QApplication | None:
            return cls._inst

        def exec(self) -> int:
            return 0

    for name, obj in (
        ("QApplication", QApplication),
        ("QCheckBox", QCheckBox),
        ("QComboBox", QComboBox),
        ("QDialog", QDialog),
        ("QFormLayout", QFormLayout),
        ("QFrame", QFrame),
        ("QHBoxLayout", QHBoxLayout),
        ("QLabel", QLabel),
        ("QLineEdit", QLineEdit),
        ("QListWidget", QListWidget),
        ("QMainWindow", QMainWindow),
        ("QPlainTextEdit", QPlainTextEdit),
        ("QPushButton", QPushButton),
        ("QSpinBox", QSpinBox),
        ("QStackedWidget", QStackedWidget),
        ("QStatusBar", QStatusBar),
        ("QVBoxLayout", QVBoxLayout),
        ("QWidget", QWidget),
    ):
        setattr(qtwidgets_mod, name, obj)

    pyside6_mod.QtCore = qtcore_mod  # type: ignore[attr-defined]
    pyside6_mod.QtWidgets = qtwidgets_mod  # type: ignore[attr-defined]
    return {
        "PySide6": pyside6_mod,
        "PySide6.QtCore": qtcore_mod,
        "PySide6.QtWidgets": qtwidgets_mod,
    }


class TestStudioShellPurePython(unittest.TestCase):
    """Pure-Python 7-view StudioShellController & presenters E2E tests (ALWAYS RUN)."""

    def test_switch_workspace_resets_presenters_but_keeps_navigation(self) -> None:
        with (
            temp_dir("wvr_gui_switch_") as tmp,
            StudioService.init_project(tmp / "one") as first,
            StudioService.init_project(tmp / "two") as second,
        ):
            shell = StudioShellController(first)
            shell.navigate_to("Export")
            shell.first_run.confirmed_licenses["one"] = object()
            shell.corpus.last_inspect = object()
            shell.voice_studio.generation_params["seed"] = 13
            shell.script_review.selected_detail = {"id": "stale"}
            shell.queue.pause()
            shell.queue.log_lines.append("stale")
            shell.quality_review.last_qc_report = {"project": "one"}
            shell.export.last_build = {"id": "stale"}
            shell.export.confirm_install_target(tmp / "game1")
            shell.set_service(second)
            self.assertEqual(shell.current_section, "Export")
            self.assertTrue(all(p.service is second for p in shell.presenters))
            self.assertFalse(shell.first_run.confirmed_licenses)
            self.assertIsNone(shell.corpus.last_inspect)
            self.assertFalse(shell.voice_studio.generation_params)
            self.assertIsNone(shell.script_review.selected_detail)
            self.assertFalse(shell.queue.paused)
            self.assertEqual(shell.queue.log_lines, [])
            self.assertIsNone(shell.quality_review.last_qc_report)
            self.assertIsNone(shell.export.last_build)
            self.assertIsNone(shell.export.confirmed_install_target)
            self.assertEqual(first.list_exports(), [])

    def test_rebinding_same_workspace_keeps_ownership_and_selection(self) -> None:
        from unittest.mock import patch

        with temp_dir("wvr_gui_same_") as tmp:
            shell = StudioShellController()
            project = shell.open_workspace(tmp / "one", initialize_if_missing=True)
            self.addCleanup(project.close)
            shell.export.select_adapter("legacy_1_12_1")
            shell.set_service(project)
            shell.export.refresh(project)
            self.assertEqual(shell.export.selected_adapter_id, "legacy_1_12_1")
            with patch.object(project, "close", wraps=project.close) as close:
                shell.close()
                close.assert_called_once()

    def test_full_7_view_workflow_through_studio_service(self) -> None:
        with temp_dir("wvr_gui_shell_") as tmp:
            slice_csv = _write_csv_slice(tmp / "voiceover_6.csv", 6)
            fake_wow = make_fake_wow_install(tmp / "wow_host")
            fake_addons = fake_wow / "_classic_era_" / "Interface" / "AddOns"

            with StudioService.init_project(
                tmp / "proj_gui",
                name="GUI Shell 7-View Test",
                game_flavor="classic_era",
                locale="enUS",
            ) as svc:
                shell = StudioShellController(svc)
                self.assertEqual(len(shell.navigation_sections), 7)
                self.assertEqual(shell.navigation_sections, NAVIGATION_SECTIONS)

                # --- 1. First Run ---
                self.assertEqual(shell.navigate_to("First Run"), 0)
                fr_summary = shell.first_run.refresh(extra_wow_roots=[fake_wow])
                self.assertGreater(fr_summary["model_count"], 0)
                self.assertIn(str(fake_wow), fr_summary["wow_install_candidates"])
                self.assertTrue(shell.first_run.format_diagnostics_lines())

                gate = shell.first_run.prepare_license_gate("fish-audio-drama-3")
                with self.assertRaises(PermissionError):
                    shell.first_run.confirm_recipe_license("fish-audio-drama-3", gate)
                gate.set_accepted(True)
                shell.first_run.confirm_recipe_license("fish-audio-drama-3", gate)
                self.assertTrue(shell.first_run.is_recipe_confirmed("fish-audio-drama-3"))

                # --- 2. Corpus ---
                self.assertEqual(shell.navigate_to("Corpus"), 1)
                insp = shell.corpus.inspect_corpus(
                    "voiceover_csv",
                    slice_csv,
                    source_name="gui_slice_6",
                    upstream_revision="v1",
                    license_notes="100% original synthetic test fixture",
                )
                self.assertEqual(insp.utterance_total, 6)
                self.assertEqual(shell.corpus.list_sources(), [])  # inspect is strictly read-only

                applied = shell.corpus.apply_corpus(
                    "voiceover_csv",
                    slice_csv,
                    source_name="gui_slice_6",
                    upstream_revision="v1",
                    license_notes="100% original synthetic test fixture",
                )
                self.assertEqual(applied.utterances_inserted, 6)
                self.assertEqual(len(shell.corpus.list_sources()), 1)

                # Create a 1-row conflicting CSV to test conflict listing & resolution
                conflict_csv = tmp / "conflict_override.csv"
                lines = slice_csv.read_text(encoding="utf-8").splitlines()
                conflict_row = lines[1].replace("Aldric Stonehelm", "Aldric Ironhelm")
                conflict_csv.write_text(f"{lines[0]}\n{conflict_row}\n", encoding="utf-8")
                shell.corpus.apply_corpus(
                    "voiceover_csv",
                    conflict_csv,
                    source_name="gui_conflict_src",
                    upstream_revision="v2",
                    license_notes="Synthetic conflict test fixture",
                )
                open_conflicts = shell.corpus.list_conflicts(status="open")
                self.assertGreaterEqual(len(open_conflicts), 1)
                for conflict in open_conflicts:
                    resolved = shell.corpus.resolve_conflict(
                        conflict.id,
                        applied.source_id,
                        resolved_by="gui-tester",
                        resolution_note="Keep baseline CSV",
                    )
                    self.assertEqual(resolved.status, "resolved")
                self.assertEqual(shell.corpus.list_conflicts(status="open"), [])
                cov = shell.corpus.coverage_report()
                self.assertEqual(cov.total_utterances, 6)

                # --- 3. Voice Studio ---
                self.assertEqual(shell.navigate_to("Voice Studio"), 2)
                vs_info = shell.voice_studio.refresh()
                self.assertGreater(len(vs_info["tts_recipes"]), 0)

                shell.voice_studio.select_tts_recipe("ming-3.0-tts-0.5b")
                ming_params = shell.voice_studio.serialize_params(
                    {
                        "language": "enUS",
                        "voice_design_prompt": "Commanding highland marshal",
                        "delivery_style": "urgent",
                        "pronunciation_override": "must-be-dropped",
                        "pause_markup_enabled": True,
                        "seed": 42,
                    }
                )
                self.assertIn("voice_design_prompt", ming_params)
                self.assertNotIn("pronunciation_override", ming_params)
                self.assertNotIn("pause_markup_enabled", ming_params)

                seeded = shell.voice_studio.seed_archetypes(
                    auto_approve=True,
                    reviewed_by="gui-tester",
                )
                self.assertGreaterEqual(len(seeded), 36)

                draft_vp = shell.voice_studio.create_voice_profile(
                    slug="gui-marshal-exact",
                    display_name="GUI Marshal Exact",
                    description="Heroic commander voice",
                    creation_method=CreationMethod.VOICE_DESIGN,
                    rights_status="original_design",
                    consent_notes="Original synthetic voice design",
                    design_instruction="Deep commanding highland marshal baritone",
                    status=ProfileStatus.DRAFT,
                )
                approved_vp = shell.voice_studio.approve_voice_profile(
                    draft_vp["id"],
                    reviewed_by="gui-tester",
                )
                self.assertEqual(approved_vp["status"], ProfileStatus.APPROVED.value)

                bumped_vp = shell.voice_studio.bump_voice_profile(
                    draft_vp["id"],
                    description="Heroic commander voice v2",
                )
                self.assertEqual(bumped_vp["version"], 2)
                shell.voice_studio.approve_voice_profile(
                    bumped_vp["id"],
                    reviewed_by="gui-tester",
                )

                shell.voice_studio.add_voice_assignment(
                    AssignmentScope.EXACT_NPC,
                    "classic_era:creature:1001",
                    bumped_vp["id"],
                    priority=10,
                    reason="GUI test exact override",
                )
                resolutions = shell.voice_studio.assign_voices()
                self.assertGreaterEqual(len(resolutions), 1)
                explained = shell.voice_studio.explain_voice_assignment("classic_era:creature:1001")
                self.assertEqual(explained.winning_scope, AssignmentScope.EXACT_NPC)
                self.assertEqual(explained.voice_profile_id, bumped_vp["id"])

                # --- 4. Script Review ---
                self.assertEqual(shell.navigate_to("Script Review"), 3)
                shell.script_review.import_pronunciations(
                    recipe_path("sample_pronunciations.json")
                )
                prep = shell.script_review.prepare_text(
                    policy=DynamicVarPolicy.STRICT_NEUTRAL,
                    reviewed_by="gui-tester",
                )
                self.assertEqual(prep["prepared_count"], 6)
                self.assertEqual(len(shell.script_review.utterances), 6)

                first_uid = str(shell.script_review.utterances[0]["id"])
                shell.script_review.select_utterance(first_uid)
                original_source = shell.script_review.immutable_source_text()
                self.assertTrue(original_source)

                edited_rev = shell.script_review.update_revision_text(
                    first_uid,
                    "Hold the ridge, adventurer, and report back to Sunreach Keep.",
                    reviewed_by="gui-tester",
                    approve=False,
                )
                self.assertEqual(edited_rev["revision_number"], 2)
                # Immutable source_text MUST NEVER mutate
                self.assertEqual(shell.script_review.immutable_source_text(), original_source)

                approved_rev = shell.script_review.approve_revision(
                    str(edited_rev["id"]),
                    reviewed_by="gui-tester",
                )
                self.assertEqual(approved_rev["approval_status"], "approved")
                shell.script_review.approve_revisions("gui-tester", include_needs_review=True)

                # --- 5. Generation Queue ---
                self.assertEqual(shell.navigate_to("Generation Queue"), 4)
                qbuild = shell.queue.build_render_queue(only_approved_revisions=True)
                self.assertEqual(qbuild.created, 6)

                # Verify pause/resume toggle stops batch immediately when paused
                self.assertTrue(shell.queue.pause())
                paused_run = shell.queue.run_render_queue()
                self.assertTrue(paused_run.paused)
                self.assertEqual(paused_run.processed, 0)
                self.assertFalse(shell.queue.resume())

                # Verify cancel_job works cleanly and queue rebuild re-creates cancelled job
                pending_jobs = shell.queue.list_render_jobs(state="pending")
                self.assertEqual(len(pending_jobs), 6)
                self.assertTrue(shell.queue.cancel_job(str(pending_jobs[-1]["id"])))
                rebuild = shell.queue.build_render_queue(only_approved_revisions=True)
                self.assertEqual(rebuild.created, 1)

                # Verify reclaim_stale_jobs and subprocess synthesis run
                self.assertEqual(shell.queue.reclaim_stale_jobs(), [])
                qrun = shell.queue.run_render_queue_subprocess(batch_size=6)
                self.assertEqual(qrun.succeeded, 6)
                self.assertEqual(qrun.failed, 0)
                qstatus = shell.queue.queue_status()
                self.assertEqual(qstatus.total, 7)
                self.assertEqual(len(shell.queue.list_render_jobs()), 7)
                self.assertEqual(shell.queue.retry_failed_jobs(), 0)

                # --- 6. Quality Review ---
                self.assertEqual(shell.navigate_to("Quality Review"), 5)
                mastered = shell.quality_review.master_succeeded_jobs()
                self.assertEqual(mastered["mastered_count"], 6)
                self.assertEqual(mastered["failed_count"], 0)

                qc_res = shell.quality_review.run_qc(asr_provider=MockASRProvider())
                self.assertEqual(qc_res["evaluated"], 6)
                self.assertEqual(qc_res["failed"], 0)
                artifacts = shell.quality_review.list_qc_results()
                self.assertEqual(len(artifacts), 6)

                first_art_id = str(artifacts[0]["id"])
                checks = shell.quality_review.select_artifact(first_art_id)
                self.assertGreater(len(checks), 0)

                # Simulate a QC-failed artifact and verify override_reason gate
                with svc.db.transaction():
                    svc.db.execute(
                        "UPDATE artifact SET qc_status = ? WHERE id = ?",
                        (QCStatus.FAILED.value, first_art_id),
                    )
                shell.quality_review.refresh()
                with self.assertRaises(RemakerError):
                    shell.quality_review.approve_artifact(first_art_id, "gui-tester")

                # Explicit override_reason permits controlled approval, and reject works cleanly
                overridden = shell.quality_review.approve_artifact(
                    first_art_id,
                    "gui-tester",
                    override_reason="Human listener confirmed audio clarity",
                )
                self.assertEqual(overridden["approval_status"], "approved")

                rejected = shell.quality_review.reject_artifact(
                    first_art_id,
                    "gui-tester",
                    "Test rejection before restoring",
                )
                self.assertEqual(rejected["approval_status"], "rejected")
                with svc.db.transaction():
                    svc.db.execute(
                        "UPDATE artifact SET qc_status = ? WHERE id = ?",
                        (QCStatus.PASSED.value, first_art_id),
                    )

                bulk_approved = shell.quality_review.approve_passing_artifacts("gui-tester")
                self.assertEqual(bulk_approved["approved_count"], 5)
                self.assertNotIn(first_art_id, bulk_approved["approved_artifact_ids"])
                shell.quality_review.approve_artifact(first_art_id, "gui-tester")

                # --- 7. Export ---
                self.assertEqual(shell.navigate_to("Export"), 6)
                with self.assertRaises(ValueError):
                    shell.export.select_adapter("nonexistent_adapter")
                self.assertEqual(
                    shell.export.select_adapter("classic_era_voiceover"),
                    "classic_era_voiceover",
                )

                build = shell.export.build_export(
                    adapter_id="classic_era_voiceover",
                    allow_partial=False,
                )
                self.assertEqual(build["validation_status"], "passed")
                self.assertEqual(build["exported_count"], 6)

                val = shell.export.validate_staging(build["staging_dir"])
                self.assertTrue(val.passed)

                zip_out = tmp / "gui_shell_pack.zip"
                zip_path = shell.export.package_export(build["build_id"], zip_out)
                self.assertTrue(zip_path.is_file())

                # Explicit user target confirmation gate must block unconfirmed install
                with self.assertRaises(PermissionError):
                    shell.export.install_export(build["build_id"], fake_addons)

                shell.export.confirm_install_target(fake_addons)
                receipt = shell.export.install_export(build["build_id"], fake_addons)
                self.assertTrue(Path(receipt.installed_path).is_dir())
                self.assertTrue(Path(receipt.receipt_path).is_file())
                # Confirmation must be cleared after install
                self.assertIsNone(shell.export.confirmed_install_target)
                self.assertEqual(len(shell.export.list_exports()), 1)

                # Shell status bar summary & strict no-torch check
                summary = shell.status_summary()
                self.assertIn("GUI Shell 7-View Test", summary)
                self.assertIn("Export", summary)
                self.assertNotIn("torch", sys.modules)
                self.assertNotIn("cuda", sys.modules)


class TestMainWindowInMemoryQtHarness(unittest.TestCase):
    """Exercises real MainWindow + all 7 QWidget classes using an in-memory PySide6 harness."""

    def test_main_window_and_app_entrypoint_with_in_memory_pyside6(self) -> None:
        if pyside6_available():
            self.skipTest("Real PySide6 is installed; covered by TestMainWindowOffscreenQt")

        gui_module_names = (
            "wow_voice_remaker.gui.capability_panel",
            "wow_voice_remaker.gui.license_dialog",
            "wow_voice_remaker.gui.views.first_run_view",
            "wow_voice_remaker.gui.views.corpus_view",
            "wow_voice_remaker.gui.views.voice_studio_view",
            "wow_voice_remaker.gui.views.script_review_view",
            "wow_voice_remaker.gui.views.queue_view",
            "wow_voice_remaker.gui.views.quality_review_view",
            "wow_voice_remaker.gui.views.export_view",
            "wow_voice_remaker.gui.views",
            "wow_voice_remaker.gui.main_window",
            "wow_voice_remaker.gui.app",
        )
        saved_modules = {
            name: sys.modules.get(name)
            for name in ("PySide6", "PySide6.QtCore", "PySide6.QtWidgets", *gui_module_names)
        }
        fake_pyside = _build_in_memory_pyside6_modules()

        try:
            sys.modules.update(fake_pyside)
            for name in gui_module_names:
                sys.modules.pop(name, None)

            mw_mod = importlib.import_module("wow_voice_remaker.gui.main_window")
            app_mod = importlib.import_module("wow_voice_remaker.gui.app")
            self.assertIsNotNone(mw_mod.MainWindow)

            with temp_dir("wvr_qt_harness_") as tmp:
                with StudioService.init_project(
                    tmp / "proj_qt",
                    name="In-Memory Qt Harness",
                    game_flavor="classic_era",
                    locale="enUS",
                ) as svc:
                    window = mw_mod.MainWindow(service=svc)
                    self.assertEqual(window.nav_list.count(), 7)
                    self.assertEqual(window.stack.count(), 7)
                    self.assertEqual(len(window.views), 7)

                    # Navigate through every single workflow view
                    for idx, section in enumerate(mw_mod.NAVIGATION_SECTIONS):
                        self.assertEqual(window.navigate_to(section), idx)
                        self.assertEqual(window.stack.currentIndex(), idx)
                        self.assertIn(section, window.statusBar().currentMessage())

                    # Voice Studio CapabilityControlPanel updates on recipe change
                    window.navigate_to("Voice Studio")
                    vs_view = window.voice_studio_view
                    self.assertIn("approve", vs_view.seed_button.text().lower())
                    vs_view.recipe_combo.setCurrentText("ming-3.0-tts-0.5b")
                    self.assertTrue(vs_view.capability_panel.is_control_enabled("voice_design"))
                    vs_view.recipe_combo.setCurrentText("moss-tts-local-v1.5")
                    self.assertFalse(vs_view.capability_panel.is_control_enabled("voice_design"))
                    self.assertTrue(
                        vs_view.capability_panel.is_control_enabled("pronunciation_controls")
                    )

                    # Script Review source_text editor is strictly read-only
                    self.assertTrue(window.script_review_view.source_text_view.isReadOnly())

                    # Queue pause/resume button toggles cleanly
                    window.navigate_to("Generation Queue")
                    q_view = window.queue_view
                    self.assertEqual(q_view.pause_resume_button.text(), "Pause")
                    q_view.pause_resume_button.click()
                    self.assertEqual(q_view.pause_resume_button.text(), "Resume")
                    q_view.pause_resume_button.click()
                    self.assertEqual(q_view.pause_resume_button.text(), "Pause")

                    # Export install stays disabled until path + checkbox confirmation
                    window.navigate_to("Export")
                    exp_view = window.export_view
                    self.assertFalse(exp_view.install_button.isEnabled())
                    exp_view.addons_dir_input.setText(str(tmp / "AddOns"))
                    self.assertFalse(exp_view.install_button.isEnabled())
                    exp_view.confirm_install_checkbox.setChecked(True)
                    self.assertTrue(exp_view.install_button.isEnabled())
                    # Changing target path automatically resets confirmation!
                    exp_view.addons_dir_input.setText(str(tmp / "OtherAddOns"))
                    self.assertFalse(exp_view.confirm_install_checkbox.isChecked())
                    self.assertFalse(exp_view.install_button.isEnabled())

                # Also verify starting MainWindow without a project & initializing via top bar
                empty_window = mw_mod.MainWindow(service=None)
                self.assertIn("None loaded", empty_window.status_text())
                new_ws_dir = tmp / "proj_from_topbar"
                empty_window.workspace_path_input.setText(str(new_ws_dir))
                empty_window.init_workspace_button.click()
                self.assertIsNotNone(empty_window.controller.service)
                self.assertIn(new_ws_dir.name, empty_window.status_text())
                empty_window.controller.close()

                # Exercise gui.app.main(["--project", ..., "--offscreen"]) cleanly
                exit_code = app_mod.main(["--project", str(tmp / "proj_qt"), "--offscreen"])
                self.assertEqual(exit_code, 0)
                self.assertNotIn("torch", sys.modules)
                self.assertNotIn("cuda", sys.modules)
        finally:
            for name, original in saved_modules.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original


@unittest.skipUnless(pyside6_available(), "PySide6 not installed")
class TestMainWindowOffscreenQt(unittest.TestCase):
    """Real PySide6 offscreen MainWindow tests executed in CI `gui-offscreen` job."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_editing_requires_saving_before_approval(self) -> None:
        assert MainWindow is not None
        with temp_dir("wvr_qt_edit_") as tmp, StudioService.init_project(tmp / "project") as svc:
            fixture = tmp / "line.csv"
            fixture.write_text(
                "source,quest,text,id,name\naccept,1,Look for the $P sign.,7,Guide\n",
                encoding="utf-8",
            )
            svc.apply_corpus("voiceover_csv", fixture)
            svc.prepare_text()
            window = MainWindow(service=svc)
            try:
                view = window.script_review_view
                view.refresh(svc)
                view.spoken_text_editor.setPlainText("Look for the sign.")
                view.approve_revision_button.click()
                self.assertIn("Save your edits", view.status_label.text())
                self.assertEqual(
                    svc.list_utterances()[0]["revision_approval_status"], "needs_review"
                )
                view.save_revision_button.click()
                saved = svc.list_utterances()[0]
                self.assertEqual(saved["latest_spoken_text"], "Look for the sign.")
                self.assertEqual(saved["revision_approval_status"], "draft")
                self.assertEqual(saved["dynamic_var_status"], "resolved_neutral")
                view.approve_revision_button.click()
                self.assertEqual(svc.list_utterances()[0]["revision_approval_status"], "approved")
            finally:
                window.close()

    def test_queue_leaves_out_progress_lines_only_when_checked(self) -> None:
        assert MainWindow is not None
        with temp_dir("wvr_qt_queue_") as tmp, StudioService.init_project(tmp / "project") as svc:
            fixture = tmp / "line.csv"
            fixture.write_text(
                "source,quest,text,id,name\naccept,1,Fetch the ladder.,7,Guide\n"
                "progress,1,Is it too heavy?,7,Guide\n",
                encoding="utf-8",
            )
            svc.apply_corpus("voiceover_csv", fixture)
            svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
            svc.prepare_text()
            window = MainWindow(service=svc)
            try:
                view = window.queue_view
                self.assertFalse(view.skip_progress_checkbox.isChecked())
                view.skip_progress_checkbox.setChecked(True)
                view.build_button.click()
                self.assertEqual(len(svc.list_render_jobs()), 1)
                self.assertIn("skipped_progress=1", view.log_view.toPlainText())
                view.skip_progress_checkbox.setChecked(False)
                view.build_button.click()
                self.assertEqual(len(svc.list_render_jobs()), 2)
            finally:
                window.close()

    def test_culture_voices_need_a_preview_and_a_person_who_listened(self) -> None:
        assert MainWindow is not None
        with temp_dir("wvr_qt_culture_") as tmp, StudioService.init_project(tmp / "p") as svc:
            fixture = tmp / "line.csv"
            fixture.write_text(
                "source,quest,text,id,name,race,sex\n"
                "accept,1,Aye.,7,Smith,dwarf,male\naccept,2,Hm.,8,Nobody,,\n",
                encoding="utf-8",
            )
            svc.apply_corpus("voiceover_csv", fixture)
            window = MainWindow(service=svc)
            try:
                view = window.voice_studio_view
                view.refresh(svc)
                self.assertFalse(view.seed_cultures_button.isEnabled())
                view.preview_cultures_button.click()
                self.assertIn("1 speakers with 1 lines", view.status_label.text())
                self.assertEqual(svc.list_voice_profiles(), [])
                view.seed_cultures_button.click()
                self.assertEqual({p["status"] for p in svc.list_voice_profiles()}, {"draft"})
                rows = [
                    view.cultures_list.item(i).text() for i in range(view.cultures_list.count())
                ]
                self.assertIn("1 lines have no approved voice", rows[0])
                self.assertIn("ACCENT NOT ACHIEVABLE", rows[0])
                self.assertIn("No culture: 1 speakers", rows[1])
                view.confirm_accent_button.click()
                self.assertIn("Select the voice", view.status_label.text())
                view.profiles_list.setCurrentRow(0)
                view.confirm_accent_button.click()
                self.assertIn("1 of 14 accents confirmed by ear", view.cultures_list.item(0).text())
                view.speaker_key_input.setText("classic_era:creature:7")
                view.explain_button.click()
                self.assertIn("Speech culture: Dwarf", view.explanation_box.toPlainText())
            finally:
                window.close()

    def test_export_view_passes_the_module_limit(self) -> None:
        from unittest.mock import patch

        assert MainWindow is not None
        with temp_dir("wvr_qt_split_") as tmp, StudioService.init_project(tmp / "p") as svc:
            window = MainWindow(service=svc)
            try:
                view = window.export_view
                built = {"build_id": "exp-1", "exported_count": 3, "module_names": ["A", "B"]}
                with patch.object(svc, "build_export", return_value=built) as build:
                    view.build_button.click()
                    self.assertIsNone(build.call_args.kwargs["max_module_clips"])
                    view.module_clips_input.setValue(500)
                    view.build_button.click()
                    self.assertEqual(build.call_args.kwargs["max_module_clips"], 500)
                self.assertIn("Modules: A, B", view.validation_view.toPlainText())
            finally:
                window.close()

    def test_conflicts_and_missing_work_are_reviewed_in_the_corpus_view(self) -> None:
        assert MainWindow is not None
        with temp_dir("wvr_qt_conflicts_") as tmp, StudioService.init_project(
            tmp / "project", game_flavor="tbc_anniversary"
        ) as svc:
            for adapter, name in (
                ("voiceover_csv", "voiceover_tbc_sample.csv"),
                ("cmangos_extract", "cmangos_tbc_extract_sample.json"),
            ):
                svc.apply_corpus(adapter, fixture_path("tbc_slice", name), source_name=adapter)
            window = MainWindow(service=svc)
            try:
                view = window.corpus_view
                view.refresh(svc)
                self.assertEqual(view.conflict_page_label.text(), "1–2 of 2")
                self.assertFalse(view.conflict_next_button.isEnabled())
                view.keep_existing_button.click()
                self.assertIn("Select a conflict", view.status_label.text())
                text = view.conflicts_list.item(0).text()
                self.assertIn("Current (voiceover_csv): Warden of Lenses", text)
                self.assertIn("Imported (cmangos_extract): Keeper of the Last Lamp", text)
                view.conflicts_list.setCurrentRow(0)
                view.use_incoming_button.click()
                self.assertEqual(view.conflicts_list.count(), 1)
                view.conflicts_list.setCurrentRow(0)
                view.keep_existing_button.click()
                self.assertEqual(svc.conflict_page()["total"], 0)
                names = {
                    r["entity_id"]: r["subname"] for r in svc.db.fetchall("SELECT * FROM npc")
                }
                self.assertEqual(names[2101], "Keeper of the Last Lamp")

                self.assertIn("Shal'Veyra: 0 of 6 lines ready", view.gaps_list.item(0).text())
                view.gap_group_combo.setCurrentIndex(view.gap_group_combo.findData("type"))
                self.assertEqual(view.gaps_list.count(), 4)
            finally:
                window.close()

    def test_corrupt_database_does_not_replace_active_workspace(self) -> None:
        import io
        from contextlib import redirect_stderr

        from wow_voice_remaker.gui.app import main

        assert MainWindow is not None
        with temp_dir("wvr_gui_invalid_") as tmp, StudioService.init_project(tmp / "ok") as svc:
            invalid = tmp / "invalid"
            invalid.mkdir()
            (invalid / "project.sqlite3").write_bytes(b"invalid sqlite file" * 100)
            window = MainWindow(service=svc)
            try:
                window.workspace_path_input.setText(str(invalid))
                window._on_open_workspace_clicked()
                self.assertIs(window.controller.service, svc)
                self.assertIn("Open workspace failed", window.statusBar().currentMessage())
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(main(["--project", str(invalid), "--offscreen"]), 1)
                self.assertIn("Failed to open project", err.getvalue())
            finally:
                window.close()

    def test_workspace_change_clears_inputs_and_previous_confirmations(self) -> None:
        assert MainWindow is not None
        with (
            temp_dir("wvr_qt_switch_") as tmp,
            StudioService.init_project(tmp / "first") as first,
            StudioService.init_project(tmp / "second", game_flavor="legacy_1_12_1") as second,
        ):
            window = MainWindow(service=first)
            try:
                window.navigate_to("Export")
                window.corpus_view.source_path_input.setText("stale.csv")
                window.script_review_view.glimmer_checkbox.setChecked(True)
                window.quality_review_view.allow_warnings.setChecked(True)
                window.export_view.allow_partial_checkbox.setChecked(True)
                window.export_view.addons_dir_input.setText(str(tmp / "game1"))
                window.export_view.confirm_install_checkbox.setChecked(True)
                self.assertTrue(window.export_view.install_button.isEnabled())
                window.workspace_path_input.setText(str(second.paths.root))
                window.open_workspace_button.click()
                self.assertEqual(window.controller.service.project_id, second.project_id)
                self.assertEqual(window.stack.count(), 7)
                self.assertIs(window.stack.currentWidget(), window.export_view)
                self.assertEqual(window.export_view.adapter_combo.currentText(), "legacy_1_12_1")
                self.assertFalse(window.export_view.install_button.isEnabled())
                self.assertEqual(window.export_view.addons_dir_input.text(), "")
                self.assertFalse(window.export_view.confirm_install_checkbox.isChecked())
                self.assertFalse(window.export_view.allow_partial_checkbox.isChecked())
                self.assertFalse(window.script_review_view.glimmer_checkbox.isChecked())
                self.assertFalse(window.quality_review_view.allow_warnings.isChecked())
                self.assertEqual(window.corpus_view.source_path_input.text(), "")
                window.set_service(first)
                self.assertEqual(window.stack.count(), 7)
                self.assertIs(window.stack.currentWidget(), window.export_view)
            finally:
                window.close()

    def test_bulk_qc_warning_opt_in_is_single_use(self) -> None:
        from unittest.mock import patch

        assert MainWindow is not None
        with temp_dir("wvr_qt_qc_") as tmp, StudioService.init_project(tmp / "proj") as svc:
            window = MainWindow(service=svc)
            try:
                view = window.quality_review_view
                with patch.object(svc, "run_qc", return_value={}) as run:
                    for enabled in (False, True):
                        view.use_local_asr.setChecked(enabled)
                        view.recheck.setChecked(enabled)
                        view.run_qc_button.click()
                        self.assertEqual(run.call_args.kwargs["use_local_asr"], enabled)
                        self.assertEqual(run.call_args.kwargs["include_already_checked"], enabled)
                        self.assertFalse(view.use_local_asr.isChecked())
                        self.assertFalse(view.recheck.isChecked())
                with patch.object(svc, "approve_passing_artifacts", return_value={}) as approve:
                    for allow in (False, True):
                        view.allow_warnings.setChecked(allow)
                        view.approve_passing_button.click()
                        self.assertEqual(approve.call_args.kwargs["allow_warning"], allow)
                        self.assertFalse(view.allow_warnings.isChecked())
            finally:
                window.close()

    def test_local_glimmer_only_revises_selected_line_and_reports_fallback(self) -> None:
        from unittest.mock import patch

        from wow_voice_remaker.providers.mock_text import LoopbackMockLLMServer

        assert MainWindow is not None
        with (
            temp_dir("wvr_qt_text_") as tmp,
            LoopbackMockLLMServer() as server,
            patch.dict(os.environ, {"WOW_VR_GLIMMER_BASE_URL": server.base_url}),
            StudioService.init_project(tmp / "project") as svc,
        ):
            lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
            fixture = tmp / "test.csv"
            fixture.write_text("\n".join(lines.splitlines()[:3]) + "\n", encoding="utf-8")
            svc.apply_corpus(
                "voiceover_csv", fixture, source_name="test", upstream_revision="v1",
                license_notes="Fictional test fixture",
            )
            window = MainWindow(service=svc)
            try:
                view = window.script_review_view
                view.refresh(svc)
                self.assertFalse(view.glimmer_checkbox.isChecked())
                view.utterances_list.setCurrentRow(1)
                view.glimmer_checkbox.setChecked(True)
                view.prepare_button.click()
                self.assertIn("Glimmer applied 1", view.status_label.text())
                self.assertEqual(len(server.recorded_requests), 1)
                rows = svc.list_utterances()
                self.assertIsNone(rows[0]["latest_revision_id"])
                self.assertEqual(rows[1]["revision_approval_status"], "draft")
                server.set_mode("model_unavailable")
                view.prepare_button.click()
                self.assertIn("fallback 1", view.status_label.text())
                self.assertEqual(len(server.recorded_requests), 2)
            finally:
                window.close()

    def test_main_window_navigates_all_7_views_without_torch_or_cuda(self) -> None:
        assert MainWindow is not None
        with temp_dir("wvr_qt_offscreen_") as tmp:
            with StudioService.init_project(
                tmp / "proj_offscreen",
                name="Offscreen 7-View Studio",
                game_flavor="classic_era",
                locale="enUS",
            ) as svc:
                window = MainWindow(service=svc)
                self.assertEqual(window.nav_list.count(), 7)
                self.assertEqual(window.stack.count(), 7)

                for idx, section in enumerate(NAVIGATION_SECTIONS):
                    with self.subTest(section=section):
                        self.assertEqual(window.navigate_to(idx), idx)
                        self.assertEqual(window.stack.currentIndex(), idx)
                        self.assertEqual(window.controller.current_section, section)
                        self.assertIn(section, window.statusBar().currentMessage())

                self.assertTrue(window.script_review_view.source_text_view.isReadOnly())
                self.assertFalse(window.export_view.install_button.isEnabled())
                self.assertNotIn("torch", sys.modules)
                self.assertNotIn("cuda", sys.modules)
                window.close()


if __name__ == "__main__":
    unittest.main()
