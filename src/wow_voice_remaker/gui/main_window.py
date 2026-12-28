"""Main 7-view desktop shell (`StudioShellController` + optional PySide6 `MainWindow`)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.views import (
    CorpusPresenter,
    CorpusView,
    ExportPresenter,
    ExportView,
    FirstRunPresenter,
    FirstRunView,
    QualityReviewPresenter,
    QualityReviewView,
    QueuePresenter,
    QueueView,
    ScriptReviewPresenter,
    ScriptReviewView,
    VoiceStudioPresenter,
    VoiceStudioView,
)

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService

NAVIGATION_SECTIONS: tuple[str, ...] = (
    "First Run",
    "Corpus",
    "Voice Studio",
    "Script Review",
    "Generation Queue",
    "Quality Review",
    "Export",
)


class StudioShellController:
    """Pure-Python coordinator binding the 7 workflow presenters to one active StudioService."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self._owns_service: bool = False
        self.current_index: int = 0
        self.last_error: str | None = None

        self._create_presenters(service)

    def _create_presenters(self, service: StudioService | None) -> None:
        self.first_run = FirstRunPresenter(service)
        self.corpus = CorpusPresenter(service)
        self.voice_studio = VoiceStudioPresenter(service)
        self.script_review = ScriptReviewPresenter(service)
        self.queue = QueuePresenter(service)
        self.quality_review = QualityReviewPresenter(service)
        self.export = ExportPresenter(service)

        self.presenters: tuple[Any, ...] = (
            self.first_run,
            self.corpus,
            self.voice_studio,
            self.script_review,
            self.queue,
            self.quality_review,
            self.export,
        )

    @property
    def service(self) -> StudioService | None:
        return self._service

    @property
    def navigation_sections(self) -> tuple[str, ...]:
        return NAVIGATION_SECTIONS

    @property
    def current_section(self) -> str:
        return NAVIGATION_SECTIONS[self.current_index]

    @property
    def current_presenter(self) -> Any:
        return self.presenters[self.current_index]

    def set_service(self, service: StudioService | None, *, owns_service: bool = False) -> None:
        """Bind a StudioService instance across all 7 workflow presenters."""
        if self._service is service:
            self._owns_service = self._owns_service or owns_service
            return
        if self._owns_service and self._service is not None:
            self._service.close()
        for presenter in self.presenters:
            presenter.set_service(None)
        self._service = service
        self._owns_service = owns_service
        self.last_error = None
        self._create_presenters(service)

    def open_workspace(
        self,
        project_root: Path | str,
        *,
        initialize_if_missing: bool = False,
        name: str | None = None,
        game_flavor: GameFlavor | str = GameFlavor.CLASSIC_ERA,
        locale: str = "enUS",
        recipes_dir: Path | str | None = None,
    ) -> StudioService:
        """Open (or initialize when requested) a StudioService workspace for the shell."""
        from wow_voice_remaker.services.studio_service import StudioService

        root = Path(project_root).expanduser().resolve()
        config_exists = (root / "project.json").is_file() or (root / "project.sqlite3").is_file()
        if config_exists:
            service = StudioService.open(root, recipes_dir=recipes_dir)
        elif initialize_if_missing:
            service = StudioService.init_project(
                root,
                name=name,
                game_flavor=game_flavor,
                locale=locale,
                recipes_dir=recipes_dir,
            )
        else:
            service = StudioService.open(root, recipes_dir=recipes_dir)

        self.set_service(service, owns_service=True)
        return service

    def close(self) -> None:
        """Close any StudioService owned by this controller."""
        if self._owns_service:
            self.set_service(None)

    def navigate_to(self, index_or_section: int | str) -> int:
        """Switch active workflow section by 0-based index or exact section title."""
        if isinstance(index_or_section, int):
            if not (0 <= index_or_section < len(NAVIGATION_SECTIONS)):
                raise IndexError(
                    f"Navigation index {index_or_section} out of range "
                    f"(0..{len(NAVIGATION_SECTIONS) - 1})"
                )
            self.current_index = index_or_section
            return self.current_index

        clean = index_or_section.strip()
        try:
            idx = NAVIGATION_SECTIONS.index(clean)
        except ValueError as exc:
            raise ValueError(
                f"Unknown navigation section {index_or_section!r}; expected one of: "
                + ", ".join(NAVIGATION_SECTIONS)
            ) from exc
        self.current_index = idx
        return self.current_index

    def refresh_current(self) -> Any:
        """Refresh the currently selected workflow presenter."""
        self.last_error = None
        return self.current_presenter.refresh(self._service)

    def refresh_all(self) -> dict[str, Any]:
        """Refresh all 7 presenters and return their results keyed by section name."""
        self.last_error = None
        results: dict[str, Any] = {}
        for section, presenter in zip(NAVIGATION_SECTIONS, self.presenters, strict=True):
            results[section] = presenter.refresh(self._service)
        return results

    def status_summary(self) -> str:
        """Build the status bar summary showing active project and GPU/CPU scheduler mode."""
        if self._service is not None:
            cfg = self._service.config
            project_part = (
                f"Project: {cfg.name} ({cfg.game_flavor.value} / {cfg.locale}) "
                f"[{self._service.paths.root}]"
            )
        else:
            project_part = "Project: None loaded"

        mode_part = self.first_run.gpu_mode_summary()
        return f"{project_part} | View: {self.current_section} | Mode: {mode_part}"


if pyside6_available():
    from PySide6.QtWidgets import (
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QMainWindow,
        QPushButton,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )

    class MainWindow(QMainWindow):
        """PySide6 7-view production studio desktop shell bound strictly to StudioService."""

        def __init__(
            self,
            service: StudioService | None = None,
            *,
            controller: StudioShellController | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.controller = controller or StudioShellController(service)
            if controller is not None and service is not None:
                self.controller.set_service(service)

            self.setWindowTitle("WOW Voice Remaker — Local Production Studio")
            self.resize(1180, 760)

            central = QWidget(self)
            self.setCentralWidget(central)
            root_layout = QVBoxLayout(central)

            # Top workspace selector bar
            top_bar = QHBoxLayout()
            top_bar.addWidget(QLabel("Workspace:", central))
            self.workspace_path_input = QLineEdit(central)
            self.workspace_path_input.setPlaceholderText("/path/to/wow-voice-project")
            top_bar.addWidget(self.workspace_path_input, 1)

            self.open_workspace_button = QPushButton("Open Workspace", central)
            self.open_workspace_button.clicked.connect(self._on_open_workspace_clicked)
            top_bar.addWidget(self.open_workspace_button)

            self.init_workspace_button = QPushButton("Init Workspace", central)
            self.init_workspace_button.clicked.connect(self._on_init_workspace_clicked)
            top_bar.addWidget(self.init_workspace_button)

            self.project_label = QLabel("No project loaded", central)
            top_bar.addWidget(self.project_label)
            root_layout.addLayout(top_bar)

            # Main body: left navigation rail + 7-view QStackedWidget
            body = QHBoxLayout()
            self.nav_list = QListWidget(central)
            self.nav_list.setObjectName("navigation_rail")
            self.nav_list.setMaximumWidth(210)
            for section in NAVIGATION_SECTIONS:
                self.nav_list.addItem(section)
            body.addWidget(self.nav_list)

            self.stack = QStackedWidget(central)
            self.stack.setObjectName("workflow_stack")

            self.views: tuple[QWidget, ...] = ()
            self._view_presenters: tuple[Any, ...] = ()

            body.addWidget(self.stack, 1)
            root_layout.addLayout(body, 1)

            self.nav_list.currentRowChanged.connect(self._on_nav_row_changed)
            self._sync_workspace_header()
            self.nav_list.blockSignals(True)
            self.nav_list.setCurrentRow(self.controller.current_index)
            self.nav_list.blockSignals(False)
            self.refresh_all()

        def _bind_workspace_views(self) -> None:
            """Recreate all project-bound controls only when the workspace changes."""
            if self._view_presenters is self.controller.presenters:
                return
            for old_view in self.views:
                self.stack.removeWidget(old_view)
                old_view.deleteLater()

            assert FirstRunView is not None
            assert CorpusView is not None
            assert VoiceStudioView is not None
            assert ScriptReviewView is not None
            assert QueueView is not None
            assert QualityReviewView is not None
            assert ExportView is not None

            self.first_run_view = FirstRunView(self.controller.first_run, parent=self.stack)
            self.corpus_view = CorpusView(self.controller.corpus, parent=self.stack)
            self.voice_studio_view = VoiceStudioView(
                self.controller.voice_studio,
                parent=self.stack,
            )
            self.script_review_view = ScriptReviewView(
                self.controller.script_review,
                parent=self.stack,
            )
            self.queue_view = QueueView(self.controller.queue, parent=self.stack)
            self.quality_review_view = QualityReviewView(
                self.controller.quality_review,
                parent=self.stack,
            )
            self.export_view = ExportView(self.controller.export, parent=self.stack)

            self.views = (
                self.first_run_view,
                self.corpus_view,
                self.voice_studio_view,
                self.script_review_view,
                self.queue_view,
                self.quality_review_view,
                self.export_view,
            )
            for view in self.views:
                self.stack.addWidget(view)
            self._view_presenters = self.controller.presenters
            self.stack.setCurrentIndex(self.controller.current_index)

        def set_service(self, service: StudioService | None) -> None:
            """Bind an active StudioService and refresh all views and status bar."""
            self.controller.set_service(service)
            self._sync_workspace_header()
            self.refresh_all()

        def navigate_to(self, index_or_section: int | str) -> int:
            """Navigate to one of the 7 workflow screens by index or section title."""
            idx = self.controller.navigate_to(index_or_section)
            self.nav_list.blockSignals(True)
            self.nav_list.setCurrentRow(idx)
            self.nav_list.blockSignals(False)
            self.stack.setCurrentIndex(idx)
            self.refresh_current()
            self._update_status_bar()
            return idx

        def refresh_current(self) -> None:
            """Refresh the currently visible workflow widget."""
            self._bind_workspace_views()
            view = self.views[self.controller.current_index]
            refresh_fn = getattr(view, "refresh", None)
            if callable(refresh_fn):
                refresh_fn(self.controller.service)
            self._update_status_bar()

        def refresh_all(self) -> None:
            """Refresh all 7 workflow widgets and update the status bar."""
            self._bind_workspace_views()
            for view in self.views:
                refresh_fn = getattr(view, "refresh", None)
                if callable(refresh_fn):
                    refresh_fn(self.controller.service)
            self._update_status_bar()

        def status_text(self) -> str:
            """Return the active status bar summary string."""
            return self.controller.status_summary()

        def _sync_workspace_header(self) -> None:
            svc = self.controller.service
            if svc is not None:
                self.workspace_path_input.setText(str(svc.paths.root))
                cfg = svc.config
                self.project_label.setText(f"{cfg.name} ({cfg.game_flavor.value})")
            else:
                self.project_label.setText("No project loaded")

        def _update_status_bar(self) -> None:
            self.statusBar().showMessage(self.controller.status_summary())

        def _on_nav_row_changed(self, row: int) -> None:
            if 0 <= row < len(NAVIGATION_SECTIONS):
                self.controller.navigate_to(row)
                self.stack.setCurrentIndex(row)
                self.refresh_current()

        def _on_open_workspace_clicked(self, _checked: bool = False) -> None:
            raw_path = self.workspace_path_input.text().strip()
            if not raw_path:
                self.statusBar().showMessage("Enter a project workspace directory path to open.")
                return
            try:
                self.controller.open_workspace(raw_path, initialize_if_missing=False)
            except (RemakerError, OSError, ValueError) as exc:
                self.controller.last_error = str(exc)
                self.statusBar().showMessage(f"Open workspace failed: {exc}")
                return
            self._sync_workspace_header()
            self.refresh_all()

        def _on_init_workspace_clicked(self, _checked: bool = False) -> None:
            raw_path = self.workspace_path_input.text().strip()
            if not raw_path:
                self.statusBar().showMessage(
                    "Enter a project workspace directory path to initialize."
                )
                return
            try:
                self.controller.open_workspace(raw_path, initialize_if_missing=True)
            except (RemakerError, OSError, ValueError) as exc:
                self.controller.last_error = str(exc)
                self.statusBar().showMessage(f"Init workspace failed: {exc}")
                return
            self._sync_workspace_header()
            self.refresh_all()

        def closeEvent(self, event: Any) -> None:
            self.controller.close()
            super().closeEvent(event)

else:
    MainWindow = None  # type: ignore[assignment,misc]


__all__ = ["MainWindow", "NAVIGATION_SECTIONS", "StudioShellController"]
