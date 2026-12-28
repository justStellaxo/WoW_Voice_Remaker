"""Corpus workflow view: inspect/apply snapshots, coverage reporting, and conflict resolution."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.gui import pyside6_available

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService

CORPUS_ADAPTER_IDS: tuple[str, ...] = (
    "voiceover_csv",
    "cmangos_extract",
    "questie_lua",
    "savedvariables_lua",
)


class CorpusPresenter:
    """Pure-Python presenter for corpus snapshot import, conflicts, and coverage."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.sources: list[dict[str, Any]] = []
        self.conflicts: list[Any] = []
        self.coverage: Any | None = None
        self.last_inspect: Any | None = None
        self.last_apply: Any | None = None
        self.last_error: str | None = None

    @property
    def service(self) -> StudioService | None:
        return self._service

    def set_service(self, service: StudioService | None) -> None:
        self._service = service

    def _require_service(self) -> StudioService:
        if self._service is None:
            raise RemakerError("No project workspace is currently open")
        return self._service

    def refresh(
        self,
        service: StudioService | None = None,
        *,
        conflict_status: str | None = "open",
    ) -> dict[str, Any]:
        """Reload sources, conflicts, and coverage report from StudioService."""
        if service is not None:
            self._service = service
        self.last_error = None
        if self._service is None:
            self.sources = []
            self.conflicts = []
            self.coverage = None
            return {"sources": [], "conflicts": [], "coverage": None}

        self.sources = self._service.list_sources()
        self.conflicts = self._service.list_conflicts(status=conflict_status)
        self.coverage = self._service.coverage_report()
        return {
            "sources": self.sources,
            "conflicts": self.conflicts,
            "coverage": self.coverage,
        }

    def inspect_corpus(
        self,
        adapter_id: str,
        source_path: Path | str,
        *,
        source_name: str | None = None,
        upstream_revision: str = "local",
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        license_notes: str = "Local user-supplied corpus snapshot",
        source_url: str | None = None,
        copyright_notes: str | None = None,
        user_notes: str | None = None,
    ) -> Any:
        """Run read-only phase-1 inspection without mutating the database."""
        svc = self._require_service()
        self.last_error = None
        report = svc.inspect_corpus(
            adapter_id,
            source_path,
            source_name=source_name,
            upstream_revision=upstream_revision,
            game_flavor=game_flavor,
            locale=locale,
            license_notes=license_notes,
            source_url=source_url,
            copyright_notes=copyright_notes,
            user_notes=user_notes,
        )
        self.last_inspect = report
        return report

    def apply_corpus(
        self,
        adapter_id: str,
        source_path: Path | str,
        *,
        source_name: str | None = None,
        upstream_revision: str = "local",
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        license_notes: str = "Local user-supplied corpus snapshot",
        source_url: str | None = None,
        copyright_notes: str | None = None,
        user_notes: str | None = None,
        copy_raw_snapshot: bool = True,
        source_id: str | None = None,
    ) -> Any:
        """Transactionally apply a corpus snapshot and refresh corpus state."""
        svc = self._require_service()
        self.last_error = None
        report = svc.apply_corpus(
            adapter_id,
            source_path,
            source_name=source_name,
            upstream_revision=upstream_revision,
            game_flavor=game_flavor,
            locale=locale,
            license_notes=license_notes,
            source_url=source_url,
            copyright_notes=copyright_notes,
            user_notes=user_notes,
            copy_raw_snapshot=copy_raw_snapshot,
            source_id=source_id,
        )
        self.last_apply = report
        self.refresh()
        return report

    def list_sources(self) -> list[dict[str, Any]]:
        """List imported corpus snapshots from StudioService."""
        svc = self._require_service()
        self.sources = svc.list_sources()
        return self.sources

    def coverage_report(
        self,
        *,
        game_flavor: GameFlavor | str | None = None,
        locale: str | None = None,
        source_id: str | None = None,
    ) -> Any:
        """Compute and cache the project coverage report."""
        svc = self._require_service()
        self.coverage = svc.coverage_report(
            game_flavor=game_flavor,
            locale=locale,
            source_id=source_id,
        )
        return self.coverage

    def list_conflicts(
        self,
        *,
        status: str | None = "open",
        entity_kind: str | None = None,
    ) -> list[Any]:
        """List reconciliation conflicts via StudioService."""
        svc = self._require_service()
        self.conflicts = svc.list_conflicts(status=status, entity_kind=entity_kind)
        return self.conflicts

    def resolve_conflict(
        self,
        conflict_id: str,
        winning_source_id: str,
        resolved_by: str,
        *,
        resolution_note: str | None = None,
    ) -> Any:
        """Resolve an open conflict and refresh cached conflicts/coverage."""
        svc = self._require_service()
        self.last_error = None
        resolved = svc.resolve_conflict(
            conflict_id,
            winning_source_id,
            resolved_by,
            resolution_note=resolution_note,
        )
        self.refresh()
        return resolved

    def import_display_model_map(
        self,
        map_path: Path | str,
        *,
        map_version: str | None = None,
        game_flavor: GameFlavor | str | None = None,
        resolve_npcs: bool = True,
    ) -> dict[str, Any]:
        """Import a display_id -> race/sex mapping and refresh coverage."""
        svc = self._require_service()
        result = svc.import_display_model_map(
            map_path,
            map_version=map_version,
            game_flavor=game_flavor,
            resolve_npcs=resolve_npcs,
        )
        self.refresh()
        return result

    def format_coverage_summary(self) -> str:
        """Render a concise summary string from the cached CoverageReport."""
        cov = self.coverage
        if cov is None:
            return "No coverage data loaded."
        lines = [
            f"Flavor: {cov.game_flavor} | Locale: {cov.locale}",
            f"NPCs: {cov.total_npcs} (factual race/sex: {cov.npcs_with_factual_race_sex})",
            f"Utterances: {cov.total_utterances} "
            f"(resolved speakers: {cov.records_with_resolved_speakers})",
            f"Voice Assigned: {cov.records_with_voice_assignment}",
            f"Speech Revisions: {cov.speech_revisions_total} "
            f"(approved: {cov.speech_revisions_approved})",
            f"Dynamic Exclusions: {cov.dynamic_exclusions}",
            f"Conflicts: {cov.open_conflicts} open / {cov.resolved_conflicts} resolved",
        ]
        if cov.totals_by_content_type:
            breakdown = ", ".join(
                f"{ct}={count}" for ct, count in sorted(cov.totals_by_content_type.items())
            )
            lines.append(f"By Content Type: {breakdown}")
        return "\n".join(lines)


if pyside6_available():
    from PySide6.QtWidgets import (
        QComboBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class CorpusView(QWidget):
        """PySide6 Corpus view for inspecting, applying, and reconciling snapshots."""

        def __init__(
            self,
            presenter: CorpusPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or CorpusPresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(QLabel("Corpus — Snapshot Import, Coverage & Conflicts", self))

            form = QFormLayout()
            self.adapter_combo = QComboBox(self)
            self.adapter_combo.addItems(list(CORPUS_ADAPTER_IDS))
            form.addRow("Adapter:", self.adapter_combo)

            self.source_path_input = QLineEdit(self)
            self.source_path_input.setPlaceholderText("/path/to/corpus_snapshot")
            form.addRow("Snapshot Path:", self.source_path_input)

            self.source_name_input = QLineEdit(self)
            self.source_name_input.setPlaceholderText("Optional source name")
            form.addRow("Source Name:", self.source_name_input)

            self.revision_input = QLineEdit("local", self)
            form.addRow("Upstream Revision:", self.revision_input)

            self.license_notes_input = QLineEdit("Local user-supplied corpus snapshot", self)
            form.addRow("License Notes:", self.license_notes_input)
            layout.addLayout(form)

            btn_row = QHBoxLayout()
            self.inspect_button = QPushButton("Inspect (Read-Only)", self)
            self.inspect_button.clicked.connect(self._on_inspect_clicked)
            btn_row.addWidget(self.inspect_button)

            self.apply_button = QPushButton("Apply Snapshot", self)
            self.apply_button.clicked.connect(self._on_apply_clicked)
            btn_row.addWidget(self.apply_button)

            self.refresh_button = QPushButton("Refresh Coverage", self)
            self.refresh_button.clicked.connect(self._on_refresh_clicked)
            btn_row.addWidget(self.refresh_button)
            layout.addLayout(btn_row)

            self.status_label = QLabel("Ready.", self)
            layout.addWidget(self.status_label)

            layout.addWidget(QLabel("Imported Sources", self))
            self.sources_list = QListWidget(self)
            self.sources_list.setMaximumHeight(90)
            layout.addWidget(self.sources_list)

            layout.addWidget(QLabel("Coverage Summary", self))
            self.coverage_view = QPlainTextEdit(self)
            self.coverage_view.setReadOnly(True)
            self.coverage_view.setMaximumHeight(120)
            layout.addWidget(self.coverage_view)

            layout.addWidget(QLabel("Open Reconciliation Conflicts", self))
            self.conflicts_list = QListWidget(self)
            self.conflicts_list.setMaximumHeight(90)
            layout.addWidget(self.conflicts_list)

            resolve_row = QHBoxLayout()
            self.winning_source_input = QLineEdit(self)
            self.winning_source_input.setPlaceholderText("Winning source_id")
            resolve_row.addWidget(self.winning_source_input)

            self.resolver_name_input = QLineEdit("studio-user", self)
            resolve_row.addWidget(self.resolver_name_input)

            self.resolve_conflict_button = QPushButton("Resolve Selected Conflict", self)
            self.resolve_conflict_button.clicked.connect(self._on_resolve_conflict_clicked)
            resolve_row.addWidget(self.resolve_conflict_button)
            layout.addLayout(resolve_row)

        def refresh(self, service: StudioService | None = None) -> None:
            """Reload corpus sources, coverage, and open conflicts."""
            try:
                self.presenter.refresh(service)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.sources_list.clear()
            for src in self.presenter.sources:
                self.sources_list.addItem(
                    f"{src.get('id')} | {src.get('adapter_id')} | "
                    f"{src.get('source_name')} ({src.get('upstream_revision')})"
                )

            self.coverage_view.setPlainText(self.presenter.format_coverage_summary())

            self.conflicts_list.clear()
            for conflict in self.presenter.conflicts:
                self.conflicts_list.addItem(
                    f"{conflict.id} [{conflict.entity_kind}:{conflict.field_name}] "
                    f"{conflict.canonical_key}"
                )

        def _on_refresh_clicked(self, _checked: bool = False) -> None:
            self.refresh()

        def _on_inspect_clicked(self, _checked: bool = False) -> None:
            path = self.source_path_input.text().strip()
            if not path:
                self.status_label.setText("Enter a snapshot file path first.")
                return
            try:
                report = self.presenter.inspect_corpus(
                    self.adapter_combo.currentText(),
                    path,
                    source_name=self.source_name_input.text().strip() or None,
                    upstream_revision=self.revision_input.text().strip() or "local",
                    license_notes=(
                        self.license_notes_input.text().strip()
                        or "Local user-supplied corpus snapshot"
                    ),
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Inspect failed: {exc}")
                return
            self.status_label.setText(
                f"Inspected {report.utterance_total} utterances, {report.npc_total} NPCs, "
                f"{len(report.conflicts)} conflicts (zero DB writes)."
            )

        def _on_apply_clicked(self, _checked: bool = False) -> None:
            path = self.source_path_input.text().strip()
            if not path:
                self.status_label.setText("Enter a snapshot file path first.")
                return
            try:
                report = self.presenter.apply_corpus(
                    self.adapter_combo.currentText(),
                    path,
                    source_name=self.source_name_input.text().strip() or None,
                    upstream_revision=self.revision_input.text().strip() or "local",
                    license_notes=(
                        self.license_notes_input.text().strip()
                        or "Local user-supplied corpus snapshot"
                    ),
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Apply failed: {exc}")
                return
            self.status_label.setText(
                f"Applied {report.source_id}: +{report.npcs_inserted} NPCs, "
                f"+{report.utterances_inserted} utterances, "
                f"{report.conflicts_recorded} conflicts."
            )
            self.refresh()

        def _on_resolve_conflict_clicked(self, _checked: bool = False) -> None:
            row = self.conflicts_list.currentRow()
            if not (0 <= row < len(self.presenter.conflicts)):
                self.status_label.setText("Select a conflict to resolve.")
                return
            winning_source_id = self.winning_source_input.text().strip()
            if not winning_source_id:
                self.status_label.setText("Enter a winning source_id.")
                return
            conflict = self.presenter.conflicts[row]
            try:
                self.presenter.resolve_conflict(
                    conflict.id,
                    winning_source_id,
                    resolved_by=self.resolver_name_input.text().strip() or "studio-user",
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Conflict resolution failed: {exc}")
                return
            self.status_label.setText(f"Resolved conflict {conflict.id}.")
            self.refresh()

else:
    CorpusView = None  # type: ignore[assignment,misc]


__all__ = ["CORPUS_ADAPTER_IDS", "CorpusPresenter", "CorpusView"]
