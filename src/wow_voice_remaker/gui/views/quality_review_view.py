"""Quality Review workflow view: mastering, signal/ASR QC triage, and gated approval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import QCStatus, RemakerError
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.providers.contracts import ASRProvider

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService


class QualityReviewPresenter:
    """Pure-Python presenter for mastering, automated QC checks, and artifact approval triage."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.artifacts: list[dict[str, Any]] = []
        self.selected_artifact_id: str | None = None
        self.selected_checks: list[dict[str, Any]] = []
        self.last_master_report: dict[str, Any] | None = None
        self.last_qc_report: dict[str, Any] | None = None
        self.last_approval_report: dict[str, Any] | None = None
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
        qc_status: QCStatus | str | None = None,
    ) -> list[dict[str, Any]]:
        """Reload delivery artifacts and QC summaries via StudioService."""
        if service is not None:
            self._service = service
        self.last_error = None
        if self._service is None:
            self.artifacts = []
            self.selected_artifact_id = None
            self.selected_checks = []
            return []

        self.artifacts = self._service.list_qc_results(qc_status=qc_status)
        if self.selected_artifact_id and any(
            str(a["id"]) == self.selected_artifact_id for a in self.artifacts
        ):
            self.selected_checks = self._service.list_qc_results(
                artifact_id=self.selected_artifact_id
            )
        elif self.artifacts:
            first_id = str(self.artifacts[0]["id"])
            self.selected_artifact_id = first_id
            self.selected_checks = self._service.list_qc_results(artifact_id=first_id)
        else:
            self.selected_artifact_id = None
            self.selected_checks = []
        return self.artifacts

    def master_succeeded_jobs(
        self,
        preset_id: str | None = None,
        *,
        job_ids: Sequence[str] | None = None,
        force_remaster: bool = False,
        max_workers: int | None = None,
    ) -> dict[str, Any]:
        """Master succeeded render jobs via StudioService."""
        svc = self._require_service()
        self.last_error = None
        report = svc.master_succeeded_jobs(
            preset_id=preset_id,
            job_ids=job_ids,
            force_remaster=force_remaster,
            max_workers=max_workers,
        )
        self.last_master_report = report
        self.refresh()
        return report

    def run_qc(
        self,
        *,
        asr_provider: ASRProvider | None = None,
        use_local_asr: bool = False,
        watchlist: Sequence[str] = (),
        artifact_ids: Sequence[str] | None = None,
        include_already_checked: bool = False,
        max_workers: int | None = None,
    ) -> dict[str, Any]:
        """Run automated Signal QC (and optional ASR QC) via StudioService."""
        svc = self._require_service()
        self.last_error = None
        report = svc.run_qc(
            asr_provider=asr_provider,
            use_local_asr=use_local_asr,
            watchlist=watchlist,
            artifact_ids=artifact_ids,
            include_already_checked=include_already_checked,
            max_workers=max_workers,
        )
        self.last_qc_report = report
        self.refresh()
        return report

    def list_qc_results(
        self,
        *,
        artifact_id: str | None = None,
        qc_status: QCStatus | str | None = None,
    ) -> list[dict[str, Any]]:
        """List delivery artifacts or per-artifact QC check records."""
        svc = self._require_service()
        return svc.list_qc_results(artifact_id=artifact_id, qc_status=qc_status)

    def select_artifact(self, artifact_id: str) -> list[dict[str, Any]]:
        """Load per-check QC details for a specific delivery artifact."""
        svc = self._require_service()
        self.selected_artifact_id = artifact_id
        self.selected_checks = svc.list_qc_results(artifact_id=artifact_id)
        return self.selected_checks

    def approve_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        *,
        allow_warning: bool = True,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        """Approve a delivery artifact, requiring an explicit override_reason if QC failed."""
        svc = self._require_service()
        self.last_error = None
        matching = next((a for a in self.artifacts if str(a["id"]) == artifact_id), None)
        if matching is not None and str(matching.get("qc_status")) == QCStatus.FAILED.value:
            if not (override_reason and override_reason.strip()):
                raise RemakerError(
                    "Cannot approve a QC-failed artifact without an explicit override_reason"
                )
        result = svc.approve_artifact(
            artifact_id,
            reviewed_by,
            allow_warning=allow_warning,
            override_reason=override_reason,
        )
        self.refresh()
        return result

    def reject_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        reason: str,
    ) -> dict[str, Any]:
        """Reject a delivery artifact with explicit reviewer provenance."""
        svc = self._require_service()
        self.last_error = None
        result = svc.reject_artifact(artifact_id, reviewed_by, reason)
        self.refresh()
        return result

    def approve_passing_artifacts(
        self,
        reviewed_by: str,
        *,
        allow_warning: bool = True,
    ) -> dict[str, Any]:
        """Bulk-approve QC-passing artifacts while skipping QC-failed items."""
        svc = self._require_service()
        self.last_error = None
        report = svc.approve_passing_artifacts(reviewed_by, allow_warning=allow_warning)
        self.last_approval_report = report
        self.refresh()
        return report


if pyside6_available():
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class QualityReviewView(QWidget):
        """PySide6 Quality Review screen for mastering, automated QC, and approval triage."""

        def __init__(
            self,
            presenter: QualityReviewPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or QualityReviewPresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(QLabel("Quality Review — Mastering, Signal/ASR QC & Approval", self))

            top_row = QHBoxLayout()
            self.master_button = QPushButton("Master Succeeded Jobs", self)
            self.master_button.clicked.connect(self._on_master_clicked)
            top_row.addWidget(self.master_button)

            self.run_qc_button = QPushButton("Run Automated QC", self)
            self.run_qc_button.clicked.connect(self._on_run_qc_clicked)
            top_row.addWidget(self.run_qc_button)

            self.allow_warnings = QCheckBox("Include warnings", self)
            top_row.addWidget(self.allow_warnings)

            self.approve_passing_button = QPushButton("Approve All Passing", self)
            self.approve_passing_button.clicked.connect(self._on_approve_passing_clicked)
            top_row.addWidget(self.approve_passing_button)

            self.filter_combo = QComboBox(self)
            self.filter_combo.addItems(["all", *[s.value for s in QCStatus]])
            self.filter_combo.currentTextChanged.connect(self._on_filter_changed)
            top_row.addWidget(self.filter_combo)
            layout.addLayout(top_row)

            checks_row = QHBoxLayout()
            self.use_local_asr = QCheckBox("Transcribe with local Faster-Whisper (GPU)", self)
            self.recheck = QCheckBox("Recheck existing results", self)
            checks_row.addWidget(self.use_local_asr)
            checks_row.addWidget(self.recheck)
            layout.addLayout(checks_row)

            self.status_label = QLabel("Ready.", self)
            layout.addWidget(self.status_label)

            layout.addWidget(QLabel("Delivery Artifacts", self))
            self.artifacts_list = QListWidget(self)
            self.artifacts_list.setMaximumHeight(140)
            self.artifacts_list.currentRowChanged.connect(self._on_artifact_row_changed)
            layout.addWidget(self.artifacts_list)

            layout.addWidget(QLabel("Selected Artifact QC Checks", self))
            self.checks_view = QPlainTextEdit(self)
            self.checks_view.setReadOnly(True)
            self.checks_view.setMaximumHeight(110)
            layout.addWidget(self.checks_view)

            triage_row = QHBoxLayout()
            self.reviewer_input = QLineEdit("studio-user", self)
            triage_row.addWidget(self.reviewer_input)

            self.reason_input = QLineEdit(self)
            self.reason_input.setPlaceholderText(
                "Override reason (for failed QC) or rejection note"
            )
            triage_row.addWidget(self.reason_input, 1)

            self.approve_button = QPushButton("Approve Selected", self)
            self.approve_button.clicked.connect(self._on_approve_selected_clicked)
            triage_row.addWidget(self.approve_button)

            self.reject_button = QPushButton("Reject Selected", self)
            self.reject_button.clicked.connect(self._on_reject_selected_clicked)
            triage_row.addWidget(self.reject_button)
            layout.addLayout(triage_row)

        def _current_qc_filter(self) -> str | None:
            selected = self.filter_combo.currentText()
            return None if selected == "all" else selected

        def refresh(self, service: StudioService | None = None) -> None:
            """Reload delivery artifacts and QC details."""
            try:
                self.presenter.refresh(service, qc_status=self._current_qc_filter())
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.artifacts_list.blockSignals(True)
            self.artifacts_list.clear()
            selected_row = -1
            for idx, art in enumerate(self.presenter.artifacts):
                aid = str(art.get("id"))
                summary = art.get("qc_summary") or {}
                mode = summary.get(
                    "asr_mode", "legacy" if summary.get("wer") is not None else "none"
                )
                self.artifacts_list.addItem(
                    f"{aid} | qc={art.get('qc_status')} | ASR={mode} | "
                    f"approval={art.get('approval_status')} | {art.get('duration_ms')} ms"
                )
                if aid == self.presenter.selected_artifact_id:
                    selected_row = idx
            if selected_row >= 0:
                self.artifacts_list.setCurrentRow(selected_row)
            self.artifacts_list.blockSignals(False)
            self._sync_checks_view()

        def _sync_checks_view(self) -> None:
            lines = [
                f"[{chk.get('severity')}] {chk.get('check_code')} "
                f"passed={bool(chk.get('passed'))} measured={chk.get('measured_value')}"
                for chk in self.presenter.selected_checks
            ]
            for art in self.presenter.artifacts:
                if art.get("id") != self.presenter.selected_artifact_id:
                    continue
                summary = art.get("qc_summary") or {}
                if summary.get("tempo") is not None:
                    lines.insert(
                        0, f"Slowed to {summary['tempo']:.0%} for a {summary.get('pace')} voice"
                    )
                if summary.get("wer") is not None:
                    lines[:0] = [
                        f"WER {summary['wer']:.1%} | {summary.get('asr_model_id') or 'Unknown'}",
                        summary.get("transcript") or "Empty transcript",
                    ]
                break
            self.checks_view.setPlainText("\n".join(lines) if lines else "No QC checks recorded.")

        def _on_filter_changed(self, _text: str) -> None:
            if self.presenter.service is not None:
                self.refresh()

        def _on_artifact_row_changed(self, row: int) -> None:
            if 0 <= row < len(self.presenter.artifacts):
                aid = str(self.presenter.artifacts[row]["id"])
                try:
                    self.presenter.select_artifact(aid)
                except Exception as exc:
                    self.presenter.last_error = str(exc)
                    self.status_label.setText(f"Failed to load QC checks: {exc}")
                    return
                self._sync_checks_view()

        def _on_master_clicked(self, _checked: bool = False) -> None:
            try:
                res = self.presenter.master_succeeded_jobs()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Mastering failed: {exc}")
                return
            self.status_label.setText(
                f"Mastered {res.get('mastered_count', 0)} clips "
                f"(failed: {res.get('failed_count', 0)})."
            )
            self.refresh()

        def _on_run_qc_clicked(self, _checked: bool = False) -> None:
            try:
                use_asr, recheck = self.use_local_asr.isChecked(), self.recheck.isChecked()
                self.use_local_asr.setChecked(False)
                self.recheck.setChecked(False)
                res = self.presenter.run_qc(
                    use_local_asr=use_asr, include_already_checked=recheck
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"QC failed: {exc}")
                return
            self.status_label.setText(
                f"QC evaluated={res.get('evaluated', 0)} "
                f"(passed={res.get('passed', 0)}, warning={res.get('warning', 0)}, "
                f"failed={res.get('failed', 0)})."
            )
            self.refresh()

        def _on_approve_passing_clicked(self, _checked: bool = False) -> None:
            try:
                allow_warning = self.allow_warnings.isChecked()
                self.allow_warnings.setChecked(False)
                res = self.presenter.approve_passing_artifacts(
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                    allow_warning=allow_warning,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Bulk approve failed: {exc}")
                return
            self.status_label.setText(
                f"Approved {res.get('approved_count', 0)} passing artifacts "
                f"(skipped failed: {res.get('skipped_failed_count', 0)})."
            )
            self.refresh()

        def _on_approve_selected_clicked(self, _checked: bool = False) -> None:
            aid = self.presenter.selected_artifact_id
            if not aid:
                self.status_label.setText("Select an artifact to approve.")
                return
            reason = self.reason_input.text().strip() or None
            try:
                self.presenter.approve_artifact(
                    aid,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                    override_reason=reason,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Approve failed: {exc}")
                return
            self.status_label.setText(f"Approved artifact {aid}.")
            self.refresh()

        def _on_reject_selected_clicked(self, _checked: bool = False) -> None:
            aid = self.presenter.selected_artifact_id
            if not aid:
                self.status_label.setText("Select an artifact to reject.")
                return
            reason = self.reason_input.text().strip()
            if not reason:
                self.status_label.setText("Enter a rejection reason.")
                return
            try:
                self.presenter.reject_artifact(
                    aid,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                    reason=reason,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Reject failed: {exc}")
                return
            self.status_label.setText(f"Rejected artifact {aid}.")
            self.refresh()

else:
    QualityReviewView = None  # type: ignore[assignment,misc]


__all__ = ["QualityReviewPresenter", "QualityReviewView"]
