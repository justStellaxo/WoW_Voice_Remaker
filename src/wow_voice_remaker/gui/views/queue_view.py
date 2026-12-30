"""Generation Queue workflow view: persistent batch queue, pause/resume, retries, and recovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import JobState, RemakerError
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.providers.contracts import TTSProvider

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService


class QueuePresenter:
    """Pure-Python presenter for persistent render queue controls and status monitoring."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.status_summary: Any | None = None
        self.jobs: list[dict[str, Any]] = []
        self.paused: bool = False
        self.last_build_report: Any | None = None
        self.last_run_report: Any | None = None
        self.log_lines: list[str] = []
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

    def _append_log(self, message: str) -> None:
        self.log_lines.append(message)

    def pause(self) -> bool:
        """Pause queue progression between jobs."""
        self.paused = True
        self._append_log("Queue paused by user.")
        return self.paused

    def resume(self) -> bool:
        """Resume queue progression."""
        self.paused = False
        self._append_log("Queue resumed by user.")
        return self.paused

    def toggle_pause(self) -> bool:
        """Toggle pause/resume state and return updated ``paused`` flag."""
        return self.resume() if self.paused else self.pause()

    def should_pause(self) -> bool:
        """Callback inspected by StudioService between render jobs."""
        return self.paused

    def refresh(
        self,
        service: StudioService | None = None,
        *,
        state: JobState | str | None = None,
    ) -> Any:
        """Reload queue counts and render job list from StudioService."""
        if service is not None:
            self._service = service
        self.last_error = None
        if self._service is None:
            self.status_summary = None
            self.jobs = []
            return None

        self.status_summary = self._service.queue_status()
        self.jobs = self._service.list_render_jobs(state=state)
        return self.status_summary

    def build_render_queue(
        self,
        *,
        provider_id: str | None = None,
        model_revision: str | None = None,
        mastering_preset_id: str | None = None,
        generation_params: Mapping[str, Any] | None = None,
        max_attempts: int = 3,
        only_approved_revisions: bool = False,
        skip_progress: bool = False,
    ) -> Any:
        """Enqueue render jobs with content-addressed cache deduplication."""
        svc = self._require_service()
        self.last_error = None
        report = svc.build_render_queue(
            provider_id=provider_id,
            model_revision=model_revision,
            mastering_preset_id=mastering_preset_id,
            generation_params=generation_params,
            max_attempts=max_attempts,
            only_approved_revisions=only_approved_revisions,
            skip_progress=skip_progress,
        )
        self.last_build_report = report
        self._append_log(
            f"Built queue: created={report.created}, cache_hits={report.cache_hits}, "
            f"skipped_excluded={report.skipped_excluded}, "
            f"skipped_progress={report.skipped_progress}"
        )
        self.refresh()
        return report

    def run_render_queue(
        self,
        *,
        tts_provider: TTSProvider | None = None,
        batch_size: int = 16,
        max_jobs: int | None = None,
        lease_owner: str = "gui-worker",
        lease_ttl_seconds: int = 300,
        reclaim_stale: bool = True,
    ) -> Any:
        """Run queued jobs via StudioService respecting pause/resume state."""
        svc = self._require_service()
        self.last_error = None
        report = svc.run_render_queue(
            tts_provider=tts_provider,
            batch_size=batch_size,
            max_jobs=max_jobs,
            lease_owner=lease_owner,
            lease_ttl_seconds=lease_ttl_seconds,
            should_pause=self.should_pause,
            reclaim_stale=reclaim_stale,
        )
        self.last_run_report = report
        self._append_log(
            f"Ran queue: processed={report.processed}, succeeded={report.succeeded}, "
            f"cache_hits={report.cache_hits}, failed={report.failed}, paused={report.paused}"
        )
        self.refresh()
        return report

    def run_render_queue_subprocess(
        self,
        *,
        sample_rate_hz: int = 44100,
        engine_id: str | None = None,
        model_revision: str | None = None,
        batch_size: int = 16,
        max_workers: int | None = None,
        max_jobs: int | None = None,
        lease_owner: str = "gui-subprocess-worker",
        lease_ttl_seconds: int = 300,
        reclaim_stale: bool = True,
        worker_command: Sequence[str] | None = None,
        default_timeout_s: float | None = None,
    ) -> Any:
        """Run queued jobs through a supervised worker subprocess via StudioService."""
        svc = self._require_service()
        self.last_error = None
        report = svc.run_render_queue_subprocess(
            sample_rate_hz=sample_rate_hz,
            engine_id=engine_id,
            model_revision=model_revision,
            batch_size=batch_size,
            max_workers=max_workers,
            max_jobs=max_jobs,
            lease_owner=lease_owner,
            lease_ttl_seconds=lease_ttl_seconds,
            should_pause=self.should_pause,
            reclaim_stale=reclaim_stale,
            worker_command=worker_command,
            default_timeout_s=default_timeout_s,
        )
        self.last_run_report = report
        self._append_log(
            f"Ran subprocess queue: processed={report.processed}, succeeded={report.succeeded}, "
            f"failed={report.failed}, paused={report.paused}"
        )
        self.refresh()
        return report

    def queue_status(self) -> Any:
        """Fetch current QueueStatusSummary via StudioService."""
        svc = self._require_service()
        self.status_summary = svc.queue_status()
        return self.status_summary

    def list_render_jobs(self, *, state: JobState | str | None = None) -> list[dict[str, Any]]:
        """List render jobs optionally filtered by JobState."""
        svc = self._require_service()
        self.jobs = svc.list_render_jobs(state=state)
        return self.jobs

    def retry_failed_jobs(self) -> int:
        """Reset all failed render jobs to pending."""
        svc = self._require_service()
        count = svc.retry_failed_jobs()
        self._append_log(f"Retried {count} failed jobs.")
        self.refresh()
        return count

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a specific render job by ID."""
        svc = self._require_service()
        cancelled = svc.cancel_job(job_id)
        self._append_log(f"Cancel job {job_id}: {cancelled}")
        self.refresh()
        return cancelled

    def reclaim_stale_jobs(
        self,
        *,
        now_iso: str | None = None,
        force_all_running: bool = False,
    ) -> list[str]:
        """Reclaim stale running jobs for crash recovery."""
        svc = self._require_service()
        reclaimed = svc.reclaim_stale_jobs(
            now_iso=now_iso,
            force_all_running=force_all_running,
        )
        self._append_log(f"Reclaimed {len(reclaimed)} stale jobs.")
        self.refresh()
        return reclaimed

    def format_status_text(self) -> str:
        """Format a single-line status summary of queue state and pause status."""
        pause_tag = "PAUSED" if self.paused else "ACTIVE"
        summary = self.status_summary
        if summary is None:
            return f"Queue [{pause_tag}]: No workspace loaded"
        counts = ", ".join(
            f"{k}={v}" for k, v in sorted(summary.counts_by_state.items())
        )
        return f"Queue [{pause_tag}] total={summary.total} ({counts})"


if pyside6_available():
    from PySide6.QtWidgets import (
        QCheckBox,
        QHBoxLayout,
        QLabel,
        QListWidget,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class QueueView(QWidget):
        """PySide6 Generation Queue screen with batch controls, pause/resume, and logs."""

        def __init__(
            self,
            presenter: QueuePresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or QueuePresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(
                QLabel("Generation Queue — Persistent Batch Rendering & Checkpoints", self)
            )

            self.status_label = QLabel(self.presenter.format_status_text(), self)
            layout.addWidget(self.status_label)

            btn_row = QHBoxLayout()
            self.build_button = QPushButton("Build Queue", self)
            self.build_button.clicked.connect(self._on_build_clicked)
            btn_row.addWidget(self.build_button)

            self.run_button = QPushButton("Run Queue (Subprocess)", self)
            self.run_button.clicked.connect(self._on_run_clicked)
            btn_row.addWidget(self.run_button)

            self.pause_resume_button = QPushButton("Pause", self)
            self.pause_resume_button.clicked.connect(self._on_toggle_pause_clicked)
            btn_row.addWidget(self.pause_resume_button)

            self.retry_button = QPushButton("Retry Failed", self)
            self.retry_button.clicked.connect(self._on_retry_clicked)
            btn_row.addWidget(self.retry_button)

            self.cancel_button = QPushButton("Cancel Selected", self)
            self.cancel_button.clicked.connect(self._on_cancel_clicked)
            btn_row.addWidget(self.cancel_button)

            self.reclaim_button = QPushButton("Reclaim Stale", self)
            self.reclaim_button.clicked.connect(self._on_reclaim_clicked)
            btn_row.addWidget(self.reclaim_button)
            layout.addLayout(btn_row)

            self.skip_progress_checkbox = QCheckBox(
                "Leave out quest progress lines (the player never plays them)", self
            )
            layout.addWidget(self.skip_progress_checkbox)

            layout.addWidget(QLabel("Render Jobs", self))
            self.jobs_list = QListWidget(self)
            self.jobs_list.setMaximumHeight(160)
            layout.addWidget(self.jobs_list)

            layout.addWidget(QLabel("Queue Log", self))
            self.log_view = QPlainTextEdit(self)
            self.log_view.setReadOnly(True)
            self.log_view.setMaximumHeight(120)
            layout.addWidget(self.log_view)

        def refresh(self, service: StudioService | None = None) -> None:
            """Refresh queue counts, job listing, pause label, and log output."""
            try:
                self.presenter.refresh(service)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.status_label.setText(self.presenter.format_status_text())
            self.pause_resume_button.setText("Resume" if self.presenter.paused else "Pause")

            self.jobs_list.clear()
            for job in self.presenter.jobs:
                self.jobs_list.addItem(
                    f"{job.get('id')} | state={job.get('state')} | "
                    f"provider={job.get('provider_id')} | attempts={job.get('attempt_count')}"
                )
            self.log_view.setPlainText("\n".join(self.presenter.log_lines))

        def _on_build_clicked(self, _checked: bool = False) -> None:
            try:
                self.presenter.build_render_queue(
                    skip_progress=self.skip_progress_checkbox.isChecked()
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Build failed: {exc}")
                return
            self.refresh()

        def _on_run_clicked(self, _checked: bool = False) -> None:
            try:
                self.presenter.run_render_queue_subprocess()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Run failed: {exc}")
                return
            self.refresh()

        def _on_toggle_pause_clicked(self, _checked: bool = False) -> None:
            self.presenter.toggle_pause()
            self.refresh()

        def _on_retry_clicked(self, _checked: bool = False) -> None:
            try:
                self.presenter.retry_failed_jobs()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Retry failed: {exc}")
                return
            self.refresh()

        def _on_cancel_clicked(self, _checked: bool = False) -> None:
            row = self.jobs_list.currentRow()
            if not (0 <= row < len(self.presenter.jobs)):
                self.status_label.setText("Select a render job to cancel.")
                return
            job_id = str(self.presenter.jobs[row]["id"])
            try:
                self.presenter.cancel_job(job_id)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Cancel failed: {exc}")
                return
            self.refresh()

        def _on_reclaim_clicked(self, _checked: bool = False) -> None:
            try:
                self.presenter.reclaim_stale_jobs()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Reclaim failed: {exc}")
                return
            self.refresh()

else:
    QueueView = None  # type: ignore[assignment,misc]


__all__ = ["QueuePresenter", "QueueView"]
