"""Script Review workflow view: immutable source text beside editable speech revisions."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import DeliveryPlan, DynamicVarPolicy, RemakerError
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.providers.contracts import TextProvider

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService


class ScriptReviewPresenter:
    """Pure-Python presenter preserving immutable source_text beside editable speech revisions."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.utterances: list[dict[str, Any]] = []
        self.selected_utterance_id: str | None = None
        self.selected_detail: dict[str, Any] | None = None
        self.last_prepare_report: dict[str, Any] | None = None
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
        limit: int = 200,
        offset: int = 0,
        content_type: str | None = None,
        locale: str | None = None,
    ) -> list[dict[str, Any]]:
        """Reload utterances and refresh detail for the active selection."""
        if service is not None:
            self._service = service
        self.last_error = None
        if self._service is None:
            self.utterances = []
            self.selected_utterance_id = None
            self.selected_detail = None
            return []

        self.utterances = self._service.list_utterances(
            limit=limit,
            offset=offset,
            content_type=content_type,
            locale=locale,
        )
        if self.selected_utterance_id and any(
            str(u["id"]) == self.selected_utterance_id for u in self.utterances
        ):
            self.selected_detail = self._service.get_utterance_detail(self.selected_utterance_id)
        elif self.utterances:
            first_id = str(self.utterances[0]["id"])
            self.selected_utterance_id = first_id
            self.selected_detail = self._service.get_utterance_detail(first_id)
        else:
            self.selected_utterance_id = None
            self.selected_detail = None
        return self.utterances

    def select_utterance(self, utterance_id: str) -> dict[str, Any]:
        """Load immutable source_text, revisions, and voice resolution for an utterance."""
        svc = self._require_service()
        self.last_error = None
        detail = svc.get_utterance_detail(utterance_id)
        self.selected_utterance_id = utterance_id
        self.selected_detail = detail
        return detail

    def immutable_source_text(self) -> str:
        """Return the read-only canonical game source_text for the selected utterance."""
        if self.selected_detail is None:
            return ""
        return str(self.selected_detail.get("utterance", {}).get("source_text", ""))

    def latest_revision(self) -> dict[str, Any] | None:
        """Return the latest numbered utterance_revision dict for the selected utterance."""
        if self.selected_detail is None:
            return None
        revisions = self.selected_detail.get("revisions", [])
        for revision in reversed(revisions):
            if revision.get("is_current_source", True):
                return dict(revision)
        return None

    def prepare_text(
        self,
        *,
        policy: DynamicVarPolicy | str | None = None,
        locale: str | None = None,
        utterance_ids: Sequence[str] | None = None,
        use_llm: bool = False,
        text_provider: TextProvider | None = None,
        auto_approve_deterministic: bool = False,
        reviewed_by: str = "system",
        max_chunk_chars: int = 280,
    ) -> dict[str, Any]:
        """Run deterministic 6-stage text preparation (and optional LLM hook)."""
        svc = self._require_service()
        self.last_error = None
        report = svc.prepare_text(
            policy=policy,
            locale=locale,
            utterance_ids=utterance_ids,
            use_llm=use_llm,
            text_provider=text_provider,
            auto_approve_deterministic=auto_approve_deterministic,
            reviewed_by=reviewed_by,
            max_chunk_chars=max_chunk_chars,
        )
        self.last_prepare_report = report
        self.refresh()
        return report

    def update_revision_text(
        self,
        utterance_id: str,
        spoken_text: str,
        reviewed_by: str,
        *,
        delivery_plan: DeliveryPlan | None = None,
        approve: bool = True,
    ) -> dict[str, Any]:
        """Persist a new editable speech-safe utterance_revision without mutating source_text."""
        svc = self._require_service()
        self.last_error = None
        current = self.selected_utterance_id == utterance_id and self.selected_detail is not None
        detail = self.selected_detail if current else None
        latest = self.latest_revision() if current else None
        created = svc.update_revision_text(
            utterance_id,
            spoken_text,
            reviewed_by,
            delivery_plan=delivery_plan,
            approve=approve,
            expected_revision_id=latest["id"] if latest else None,
            expected_source_id=detail["utterance"]["effective_source_id"] if detail else None,
        )
        self.selected_utterance_id = utterance_id
        self.refresh()
        return created

    def approve_revision(self, revision_id: str, reviewed_by: str) -> dict[str, Any]:
        """Explicitly approve a single speech-safe utterance revision."""
        svc = self._require_service()
        self.last_error = None
        approved = svc.approve_revision(revision_id, reviewed_by, require_latest=True)
        self.refresh()
        return approved

    def approve_revisions(
        self,
        reviewed_by: str,
        *,
        include_needs_review: bool = False,
        utterance_ids: Sequence[str] | None = None,
    ) -> int:
        """Bulk-approve prepared utterance revisions via StudioService."""
        svc = self._require_service()
        self.last_error = None
        count = svc.approve_revisions(
            reviewed_by,
            include_needs_review=include_needs_review,
            utterance_ids=utterance_ids,
        )
        self.refresh()
        return count

    def import_pronunciations(self, json_path: Path | str) -> int:
        """Import pronunciation dictionary entries into the project."""
        svc = self._require_service()
        return svc.import_pronunciations(json_path)

    def list_pronunciations(self, *, locale: str | None = None) -> list[Any]:
        """List stored pronunciation entries."""
        svc = self._require_service()
        return svc.list_pronunciations(locale=locale)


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

    class ScriptReviewView(QWidget):
        """PySide6 Script Review screen showing immutable source_text beside editable revisions."""

        def __init__(
            self,
            presenter: ScriptReviewPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or ScriptReviewPresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(
                QLabel("Script Review — Immutable Source Text vs. Speech Revision", self)
            )

            toolbar = QHBoxLayout()
            self.policy_combo = QComboBox(self)
            self.policy_combo.addItems([p.value for p in DynamicVarPolicy])
            toolbar.addWidget(self.policy_combo)

            self.reviewer_input = QLineEdit("studio-user", self)
            toolbar.addWidget(self.reviewer_input)

            self.glimmer_checkbox = QCheckBox("Local Glimmer for selected line", self)
            toolbar.addWidget(self.glimmer_checkbox)
            self.prepare_button = QPushButton("Prepare Text", self)
            self.prepare_button.clicked.connect(self._on_prepare_clicked)
            toolbar.addWidget(self.prepare_button)

            self.approve_revision_button = QPushButton("Approve Revision", self)
            self.approve_revision_button.clicked.connect(self._on_approve_revision_clicked)
            toolbar.addWidget(self.approve_revision_button)
            layout.addLayout(toolbar)

            self.status_label = QLabel("Ready.", self)
            layout.addWidget(self.status_label)

            self.utterances_list = QListWidget(self)
            self.utterances_list.setMaximumHeight(130)
            self.utterances_list.currentRowChanged.connect(self._on_utterance_row_changed)
            layout.addWidget(self.utterances_list)

            compare_row = QHBoxLayout()
            left_col = QVBoxLayout()
            left_col.addWidget(QLabel("Immutable Source Text (Read-Only)", self))
            self.source_text_view = QPlainTextEdit(self)
            self.source_text_view.setReadOnly(True)
            left_col.addWidget(self.source_text_view)
            compare_row.addLayout(left_col, 1)

            right_col = QVBoxLayout()
            right_col.addWidget(QLabel("Editable Speech-Safe Utterance Revision", self))
            self.spoken_text_editor = QPlainTextEdit(self)
            right_col.addWidget(self.spoken_text_editor)
            self.save_revision_button = QPushButton("Save Draft", self)
            self.save_revision_button.clicked.connect(self._on_save_revision_clicked)
            right_col.addWidget(self.save_revision_button)
            compare_row.addLayout(right_col, 1)
            layout.addLayout(compare_row)

        def refresh(self, service: StudioService | None = None) -> None:
            """Refresh utterance list and side-by-side source/revision editors."""
            if service is not None and service is not self.presenter.service:
                self.glimmer_checkbox.setChecked(False)
            try:
                self.presenter.refresh(service)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.utterances_list.blockSignals(True)
            self.utterances_list.clear()
            selected_row = -1
            for idx, utt in enumerate(self.presenter.utterances):
                uid = str(utt.get("id"))
                status = utt.get("revision_approval_status") or "unprepared"
                npc_name = utt.get("npc_name") or utt.get("speaker_key")
                self.utterances_list.addItem(
                    f"{uid} | {npc_name} [{utt.get('content_type')}] ({status})"
                )
                if uid == self.presenter.selected_utterance_id:
                    selected_row = idx
            if selected_row >= 0:
                self.utterances_list.setCurrentRow(selected_row)
            self.utterances_list.blockSignals(False)
            self._sync_editors()

        def _sync_editors(self) -> None:
            original = self.presenter.immutable_source_text()
            detail = self.presenter.selected_detail or {}
            selected = detail.get("utterance", {}).get("effective_source_text", original)
            self.source_text_view.setPlainText(
                original if original == selected
                else f"Selected source\n{selected}\n\nOriginal import\n{original}"
            )
            latest = self.presenter.latest_revision()
            self.spoken_text_editor.setPlainText(
                str(latest.get("spoken_text", "")) if latest is not None else ""
            )

        def _on_utterance_row_changed(self, row: int) -> None:
            if 0 <= row < len(self.presenter.utterances):
                uid = str(self.presenter.utterances[row]["id"])
                try:
                    self.presenter.select_utterance(uid)
                except Exception as exc:
                    self.presenter.last_error = str(exc)
                    self.status_label.setText(f"Load utterance failed: {exc}")
                    return
                self._sync_editors()

        def _on_prepare_clicked(self, _checked: bool = False) -> None:
            try:
                use_llm = self.glimmer_checkbox.isChecked()
                selected = self.presenter.selected_utterance_id
                if use_llm and selected is None:
                    self.status_label.setText("Select a line for local Glimmer first.")
                    return
                report = self.presenter.prepare_text(
                    policy=self.policy_combo.currentText(),
                    utterance_ids=[selected] if use_llm and selected else None,
                    use_llm=use_llm,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Prepare text failed: {exc}")
                return
            status = (
                f"Prepared {report.get('prepared_count', 0)} revisions "
                f"({report.get('needs_review_count', 0)} need review)."
            )
            if use_llm:
                status += (
                    f" Glimmer applied {report['llm_applied']}, "
                    f"fallback {report['fallback_count']}."
                )
            self.status_label.setText(status)
            self.refresh()

        def _on_save_revision_clicked(self, _checked: bool = False) -> None:
            uid = self.presenter.selected_utterance_id
            if not uid:
                self.status_label.setText("Select an utterance first.")
                return
            spoken = self.spoken_text_editor.toPlainText().strip()
            if not spoken:
                self.status_label.setText("Spoken revision text cannot be empty.")
                return
            try:
                rev = self.presenter.update_revision_text(
                    uid,
                    spoken,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                    approve=False,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Save revision failed: {exc}")
                return
            self.status_label.setText(f"Saved revision #{rev.get('revision_number')}.")
            self.refresh()

        def _on_approve_revision_clicked(self, _checked: bool = False) -> None:
            latest = self.presenter.latest_revision()
            if latest is None:
                self.status_label.setText("No prepared revision to approve.")
                return
            if self.spoken_text_editor.toPlainText().strip() != latest["spoken_text"]:
                self.status_label.setText("Save your edits as a draft before approving.")
                return
            try:
                self.presenter.approve_revision(
                    str(latest["id"]),
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Approve revision failed: {exc}")
                return
            self.status_label.setText(f"Approved revision {latest['id']}.")
            self.refresh()

else:
    ScriptReviewView = None  # type: ignore[assignment,misc]


__all__ = ["ScriptReviewPresenter", "ScriptReviewView"]
