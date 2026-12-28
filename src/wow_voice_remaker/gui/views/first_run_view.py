"""First Run workflow view: system doctor, WoW discovery, and license-gated model catalog."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import DoctorReport, ModelRecipe, ModelTask, ModelTier
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.license_dialog import (
    LicenseConfirmationDialog,
    LicenseGateState,
    LicenseReviewModel,
)

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService


class FirstRunPresenter:
    """Pure-Python presenter for First Run diagnostics and model license gating."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.doctor_report: DoctorReport | None = None
        self.models: tuple[ModelRecipe, ...] = ()
        self.selected_recipe_id: str | None = None
        self.confirmed_licenses: dict[str, LicenseReviewModel] = {}
        self.last_error: str | None = None

    @property
    def service(self) -> StudioService | None:
        return self._service

    def set_service(self, service: StudioService | None) -> None:
        self._service = service

    def refresh(
        self,
        service: StudioService | None = None,
        *,
        extra_wow_roots: Iterable[Path | str] = (),
    ) -> dict[str, Any]:
        """Run system doctor and load the reviewed model recipe catalog."""
        if service is not None:
            self._service = service
        self.last_error = None

        if self._service is not None:
            self.doctor_report = self._service.doctor(extra_wow_roots=extra_wow_roots)
            self.models = self._service.list_models()
        else:
            from wow_voice_remaker.config import run_doctor

            self.doctor_report = run_doctor(extra_wow_roots=extra_wow_roots)
            self.models = ()

        if self.models and (
            self.selected_recipe_id is None
            or all(recipe.id != self.selected_recipe_id for recipe in self.models)
        ):
            self.selected_recipe_id = self.models[0].id

        return {
            "doctor": self.doctor_report.to_dict() if self.doctor_report is not None else None,
            "model_count": len(self.models),
            "tts_models": [r.id for r in self.models if r.task == ModelTask.TTS],
            "text_models": [r.id for r in self.models if r.task == ModelTask.TEXT],
            "wow_install_candidates": (
                list(self.doctor_report.wow_install_candidates)
                if self.doctor_report is not None
                else []
            ),
            "warnings": list(self.doctor_report.warnings) if self.doctor_report is not None else [],
            "gpu_mode": self.gpu_mode_summary(),
        }

    def filter_models(
        self,
        *,
        task: ModelTask | str | None = None,
        tier: ModelTier | str | None = None,
    ) -> tuple[ModelRecipe, ...]:
        """Filter model recipes by task and/or tier via StudioService."""
        if self._service is not None:
            return self._service.list_models(task=task, tier=tier)
        resolved_task = ModelTask(task) if isinstance(task, str) else task
        resolved_tier = ModelTier(tier) if isinstance(tier, str) else tier
        out = list(self.models)
        if resolved_task is not None:
            out = [r for r in out if r.task == resolved_task]
        if resolved_tier is not None:
            out = [r for r in out if r.default_tier == resolved_tier]
        return tuple(out)

    def get_recipe(self, recipe_id: str) -> ModelRecipe:
        """Resolve a recipe by exact ID via StudioService or cached models."""
        if self._service is not None:
            return self._service.get_recipe(recipe_id)
        for recipe in self.models:
            if recipe.id == recipe_id:
                return recipe
        raise KeyError(f"Unknown model recipe: {recipe_id!r}")

    def select_recipe(self, recipe_id: str) -> ModelRecipe:
        """Select a recipe in the catalog and return its validated ModelRecipe."""
        recipe = self.get_recipe(recipe_id)
        self.selected_recipe_id = recipe.id
        return recipe

    def prepare_license_gate(self, recipe_id: str) -> LicenseGateState:
        """Build a fresh blocked LicenseGateState for the requested model recipe."""
        recipe = self.get_recipe(recipe_id)
        review = LicenseReviewModel.from_recipe(recipe)
        return LicenseGateState(review=review)

    def confirm_recipe_license(
        self,
        recipe_id: str,
        gate: LicenseGateState,
    ) -> LicenseReviewModel:
        """Record license confirmation only after explicit gate verification."""
        if gate.review.recipe_id != recipe_id:
            raise ValueError(
                f"License gate recipe mismatch: expected {recipe_id!r}, "
                f"got {gate.review.recipe_id!r}"
            )
        gate.require_confirmed()
        self.confirmed_licenses[recipe_id] = gate.review
        return gate.review

    def is_recipe_confirmed(self, recipe_id: str) -> bool:
        """Return True iff the user has explicitly confirmed upstream terms for ``recipe_id``."""
        return recipe_id in self.confirmed_licenses

    def gpu_mode_summary(self) -> str:
        """Return a concise GPU / CPU execution mode label for headers and status bars."""
        report = self.doctor_report
        if report is None:
            return "Hardware probe pending"
        if report.gpu_name and report.vram_total_mb is not None:
            free = report.vram_free_mb if report.vram_free_mb is not None else 0
            return f"Exclusive GPU: {report.gpu_name} ({free}/{report.vram_total_mb} MiB free)"
        return "CPU / Mock Mode (no GPU detected)"

    def format_diagnostics_lines(self) -> list[str]:
        """Format human-readable diagnostic summary lines for display."""
        report = self.doctor_report
        if report is None:
            return ["Diagnostics have not been run yet."]

        encoders = ", ".join(report.ffmpeg_encoders) if report.ffmpeg_encoders else "none"
        py_status = "OK" if report.python_supported else "UNSUPPORTED"
        lines = [
            f"Platform: {report.platform_name}",
            f"Python: {report.python_version} ({py_status})",
            f"SQLite: {report.sqlite_version}",
            f"GPU / VRAM: {self.gpu_mode_summary()} [{report.gpu_status}]",
            f"FFmpeg: {report.ffmpeg_path or 'not found'} (encoders: {encoders})",
            f"FFprobe: {report.ffprobe_path or 'not found'}",
            f"Disk Free: {report.disk_free_gb:.2f} GB",
            f"PySide6 Available: {'Yes' if report.pyside6_available else 'No'}",
            f"Keyring Available: {'Yes' if report.keyring_available else 'No'}",
            f"WoW Install Candidates: {len(report.wow_install_candidates)}",
        ]
        for candidate in report.wow_install_candidates:
            lines.append(f"  - {candidate}")
        if report.warnings:
            lines.append("Warnings:")
            for warning in report.warnings:
                lines.append(f"  * {warning}")
        return lines


if pyside6_available():
    from PySide6.QtWidgets import (
        QHBoxLayout,
        QLabel,
        QListWidget,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class FirstRunView(QWidget):
        """PySide6 First Run diagnostics and license-gated model catalog screen."""

        def __init__(
            self,
            presenter: FirstRunPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or FirstRunPresenter()

            layout = QVBoxLayout(self)
            header_row = QHBoxLayout()
            self.title_label = QLabel("First Run — System Readiness & Model Catalog", self)
            header_row.addWidget(self.title_label)
            header_row.addStretch(1)
            self.refresh_button = QPushButton("Run System Doctor", self)
            self.refresh_button.clicked.connect(self._on_refresh_clicked)
            header_row.addWidget(self.refresh_button)
            layout.addLayout(header_row)

            self.gpu_label = QLabel("GPU / Mode: Pending", self)
            self.python_label = QLabel("Python / SQLite: Pending", self)
            self.ffmpeg_label = QLabel("FFmpeg / Disk: Pending", self)
            layout.addWidget(self.gpu_label)
            layout.addWidget(self.python_label)
            layout.addWidget(self.ffmpeg_label)

            self.diagnostics_view = QPlainTextEdit(self)
            self.diagnostics_view.setReadOnly(True)
            self.diagnostics_view.setMaximumHeight(160)
            layout.addWidget(self.diagnostics_view)

            layout.addWidget(QLabel("Detected WoW Installations", self))
            self.wow_candidates_list = QListWidget(self)
            self.wow_candidates_list.setMaximumHeight(80)
            layout.addWidget(self.wow_candidates_list)

            layout.addWidget(QLabel("Reviewed Model Recipes (Metadata Only)", self))
            self.models_list = QListWidget(self)
            self.models_list.currentRowChanged.connect(self._on_model_row_changed)
            layout.addWidget(self.models_list)

            actions_row = QHBoxLayout()
            self.review_license_button = QPushButton("Review & Confirm Model License", self)
            self.review_license_button.clicked.connect(self._on_review_license_clicked)
            actions_row.addWidget(self.review_license_button)
            self.license_status_label = QLabel(
                "Select a model recipe to review upstream terms.",
                self,
            )
            actions_row.addWidget(self.license_status_label, 1)
            layout.addLayout(actions_row)

        def refresh(self, service: StudioService | None = None) -> None:
            """Refresh diagnostics and model catalog widgets from StudioService."""
            self.presenter.refresh(service)
            report = self.presenter.doctor_report
            if report is not None:
                self.gpu_label.setText(f"GPU / Mode: {self.presenter.gpu_mode_summary()}")
                self.python_label.setText(
                    f"Python {report.python_version} | SQLite {report.sqlite_version}"
                )
                self.ffmpeg_label.setText(
                    f"FFmpeg: {report.ffmpeg_path or 'missing'} | "
                    f"Disk Free: {report.disk_free_gb:.2f} GB"
                )
                self.wow_candidates_list.clear()
                for candidate in report.wow_install_candidates:
                    self.wow_candidates_list.addItem(candidate)
            self.diagnostics_view.setPlainText("\n".join(self.presenter.format_diagnostics_lines()))
            self._populate_models_list()

        def _populate_models_list(self) -> None:
            self.models_list.clear()
            for recipe in self.presenter.models:
                confirmed = (
                    "CONFIRMED"
                    if self.presenter.is_recipe_confirmed(recipe.id)
                    else "UNCONFIRMED"
                )
                self.models_list.addItem(
                    f"{recipe.id} — {recipe.display_name} "
                    f"[{recipe.task.value} | {recipe.default_tier.value} | "
                    f"{recipe.vram_estimate_gb:.1f} GB | {recipe.license_id} | {confirmed}]"
                )

        def _on_refresh_clicked(self, _checked: bool = False) -> None:
            self.refresh()

        def _on_model_row_changed(self, row: int) -> None:
            if 0 <= row < len(self.presenter.models):
                recipe = self.presenter.models[row]
                self.presenter.selected_recipe_id = recipe.id
                state = (
                    "License confirmed"
                    if self.presenter.is_recipe_confirmed(recipe.id)
                    else "License confirmation required before download/use"
                )
                self.license_status_label.setText(f"{recipe.display_name}: {state}")

        def _on_review_license_clicked(self, _checked: bool = False) -> None:
            recipe_id = self.presenter.selected_recipe_id
            if not recipe_id or LicenseConfirmationDialog is None:
                return
            try:
                recipe = self.presenter.get_recipe(recipe_id)
            except KeyError as exc:
                self.presenter.last_error = str(exc)
                self.license_status_label.setText(str(exc))
                return
            dialog = LicenseConfirmationDialog(recipe, parent=self)
            dialog.exec()
            if dialog.is_confirmed:
                self.presenter.confirm_recipe_license(recipe.id, dialog.gate_state)
                self.license_status_label.setText(f"{recipe.display_name}: License confirmed")
                self._populate_models_list()
            else:
                self.license_status_label.setText(
                    f"{recipe.display_name}: License confirmation cancelled"
                )

else:
    FirstRunView = None  # type: ignore[assignment,misc]


__all__ = ["FirstRunPresenter", "FirstRunView"]
