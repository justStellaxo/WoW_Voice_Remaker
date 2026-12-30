"""Export workflow view: target adapter, validation report, ZIP packaging, and gated install."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.gui import pyside6_available

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService

EXPORT_ADAPTER_IDS: tuple[str, ...] = (
    "classic_era_voiceover",
    "tbc_anniversary_voiceover",
    "forever_voiceover",
    "legacy_1_12_1",
    "legacy_2_4_3",
)

DEFAULT_ADAPTER_BY_FLAVOR: dict[GameFlavor, str] = {
    GameFlavor.CLASSIC_ERA: "classic_era_voiceover",
    GameFlavor.TBC_ANNIVERSARY: "tbc_anniversary_voiceover",
    GameFlavor.WOW_FOREVER: "forever_voiceover",
    GameFlavor.LEGACY_1_12_1: "legacy_1_12_1",
    GameFlavor.LEGACY_2_4_3: "legacy_2_4_3",
}


def default_export_adapter_for_flavor(flavor: GameFlavor | str) -> str:
    """Return the canonical VoiceOver export adapter ID for a GameFlavor."""
    gf = flavor if isinstance(flavor, GameFlavor) else GameFlavor(flavor)
    return DEFAULT_ADAPTER_BY_FLAVOR[gf]


class ExportPresenter:
    """Pure-Python presenter for building, validating, packaging, and installing addon modules."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.selected_adapter_id: str = EXPORT_ADAPTER_IDS[0]
        self._adapter_explicitly_set: bool = False
        self.exports: list[dict[str, Any]] = []
        self.last_build: dict[str, Any] | None = None
        self.last_validation: Any | None = None
        self.last_zip_path: Path | None = None
        self.last_install_receipt: Any | None = None
        self.confirmed_install_target: str | None = None
        self.last_error: str | None = None

    @property
    def service(self) -> StudioService | None:
        return self._service

    def set_service(self, service: StudioService | None) -> None:
        self._service = service
        self._adapter_explicitly_set = False
        self.confirmed_install_target = None

    def _require_service(self) -> StudioService:
        if self._service is None:
            raise RemakerError("No project workspace is currently open")
        return self._service

    def select_adapter(self, adapter_id: str) -> str:
        """Select a supported VoiceOver export adapter ID."""
        clean = adapter_id.strip()
        if clean not in EXPORT_ADAPTER_IDS:
            raise ValueError(
                f"Unsupported export adapter {adapter_id!r}; expected one of: "
                + ", ".join(EXPORT_ADAPTER_IDS)
            )
        self.selected_adapter_id = clean
        self._adapter_explicitly_set = True
        return clean

    def confirm_install_target(self, addons_dir: Path | str) -> str:
        """Record explicit user confirmation of the target WoW AddOns directory."""
        resolved = str(Path(addons_dir).expanduser().resolve())
        self.confirmed_install_target = resolved
        return resolved

    def clear_install_confirmation(self) -> None:
        """Clear any prior install target confirmation."""
        self.confirmed_install_target = None

    def refresh(self, service: StudioService | None = None) -> list[dict[str, Any]]:
        """Reload export build history and synchronize default target adapter."""
        if service is not None and service is not self._service:
            self.set_service(service)
        self.last_error = None
        if self._service is None:
            self.exports = []
            return []

        if not self._adapter_explicitly_set:
            self.selected_adapter_id = default_export_adapter_for_flavor(
                self._service.config.game_flavor
            )
        self.exports = self._service.list_exports()
        return self.exports

    def build_export(
        self,
        adapter_id: str | None = None,
        *,
        locale: str | None = None,
        allow_partial: bool = False,
        max_package_bytes: int | None = None,
        known_limitations: Sequence[str] = (),
        max_module_clips: int | None = None,
    ) -> dict[str, Any]:
        """Build and validate a staged VoiceOver module via StudioService."""
        svc = self._require_service()
        self.last_error = None
        target_adapter = (
            self.select_adapter(adapter_id)
            if adapter_id is not None
            else self.selected_adapter_id
        )
        result = svc.build_export(
            adapter_id=target_adapter,
            locale=locale,
            allow_partial=allow_partial,
            max_package_bytes=max_package_bytes,
            known_limitations=known_limitations,
            max_module_clips=max_module_clips,
        )
        self.last_build = result
        self.refresh()
        return result

    def validate_staging(
        self,
        staging_dir: Path | str,
        *,
        max_package_bytes: int | None = None,
    ) -> Any:
        """Validate a staged export directory via StudioService."""
        svc = self._require_service()
        self.last_error = None
        report = svc.validate_staging(staging_dir, max_package_bytes=max_package_bytes)
        self.last_validation = report
        return report

    def package_export(
        self,
        build_id: str,
        out_zip: Path | str,
        *,
        max_package_bytes: int | None = None,
    ) -> Path:
        """Package a recorded validated export build into a deterministic ZIP archive."""
        svc = self._require_service()
        self.last_error = None
        zip_path = svc.package_export(
            build_id,
            out_zip,
            max_package_bytes=max_package_bytes,
        )
        self.last_zip_path = zip_path
        self.refresh()
        return zip_path

    def install_export(
        self,
        build_id: str,
        addons_dir: Path | str,
        *,
        confirmed: bool = False,
        backup_dir: Path | str | None = None,
        receipt_dir: Path | str | None = None,
        use_symlink: bool = False,
        keep_staging: bool = True,
        max_package_bytes: int | None = None,
    ) -> Any:
        """Install a validated export build ONLY after explicit target directory confirmation."""
        svc = self._require_service()
        self.last_error = None
        resolved_target = str(Path(addons_dir).expanduser().resolve())
        if not confirmed and self.confirmed_install_target != resolved_target:
            raise PermissionError(
                "Explicit user confirmation of the target WoW AddOns directory is required "
                f"before installing to {resolved_target}."
            )
        receipt = svc.install_export(
            build_id,
            addons_dir,
            backup_dir=backup_dir,
            receipt_dir=receipt_dir,
            use_symlink=use_symlink,
            keep_staging=keep_staging,
            max_package_bytes=max_package_bytes,
        )
        self.last_install_receipt = receipt
        self.confirmed_install_target = None
        self.refresh()
        return receipt

    def list_exports(self) -> list[dict[str, Any]]:
        """List recorded export builds via StudioService."""
        svc = self._require_service()
        self.exports = svc.list_exports()
        return self.exports


if pyside6_available():
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QPlainTextEdit,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    class ExportView(QWidget):
        """PySide6 Export screen for building, validating, packaging, and gated installation."""

        def __init__(
            self,
            presenter: ExportPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or ExportPresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(
                QLabel("Export — VoiceOver Addon Module Build, Package & Install", self)
            )

            build_form = QFormLayout()
            self.adapter_combo = QComboBox(self)
            self.adapter_combo.addItems(list(EXPORT_ADAPTER_IDS))
            self.adapter_combo.currentTextChanged.connect(self._on_adapter_changed)
            build_form.addRow("Target Adapter:", self.adapter_combo)

            self.allow_partial_checkbox = QCheckBox(
                "Allow partial build (marks manifest completeness as partial)",
                self,
            )
            build_form.addRow("Completeness:", self.allow_partial_checkbox)
            self.module_clips_input = QSpinBox(self)
            self.module_clips_input.setRange(0, 5000)
            self.module_clips_input.setSpecialValueText("Automatic")
            build_form.addRow("Recordings per Module:", self.module_clips_input)
            layout.addLayout(build_form)

            build_row = QHBoxLayout()
            self.build_button = QPushButton("Build & Validate Export", self)
            self.build_button.clicked.connect(self._on_build_clicked)
            build_row.addWidget(self.build_button)

            self.validate_button = QPushButton("Validate Selected Staging", self)
            self.validate_button.clicked.connect(self._on_validate_clicked)
            build_row.addWidget(self.validate_button)
            layout.addLayout(build_row)

            self.status_label = QLabel("Ready.", self)
            layout.addWidget(self.status_label)

            layout.addWidget(QLabel("Recorded Export Builds", self))
            self.exports_list = QListWidget(self)
            self.exports_list.setMaximumHeight(110)
            layout.addWidget(self.exports_list)

            layout.addWidget(QLabel("Validation & Build Report", self))
            self.validation_view = QPlainTextEdit(self)
            self.validation_view.setReadOnly(True)
            self.validation_view.setMaximumHeight(90)
            layout.addWidget(self.validation_view)

            pkg_row = QHBoxLayout()
            self.zip_path_input = QLineEdit(self)
            self.zip_path_input.setPlaceholderText("/path/to/output_pack.zip")
            pkg_row.addWidget(self.zip_path_input, 1)
            self.package_button = QPushButton("Package ZIP", self)
            self.package_button.clicked.connect(self._on_package_clicked)
            pkg_row.addWidget(self.package_button)
            layout.addLayout(pkg_row)

            install_row = QHBoxLayout()
            self.addons_dir_input = QLineEdit(self)
            self.addons_dir_input.setPlaceholderText(
                "/path/to/World of Warcraft/_classic_era_/Interface/AddOns"
            )
            self.addons_dir_input.textChanged.connect(self._on_addons_dir_changed)
            install_row.addWidget(self.addons_dir_input, 1)
            layout.addLayout(install_row)

            confirm_row = QHBoxLayout()
            self.confirm_install_checkbox = QCheckBox(
                "I confirm this exact WoW AddOns target directory for backup-safe installation.",
                self,
            )
            self.confirm_install_checkbox.toggled.connect(self._on_confirm_toggled)
            confirm_row.addWidget(self.confirm_install_checkbox, 1)

            self.install_button = QPushButton("Install to WoW AddOns", self)
            self.install_button.setEnabled(False)
            self.install_button.clicked.connect(self._on_install_clicked)
            confirm_row.addWidget(self.install_button)
            layout.addLayout(confirm_row)

        def refresh(self, service: StudioService | None = None) -> None:
            """Refresh export build list and selected target adapter."""
            try:
                self.presenter.refresh(service)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.adapter_combo.blockSignals(True)
            idx = self.adapter_combo.findText(self.presenter.selected_adapter_id)
            if idx >= 0:
                self.adapter_combo.setCurrentIndex(idx)
            self.adapter_combo.blockSignals(False)

            self.exports_list.clear()
            for build in self.presenter.exports:
                self.exports_list.addItem(
                    f"{build.get('id')} | {build.get('adapter_id')} | "
                    f"validation={build.get('validation_status')} | {build.get('output_path')}"
                )
            self._sync_install_button()

        def _selected_export(self) -> dict[str, Any] | None:
            row = self.exports_list.currentRow()
            if 0 <= row < len(self.presenter.exports):
                return self.presenter.exports[row]
            if self.presenter.exports:
                return self.presenter.exports[0]
            return None

        def _sync_install_button(self) -> None:
            target = self.addons_dir_input.text().strip()
            self.install_button.setEnabled(
                bool(target) and self.confirm_install_checkbox.isChecked()
            )

        def _on_adapter_changed(self, adapter_id: str) -> None:
            if adapter_id in EXPORT_ADAPTER_IDS:
                self.presenter.select_adapter(adapter_id)

        def _on_addons_dir_changed(self, _text: str) -> None:
            self.presenter.clear_install_confirmation()
            self.confirm_install_checkbox.setChecked(False)
            self._sync_install_button()

        def _on_confirm_toggled(self, checked: bool) -> None:
            target = self.addons_dir_input.text().strip()
            if checked and target:
                self.presenter.confirm_install_target(target)
            else:
                self.presenter.clear_install_confirmation()
            self._sync_install_button()

        def _on_build_clicked(self, _checked: bool = False) -> None:
            try:
                allow_partial = self.allow_partial_checkbox.isChecked()
                self.allow_partial_checkbox.setChecked(False)
                res = self.presenter.build_export(
                    adapter_id=self.adapter_combo.currentText(),
                    allow_partial=allow_partial,
                    max_module_clips=self.module_clips_input.value() or None,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Build failed: {exc}")
                return
            self.status_label.setText(
                f"Built & validated {res.get('build_id')} ({res.get('exported_count')} clips)."
            )
            self.validation_view.setPlainText(
                f"Build ID: {res.get('build_id')}\n"
                f"Adapter: {res.get('adapter_id')}\n"
                f"Modules: {', '.join(res.get('module_names', ()))}\n"
                f"Completeness: {res.get('build_completeness')}\n"
                f"Quest progress lines left out: {res.get('unplayed_progress_count')}\n"
                f"Validation: {res.get('validation_status')}\n"
                f"Staging Dir: {res.get('staging_dir')}"
            )
            self.refresh()

        def _on_validate_clicked(self, _checked: bool = False) -> None:
            selected = self._selected_export()
            if selected is None or not selected.get("output_path"):
                self.status_label.setText("No staged export build selected.")
                return
            try:
                report = self.presenter.validate_staging(str(selected["output_path"]))
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Validation failed: {exc}")
                return
            self.validation_view.setPlainText(
                f"Passed: {report.passed}\n"
                f"Checked Files: {report.checked_files} (audio: {report.checked_audio_files})\n"
                f"Errors: {', '.join(report.error_codes) or 'none'}"
            )
            self.status_label.setText(
                "Staging validation passed." if report.passed else "Staging validation failed."
            )

        def _on_package_clicked(self, _checked: bool = False) -> None:
            selected = self._selected_export()
            zip_out = self.zip_path_input.text().strip()
            if selected is None or not zip_out:
                self.status_label.setText("Select a build and enter an output ZIP path.")
                return
            try:
                path = self.presenter.package_export(str(selected["id"]), zip_out)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Package failed: {exc}")
                return
            self.status_label.setText(f"Packaged ZIP: {path}")
            self.refresh()

        def _on_install_clicked(self, _checked: bool = False) -> None:
            selected = self._selected_export()
            target = self.addons_dir_input.text().strip()
            if selected is None or not target:
                self.status_label.setText("Select a build and enter a target WoW AddOns path.")
                return
            try:
                receipt = self.presenter.install_export(
                    str(selected["id"]),
                    target,
                    confirmed=self.confirm_install_checkbox.isChecked(),
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Install blocked/failed: {exc}")
                return
            self.confirm_install_checkbox.setChecked(False)
            self.status_label.setText(
                f"Installed {', '.join(Path(p).name for p in receipt.installed_paths)} "
                f"to {receipt.addons_dir} "
                f"(receipt: {receipt.receipt_path})."
            )
            self.refresh()

else:
    ExportView = None  # type: ignore[assignment,misc]


__all__ = [
    "DEFAULT_ADAPTER_BY_FLAVOR",
    "EXPORT_ADAPTER_IDS",
    "ExportPresenter",
    "ExportView",
    "default_export_adapter_for_flavor",
]
