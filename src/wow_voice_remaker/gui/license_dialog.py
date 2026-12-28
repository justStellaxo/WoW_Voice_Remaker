"""Mandatory upstream model license & disclosure gate (pure-Python view-model + PySide6 dialog).

Model recipes contain metadata only and never grant redistribution or automatic
download rights. Every model download or enablement action must pass through
:class:`LicenseGateState` / :class:`LicenseConfirmationDialog`.
"""

from __future__ import annotations

from dataclasses import dataclass

from wow_voice_remaker.domain import ModelRecipe, ModelTier
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.capability_panel import format_disclosure_message


@dataclass(frozen=True, slots=True)
class LicenseReviewModel:
    """Immutable pure-Python view-model describing upstream license and disclosure terms."""

    recipe_id: str
    display_name: str
    upstream_repo: str
    model_identifier: str
    license_id: str
    license_url: str
    commercial_allowed: bool
    requires_remote_code: bool
    disclosure_requirements: tuple[str, ...]
    warning_lines: tuple[str, ...]
    upstream_project: str = ""
    requires_auth: bool = False
    default_tier: str = ""
    notes: str = ""

    @classmethod
    def from_recipe(cls, recipe: ModelRecipe) -> LicenseReviewModel:
        """Build a validated review model directly from a :class:`ModelRecipe`."""
        merged_disclosures: list[str] = []
        seen: set[str] = set()
        for raw_code in (*recipe.disclosure_requirements, *recipe.capabilities.disclosures):
            code = raw_code.strip()
            if code and code not in seen:
                seen.add(code)
                merged_disclosures.append(code)

        warnings: list[str] = []
        if not recipe.commercial_allowed:
            warnings.append(
                f"Non-commercial license restriction ({recipe.license_id}): "
                "commercial use is not permitted by upstream terms."
            )
        if recipe.requires_remote_code:
            warnings.append(
                "Remote code execution required: enabling this model executes upstream "
                "Python code from the model repository and requires explicit acknowledgement."
            )
        if recipe.requires_auth:
            warnings.append(
                "Upstream authentication required: downloading weights requires accepting "
                "gated repository terms with user credentials."
            )
        if recipe.default_tier == ModelTier.ARCHIVED_REFERENCE:
            warnings.append(
                "Archived upstream reference: this model is retired/unmaintained upstream "
                "and retained solely for legacy comparison."
            )
        for code in merged_disclosures:
            warnings.append(format_disclosure_message(code))

        return cls(
            recipe_id=recipe.id,
            display_name=recipe.display_name,
            upstream_repo=recipe.upstream_repo,
            model_identifier=recipe.model_identifier,
            license_id=recipe.license_id,
            license_url=recipe.license_url,
            commercial_allowed=recipe.commercial_allowed,
            requires_remote_code=recipe.requires_remote_code,
            disclosure_requirements=tuple(merged_disclosures),
            warning_lines=tuple(warnings),
            upstream_project=recipe.upstream_project,
            requires_auth=recipe.requires_auth,
            default_tier=recipe.default_tier.value,
            notes=recipe.notes,
        )

    def format_summary_text(self) -> str:
        """Render a complete human-readable review summary for display or logging."""
        lines = [
            f"Model: {self.display_name} ({self.recipe_id})",
            f"Model Identifier: {self.model_identifier}",
            f"Upstream Repository: {self.upstream_repo}",
            f"License: {self.license_id}",
            f"License URL: {self.license_url}",
            f"Commercial Use Allowed: {'Yes' if self.commercial_allowed else 'No'}",
            f"Requires Remote Code: {'Yes' if self.requires_remote_code else 'No'}",
            f"Requires Authentication: {'Yes' if self.requires_auth else 'No'}",
        ]
        if self.disclosure_requirements:
            lines.append("Disclosure Codes: " + ", ".join(self.disclosure_requirements))
        if self.warning_lines:
            lines.append("Conditions & Warnings:")
            for warning in self.warning_lines:
                lines.append(f"- {warning}")
        if self.notes:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)


@dataclass
class LicenseGateState:
    """Mutable confirmation gate blocking model download/use until explicit acceptance."""

    review: LicenseReviewModel
    accepted: bool = False
    remote_code_acknowledged: bool = False

    @property
    def requires_remote_code(self) -> bool:
        return self.review.requires_remote_code

    @property
    def can_proceed(self) -> bool:
        """Return True iff every mandatory confirmation checkbox has been checked."""
        if not self.accepted:
            return False
        if self.review.requires_remote_code and not self.remote_code_acknowledged:
            return False
        return True

    @property
    def blocking_reasons(self) -> tuple[str, ...]:
        """Return human-readable reasons explaining why the gate is currently blocked."""
        reasons: list[str] = []
        if not self.accepted:
            reasons.append(
                f"Review and accept the upstream license terms ({self.review.license_id})."
            )
        if self.review.requires_remote_code and not self.remote_code_acknowledged:
            reasons.append(
                "Explicitly acknowledge that this model executes remote upstream code."
            )
        return tuple(reasons)

    def set_accepted(self, accepted: bool) -> bool:
        """Update primary license acceptance state and return updated ``can_proceed``."""
        self.accepted = bool(accepted)
        return self.can_proceed

    def set_remote_code_acknowledged(self, acknowledged: bool) -> bool:
        """Update remote-code acknowledgement state and return updated ``can_proceed``."""
        self.remote_code_acknowledged = bool(acknowledged)
        return self.can_proceed

    def reset(self) -> None:
        """Clear all acknowledgements back to the blocked default state."""
        self.accepted = False
        self.remote_code_acknowledged = False

    def require_confirmed(self) -> None:
        """Raise ``PermissionError`` if the gate has not been explicitly confirmed."""
        if not self.can_proceed:
            raise PermissionError("; ".join(self.blocking_reasons))


if pyside6_available():
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QFormLayout,
        QHBoxLayout,
        QLabel,
        QPlainTextEdit,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class LicenseConfirmationDialog(QDialog):
        """Modal PySide6 gate displaying upstream license & disclosure terms before use."""

        def __init__(
            self,
            recipe_or_model: ModelRecipe | LicenseReviewModel,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            if isinstance(recipe_or_model, ModelRecipe):
                self._review = LicenseReviewModel.from_recipe(recipe_or_model)
            else:
                self._review = recipe_or_model
            self._gate = LicenseGateState(review=self._review)
            self._confirmed = False

            self.setWindowTitle(f"Review Model License — {self._review.display_name}")
            self.setModal(True)
            self.setMinimumWidth(520)

            root_layout = QVBoxLayout(self)

            intro = QLabel(
                "Recipes contain metadata only and do not bundle model weights. "
                "Review and confirm the upstream license and disclosure terms before continuing.",
                self,
            )
            intro.setWordWrap(True)
            root_layout.addWidget(intro)

            meta_form = QFormLayout()
            self._add_readonly_row(
                meta_form,
                "Model:",
                f"{self._review.display_name} ({self._review.recipe_id})",
            )
            self._add_readonly_row(meta_form, "Identifier:", self._review.model_identifier)
            self._add_readonly_row(meta_form, "Upstream Repo:", self._review.upstream_repo)
            self._add_readonly_row(meta_form, "License ID:", self._review.license_id)
            self._add_readonly_row(meta_form, "License URL:", self._review.license_url)
            self._add_readonly_row(
                meta_form,
                "Commercial Use:",
                (
                    "Allowed (subject to upstream terms)"
                    if self._review.commercial_allowed
                    else "Restricted / Non-Commercial"
                ),
            )
            self._add_readonly_row(
                meta_form,
                "Remote Code:",
                (
                    "Required (explicit acknowledgement needed)"
                    if self._review.requires_remote_code
                    else "Not required"
                ),
            )
            root_layout.addLayout(meta_form)

            self.details_box = QPlainTextEdit(self)
            self.details_box.setReadOnly(True)
            self.details_box.setMaximumHeight(160)
            self.details_box.setPlainText(self._review.format_summary_text())
            root_layout.addWidget(self.details_box)

            self.accept_checkbox = QCheckBox(
                f"I have reviewed and accept the {self._review.license_id} license terms "
                "and any listed disclosure requirements.",
                self,
            )
            self.accept_checkbox.setObjectName("license_accept_checkbox")
            self.accept_checkbox.toggled.connect(self._on_accept_toggled)
            root_layout.addWidget(self.accept_checkbox)

            self.remote_code_checkbox = QCheckBox(
                "I explicitly acknowledge that this recipe requires executing remote upstream "
                "code and accept the associated security risk.",
                self,
            )
            self.remote_code_checkbox.setObjectName("license_remote_code_checkbox")
            self.remote_code_checkbox.setVisible(self._review.requires_remote_code)
            self.remote_code_checkbox.setEnabled(self._review.requires_remote_code)
            self.remote_code_checkbox.toggled.connect(self._on_remote_code_toggled)
            root_layout.addWidget(self.remote_code_checkbox)

            button_row = QHBoxLayout()
            button_row.addStretch(1)
            self.cancel_button = QPushButton("Cancel", self)
            self.cancel_button.setObjectName("license_cancel_button")
            self.cancel_button.clicked.connect(self._on_cancel_clicked)
            button_row.addWidget(self.cancel_button)

            self.confirm_button = QPushButton("Confirm and Continue", self)
            self.confirm_button.setObjectName("license_confirm_button")
            self.confirm_button.setEnabled(False)
            self.confirm_button.clicked.connect(self._on_confirm_clicked)
            button_row.addWidget(self.confirm_button)
            root_layout.addLayout(button_row)

            self._sync_confirm_button()

        def _add_readonly_row(self, form: QFormLayout, label: str, value: str) -> None:
            value_label = QLabel(value, self)
            value_label.setWordWrap(True)
            form.addRow(label, value_label)

        def _on_accept_toggled(self, checked: bool) -> None:
            self._gate.set_accepted(checked)
            self._sync_confirm_button()

        def _on_remote_code_toggled(self, checked: bool) -> None:
            self._gate.set_remote_code_acknowledged(checked)
            self._sync_confirm_button()

        def _on_confirm_clicked(self, _checked: bool = False) -> None:
            self.accept()

        def _on_cancel_clicked(self, _checked: bool = False) -> None:
            self.reject()

        def _sync_confirm_button(self) -> None:
            self.confirm_button.setEnabled(self._gate.can_proceed)

        @property
        def review_model(self) -> LicenseReviewModel:
            return self._review

        @property
        def gate_state(self) -> LicenseGateState:
            return self._gate

        @property
        def is_confirmed(self) -> bool:
            return self._confirmed and self._gate.can_proceed

        def can_confirm(self) -> bool:
            return self._gate.can_proceed and self.confirm_button.isEnabled()

        def summary_text(self) -> str:
            return self.details_box.toPlainText()

        def accept(self) -> None:
            if not self._gate.can_proceed:
                self._confirmed = False
                return
            self._confirmed = True
            super().accept()

        def reject(self) -> None:
            self._confirmed = False
            super().reject()

else:
    LicenseConfirmationDialog = None  # type: ignore[assignment,misc]


__all__ = [
    "LicenseConfirmationDialog",
    "LicenseGateState",
    "LicenseReviewModel",
]
