"""Voice Studio workflow view: archetypes, voice profiles, assignment, and capability controls."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import (
    AccentStatus,
    AssignmentScope,
    CapabilitySet,
    CreationMethod,
    ModelRecipe,
    ModelTask,
    ProfileStatus,
    RemakerError,
)
from wow_voice_remaker.gui import pyside6_available
from wow_voice_remaker.gui.capability_panel import (
    CapabilityControlPanel,
    ControlSpec,
    build_capability_control_specs,
    serialize_generation_params,
)
from wow_voice_remaker.providers.contracts import DesignVoiceResult, TTSProvider

if TYPE_CHECKING:
    from wow_voice_remaker.services.studio_service import StudioService


class VoiceStudioPresenter:
    """Pure-Python presenter for Voice Studio profile design, assignment, and capabilities."""

    def __init__(self, service: StudioService | None = None) -> None:
        self._service: StudioService | None = service
        self.tts_recipes: tuple[ModelRecipe, ...] = ()
        self.selected_recipe: ModelRecipe | None = None
        self.profiles: list[dict[str, Any]] = []
        self.assignments: list[Any] = []
        self.last_explanation: Any | None = None
        self.cultures: dict[str, Any] | None = None
        self.generation_params: dict[str, Any] = {}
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

    def refresh(self, service: StudioService | None = None) -> dict[str, Any]:
        """Reload TTS recipes and voice profiles from StudioService."""
        if service is not None:
            self._service = service
        self.last_error = None
        self.cultures = None
        if self._service is None:
            self.tts_recipes = ()
            self.selected_recipe = None
            self.profiles = []
            return {"tts_recipes": [], "profiles": []}

        self.tts_recipes = self._service.list_models(task=ModelTask.TTS)
        self.profiles = self._service.list_voice_profiles()

        if self.tts_recipes:
            if self.selected_recipe is None or all(
                r.id != self.selected_recipe.id for r in self.tts_recipes
            ):
                default_id = self._service.config.default_tts_provider
                matched = next((r for r in self.tts_recipes if r.id == default_id), None)
                self.selected_recipe = matched or self.tts_recipes[0]

        return {
            "tts_recipes": [r.id for r in self.tts_recipes],
            "selected_recipe_id": self.selected_recipe.id if self.selected_recipe else None,
            "profile_count": len(self.profiles),
        }

    def select_tts_recipe(self, recipe_id: str) -> ModelRecipe:
        """Select the active TTS recipe that drives the CapabilityControlPanel."""
        svc = self._require_service()
        recipe = svc.get_recipe(recipe_id)
        if recipe.task != ModelTask.TTS:
            raise ValueError(f"Recipe {recipe_id!r} is task {recipe.task.value!r}, expected 'tts'")
        self.selected_recipe = recipe
        return recipe

    def selected_capabilities(self) -> CapabilitySet:
        """Return CapabilitySet for the currently selected TTS recipe."""
        if self.selected_recipe is None:
            return CapabilitySet()
        return self.selected_recipe.capabilities

    def control_specs(self) -> list[ControlSpec]:
        """Build pure-Python capability control specs for the active TTS recipe."""
        return build_capability_control_specs(self.selected_capabilities())

    def serialize_params(self, raw_values: Mapping[str, Any]) -> dict[str, Any]:
        """Serialize capability-filtered generation params for the selected TTS recipe."""
        self.generation_params = serialize_generation_params(
            self.selected_capabilities(),
            raw_values,
        )
        return dict(self.generation_params)

    def seed_archetypes(
        self,
        *,
        catalog_path: Path | str | None = None,
        provider_id: str | None = None,
        model_revision: str | None = None,
        auto_approve: bool = False,
        reviewed_by: str = "system",
    ) -> list[dict[str, Any]]:
        """Seed original fantasy voice archetypes via StudioService."""
        svc = self._require_service()
        self.last_error = None
        seeded = svc.seed_archetypes(
            catalog_path=catalog_path,
            provider_id=provider_id,
            model_revision=model_revision,
            auto_approve=auto_approve,
            reviewed_by=reviewed_by,
        )
        self.profiles = svc.list_voice_profiles()
        return seeded

    def load_cultures(self) -> dict[str, Any]:
        """Load the speech cultures with their speakers, lines, voices and gaps."""
        self.cultures = self._require_service().culture_overview()
        return self.cultures

    def seed_cultures(self, *, preview: bool = False) -> dict[str, Any]:
        """Add draft voices for the cultures in this project, or only report the changes."""
        svc = self._require_service()
        self.last_error = None
        report = svc.seed_cultures(used_only=True, preview=preview, reviewed_by="studio-user")
        if not preview:
            self.profiles = svc.list_voice_profiles()
        return report

    def confirm_accent(self, profile_id: str, checked_by: str) -> dict[str, Any]:
        """Record that a person heard the accent of a voice and found it right."""
        svc = self._require_service()
        profile = next(p for p in self.profiles if p["id"] == profile_id)
        return svc.review_voice_accent(
            str(profile["slug"]), AccentStatus.CONFIRMED_BY_EAR, checked_by=checked_by
        )

    def culture_rows(self) -> list[str]:
        """Describe the loaded cultures that matter here, and speakers without one."""
        if self.cultures is None:
            return []
        rows = []
        for row in self.cultures["cultures"]:
            if not row["npcs"] and not row["voices_created"]:
                continue
            text = (
                f"{row['name']}: {row['npcs']} speakers, {row['lines']} lines, "
                f"{row['voices_approved']} of {len(row['voices'])} voices approved"
            )
            if row["lines_without_approved_voice"]:
                text += f", {row['lines_without_approved_voice']} lines have no approved voice"
            support = row["accent_support"]
            if support["achievable"]:
                text += f". Accent: {support['explanation']}"
            else:
                text += f". ACCENT NOT ACHIEVABLE: {support['explanation']}"
            confirmed = row["accent_checks"].get(AccentStatus.CONFIRMED_BY_EAR, 0)
            text += f". {confirmed} of {row['voices_created']} accents confirmed by ear"
            if row["accent_mismatches"]:
                text += f", {row['accent_mismatches']} measured as wrong"
            rows.append(text)
        rows += [
            f"No culture: {group['speakers']} speakers, {group['lines']} lines: "
            f"{group['explanation']}"
            for group in self.cultures["without_culture"]
        ]
        return rows

    def list_voice_profiles(
        self,
        *,
        status: ProfileStatus | str | None = None,
        archetype_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List voice profiles optionally filtered by status or archetype_id."""
        svc = self._require_service()
        self.profiles = svc.list_voice_profiles(status=status, archetype_id=archetype_id)
        return self.profiles

    def create_voice_profile(
        self,
        *,
        slug: str,
        display_name: str,
        description: str = "",
        creation_method: CreationMethod | str = CreationMethod.VOICE_DESIGN,
        rights_status: str = "unverified",
        consent_notes: str = "",
        provider_id: str | None = None,
        model_revision: str | None = None,
        archetype_id: str | None = None,
        reference_audio_sha256: str | None = None,
        reference_transcript: str | None = None,
        design_instruction: str | None = None,
        reusable_prompt_sha256: str | None = None,
        supported_languages: Sequence[str] = ("enUS",),
        status: ProfileStatus | str = ProfileStatus.DRAFT,
        reviewed_by: str | None = None,
    ) -> dict[str, Any]:
        """Create a versioned voice profile through StudioService."""
        svc = self._require_service()
        self.last_error = None
        created = svc.create_voice_profile(
            slug=slug,
            display_name=display_name,
            description=description,
            creation_method=creation_method,
            rights_status=rights_status,
            consent_notes=consent_notes,
            provider_id=provider_id or (self.selected_recipe.id if self.selected_recipe else None),
            model_revision=model_revision,
            archetype_id=archetype_id,
            reference_audio_sha256=reference_audio_sha256,
            reference_transcript=reference_transcript,
            design_instruction=design_instruction,
            reusable_prompt_sha256=reusable_prompt_sha256,
            supported_languages=supported_languages,
            status=status,
            reviewed_by=reviewed_by,
        )
        self.profiles = svc.list_voice_profiles()
        return created

    def approve_voice_profile(self, profile_id: str, reviewed_by: str) -> dict[str, Any]:
        """Approve a voice profile enforcing provenance/consent gates."""
        svc = self._require_service()
        self.last_error = None
        approved = svc.approve_voice_profile(profile_id, reviewed_by)
        self.profiles = svc.list_voice_profiles()
        return approved

    def bump_voice_profile(
        self,
        profile_id: str,
        *,
        retire_previous: bool = True,
        invalidate_jobs: bool = True,
        **updates: Any,
    ) -> dict[str, Any]:
        """Create next version of a voice profile and selectively invalidate affected jobs."""
        svc = self._require_service()
        self.last_error = None
        bumped = svc.bump_voice_profile(
            profile_id,
            retire_previous=retire_previous,
            invalidate_jobs=invalidate_jobs,
            **updates,
        )
        self.profiles = svc.list_voice_profiles()
        return bumped

    def add_voice_assignment(
        self,
        scope_type: AssignmentScope | str,
        scope_key: str,
        voice_profile_id: str,
        *,
        priority: int = 100,
        reason: str = "",
        assigned_by: str = "studio-user",
    ) -> str:
        """Register an assignment rule at one of the fallback precedence scopes."""
        svc = self._require_service()
        return svc.add_voice_assignment(
            scope_type,
            scope_key,
            voice_profile_id,
            priority=priority,
            reason=reason,
            assigned_by=assigned_by,
        )

    def assign_voices(self) -> list[Any]:
        """Resolve all NPCs across the deterministic precedence tiers."""
        svc = self._require_service()
        self.last_error = None
        self.assignments = svc.assign_voices()
        return self.assignments

    def explain_voice_assignment(self, speaker_key: str) -> Any:
        """Explain how a canonical speaker_key resolves to its effective voice profile."""
        svc = self._require_service()
        self.last_error = None
        self.last_explanation = svc.explain_voice_assignment(speaker_key)
        return self.last_explanation

    def explain_culture(self, speaker_key: str) -> str:
        """Say which culture a speaker has and which fact decided it."""
        try:
            found = self._require_service().explain_culture(speaker_key)
        except (KeyError, ValueError):
            return "unknown, because the project has no such speaker"
        culture = found["culture"]
        return f"{culture['name'] if culture else 'none'}, because {found['explanation']}"

    def design_voice_audition(
        self,
        *,
        description: str,
        audition_text: str,
        locale: str | None = None,
        seed: int = 42,
        tts_provider: TTSProvider | None = None,
        archetype_hints: dict[str, str] | None = None,
    ) -> DesignVoiceResult:
        """Run a voice design audition through StudioService."""
        svc = self._require_service()
        return svc.design_voice_audition(
            description=description,
            audition_text=audition_text,
            locale=locale,
            seed=seed,
            tts_provider=tts_provider,
            archetype_hints=archetype_hints,
        )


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

    class VoiceStudioView(QWidget):
        """PySide6 Voice Studio screen with embedded CapabilityControlPanel."""

        def __init__(
            self,
            presenter: VoiceStudioPresenter | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self.presenter = presenter or VoiceStudioPresenter()

            layout = QVBoxLayout(self)
            layout.addWidget(QLabel("Voice Studio — Archetypes, Profiles & Capabilities", self))

            recipe_row = QHBoxLayout()
            recipe_row.addWidget(QLabel("Active TTS Recipe:", self))
            self.recipe_combo = QComboBox(self)
            self.recipe_combo.currentTextChanged.connect(self._on_recipe_changed)
            recipe_row.addWidget(self.recipe_combo, 1)
            layout.addLayout(recipe_row)

            assert CapabilityControlPanel is not None
            self.capability_panel = CapabilityControlPanel(
                self.presenter.selected_capabilities(),
                parent=self,
            )
            self.capability_panel.params_changed.connect(self._on_params_changed)
            layout.addWidget(self.capability_panel)

            form = QFormLayout()
            self.slug_input = QLineEdit(self)
            self.slug_input.setPlaceholderText("e.g. marshal-aldric-exact")
            form.addRow("Profile Slug:", self.slug_input)

            self.display_name_input = QLineEdit(self)
            self.display_name_input.setPlaceholderText("Display Name")
            form.addRow("Display Name:", self.display_name_input)

            self.rights_status_input = QLineEdit("original_design", self)
            form.addRow("Rights Status:", self.rights_status_input)

            self.consent_notes_input = QLineEdit("Original synthetic voice design", self)
            form.addRow("Consent Notes:", self.consent_notes_input)

            self.reviewer_input = QLineEdit("studio-user", self)
            form.addRow("Reviewer:", self.reviewer_input)
            layout.addLayout(form)

            actions_row = QHBoxLayout()
            self.seed_button = QPushButton("Add and approve archetypes", self)
            self.seed_button.setToolTip(
                "Approve original catalog voices. Edited drafts still need individual review."
            )
            self.seed_button.clicked.connect(self._on_seed_clicked)
            actions_row.addWidget(self.seed_button)

            self.create_profile_button = QPushButton("Create Profile", self)
            self.create_profile_button.clicked.connect(self._on_create_profile_clicked)
            actions_row.addWidget(self.create_profile_button)

            self.approve_profile_button = QPushButton("Approve Selected", self)
            self.approve_profile_button.clicked.connect(self._on_approve_clicked)
            actions_row.addWidget(self.approve_profile_button)

            self.bump_profile_button = QPushButton("Bump Selected", self)
            self.bump_profile_button.clicked.connect(self._on_bump_clicked)
            actions_row.addWidget(self.bump_profile_button)

            self.assign_voices_button = QPushButton("Assign Voices", self)
            self.assign_voices_button.clicked.connect(self._on_assign_clicked)
            actions_row.addWidget(self.assign_voices_button)
            layout.addLayout(actions_row)

            self.status_label = QLabel("Ready.", self)
            layout.addWidget(self.status_label)

            self.profiles_list = QListWidget(self)
            self.profiles_list.setMaximumHeight(120)
            layout.addWidget(self.profiles_list)

            culture_row = QHBoxLayout()
            self.show_cultures_button = QPushButton("Show speech cultures", self)
            self.show_cultures_button.setToolTip(
                "How each race, faction and zone speaks, with its speakers and voices."
            )
            self.show_cultures_button.clicked.connect(self._on_show_cultures_clicked)
            culture_row.addWidget(self.show_cultures_button)
            self.preview_cultures_button = QPushButton("Preview culture voices", self)
            self.preview_cultures_button.clicked.connect(self._on_preview_cultures_clicked)
            culture_row.addWidget(self.preview_cultures_button)
            self.seed_cultures_button = QPushButton("Add culture voices as drafts", self)
            self.seed_cultures_button.setEnabled(False)
            self.seed_cultures_button.clicked.connect(self._on_seed_cultures_clicked)
            culture_row.addWidget(self.seed_cultures_button)
            self.confirm_accent_button = QPushButton("I heard it: accent is right", self)
            self.confirm_accent_button.setToolTip(
                "Confirm the accent of the voice selected above, after listening to it."
            )
            self.confirm_accent_button.clicked.connect(self._on_confirm_accent_clicked)
            culture_row.addWidget(self.confirm_accent_button)
            layout.addLayout(culture_row)

            self.cultures_list = QListWidget(self)
            self.cultures_list.setMaximumHeight(140)
            self.cultures_list.setWordWrap(True)
            layout.addWidget(self.cultures_list)

            explain_row = QHBoxLayout()
            self.speaker_key_input = QLineEdit(self)
            self.speaker_key_input.setPlaceholderText("classic_era:creature:1001")
            explain_row.addWidget(self.speaker_key_input, 1)
            self.explain_button = QPushButton("Explain Assignment", self)
            self.explain_button.clicked.connect(self._on_explain_clicked)
            explain_row.addWidget(self.explain_button)
            layout.addLayout(explain_row)

            self.explanation_box = QPlainTextEdit(self)
            self.explanation_box.setReadOnly(True)
            self.explanation_box.setMaximumHeight(80)
            layout.addWidget(self.explanation_box)

        def refresh(self, service: StudioService | None = None) -> None:
            """Reload TTS recipes, update CapabilityControlPanel, and list profiles."""
            try:
                self.presenter.refresh(service)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Error: {exc}")
                return

            self.recipe_combo.blockSignals(True)
            self.recipe_combo.clear()
            for recipe in self.presenter.tts_recipes:
                self.recipe_combo.addItem(recipe.id)
            if self.presenter.selected_recipe is not None:
                idx = self.recipe_combo.findText(self.presenter.selected_recipe.id)
                if idx >= 0:
                    self.recipe_combo.setCurrentIndex(idx)
            self.recipe_combo.blockSignals(False)
            self.capability_panel.set_capabilities(self.presenter.selected_capabilities())

            self.seed_cultures_button.setEnabled(False)
            self._show_cultures()
            self.profiles_list.clear()
            for prof in self.presenter.profiles:
                self.profiles_list.addItem(
                    f"{prof.get('id')} | {prof.get('slug')} v{prof.get('version')} "
                    f"({prof.get('status')}) — {prof.get('display_name')}"
                )

        def _on_recipe_changed(self, recipe_id: str) -> None:
            if not recipe_id or self.presenter.service is None:
                return
            try:
                recipe = self.presenter.select_tts_recipe(recipe_id)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Recipe selection error: {exc}")
                return
            self.capability_panel.set_capabilities(recipe.capabilities)

        def _on_params_changed(self, params: dict[str, Any]) -> None:
            self.presenter.generation_params = dict(params)

        def _on_seed_clicked(self, _checked: bool = False) -> None:
            try:
                seeded = self.presenter.seed_archetypes(
                    auto_approve=True,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Seed failed: {exc}")
                return
            self.status_label.setText(f"Seeded {len(seeded)} archetype profiles.")
            self.refresh()

        def _show_cultures(self) -> None:
            self.cultures_list.clear()
            self.cultures_list.addItems(self.presenter.culture_rows())

        def _culture_action(self, action: Callable[[], str]) -> bool:
            """Run a culture request and show its result or its error."""
            try:
                message = action()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Speech cultures failed: {exc}")
                return False
            self.status_label.setText(message)
            return True

        def _load_cultures(self) -> None:
            self.presenter.load_cultures()
            self._show_cultures()

        def _on_show_cultures_clicked(self, _checked: bool = False) -> None:
            def load() -> str:
                self._load_cultures()
                return "Speech cultures of this project."

            self._culture_action(load)

        def _on_preview_cultures_clicked(self, _checked: bool = False) -> None:
            def preview() -> str:
                report = self.presenter.seed_cultures(preview=True)
                return (
                    f"This adds {len(report['created'])} draft voices. "
                    f"{report['speakers_changed']} speakers with {report['lines_changed']} lines "
                    f"get another voice, {report['lines_waiting_for_approval']} of these lines "
                    "then wait for its approval, and "
                    f"{report['jobs_cancelled']} render jobs are cancelled."
                    + (
                        f" {len(report['reworded'])} voices nobody edited become new drafts, "
                        "because descriptions now name accent, age and sex first. "
                        "Voices with a recording stay as they are."
                        if report["reworded"] else ""
                    )
                )

            self.seed_cultures_button.setEnabled(self._culture_action(preview))

        def _on_seed_cultures_clicked(self, _checked: bool = False) -> None:
            def seed() -> str:
                report = self.presenter.seed_cultures()
                self.refresh()
                self._load_cultures()
                return (
                    f"Added {len(report['created'])} culture voices as drafts, "
                    f"updated {len(report['updated'])}."
                )

            self._culture_action(seed)

        def _on_confirm_accent_clicked(self, _checked: bool = False) -> None:
            def confirm() -> str:
                profile_id = self._selected_profile_id()
                if not profile_id:
                    return "Select the voice you listened to."
                self.presenter.confirm_accent(profile_id, self.reviewer_input.text())
                self._load_cultures()
                return "Accent confirmed by ear."

            self._culture_action(confirm)

        def _on_create_profile_clicked(self, _checked: bool = False) -> None:
            slug = self.slug_input.text().strip()
            name = self.display_name_input.text().strip()
            if not slug or not name:
                self.status_label.setText("Enter profile slug and display name.")
                return
            params = self.capability_panel.get_generation_params()
            try:
                created = self.presenter.create_voice_profile(
                    slug=slug,
                    display_name=name,
                    rights_status=self.rights_status_input.text().strip() or "original_design",
                    consent_notes=self.consent_notes_input.text().strip() or "Original design",
                    design_instruction=str(params.get("voice_design_prompt", "")) or None,
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Create profile failed: {exc}")
                return
            self.status_label.setText(f"Created profile {created.get('id')}.")
            self.refresh()

        def _selected_profile_id(self) -> str | None:
            row = self.profiles_list.currentRow()
            if 0 <= row < len(self.presenter.profiles):
                return str(self.presenter.profiles[row]["id"])
            return None

        def _on_approve_clicked(self, _checked: bool = False) -> None:
            profile_id = self._selected_profile_id()
            if not profile_id:
                self.status_label.setText("Select a profile to approve.")
                return
            try:
                self.presenter.approve_voice_profile(
                    profile_id,
                    reviewed_by=self.reviewer_input.text().strip() or "studio-user",
                )
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Approve failed: {exc}")
                return
            self.status_label.setText(f"Approved profile {profile_id}.")
            self.refresh()

        def _on_bump_clicked(self, _checked: bool = False) -> None:
            profile_id = self._selected_profile_id()
            if not profile_id:
                self.status_label.setText("Select a profile to bump.")
                return
            try:
                bumped = self.presenter.bump_voice_profile(profile_id)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Bump failed: {exc}")
                return
            self.status_label.setText(
                f"Bumped {profile_id} -> {bumped.get('id')} (v{bumped.get('version')})."
            )
            self.refresh()

        def _on_assign_clicked(self, _checked: bool = False) -> None:
            try:
                resolved = self.presenter.assign_voices()
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Assign voices failed: {exc}")
                return
            self.status_label.setText(f"Resolved voice assignments for {len(resolved)} NPCs.")

        def _on_explain_clicked(self, _checked: bool = False) -> None:
            speaker_key = self.speaker_key_input.text().strip()
            if not speaker_key:
                self.status_label.setText("Enter a canonical speaker_key to explain.")
                return
            try:
                res = self.presenter.explain_voice_assignment(speaker_key)
                culture = self.presenter.explain_culture(speaker_key)
            except Exception as exc:
                self.presenter.last_error = str(exc)
                self.status_label.setText(f"Explain failed: {exc}")
                return
            self.explanation_box.setPlainText(
                f"Speaker: {res.speaker_key}\n"
                f"Profile: {res.voice_profile_id}\n"
                f"Winning Scope: {res.winning_scope.value}\n"
                f"Explanation: {res.explanation}\n"
                f"Speech culture: {culture}"
            )

else:
    VoiceStudioView = None  # type: ignore[assignment,misc]


__all__ = ["VoiceStudioPresenter", "VoiceStudioView"]
