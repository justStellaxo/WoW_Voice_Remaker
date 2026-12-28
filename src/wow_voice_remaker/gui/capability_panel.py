"""Capability-driven generation controls (pure-Python view-model + optional PySide6 widget).

Unsupported provider capabilities are strictly disabled, hidden, and dropped
during parameter serialization so the UI never simulates features a model does
not actually support.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.domain import CapabilitySet
from wow_voice_remaker.gui import pyside6_available

KNOWN_DELIVERY_STYLES: tuple[str, ...] = (
    "neutral",
    "calm",
    "warm",
    "suspicious",
    "sad",
    "urgent",
    "angry",
    "mysterious",
)

KNOWN_PARALINGUISTIC_TAGS: tuple[str, ...] = (
    "[Laughter]",
    "[Sigh]",
    "[Cough]",
    "[Gasp]",
    "[Chuckle]",
    "[Whisper]",
)

DISCLOSURE_MESSAGES: dict[str, str] = {
    "fish_community_attribution": (
        "Attribution required (fish_community_attribution): Fish Audio Community License "
        "requires attribution in exported manifests and release notes."
    ),
    "revenue_cap_notice": (
        "Revenue-cap clause (revenue_cap_notice): Fish Audio Community License permits free "
        "commercial use only below USD 500,000 annual gross revenue."
    ),
    "no_third_party_tts_api": (
        "Hosted API restriction (no_third_party_tts_api): Fish Audio Community License "
        "prohibits reselling outputs as a third-party hosted TTS API."
    ),
    "perth_watermark": (
        "Embedded PerTh watermark disclosure (perth_watermark): generated audio embeds a "
        "Resemble AI PerTh watermark; exported pack manifests must disclose it."
    ),
    "verify_weight_and_dataset_terms": (
        "Weight/dataset license verification (verify_weight_and_dataset_terms): source code "
        "is Apache-2.0; verify exact model weight and dataset license terms before redistribution."
    ),
    "non_commercial_weights": (
        "Non-commercial weights (non_commercial_weights): the source code is Apache-2.0, but "
        "the model weights are CC-BY-NC. Do not use the generated audio commercially."
    ),
    "higgs_audio_tokenizer_terms": (
        "Bundled audio tokenizer (higgs_audio_tokenizer_terms): the Boson Higgs Audio 2 "
        "Community License adds attribution and usage limits. Read audio_tokenizer/LICENSE."
    ),
    "synthetic_test_audio": (
        "Synthetic test audio (synthetic_test_audio): generates deterministic CPU test "
        "waveforms only, not neural voice synthesis."
    ),
}

_SEED_MIN = 0
_SEED_MAX = 2_147_483_647


def format_disclosure_message(code: str) -> str:
    """Return a clear user-facing explanation for a recipe disclosure identifier."""
    cleaned = code.strip()
    if cleaned in DISCLOSURE_MESSAGES:
        return DISCLOSURE_MESSAGES[cleaned]
    return f"Required disclosure ({cleaned}): review upstream terms before release."


@dataclass(frozen=True, slots=True)
class ControlSpec:
    """Pure-Python descriptor for a single capability-gated generation control."""

    key: str
    label: str
    control_type: str
    capability_flag: str
    enabled: bool
    visible: bool
    default_value: Any = None
    options: tuple[str, ...] = ()
    placeholder: str = ""
    help_text: str = ""
    serializable: bool = True
    min_value: int | None = None
    max_value: int | None = None


def build_capability_control_specs(capabilities: CapabilitySet) -> list[ControlSpec]:
    """Build ordered UI control descriptors driven strictly by ``capabilities``."""
    languages = tuple(lang for lang in capabilities.supported_languages if lang.strip())
    default_lang = languages[0] if languages else "enUS"
    disclosures = tuple(d.strip() for d in capabilities.disclosures if d.strip())
    disclosure_banner_text = "\n".join(format_disclosure_message(d) for d in disclosures)

    return [
        ControlSpec(
            key="language",
            label="Language / Locale",
            control_type="combo",
            capability_flag="supported_languages",
            enabled=bool(languages),
            visible=bool(languages),
            default_value=default_lang,
            options=languages,
            help_text="Output language supported by the selected TTS engine.",
            serializable=True,
        ),
        ControlSpec(
            key="voice_design_prompt",
            label="Voice Design Prompt",
            control_type="text_area",
            capability_flag="voice_design",
            enabled=capabilities.voice_design,
            visible=capabilities.voice_design,
            default_value="",
            placeholder="Describe an original fantasy voice (age, timbre, accent, texture)...",
            help_text="Natural-language voice design prompt (only for VoiceDesign-capable models).",
            serializable=True,
        ),
        ControlSpec(
            key="delivery_style",
            label="Delivery Style",
            control_type="combo",
            capability_flag="instruction_style_control",
            enabled=capabilities.instruction_style_control,
            visible=capabilities.instruction_style_control,
            default_value="neutral",
            options=KNOWN_DELIVERY_STYLES,
            help_text="Emotion or performance style supported by instruction-controlled models.",
            serializable=True,
        ),
        ControlSpec(
            key="style_instruction",
            label="Style / Acting Instruction",
            control_type="line_edit",
            capability_flag="instruction_style_control",
            enabled=capabilities.instruction_style_control,
            visible=capabilities.instruction_style_control,
            default_value="",
            placeholder="Optional acting direction (e.g. 'weary, hushed urgency')",
            help_text="Free-text performance instruction forwarded to style-capable engines.",
            serializable=True,
        ),
        ControlSpec(
            key="pronunciation_override",
            label="Pronunciation (IPA / Phonemes)",
            control_type="line_edit",
            capability_flag="pronunciation_controls",
            enabled=capabilities.pronunciation_controls,
            visible=capabilities.pronunciation_controls,
            default_value="",
            placeholder="Optional IPA / phoneme guidance (e.g. /ˈkeɪl.θɑːr/)",
            help_text=(
                "Explicit pronunciation override for engines supporting phoneme/IPA controls."
            ),
            serializable=True,
        ),
        ControlSpec(
            key="paralinguistic_tags",
            label="Inline Paralinguistic Tags",
            control_type="tag_helper",
            capability_flag="inline_paralinguistic_tags",
            enabled=capabilities.inline_paralinguistic_tags,
            visible=capabilities.inline_paralinguistic_tags,
            default_value=(),
            options=KNOWN_PARALINGUISTIC_TAGS,
            placeholder="Comma-separated tags (e.g. [Sigh], [Laughter])",
            help_text="Inline non-verbal cues supported natively by the selected engine.",
            serializable=True,
        ),
        ControlSpec(
            key="pause_markup_enabled",
            label="Inline Pause Markup",
            control_type="checkbox",
            capability_flag="pause_markup",
            enabled=capabilities.pause_markup,
            visible=capabilities.pause_markup,
            default_value=False,
            help_text="Allow inline pause directives such as [pause 1.0s] when supported.",
            serializable=True,
        ),
        ControlSpec(
            key="seed",
            label="Deterministic Seed",
            control_type="spinbox",
            capability_flag="deterministic_seed",
            enabled=capabilities.deterministic_seed,
            visible=capabilities.deterministic_seed,
            default_value=0,
            min_value=_SEED_MIN,
            max_value=_SEED_MAX,
            help_text="Fixed integer seed for reproducible generations.",
            serializable=True,
        ),
        ControlSpec(
            key="disclosures_banner",
            label="Model Disclosures",
            control_type="banner",
            capability_flag="disclosures",
            enabled=bool(disclosures),
            visible=bool(disclosures),
            default_value=disclosure_banner_text,
            options=disclosures,
            help_text="Mandatory license, attribution, or watermark notices for this model.",
            serializable=False,
        ),
    ]


def _normalize_paralinguistic_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    candidates: list[str] = []
    if isinstance(raw, str):
        for piece in raw.split(","):
            cleaned = piece.strip()
            if cleaned:
                candidates.append(cleaned)
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        for item in raw:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    candidates.append(cleaned)

    deduped: list[str] = []
    seen: set[str] = set()
    for tag in candidates:
        if tag not in seen:
            seen.add(tag)
            deduped.append(tag)
    return deduped


def _coerce_seed(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return _SEED_MIN
    try:
        parsed = int(raw)
    except (TypeError, ValueError):
        return _SEED_MIN
    return max(_SEED_MIN, min(_SEED_MAX, parsed))


def serialize_generation_params(
    capabilities: CapabilitySet,
    raw_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize generation parameters strictly filtered by ``capabilities``.

    Any control whose underlying capability flag is ``False`` (as well as unknown
    keys and non-serializable display banners) is silently dropped so unsupported
    controls are never simulated or leaked into render cache keys.
    """
    specs_by_key = {spec.key: spec for spec in build_capability_control_specs(capabilities)}
    params: dict[str, Any] = {}

    lang_spec = specs_by_key["language"]
    if lang_spec.enabled and lang_spec.serializable and lang_spec.options:
        raw_lang = raw_values.get("language")
        if isinstance(raw_lang, str) and raw_lang.strip() in lang_spec.options:
            params["language"] = raw_lang.strip()
        else:
            params["language"] = lang_spec.options[0]

    design_spec = specs_by_key["voice_design_prompt"]
    if design_spec.enabled and design_spec.serializable:
        raw_prompt = raw_values.get("voice_design_prompt")
        if isinstance(raw_prompt, str) and raw_prompt.strip():
            params["voice_design_prompt"] = raw_prompt.strip()

    style_spec = specs_by_key["delivery_style"]
    if style_spec.enabled and style_spec.serializable:
        raw_style = raw_values.get("delivery_style")
        if isinstance(raw_style, str) and raw_style.strip():
            params["delivery_style"] = raw_style.strip().lower()
        else:
            params["delivery_style"] = str(style_spec.default_value or "neutral")

    instr_spec = specs_by_key["style_instruction"]
    if instr_spec.enabled and instr_spec.serializable:
        raw_instr = raw_values.get("style_instruction")
        if isinstance(raw_instr, str) and raw_instr.strip():
            params["style_instruction"] = raw_instr.strip()

    pron_spec = specs_by_key["pronunciation_override"]
    if pron_spec.enabled and pron_spec.serializable:
        raw_pron = raw_values.get("pronunciation_override")
        if isinstance(raw_pron, str) and raw_pron.strip():
            params["pronunciation_override"] = raw_pron.strip()

    tags_spec = specs_by_key["paralinguistic_tags"]
    if tags_spec.enabled and tags_spec.serializable:
        normalized_tags = _normalize_paralinguistic_tags(raw_values.get("paralinguistic_tags"))
        if normalized_tags:
            params["paralinguistic_tags"] = normalized_tags

    pause_spec = specs_by_key["pause_markup_enabled"]
    if pause_spec.enabled and pause_spec.serializable:
        params["pause_markup_enabled"] = bool(raw_values.get("pause_markup_enabled", False))

    seed_spec = specs_by_key["seed"]
    if seed_spec.enabled and seed_spec.serializable:
        params["seed"] = _coerce_seed(raw_values.get("seed", 0))

    return params


if pyside6_available():
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QFormLayout,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QPlainTextEdit,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    class CapabilityControlPanel(QWidget):
        """Dynamic PySide6 panel showing/enabling controls strictly from a CapabilitySet."""

        params_changed = Signal(dict)

        def __init__(
            self,
            capabilities: CapabilitySet | None = None,
            parent: QWidget | None = None,
        ) -> None:
            super().__init__(parent)
            self._capabilities = capabilities or CapabilitySet()
            self._specs: list[ControlSpec] = []
            self._labels: dict[str, QLabel] = {}
            self._rows: dict[str, QWidget] = {}
            self._inputs: dict[str, QWidget] = {}
            self._tag_buttons: list[QPushButton] = []

            self._root_layout = QVBoxLayout(self)
            self._root_layout.setContentsMargins(0, 0, 0, 0)

            self._disclosure_frame = QFrame(self)
            self._disclosure_frame.setObjectName("disclosures_banner")
            self._disclosure_frame.setFrameShape(QFrame.Shape.StyledPanel)
            banner_layout = QVBoxLayout(self._disclosure_frame)
            self._disclosure_title = QLabel(
                "Model Disclosures & Restrictions",
                self._disclosure_frame,
            )
            self._disclosure_label = QLabel("", self._disclosure_frame)
            self._disclosure_label.setWordWrap(True)
            banner_layout.addWidget(self._disclosure_title)
            banner_layout.addWidget(self._disclosure_label)
            self._root_layout.addWidget(self._disclosure_frame)

            self._form_layout = QFormLayout()
            self._root_layout.addLayout(self._form_layout)

            self._build_static_controls()
            self.set_capabilities(self._capabilities)

        def _build_static_controls(self) -> None:
            # Language dropdown
            lang_combo = QComboBox(self)
            lang_combo.setObjectName("control_language")
            lang_combo.currentTextChanged.connect(self._emit_params_changed)
            self._register_form_control("language", "Language / Locale", lang_combo)

            # Voice design prompt
            design_edit = QPlainTextEdit(self)
            design_edit.setObjectName("control_voice_design_prompt")
            design_edit.setMaximumHeight(80)
            design_edit.textChanged.connect(self._emit_params_changed)
            self._register_form_control("voice_design_prompt", "Voice Design Prompt", design_edit)

            # Delivery style dropdown
            style_combo = QComboBox(self)
            style_combo.setObjectName("control_delivery_style")
            style_combo.addItems(list(KNOWN_DELIVERY_STYLES))
            style_combo.currentTextChanged.connect(self._emit_params_changed)
            self._register_form_control("delivery_style", "Delivery Style", style_combo)

            # Style / acting instruction
            instr_edit = QLineEdit(self)
            instr_edit.setObjectName("control_style_instruction")
            instr_edit.textChanged.connect(self._emit_params_changed)
            self._register_form_control(
                "style_instruction",
                "Style / Acting Instruction",
                instr_edit,
            )

            # Pronunciation IPA / phoneme box
            pron_edit = QLineEdit(self)
            pron_edit.setObjectName("control_pronunciation_override")
            pron_edit.textChanged.connect(self._emit_params_changed)
            self._register_form_control(
                "pronunciation_override",
                "Pronunciation (IPA / Phonemes)",
                pron_edit,
            )

            # Paralinguistic tags helper (input + quick-insert buttons)
            tags_container = QWidget(self)
            tags_container.setObjectName("container_paralinguistic_tags")
            tags_layout = QVBoxLayout(tags_container)
            tags_layout.setContentsMargins(0, 0, 0, 0)
            tags_edit = QLineEdit(tags_container)
            tags_edit.setObjectName("control_paralinguistic_tags")
            tags_edit.textChanged.connect(self._emit_params_changed)
            tags_layout.addWidget(tags_edit)

            btn_row = QHBoxLayout()
            btn_row.setContentsMargins(0, 0, 0, 0)
            for tag in KNOWN_PARALINGUISTIC_TAGS:
                btn = QPushButton(tag, tags_container)
                btn.clicked.connect(
                    lambda _checked=False, t=tag: self._append_paralinguistic_tag(t)
                )
                self._tag_buttons.append(btn)
                btn_row.addWidget(btn)
            tags_layout.addLayout(btn_row)
            self._register_form_control(
                "paralinguistic_tags",
                "Inline Paralinguistic Tags",
                tags_edit,
                row_widget=tags_container,
            )

            # Pause markup checkbox
            pause_cb = QCheckBox("Enable inline pause markup (e.g. [pause 1.0s])", self)
            pause_cb.setObjectName("control_pause_markup_enabled")
            pause_cb.toggled.connect(self._emit_params_changed)
            self._register_form_control("pause_markup_enabled", "Inline Pause Markup", pause_cb)

            # Deterministic seed spinbox
            seed_spin = QSpinBox(self)
            seed_spin.setObjectName("control_seed")
            seed_spin.setRange(_SEED_MIN, _SEED_MAX)
            seed_spin.valueChanged.connect(self._emit_params_changed)
            self._register_form_control("seed", "Deterministic Seed", seed_spin)

            # Register disclosures banner reference
            self._rows["disclosures_banner"] = self._disclosure_frame
            self._inputs["disclosures_banner"] = self._disclosure_label

        def _register_form_control(
            self,
            key: str,
            label_text: str,
            input_widget: QWidget,
            *,
            row_widget: QWidget | None = None,
        ) -> None:
            label = QLabel(label_text, self)
            container = row_widget if row_widget is not None else input_widget
            self._labels[key] = label
            self._rows[key] = container
            self._inputs[key] = input_widget
            self._form_layout.addRow(label, container)

        def _append_paralinguistic_tag(self, tag: str) -> None:
            widget = self._inputs["paralinguistic_tags"]
            if not isinstance(widget, QLineEdit) or not widget.isEnabled():
                return
            current = _normalize_paralinguistic_tags(widget.text())
            if tag not in current:
                current.append(tag)
            widget.setText(", ".join(current))

        def _emit_params_changed(self, *_args: Any) -> None:
            self.params_changed.emit(self.get_generation_params())

        @property
        def capabilities(self) -> CapabilitySet:
            return self._capabilities

        @property
        def control_specs(self) -> list[ControlSpec]:
            return list(self._specs)

        def set_capabilities(self, capabilities: CapabilitySet) -> None:
            """Reconfigure control visibility, enabled states, and options from ``capabilities``."""
            self._capabilities = capabilities
            self._specs = build_capability_control_specs(capabilities)

            for spec in self._specs:
                label = self._labels.get(spec.key)
                row_widget = self._rows.get(spec.key)
                input_widget = self._inputs.get(spec.key)

                if spec.key == "language" and isinstance(input_widget, QComboBox):
                    previous = input_widget.currentText()
                    input_widget.blockSignals(True)
                    input_widget.clear()
                    input_widget.addItems(list(spec.options))
                    if previous and previous in spec.options:
                        input_widget.setCurrentText(previous)
                    elif spec.options:
                        input_widget.setCurrentIndex(0)
                    input_widget.blockSignals(False)
                elif spec.key == "disclosures_banner" and isinstance(input_widget, QLabel):
                    input_widget.setText(str(spec.default_value or ""))
                elif isinstance(input_widget, QLineEdit) and spec.placeholder:
                    input_widget.setPlaceholderText(spec.placeholder)
                elif isinstance(input_widget, QPlainTextEdit) and spec.placeholder:
                    input_widget.setPlaceholderText(spec.placeholder)

                if label is not None:
                    label.setVisible(spec.visible)
                    label.setEnabled(spec.enabled)
                if row_widget is not None:
                    row_widget.setVisible(spec.visible)
                    row_widget.setEnabled(spec.enabled)
                if input_widget is not None:
                    input_widget.setVisible(spec.visible)
                    input_widget.setEnabled(spec.enabled)
                    if spec.help_text:
                        input_widget.setToolTip(spec.help_text)

                if spec.key == "paralinguistic_tags":
                    for btn in self._tag_buttons:
                        btn.setEnabled(spec.enabled)
                        btn.setVisible(spec.visible)

            self._emit_params_changed()

        def _matching_specs(self, key: str) -> list[ControlSpec]:
            exact = [spec for spec in self._specs if spec.key == key]
            if exact:
                return exact
            return [spec for spec in self._specs if spec.capability_flag == key]

        def is_control_enabled(self, key: str) -> bool:
            """Return True iff the control (by control key or capability flag) is enabled."""
            matches = self._matching_specs(key)
            if not matches:
                return False
            for spec in matches:
                widget = self._inputs.get(spec.key)
                row = self._rows.get(spec.key)
                if (
                    spec.enabled
                    and widget is not None
                    and widget.isEnabled()
                    and not widget.isHidden()
                    and (row is None or not row.isHidden())
                ):
                    return True
            return False

        def is_control_visible(self, key: str) -> bool:
            """Return True iff the control (by control key or capability flag) is unhidden."""
            matches = self._matching_specs(key)
            if not matches:
                return False
            for spec in matches:
                row = self._rows.get(spec.key)
                if spec.visible and row is not None and not row.isHidden():
                    return True
            return False

        def get_control_widget(self, key: str) -> QWidget | None:
            """Return the underlying Qt input widget for a control key, if any."""
            return self._inputs.get(key)

        def set_control_value(self, key: str, value: Any) -> None:
            """Set a control's widget value programmatically (primarily for views & tests)."""
            widget = self._inputs.get(key)
            if widget is None:
                raise KeyError(f"Unknown capability control key: {key!r}")
            if isinstance(widget, QComboBox):
                text = str(value)
                idx = widget.findText(text)
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(value))
            elif isinstance(widget, QLineEdit):
                if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
                    widget.setText(", ".join(str(item) for item in value))
                else:
                    widget.setText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(_coerce_seed(value))

        def _collect_raw_values(self) -> dict[str, Any]:
            raw: dict[str, Any] = {}
            lang_w = self._inputs.get("language")
            if isinstance(lang_w, QComboBox):
                raw["language"] = lang_w.currentText()
            design_w = self._inputs.get("voice_design_prompt")
            if isinstance(design_w, QPlainTextEdit):
                raw["voice_design_prompt"] = design_w.toPlainText()
            style_w = self._inputs.get("delivery_style")
            if isinstance(style_w, QComboBox):
                raw["delivery_style"] = style_w.currentText()
            instr_w = self._inputs.get("style_instruction")
            if isinstance(instr_w, QLineEdit):
                raw["style_instruction"] = instr_w.text()
            pron_w = self._inputs.get("pronunciation_override")
            if isinstance(pron_w, QLineEdit):
                raw["pronunciation_override"] = pron_w.text()
            tags_w = self._inputs.get("paralinguistic_tags")
            if isinstance(tags_w, QLineEdit):
                raw["paralinguistic_tags"] = tags_w.text()
            pause_w = self._inputs.get("pause_markup_enabled")
            if isinstance(pause_w, QCheckBox):
                raw["pause_markup_enabled"] = pause_w.isChecked()
            seed_w = self._inputs.get("seed")
            if isinstance(seed_w, QSpinBox):
                raw["seed"] = seed_w.value()
            return raw

        def get_generation_params(self) -> dict[str, Any]:
            """Return capability-filtered generation parameters from active widgets."""
            return serialize_generation_params(self._capabilities, self._collect_raw_values())

else:
    CapabilityControlPanel = None  # type: ignore[assignment,misc]


__all__ = [
    "CapabilityControlPanel",
    "ControlSpec",
    "DISCLOSURE_MESSAGES",
    "KNOWN_DELIVERY_STYLES",
    "KNOWN_PARALINGUISTIC_TAGS",
    "build_capability_control_specs",
    "format_disclosure_message",
    "serialize_generation_params",
]
