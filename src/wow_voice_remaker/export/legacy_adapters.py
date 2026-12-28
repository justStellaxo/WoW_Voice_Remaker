"""Isolated legacy WoW 1.12.1 and 2.4.3 VoiceOver export adapters.

Their specs and TOC files are separate from the modern Classic Era / TBC Anniversary
adapters because legacy clients differ in Interface numbers, TOC path separators,
strict CBR MP3 framing (no ID3v2 / no bit reservoir), and lack of StopSound handles.
"""

from __future__ import annotations

from wow_voice_remaker import __version__
from wow_voice_remaker.domain import GameFlavor
from wow_voice_remaker.export.base import ExportAdapterSpec
from wow_voice_remaker.export.player import MODULE_FILE, PLAYER_METADATA
from wow_voice_remaker.export.voiceover_classic import VoiceOverAdapterBase


def _render_legacy_toc(spec: ExportAdapterSpec, locale: str) -> str:
    """Render legacy-client TOC with explicit CBR & playback-control metadata."""
    lines = [
        f"## Interface: {spec.interface_version}",
        f"## Title: {spec.display_name} ({locale})",
        "## Notes: AI-generated legacy VoiceOver data module (strict CBR MP3, no ID3v2).",
        "## Author: WOW Voice Remaker",
        f"## Version: {__version__}",
        *PLAYER_METADATA,
        f"## X-WVR-Adapter: {spec.adapter_id}",
        f"## X-WVR-Flavor: {spec.game_flavor.value}",
        f"## X-WVR-Locale: {locale}",
        f"## X-WVR-Audio-Preset: {spec.required_preset_id}",
        "## X-WVR-Legacy-Mode: true",
        "## X-WVR-AI-Generated: true",
        "",
        "generated\\lookup-data.lua",
        "generated\\sound-length-data.lua",
        MODULE_FILE,
        "",
    ]
    return "\n".join(lines)


class _LegacyVoiceOverAdapterBase(VoiceOverAdapterBase):
    """Staging for legacy 1.12.1 and 2.4.3 clients, which need their own TOC format."""

    _render_toc = staticmethod(_render_legacy_toc)


class Legacy1121Adapter(_LegacyVoiceOverAdapterBase):
    """Isolated export adapter for legacy WoW 1.12.1 clients (Interface 11200)."""

    _spec = ExportAdapterSpec(
        adapter_id="legacy_1_12_1",
        display_name="AI VoiceOver Data - Legacy 1.12.1",
        module_name="AI_VoiceOverData_Legacy112",
        toc_filename="AI_VoiceOverData_Legacy112.toc",
        interface_version="11200",
        game_flavor=GameFlavor.LEGACY_1_12_1,
        target_clients=("Legacy WoW 1.12.1 (Interface 11200)",),
        required_preset_id="legacy_112_mp3_cbr",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Legacy112_Lookup",
        sound_length_table_global="AI_VoiceOverData_Legacy112_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Legacy112.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes=(
            "Legacy 1.12.1 requires strict CBR MP3 without ID3v2 tags and does not support "
            "modern StopSound handles; do not mix with Classic Era 1.15.x packs."
        ),
        legacy_mode=True,
    )


class Legacy243Adapter(_LegacyVoiceOverAdapterBase):
    """Isolated export adapter for legacy WoW 2.4.3 TBC clients (Interface 20400)."""

    _spec = ExportAdapterSpec(
        adapter_id="legacy_2_4_3",
        display_name="AI VoiceOver Data - Legacy 2.4.3",
        module_name="AI_VoiceOverData_Legacy243",
        toc_filename="AI_VoiceOverData_Legacy243.toc",
        interface_version="20400",
        game_flavor=GameFlavor.LEGACY_2_4_3,
        target_clients=("Legacy WoW 2.4.3 (Interface 20400)",),
        required_preset_id="legacy_243_mp3_cbr",
        audio_format="mp3",
        lookup_table_global="AI_VoiceOverData_Legacy243_Lookup",
        sound_length_table_global="AI_VoiceOverData_Legacy243_SoundLengths",
        required_files=(
            "AI_VoiceOverData_Legacy243.toc",
            MODULE_FILE,
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ),
        playback_notes=(
            "Legacy 2.4.3 requires strict CBR MP3 without ID3v2 tags and legacy sound channel "
            "handling; isolated from modern TBC Anniversary 2.5.x packs."
        ),
        legacy_mode=True,
    )


__all__ = ["Legacy1121Adapter", "Legacy243Adapter"]
