"""VoiceOver addon export adapters, Lua serializer, manifest builder, validator, and installer."""

from __future__ import annotations

from collections.abc import Callable

from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.export.base import (
    ExportAdapter,
    ExportAdapterSpec,
    ExportRecord,
    InstallReceipt,
    StagingResult,
    ValidationIssue,
    ValidationReport,
)
from wow_voice_remaker.export.installer import install_addon_module, package_export_zip
from wow_voice_remaker.export.legacy_adapters import Legacy243Adapter, Legacy1121Adapter
from wow_voice_remaker.export.lua_writer import (
    check_lua_syntax_sanity,
    find_duplicate_lua_table_keys,
    render_lookup_table_lua,
    render_sound_length_table_lua,
    serialize_lua_key,
    serialize_lua_string,
    serialize_lua_value,
)
from wow_voice_remaker.export.manifest import (
    AI_GENERATED_DISCLOSURE_CODE,
    DISCLOSURE_TEXTS,
    MANIFEST_SCHEMA_VERSION,
    build_export_manifest,
    collect_staged_file_hashes,
    disclosure_entry,
    validate_manifest_disclosures,
)
from wow_voice_remaker.export.validator import (
    DEFAULT_MAX_DURATION_S,
    DEFAULT_MAX_PACKAGE_BYTES,
    DEFAULT_MIN_DURATION_S,
    VAL_AUDIO_DECODE_FAILED,
    VAL_AUDIO_FORMAT_MISMATCH,
    VAL_CASE_PATH_COLLISION,
    VAL_DUPLICATE_LOOKUP_KEY,
    VAL_IMPLAUSIBLE_DURATION,
    VAL_LUA_SYNTAX_ERROR,
    VAL_MANIFEST_MISMATCH,
    VAL_MISSING_AUDIO_FILE,
    VAL_MISSING_DISCLOSURE,
    VAL_MISSING_REQUIRED_FILE,
    VAL_PATH_ESCAPE,
    VAL_PLAYER_CONTRACT,
    VAL_SIZE_LIMIT_EXCEEDED,
    StagingValidator,
)
from wow_voice_remaker.export.voiceover_classic import (
    ClassicEraVoiceOverAdapter,
    ForeverVoiceOverAdapter,
    TBCAnniversaryVoiceOverAdapter,
    compute_modern_voiceover_keys,
    query_approved_export_records,
)

_ADAPTER_FACTORIES: dict[str, Callable[[], ExportAdapter]] = {
    ClassicEraVoiceOverAdapter._spec.adapter_id: ClassicEraVoiceOverAdapter,
    TBCAnniversaryVoiceOverAdapter._spec.adapter_id: TBCAnniversaryVoiceOverAdapter,
    ForeverVoiceOverAdapter._spec.adapter_id: ForeverVoiceOverAdapter,
    Legacy1121Adapter._spec.adapter_id: Legacy1121Adapter,
    Legacy243Adapter._spec.adapter_id: Legacy243Adapter,
}

_DEFAULT_ADAPTER_BY_FLAVOR: dict[GameFlavor, str] = {
    GameFlavor.CLASSIC_ERA: "classic_era_voiceover",
    GameFlavor.TBC_ANNIVERSARY: "tbc_anniversary_voiceover",
    GameFlavor.WOW_FOREVER: "forever_voiceover",
    GameFlavor.LEGACY_1_12_1: "legacy_1_12_1",
    GameFlavor.LEGACY_2_4_3: "legacy_2_4_3",
}


def get_export_adapter(adapter_id: str) -> ExportAdapter:
    """Instantiate a registered VoiceOver export adapter by ID."""
    key = adapter_id.strip().lower()
    factory = _ADAPTER_FACTORIES.get(key)
    if factory is None:
        supported = ", ".join(sorted(_ADAPTER_FACTORIES))
        raise RemakerError(
            f"Unknown export adapter {adapter_id!r}; expected one of: {supported}"
        )
    return factory()


def default_adapter_id_for_flavor(flavor: GameFlavor | str) -> str:
    """Return the canonical default export adapter ID for a target GameFlavor."""
    gf = flavor if isinstance(flavor, GameFlavor) else GameFlavor(flavor)
    return _DEFAULT_ADAPTER_BY_FLAVOR[gf]


def list_export_adapters() -> tuple[ExportAdapterSpec, ...]:
    """Return specs of all registered export adapters in deterministic order."""
    return tuple(
        _ADAPTER_FACTORIES[key]().spec for key in sorted(_ADAPTER_FACTORIES)
    )


__all__ = [
    "AI_GENERATED_DISCLOSURE_CODE",
    "ClassicEraVoiceOverAdapter",
    "DEFAULT_MAX_DURATION_S",
    "DEFAULT_MAX_PACKAGE_BYTES",
    "DEFAULT_MIN_DURATION_S",
    "DISCLOSURE_TEXTS",
    "ExportAdapter",
    "ExportAdapterSpec",
    "ExportRecord",
    "ForeverVoiceOverAdapter",
    "InstallReceipt",
    "Legacy1121Adapter",
    "Legacy243Adapter",
    "MANIFEST_SCHEMA_VERSION",
    "StagingResult",
    "StagingValidator",
    "TBCAnniversaryVoiceOverAdapter",
    "VAL_AUDIO_DECODE_FAILED",
    "VAL_AUDIO_FORMAT_MISMATCH",
    "VAL_CASE_PATH_COLLISION",
    "VAL_DUPLICATE_LOOKUP_KEY",
    "VAL_IMPLAUSIBLE_DURATION",
    "VAL_LUA_SYNTAX_ERROR",
    "VAL_MANIFEST_MISMATCH",
    "VAL_MISSING_AUDIO_FILE",
    "VAL_MISSING_DISCLOSURE",
    "VAL_MISSING_REQUIRED_FILE",
    "VAL_PATH_ESCAPE",
    "VAL_PLAYER_CONTRACT",
    "VAL_SIZE_LIMIT_EXCEEDED",
    "ValidationIssue",
    "ValidationReport",
    "build_export_manifest",
    "check_lua_syntax_sanity",
    "collect_staged_file_hashes",
    "compute_modern_voiceover_keys",
    "default_adapter_id_for_flavor",
    "disclosure_entry",
    "find_duplicate_lua_table_keys",
    "get_export_adapter",
    "install_addon_module",
    "list_export_adapters",
    "package_export_zip",
    "query_approved_export_records",
    "render_lookup_table_lua",
    "render_sound_length_table_lua",
    "serialize_lua_key",
    "serialize_lua_string",
    "serialize_lua_value",
    "validate_manifest_disclosures",
]
