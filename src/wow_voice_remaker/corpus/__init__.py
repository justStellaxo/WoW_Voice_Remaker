"""Two-phase corpus import framework, adapters, Lua parser, reconciliation, and coverage."""

from __future__ import annotations

from collections.abc import Callable

from wow_voice_remaker.corpus.base import (
    ApplyReport,
    ConflictPreview,
    CorpusImportEngine,
    CorpusImporter,
    CorpusImportError,
    ImportSourceMeta,
    InspectReport,
    ParsedBatch,
    ParsedNPC,
    ParsedUtterance,
)
from wow_voice_remaker.corpus.cmangos_adapter import CMaNGOSExtractImporter
from wow_voice_remaker.corpus.lua_parser import (
    DEFAULT_LUA_LIMITS,
    LuaParseError,
    LuaParserLimits,
    lua_table_values,
    parse_lua_assignments,
    parse_lua_file,
    parse_lua_value,
)
from wow_voice_remaker.corpus.questie_adapter import QuestieLuaImporter
from wow_voice_remaker.corpus.reconciliation import (
    NPC_CONFLICT_FIELDS,
    ConflictRecord,
    CoverageReport,
    DisplayModelImportReport,
    DisplayResolutionReport,
    apply_source_priority,
    detect_unsupported_dynamic_variables,
    generate_coverage_report,
    get_effective_utterance_text,
    import_display_model_map,
    list_conflicts,
    npc_canonical_key,
    resolve_conflict,
    resolve_npc_race_sex_from_display_models,
)
from wow_voice_remaker.corpus.review import conflict_page, coverage_gaps, gap_lines
from wow_voice_remaker.corpus.savedvariables import SavedVariablesImporter
from wow_voice_remaker.corpus.voiceover_csv import VoiceOverCSVImporter

_IMPORTER_FACTORIES: dict[str, Callable[[], CorpusImporter]] = {
    VoiceOverCSVImporter.adapter_id: VoiceOverCSVImporter,
    CMaNGOSExtractImporter.adapter_id: CMaNGOSExtractImporter,
    QuestieLuaImporter.adapter_id: QuestieLuaImporter,
    SavedVariablesImporter.adapter_id: SavedVariablesImporter,
}


def get_importer(adapter_id: str) -> CorpusImporter:
    """Instantiate a registered corpus importer by its stable adapter_id."""
    key = adapter_id.strip().lower()
    factory = _IMPORTER_FACTORIES.get(key)
    if factory is None:
        supported = ", ".join(sorted(_IMPORTER_FACTORIES))
        raise CorpusImportError(
            f"Unknown corpus importer adapter {adapter_id!r}; expected one of: {supported}"
        )
    return factory()


def list_importers() -> tuple[str, ...]:
    """Return sorted adapter IDs of all registered corpus importers."""
    return tuple(sorted(_IMPORTER_FACTORIES))


__all__ = [
    "ApplyReport",
    "CMaNGOSExtractImporter",
    "ConflictPreview",
    "ConflictRecord",
    "CorpusImportEngine",
    "CorpusImportError",
    "CorpusImporter",
    "CoverageReport",
    "DEFAULT_LUA_LIMITS",
    "DisplayModelImportReport",
    "DisplayResolutionReport",
    "ImportSourceMeta",
    "InspectReport",
    "LuaParseError",
    "LuaParserLimits",
    "NPC_CONFLICT_FIELDS",
    "ParsedBatch",
    "ParsedNPC",
    "ParsedUtterance",
    "QuestieLuaImporter",
    "SavedVariablesImporter",
    "VoiceOverCSVImporter",
    "apply_source_priority",
    "conflict_page",
    "coverage_gaps",
    "detect_unsupported_dynamic_variables",
    "gap_lines",
    "generate_coverage_report",
    "get_effective_utterance_text",
    "get_importer",
    "import_display_model_map",
    "list_conflicts",
    "list_importers",
    "lua_table_values",
    "npc_canonical_key",
    "parse_lua_assignments",
    "parse_lua_file",
    "parse_lua_value",
    "resolve_conflict",
    "resolve_npc_race_sex_from_display_models",
]
