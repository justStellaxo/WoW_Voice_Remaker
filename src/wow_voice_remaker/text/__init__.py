"""Deterministic 6-stage text preparation, WoW token parser, pronunciation dict, and LLM hook."""

from __future__ import annotations

from wow_voice_remaker.text.llm_reviser import (
    ALLOWED_NPC_FACT_KEYS,
    ALLOWED_REVISION_CONTEXT_KEYS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    CastingBriefOutcome,
    LLMReviser,
    LLMRevisionOutcome,
)
from wow_voice_remaker.text.normalizer import (
    RULESET_VERSION,
    NormalizationResult,
    PreparedRevision,
    TextNormalizer,
    TextPreparationService,
    normalize_text,
    split_sentences,
)
from wow_voice_remaker.text.pronunciation import (
    PronunciationDictionary,
    PronunciationEntry,
)
from wow_voice_remaker.text.wow_tokens import (
    DEFAULT_GENDER_NEUTRAL_MAP,
    DynamicResolutionResult,
    NeutralSubstitutions,
    ParsedToken,
    TokenAnalysis,
    analyze_tokens,
    resolve_dynamic_tokens,
    strip_presentation_markup,
)

__all__ = [
    "ALLOWED_NPC_FACT_KEYS",
    "ALLOWED_REVISION_CONTEXT_KEYS",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_GENDER_NEUTRAL_MAP",
    "RULESET_VERSION",
    "CastingBriefOutcome",
    "DynamicResolutionResult",
    "LLMReviser",
    "LLMRevisionOutcome",
    "NeutralSubstitutions",
    "NormalizationResult",
    "ParsedToken",
    "PreparedRevision",
    "PronunciationDictionary",
    "PronunciationEntry",
    "TextNormalizer",
    "TextPreparationService",
    "TokenAnalysis",
    "analyze_tokens",
    "normalize_text",
    "resolve_dynamic_tokens",
    "split_sentences",
    "strip_presentation_markup",
]
