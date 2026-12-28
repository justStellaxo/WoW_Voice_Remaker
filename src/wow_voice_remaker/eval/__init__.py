"""Multi-take TTS model bake-off harness and blind A/B review packet generator."""

from wow_voice_remaker.eval.bakeoff import (
    BakeoffEngineSummary,
    BakeoffReport,
    BakeoffRunner,
    BakeoffSampleMetrics,
    load_entity_watchlist,
    load_eval_corpus,
)

__all__ = [
    "BakeoffEngineSummary",
    "BakeoffReport",
    "BakeoffRunner",
    "BakeoffSampleMetrics",
    "load_entity_watchlist",
    "load_eval_corpus",
]
