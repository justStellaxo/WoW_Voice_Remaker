"""Workflow views and pure-Python presenters for the 7-screen WOW Voice Remaker GUI."""

from __future__ import annotations

from wow_voice_remaker.gui.views.corpus_view import (
    CORPUS_ADAPTER_IDS,
    CorpusPresenter,
    CorpusView,
)
from wow_voice_remaker.gui.views.export_view import (
    DEFAULT_ADAPTER_BY_FLAVOR,
    EXPORT_ADAPTER_IDS,
    ExportPresenter,
    ExportView,
    default_export_adapter_for_flavor,
)
from wow_voice_remaker.gui.views.first_run_view import FirstRunPresenter, FirstRunView
from wow_voice_remaker.gui.views.quality_review_view import (
    QualityReviewPresenter,
    QualityReviewView,
)
from wow_voice_remaker.gui.views.queue_view import QueuePresenter, QueueView
from wow_voice_remaker.gui.views.script_review_view import (
    ScriptReviewPresenter,
    ScriptReviewView,
)
from wow_voice_remaker.gui.views.voice_studio_view import (
    VoiceStudioPresenter,
    VoiceStudioView,
)

__all__ = [
    "CORPUS_ADAPTER_IDS",
    "CorpusPresenter",
    "CorpusView",
    "DEFAULT_ADAPTER_BY_FLAVOR",
    "EXPORT_ADAPTER_IDS",
    "ExportPresenter",
    "ExportView",
    "FirstRunPresenter",
    "FirstRunView",
    "QualityReviewPresenter",
    "QualityReviewView",
    "QueuePresenter",
    "QueueView",
    "ScriptReviewPresenter",
    "ScriptReviewView",
    "VoiceStudioPresenter",
    "VoiceStudioView",
    "default_export_adapter_for_flavor",
]
