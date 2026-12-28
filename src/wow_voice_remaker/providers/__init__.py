"""Provider contracts and model-free synthetic/mock provider implementations."""

from __future__ import annotations

from wow_voice_remaker.providers.contracts import (
    ASRProvider,
    ASRTranscript,
    DesignVoiceRequest,
    DesignVoiceResult,
    ExtractPromptRequest,
    ExtractPromptResult,
    SpeechRevisionProposal,
    SynthesisRequest,
    SynthesisResult,
    TextProvider,
    TTSProvider,
)

__all__ = [
    "ASRProvider",
    "ASRTranscript",
    "DesignVoiceRequest",
    "DesignVoiceResult",
    "ExtractPromptRequest",
    "ExtractPromptResult",
    "SpeechRevisionProposal",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSProvider",
    "TextProvider",
]
