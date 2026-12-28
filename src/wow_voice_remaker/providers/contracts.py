"""Capability-aware contracts for TTS, Text LLM, and ASR providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from wow_voice_remaker.domain import CapabilitySet, CastingBrief, DeliveryPlan, validate_seed


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    """Input payload for TTS synthesis."""

    job_id: str
    text: str
    locale: str
    voice_profile_id: str
    output_wav_path: Path
    delivery: DeliveryPlan = field(default_factory=DeliveryPlan)
    seed: int = 0
    reference_audio_path: Path | None = None
    reference_transcript: str | None = None
    reusable_prompt_path: Path | None = None
    archetype_hints: dict[str, str] = field(default_factory=dict)
    extra_params: dict[str, Any] = field(default_factory=dict)
    fault_inject: str | None = None

    def __post_init__(self) -> None:
        validate_seed(self.seed)


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Output metadata from a TTS synthesis call."""

    output_wav_path: Path
    sha256: str
    sample_rate_hz: int
    channels: int
    duration_ms: int
    rtf: float = 0.0
    peak_vram_mb: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DesignVoiceRequest:
    """Input payload for creating an original fantasy voice via VoiceDesign."""

    request_id: str
    description: str
    audition_text: str
    locale: str
    output_wav_path: Path
    seed: int = 0
    archetype_hints: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_seed(self.seed)


@dataclass(frozen=True, slots=True)
class DesignVoiceResult:
    """Output metadata from a VoiceDesign call."""

    output_wav_path: Path
    sha256: str
    sample_rate_hz: int
    duration_ms: int
    reusable_prompt_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ExtractPromptRequest:
    """Input payload for extracting a reusable speaker prompt from a reference clip."""

    reference_audio_path: Path
    reference_transcript: str
    output_prompt_path: Path


@dataclass(frozen=True, slots=True)
class ExtractPromptResult:
    """Output metadata from reusable speaker prompt extraction."""

    reusable_prompt_path: Path
    sha256: str
    format_version: str = "1"


@dataclass(frozen=True, slots=True)
class SpeechRevisionProposal:
    """Structured speech-safe normalization proposal returned by a TextProvider."""

    spoken_text: str
    delivery_labels: tuple[str, ...]
    changes: tuple[dict[str, str], ...]
    confidence: float
    evidence: tuple[str, ...]
    model_id: str


@dataclass(frozen=True, slots=True)
class ASRTranscript:
    """Output returned by an ASRProvider for automated QC."""

    text: str
    locale: str
    confidence: float = 1.0
    model_id: str = "mock-asr"
    segments: tuple[dict[str, Any], ...] = ()


@runtime_checkable
class TTSProvider(Protocol):
    """Capability-aware TTS engine interface (local worker, synthetic, or API)."""

    @property
    def provider_id(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    def capabilities(self) -> CapabilitySet: ...

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult: ...

    def design_voice(self, request: DesignVoiceRequest) -> DesignVoiceResult: ...

    def extract_prompt(self, request: ExtractPromptRequest) -> ExtractPromptResult: ...


@runtime_checkable
class TextProvider(Protocol):
    """Constrained text-analysis provider (never mutates canonical corpus directly)."""

    @property
    def provider_id(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def infer_casting_brief(self, npc_facts: dict[str, Any]) -> CastingBrief: ...

    def propose_speech_revision(
        self,
        *,
        source_text: str,
        deterministic_text: str,
        context_facts: dict[str, Any],
    ) -> SpeechRevisionProposal: ...


@runtime_checkable
class ASRProvider(Protocol):
    """Automatic speech recognition provider used solely for automated QC."""

    @property
    def provider_id(self) -> str: ...

    def transcribe(
        self,
        audio_path: Path,
        locale: str,
        *,
        reference_text_hint: str | None = None,
    ) -> ASRTranscript: ...
