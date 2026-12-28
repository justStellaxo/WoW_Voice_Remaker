"""Stable domain types, canonical keys, enums, hashing utilities, and error hierarchy."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class GameFlavor(StrEnum):
    CLASSIC_ERA = "classic_era"
    TBC_ANNIVERSARY = "tbc_anniversary"
    WOW_FOREVER = "wow_forever"
    LEGACY_1_12_1 = "legacy_1_12_1"
    LEGACY_2_4_3 = "legacy_2_4_3"


class ContentType(StrEnum):
    ACCEPT = "accept"
    PROGRESS = "progress"
    COMPLETE = "complete"
    GOSSIP = "gossip"
    SCRIPTED = "scripted"
    ITEM = "item"
    OBJECT = "object"
    NARRATOR = "narrator"


class JobState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    APPROVED = "approved"


class DynamicVarPolicy(StrEnum):
    STRICT_NEUTRAL = "strict_neutral"
    OMIT_DYNAMIC = "omit_dynamic"
    VARIANT_EXPAND = "variant_expand"


class ApprovalStatus(StrEnum):
    DRAFT = "draft"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class QCStatus(StrEnum):
    PENDING = "pending"
    PASSED = "passed"
    WARNING = "warning"
    FAILED = "failed"


class AccentStatus(StrEnum):
    """What is known about the accent of one voice version. Only a person sets the last one."""

    UNVERIFIED = "unverified"
    MEASURED = "measured"
    CONFIRMED_BY_EAR = "confirmed_by_ear"


class ProfileStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"
    RETIRED = "retired"


class CreationMethod(StrEnum):
    VOICE_DESIGN = "voice_design"
    CONTRIBUTOR_SELF = "contributor_self"
    LICENSED_DATASET = "licensed_dataset"
    PROVIDER_VOICE = "provider_voice"


class AssignmentScope(StrEnum):
    EXACT_NPC = "exact_npc"
    NAMED_OVERRIDE = "named_override"
    CULTURE = "culture"
    ARCHETYPE = "archetype"
    RACE_SEX_BASELINE = "race_sex_baseline"
    NARRATOR = "narrator"


class ModelTask(StrEnum):
    TTS = "tts"
    TEXT = "text"
    ASR = "asr"
    # Companion weights that a speech engine loads. Never selectable as a voice.
    CODEC = "codec"


class ModelTier(StrEnum):
    PRIMARY_DEFAULT = "primary_default"
    ALTERNATIVE = "alternative"
    OPTIONAL_HEAVY = "optional_heavy"
    TEXT_ANALYSIS = "text_analysis"
    ARCHIVED_REFERENCE = "archived_reference"
    TESTING_MOCK = "testing_mock"


# ---------------------------------------------------------------------------
# Error hierarchy
# ---------------------------------------------------------------------------


class RemakerError(Exception):
    """Base application exception."""


class ConfigError(RemakerError):
    """Invalid project configuration or environment setup."""


class SchemaError(RemakerError):
    """SQLite schema or migration failure."""


class IncompatibleSchemaError(SchemaError):
    """Database schema version is newer than supported by this build."""


class RecipeValidationError(RemakerError):
    """Invalid or unsafe model/archetype recipe metadata."""


class SecurityError(RemakerError):
    """Security policy violation."""


class ArchiveSecurityError(SecurityError):
    """Unsafe archive entry (path traversal, symlink escape, zip bomb)."""


class ProviderError(RemakerError):
    """Failure in a TTS, text, or ASR provider."""


class WorkerError(ProviderError):
    """Failure in a managed subprocess worker or IPC exchange."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = dict(details or {})


class InsufficientVramError(WorkerError):
    """Measured free GPU VRAM is insufficient for the requested model."""

    def __init__(
        self,
        message: str,
        *,
        measured_free_mb: int,
        required_mb: int,
        safety_margin_mb: int,
    ) -> None:
        super().__init__(
            "E_INSUFFICIENT_VRAM",
            message,
            retryable=True,
            details={
                "measured_free_mb": measured_free_mb,
                "required_mb": required_mb,
                "safety_margin_mb": safety_margin_mb,
            },
        )


class TextSchemaValidationError(ProviderError):
    """Text LLM response violated required JSON schema or provenance rules."""


class AudioMasteringError(RemakerError):
    """FFmpeg/ffprobe mastering or audio inspection failure."""


class ExportValidationError(RemakerError):
    """Staged export build failed one or more strict validation checks."""

    def __init__(self, message: str, *, error_codes: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.error_codes = error_codes


class ProvenanceError(RemakerError):
    """Missing required provenance, consent, or rights metadata."""


# ---------------------------------------------------------------------------
# Deterministic timestamps and hashing utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC time as explicit ISO-8601 string (YYYY-MM-DDTHH:MM:SSZ)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(data: Any) -> str:
    """Serialize data deterministically for hashing and cache keys."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def strict_json_loads(text: str) -> Any:
    """Parse interchange data without duplicate object keys or non-finite numbers."""
    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError("Duplicate JSON field")
            fields[key] = value
        return fields

    def finite_number(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Non-finite JSON number")
        return value

    return json.loads(
        text, object_pairs_hook=unique_fields, parse_constant=finite_number,
        parse_float=finite_number,
    )


def strict_json_object(text: str) -> dict[str, Any]:
    """Load persisted object settings without accepting ambiguous values or defaults."""
    parsed = strict_json_loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object")
    return parsed


def validate_seed(seed: Any) -> int:
    """Accept precisely the integer range supported by torch.manual_seed."""
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("Generation seed must be an integer from -2**63 to 2**64 - 1")
    return seed


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Canonical keys
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeakerKey:
    """Canonical speaker identity scoped by game flavor and entity type."""

    game_flavor: GameFlavor
    entity_type: str
    entity_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.game_flavor, GameFlavor):
            object.__setattr__(self, "game_flavor", GameFlavor(self.game_flavor))
        entity_type = self.entity_type.strip().lower()
        if not entity_type or ":" in entity_type:
            raise ValueError(f"Invalid entity_type: {self.entity_type!r}")
        if self.entity_id < 0:
            raise ValueError(f"entity_id must be >= 0, got {self.entity_id}")
        object.__setattr__(self, "entity_type", entity_type)

    def as_string(self) -> str:
        return f"{self.game_flavor.value}:{self.entity_type}:{self.entity_id}"

    @classmethod
    def from_string(cls, raw: str) -> SpeakerKey:
        parts = raw.split(":")
        if len(parts) != 3:
            raise ValueError(f"Malformed SpeakerKey: {raw!r}")
        return cls(
            game_flavor=GameFlavor(parts[0]),
            entity_type=parts[1],
            entity_id=int(parts[2]),
        )


@dataclass(frozen=True, slots=True)
class UtteranceKey:
    """Canonical utterance identity including content role and speaker context."""

    game_flavor: GameFlavor
    locale: str
    content_type: ContentType
    source_identifier: str
    speaker_key: SpeakerKey

    def __post_init__(self) -> None:
        if not isinstance(self.game_flavor, GameFlavor):
            object.__setattr__(self, "game_flavor", GameFlavor(self.game_flavor))
        if not isinstance(self.content_type, ContentType):
            object.__setattr__(self, "content_type", ContentType(self.content_type))
        locale = self.locale.strip()
        if not locale:
            raise ValueError("locale must be non-empty")
        src_id = self.source_identifier.strip()
        if not src_id:
            raise ValueError("source_identifier must be non-empty")
        if self.speaker_key.game_flavor != self.game_flavor:
            raise ValueError(
                f"UtteranceKey game_flavor ({self.game_flavor}) does not match "
                f"speaker_key.game_flavor ({self.speaker_key.game_flavor})"
            )
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "source_identifier", src_id)

    def as_string(self) -> str:
        return (
            f"{self.game_flavor.value}|{self.locale}|{self.content_type.value}|"
            f"{self.source_identifier}|{self.speaker_key.as_string()}"
        )


# ---------------------------------------------------------------------------
# Capabilities, recipes, config, and metadata models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CapabilitySet:
    """Capabilities advertised by a TTS provider or recipe."""

    voice_cloning: bool = False
    voice_design: bool = False
    reusable_prompt_extraction: bool = False
    instruction_style_control: bool = False
    multilingual_synthesis: bool = False
    batch_generation: bool = False
    streaming: bool = False
    pronunciation_controls: bool = False
    deterministic_seed: bool = False
    inline_paralinguistic_tags: bool = False
    pause_markup: bool = False
    multi_speaker: bool = False
    supported_languages: tuple[str, ...] = ("enUS",)
    native_sample_rate_hz: int = 24000
    disclosures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_cloning": self.voice_cloning,
            "voice_design": self.voice_design,
            "reusable_prompt_extraction": self.reusable_prompt_extraction,
            "instruction_style_control": self.instruction_style_control,
            "multilingual_synthesis": self.multilingual_synthesis,
            "batch_generation": self.batch_generation,
            "streaming": self.streaming,
            "pronunciation_controls": self.pronunciation_controls,
            "deterministic_seed": self.deterministic_seed,
            "inline_paralinguistic_tags": self.inline_paralinguistic_tags,
            "pause_markup": self.pause_markup,
            "multi_speaker": self.multi_speaker,
            "supported_languages": list(self.supported_languages),
            "native_sample_rate_hz": self.native_sample_rate_hz,
            "disclosures": list(self.disclosures),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapabilitySet:
        return cls(
            voice_cloning=bool(data.get("voice_cloning", False)),
            voice_design=bool(data.get("voice_design", False)),
            reusable_prompt_extraction=bool(data.get("reusable_prompt_extraction", False)),
            instruction_style_control=bool(data.get("instruction_style_control", False)),
            multilingual_synthesis=bool(data.get("multilingual_synthesis", False)),
            batch_generation=bool(data.get("batch_generation", False)),
            streaming=bool(data.get("streaming", False)),
            pronunciation_controls=bool(data.get("pronunciation_controls", False)),
            deterministic_seed=bool(data.get("deterministic_seed", False)),
            inline_paralinguistic_tags=bool(data.get("inline_paralinguistic_tags", False)),
            pause_markup=bool(data.get("pause_markup", False)),
            multi_speaker=bool(data.get("multi_speaker", False)),
            supported_languages=tuple(data.get("supported_languages", ("enUS",))),
            native_sample_rate_hz=int(data.get("native_sample_rate_hz", 24000)),
            disclosures=tuple(data.get("disclosures", ())),
        )


@dataclass(frozen=True, slots=True)
class ModelRecipe:
    """Reviewed metadata entry from recipes/models.json (never bundles weights)."""

    id: str
    display_name: str
    task: ModelTask
    default_tier: ModelTier
    upstream_project: str
    upstream_repo: str
    model_identifier: str
    license_id: str
    license_url: str
    commercial_allowed: bool
    recommended_dtype: str
    recommended_runtime: str
    vram_estimate_gb: float
    requires_remote_code: bool = False
    requires_auth: bool = False
    download_revision: str | None = None
    expected_size_bytes: int | None = None
    capabilities: CapabilitySet = field(default_factory=CapabilitySet)
    disclosure_requirements: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "task": self.task.value,
            "default_tier": self.default_tier.value,
            "upstream_project": self.upstream_project,
            "upstream_repo": self.upstream_repo,
            "model_identifier": self.model_identifier,
            "license_id": self.license_id,
            "license_url": self.license_url,
            "commercial_allowed": self.commercial_allowed,
            "recommended_dtype": self.recommended_dtype,
            "recommended_runtime": self.recommended_runtime,
            "vram_estimate_gb": self.vram_estimate_gb,
            "requires_remote_code": self.requires_remote_code,
            "requires_auth": self.requires_auth,
            "download_revision": self.download_revision,
            "expected_size_bytes": self.expected_size_bytes,
            "capabilities": self.capabilities.to_dict(),
            "disclosure_requirements": list(self.disclosure_requirements),
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class DeliveryPlan:
    """Structured delivery metadata for an utterance revision."""

    style: str = "neutral"
    pace: float = 1.0
    energy: float = 0.5
    instruction: str = ""
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for key in ("style", "instruction"):
            if not isinstance(getattr(self, key), str):
                raise ValueError(f"Delivery {key} must be text")
        for key in ("pace", "energy"):
            value = getattr(self, key)
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError as exc:
                raise ValueError(f"Delivery {key} must be a finite number") from exc
            if not finite:
                raise ValueError(f"Delivery {key} must be a finite number")
            object.__setattr__(self, key, float(value))
        if self.pace <= 0:
            raise ValueError("Delivery pace must be positive")
        if not 0 <= self.energy <= 1:
            raise ValueError("Delivery energy must be between 0 and 1")
        if not isinstance(self.tags, (list, tuple)) or not all(
            isinstance(tag, str) for tag in self.tags
        ):
            raise ValueError("Delivery tags must be a list of strings")
        object.__setattr__(self, "tags", tuple(self.tags))

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style,
            "pace": self.pace,
            "energy": self.energy,
            "instruction": self.instruction,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeliveryPlan:
        if not isinstance(data, Mapping):
            raise ValueError("Delivery plan must be a JSON object")
        return cls(
            style=data.get("style", "neutral"),
            pace=data.get("pace", 1.0),
            energy=data.get("energy", 0.5),
            instruction=data.get("instruction", ""),
            tags=data.get("tags", ()),
        )


@dataclass(frozen=True, slots=True)
class CastingBrief:
    """Constrained inferred character casting brief (strictly separate from factual lore)."""

    age_band: str
    pitch: str
    texture: str
    pace: str
    energy: str
    accent_family: str
    role: str
    confidence: float
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "age_band": self.age_band,
            "pitch": self.pitch,
            "texture": self.texture,
            "pace": self.pace,
            "energy": self.energy,
            "accent_family": self.accent_family,
            "role": self.role,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class VoiceArchetype:
    """Original fantasy voice archetype template from recipes/archetypes.json."""

    id: str
    display_name: str
    race: str
    sex: str
    age_band: str
    role: str
    pitch: str
    texture: str
    pace: str
    accent_family: str
    design_prompt: str
    priority: int = 100

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "race": self.race,
            "sex": self.sex,
            "age_band": self.age_band,
            "role": self.role,
            "pitch": self.pitch,
            "texture": self.texture,
            "pace": self.pace,
            "accent_family": self.accent_family,
            "design_prompt": self.design_prompt,
            "priority": self.priority,
        }


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Serializable project settings."""

    project_id: str
    name: str
    game_flavor: GameFlavor = GameFlavor.CLASSIC_ERA
    build_family: str = "classic"
    expansion: str = "vanilla"
    locale: str = "enUS"
    dynamic_var_policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL
    default_tts_provider: str = "synthetic-tts-local"
    default_mastering_preset: str = "classic_voiceover_mp3_64k"

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "name": self.name,
            "game_flavor": self.game_flavor.value,
            "build_family": self.build_family,
            "expansion": self.expansion,
            "locale": self.locale,
            "dynamic_var_policy": self.dynamic_var_policy.value,
            "default_tts_provider": self.default_tts_provider,
            "default_mastering_preset": self.default_mastering_preset,
        }


@dataclass(frozen=True, slots=True)
class DoctorReport:
    """System readiness diagnostics produced by `wow-voice-remaker doctor`."""

    platform_name: str
    python_version: str
    python_supported: bool
    sqlite_version: str
    ffmpeg_path: str | None
    ffprobe_path: str | None
    ffmpeg_encoders: tuple[str, ...]
    gpu_status: str
    gpu_name: str | None
    vram_total_mb: int | None
    vram_free_mb: int | None
    disk_free_gb: float
    pyside6_available: bool
    keyring_available: bool
    wow_install_candidates: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform_name": self.platform_name,
            "python_version": self.python_version,
            "python_supported": self.python_supported,
            "sqlite_version": self.sqlite_version,
            "ffmpeg_path": self.ffmpeg_path,
            "ffprobe_path": self.ffprobe_path,
            "ffmpeg_encoders": list(self.ffmpeg_encoders),
            "gpu_status": self.gpu_status,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "disk_free_gb": self.disk_free_gb,
            "pyside6_available": self.pyside6_available,
            "keyring_available": self.keyring_available,
            "wow_install_candidates": list(self.wow_install_candidates),
            "warnings": list(self.warnings),
        }
