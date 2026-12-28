"""OpenAI-compatible HTTP text LLM provider using stdlib urllib and strict schema validation."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.domain import (
    ApprovalStatus,
    CastingBrief,
    InsufficientVramError,
    ProviderError,
    SecurityError,
    TextSchemaValidationError,
)
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal
from wow_voice_remaker.security.secrets import LogRedactor, SecretStore
from wow_voice_remaker.workers.gpu_probe import GpuProbe

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.75
DEFAULT_PROJECT_ID: str = "wowvoice"
DEFAULT_MAX_TOKENS: int = 2048
DEFAULT_MAX_RESPONSE_BYTES: int = 2 * 1024 * 1024

DEFAULT_CONTEXT_TOKENS: int = 32768
MAX_OPT_IN_CONTEXT_TOKENS: int = 524288
DEFAULT_OUTPUT_RESERVE_TOKENS: int = 2048

DEFAULT_GLIMMER_BASE_MODEL_MB: int = 18_432
VISION_MODULE_VRAM_MB: int = 2_048
ASSISTANT_MODULE_VRAM_MB: int = 2_560
KV_CACHE_MB_PER_1K_TOKENS: int = 28
PREFILL_BASE_ACTIVATIONS_MB: int = 1_024
PREFILL_MB_PER_1K_TOKENS: int = 8
OUTPUT_RESERVE_BASE_MB: int = 256
OUTPUT_RESERVE_MB_PER_1K_TOKENS: int = 128
DEFAULT_LONG_CONTEXT_SAFETY_MARGIN_MB: int = 1_536

CASTING_BRIEF_KEYS: frozenset[str] = frozenset(
    {
        "age_band",
        "pitch",
        "texture",
        "pace",
        "energy",
        "accent_family",
        "role",
        "confidence",
        "evidence",
    }
)

SPEECH_REVISION_KEYS: frozenset[str] = frozenset(
    {
        "spoken_text",
        "delivery_labels",
        "changes",
        "confidence",
        "evidence",
    }
)

ALLOWED_NPC_FACT_KEYS: frozenset[str] = frozenset(
    {
        "entity_type",
        "entity_id",
        "game_flavor",
        "locale",
        "name",
        "subname",
        "race",
        "sex",
        "faction",
        "rank",
        "zones",
        "profession",
        "class",
        "role_hint",
        "quest_topics",
    }
)

ALLOWED_REVISION_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "game_flavor",
        "locale",
        "content_type",
        "npc_name",
        "subname",
        "race",
        "sex",
        "zone",
        "archetype_id",
        "pronunciation_hints",
        "delivery_hint",
    }
)

PROBE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {
        "ok": {"type": "boolean"},
    },
}

CASTING_BRIEF_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "age_band",
        "pitch",
        "texture",
        "pace",
        "energy",
        "accent_family",
        "role",
        "confidence",
        "evidence",
    ],
    "properties": {
        "age_band": {"type": "string", "minLength": 1},
        "pitch": {"type": "string", "minLength": 1},
        "texture": {"type": "string", "minLength": 1},
        "pace": {"type": "string", "minLength": 1},
        "energy": {"type": "string", "minLength": 1},
        "accent_family": {"type": "string", "minLength": 1},
        "role": {"type": "string", "minLength": 1},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
    },
}

SPEECH_REVISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "spoken_text",
        "delivery_labels",
        "changes",
        "confidence",
        "evidence",
    ],
    "properties": {
        "spoken_text": {"type": "string", "minLength": 1},
        "delivery_labels": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["before", "after", "reason"],
                "properties": {
                    "before": {"type": "string"},
                    "after": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string", "minLength": 1},
        },
    },
}

_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_ERROR_CODES: frozenset[str] = frozenset({"busy", "model_unavailable", "timeout"})
_HTTP_STATUS_DEFAULT_CODES: dict[int, str] = {
    413: "context_length_exceeded",
    422: "unsupported_schema",
    429: "busy",
    503: "model_unavailable",
    504: "timeout",
}
_TOKEN_UNIT_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

_MODULE_LOGGER = logging.getLogger(__name__)


class ContextBudgetExceededError(ProviderError):
    """Prompt + output reserve exceeded active context limit (never silently truncated)."""

    def __init__(
        self,
        message: str,
        *,
        estimated_tokens: int | None = None,
        max_context_tokens: int | None = None,
        output_reserve_tokens: int | None = None,
        error_code: str = "context_length_exceeded",
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.estimated_tokens = estimated_tokens
        self.max_context_tokens = max_context_tokens
        self.output_reserve_tokens = output_reserve_tokens
        self.error_code = error_code
        self.http_status = http_status
        self.retryable = False


@dataclass(frozen=True, slots=True)
class ContextBudgetConfig:
    """Context-window budget policy: 32K default, explicit opt-in up to 512K with VRAM gate."""

    target_context_tokens: int = DEFAULT_CONTEXT_TOKENS
    allow_long_context_512k: bool = False
    output_reserve_tokens: int = DEFAULT_OUTPUT_RESERVE_TOKENS
    base_model_mb: int = DEFAULT_GLIMMER_BASE_MODEL_MB
    vision_enabled: bool = False
    assistant_enabled: bool = False
    safety_margin_mb: int = DEFAULT_LONG_CONTEXT_SAFETY_MARGIN_MB

    def __post_init__(self) -> None:
        if isinstance(self.target_context_tokens, bool) or not isinstance(
            self.target_context_tokens, int
        ):
            raise ValueError("target_context_tokens must be a positive integer")
        if self.target_context_tokens <= 0:
            raise ValueError(
                f"target_context_tokens must be > 0, got {self.target_context_tokens}"
            )
        if self.target_context_tokens > MAX_OPT_IN_CONTEXT_TOKENS:
            raise ValueError(
                f"target_context_tokens ({self.target_context_tokens}) exceeds "
                f"MAX_OPT_IN_CONTEXT_TOKENS ({MAX_OPT_IN_CONTEXT_TOKENS})"
            )
        if isinstance(self.output_reserve_tokens, bool) or not isinstance(
            self.output_reserve_tokens, int
        ):
            raise ValueError("output_reserve_tokens must be a non-negative integer")
        if self.output_reserve_tokens < 0:
            raise ValueError(
                f"output_reserve_tokens must be >= 0, got {self.output_reserve_tokens}"
            )
        if self.output_reserve_tokens >= self.target_context_tokens:
            raise ValueError(
                f"output_reserve_tokens ({self.output_reserve_tokens}) must be smaller than "
                f"target_context_tokens ({self.target_context_tokens})"
            )
        if not isinstance(self.allow_long_context_512k, bool):
            raise ValueError("allow_long_context_512k must be a boolean")
        if not isinstance(self.vision_enabled, bool):
            raise ValueError("vision_enabled must be a boolean")
        if not isinstance(self.assistant_enabled, bool):
            raise ValueError("assistant_enabled must be a boolean")
        if isinstance(self.base_model_mb, bool) or not isinstance(self.base_model_mb, int):
            raise ValueError("base_model_mb must be an integer >= 0")
        if self.base_model_mb < 0:
            raise ValueError(f"base_model_mb must be >= 0, got {self.base_model_mb}")
        if isinstance(self.safety_margin_mb, bool) or not isinstance(
            self.safety_margin_mb, int
        ):
            raise ValueError("safety_margin_mb must be an integer >= 0")
        if self.safety_margin_mb < 0:
            raise ValueError(f"safety_margin_mb must be >= 0, got {self.safety_margin_mb}")

    @property
    def requires_long_context_opt_in(self) -> bool:
        return self.target_context_tokens > DEFAULT_CONTEXT_TOKENS

    @property
    def active_limit_tokens(self) -> int:
        if self.requires_long_context_opt_in and not self.allow_long_context_512k:
            return DEFAULT_CONTEXT_TOKENS
        return self.target_context_tokens


@dataclass(frozen=True, slots=True)
class LongContextVramEstimate:
    """Itemized VRAM budget breakdown (in MiB) for long-context local LLM execution."""

    target_context_tokens: int
    base_model_mb: int
    vision_module_mb: int
    assistant_module_mb: int
    kv_cache_mb: int
    prefill_activations_mb: int
    output_reserve_mb: int
    safety_margin_mb: int

    @property
    def required_vram_mb(self) -> int:
        return (
            self.base_model_mb
            + self.vision_module_mb
            + self.assistant_module_mb
            + self.kv_cache_mb
            + self.prefill_activations_mb
            + self.output_reserve_mb
        )

    @property
    def total_required_with_margin_mb(self) -> int:
        return self.required_vram_mb + self.safety_margin_mb

    def to_dict(self) -> dict[str, int]:
        return {
            "target_context_tokens": self.target_context_tokens,
            "base_model_mb": self.base_model_mb,
            "vision_module_mb": self.vision_module_mb,
            "assistant_module_mb": self.assistant_module_mb,
            "kv_cache_mb": self.kv_cache_mb,
            "prefill_activations_mb": self.prefill_activations_mb,
            "output_reserve_mb": self.output_reserve_mb,
            "required_vram_mb": self.required_vram_mb,
            "safety_margin_mb": self.safety_margin_mb,
            "total_required_with_margin_mb": self.total_required_with_margin_mb,
        }


def estimate_long_context_vram_mb(
    target_context_tokens: int,
    *,
    base_model_mb: int = DEFAULT_GLIMMER_BASE_MODEL_MB,
    vision_enabled: bool = False,
    assistant_enabled: bool = False,
    safety_margin_mb: int = DEFAULT_LONG_CONTEXT_SAFETY_MARGIN_MB,
    output_reserve_tokens: int = DEFAULT_OUTPUT_RESERVE_TOKENS,
) -> LongContextVramEstimate:
    """Calculate itemized VRAM requirements (MiB) for long-context local LLM inference."""
    if isinstance(target_context_tokens, bool) or not isinstance(target_context_tokens, int):
        raise ValueError("target_context_tokens must be a positive integer")
    if target_context_tokens <= 0 or target_context_tokens > MAX_OPT_IN_CONTEXT_TOKENS:
        raise ValueError(
            f"target_context_tokens must be in [1, {MAX_OPT_IN_CONTEXT_TOKENS}], "
            f"got {target_context_tokens}"
        )
    if isinstance(base_model_mb, bool) or not isinstance(base_model_mb, int) or base_model_mb < 0:
        raise ValueError("base_model_mb must be an integer >= 0")
    if (
        isinstance(safety_margin_mb, bool)
        or not isinstance(safety_margin_mb, int)
        or safety_margin_mb < 0
    ):
        raise ValueError("safety_margin_mb must be an integer >= 0")
    if (
        isinstance(output_reserve_tokens, bool)
        or not isinstance(output_reserve_tokens, int)
        or output_reserve_tokens < 0
    ):
        raise ValueError("output_reserve_tokens must be an integer >= 0")

    context_k = math.ceil(target_context_tokens / 1024)
    output_k = math.ceil(output_reserve_tokens / 1024) if output_reserve_tokens > 0 else 0

    vision_mb = VISION_MODULE_VRAM_MB if vision_enabled else 0
    assistant_mb = ASSISTANT_MODULE_VRAM_MB if assistant_enabled else 0
    kv_cache_mb = context_k * KV_CACHE_MB_PER_1K_TOKENS
    prefill_activations_mb = PREFILL_BASE_ACTIVATIONS_MB + (context_k * PREFILL_MB_PER_1K_TOKENS)
    output_reserve_mb = OUTPUT_RESERVE_BASE_MB + (output_k * OUTPUT_RESERVE_MB_PER_1K_TOKENS)

    return LongContextVramEstimate(
        target_context_tokens=target_context_tokens,
        base_model_mb=base_model_mb,
        vision_module_mb=vision_mb,
        assistant_module_mb=assistant_mb,
        kv_cache_mb=kv_cache_mb,
        prefill_activations_mb=prefill_activations_mb,
        output_reserve_mb=output_reserve_mb,
        safety_margin_mb=safety_margin_mb,
    )


def check_long_context_vram_budget(
    gpu_probe: GpuProbe | None,
    target_context_tokens: int,
    base_model_mb: int = DEFAULT_GLIMMER_BASE_MODEL_MB,
    vision_enabled: bool = False,
    assistant_enabled: bool = False,
    safety_margin_mb: int = DEFAULT_LONG_CONTEXT_SAFETY_MARGIN_MB,
    *,
    output_reserve_tokens: int = DEFAULT_OUTPUT_RESERVE_TOKENS,
) -> LongContextVramEstimate:
    """Verify via live GpuProbe that free VRAM covers long-context (>32K) requirements.

    Accounts for base model weights, optional vision module, speculative assistant
    (DFlash-2), hybrid KV-cache growth, prefill activations, output reserve, and safety
    margin. Never assumes 24 GB or 32 GB VRAM is sufficient; raises InsufficientVramError
    whenever GPU telemetry is missing or measured free VRAM is below the calculated budget.
    """
    estimate = estimate_long_context_vram_mb(
        target_context_tokens,
        base_model_mb=base_model_mb,
        vision_enabled=vision_enabled,
        assistant_enabled=assistant_enabled,
        safety_margin_mb=safety_margin_mb,
        output_reserve_tokens=output_reserve_tokens,
    )

    if gpu_probe is None:
        raise InsufficientVramError(
            f"Long-context window ({target_context_tokens} tokens) requires live GpuProbe "
            f"VRAM verification (need {estimate.total_required_with_margin_mb} MiB including "
            f"{estimate.safety_margin_mb} MiB safety margin), but no GpuProbe was provided.",
            measured_free_mb=0,
            required_mb=estimate.required_vram_mb,
            safety_margin_mb=estimate.safety_margin_mb,
        )

    telemetry = gpu_probe.sample()
    if not telemetry.available:
        raise InsufficientVramError(
            f"Long-context window ({target_context_tokens} tokens) rejected: no GPU detected "
            f"(need {estimate.total_required_with_margin_mb} MiB total VRAM).",
            measured_free_mb=0,
            required_mb=estimate.required_vram_mb,
            safety_margin_mb=estimate.safety_margin_mb,
        )

    if telemetry.vram_free_mb < estimate.total_required_with_margin_mb:
        raise InsufficientVramError(
            f"Insufficient free GPU VRAM for {target_context_tokens}-token long context on "
            f"{telemetry.gpu_name or 'GPU'}: measured {telemetry.vram_free_mb} MiB free, "
            f"need {estimate.required_vram_mb} MiB (base={estimate.base_model_mb}, "
            f"vision={estimate.vision_module_mb}, assistant={estimate.assistant_module_mb}, "
            f"kv_cache={estimate.kv_cache_mb}, prefill={estimate.prefill_activations_mb}, "
            f"output_reserve={estimate.output_reserve_mb}) + "
            f"{estimate.safety_margin_mb} MiB safety margin "
            f"({estimate.total_required_with_margin_mb} MiB total).",
            measured_free_mb=telemetry.vram_free_mb,
            required_mb=estimate.required_vram_mb,
            safety_margin_mb=estimate.safety_margin_mb,
        )

    return estimate


def estimate_text_tokens(text: str) -> int:
    """Conservatively estimate token count without third-party tokenizer dependencies."""
    if not text:
        return 0
    utf8_bytes = len(text.encode("utf-8"))
    by_bytes = (utf8_bytes + 2) // 3
    by_units = len(_TOKEN_UNIT_RE.findall(text))
    return max(by_bytes, by_units)


def estimate_prompt_tokens(
    messages: list[dict[str, Any]],
    *,
    response_format: dict[str, Any] | None = None,
) -> int:
    """Conservatively estimate total prompt tokens including chat framing and JSON schema."""
    total = 16
    for msg in messages:
        total += 12
        role = msg.get("role")
        if isinstance(role, str):
            total += estimate_text_tokens(role)
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
    if response_format is not None and response_format.get("type") == "json_schema":
        schema_str = json.dumps(response_format, ensure_ascii=False, sort_keys=True)
        total += (len(schema_str.encode("utf-8")) + 3) // 4
    return total


def is_loopback_host(host: str | None) -> bool:
    """Return True strictly for loopback hosts (`127.0.0.1`, `localhost`, `::1`)."""
    if not host:
        return False
    normalized = host.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return addr in (ipaddress.IPv4Address("127.0.0.1"), ipaddress.IPv6Address("::1"))


def requires_human_review(
    confidence: float,
    *,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> bool:
    """Return True when confidence is below the review-gating threshold."""
    return float(confidence) < threshold


def revision_status_for_confidence(
    confidence: float,
    *,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> ApprovalStatus:
    """Low-confidence proposals are forced to `needs_review`; never auto-approved."""
    if requires_human_review(confidence, threshold=threshold):
        return ApprovalStatus.NEEDS_REVIEW
    return ApprovalStatus.DRAFT


def scope_npc_facts(npc_facts: dict[str, Any]) -> dict[str, Any]:
    """Filter NPC metadata to strictly scoped factual fields for a single NPC."""
    return {k: v for k, v in npc_facts.items() if k in ALLOWED_NPC_FACT_KEYS and v is not None}


def scope_revision_context(context_facts: dict[str, Any]) -> dict[str, Any]:
    """Filter utterance revision context to strictly scoped factual fields."""
    return {
        k: v
        for k, v in context_facts.items()
        if k in ALLOWED_REVISION_CONTEXT_KEYS and v is not None
    }


def _parse_json_object(raw_content: str, *, context: str) -> dict[str, Any]:
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise TextSchemaValidationError(f"{context}: response content is empty or non-string")
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise TextSchemaValidationError(
            f"{context}: response is not valid JSON ({exc.msg})"
        ) from exc
    if not isinstance(parsed, dict):
        raise TextSchemaValidationError(
            f"{context}: expected JSON object, got {type(parsed).__name__}"
        )
    return parsed


def _validate_non_empty_str(data: dict[str, Any], key: str, *, context: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise TextSchemaValidationError(f"{context}: field {key!r} must be a non-empty string")
    return val.strip()


def _validate_confidence(data: dict[str, Any], *, context: str) -> float:
    val = data.get("confidence")
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise TextSchemaValidationError(
            f"{context}: field 'confidence' must be a number in [0.0, 1.0]"
        )
    fval = float(val)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise TextSchemaValidationError(
            f"{context}: field 'confidence' out of range [0.0, 1.0]: {fval}"
        )
    return fval


def _validate_evidence(data: dict[str, Any], *, context: str) -> tuple[str, ...]:
    val = data.get("evidence")
    if not isinstance(val, list) or not val:
        raise TextSchemaValidationError(
            f"{context}: field 'evidence' must be a non-empty list of strings"
        )
    out: list[str] = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise TextSchemaValidationError(
                f"{context}: every 'evidence' entry must be a non-empty string"
            )
        out.append(item.strip())
    return tuple(out)


def validate_probe_payload(data: dict[str, Any]) -> bool:
    """Strictly validate JSON object against the tiny readiness probe schema."""
    ctx = "Probe"
    keys = set(data.keys())
    if keys != {"ok"}:
        raise TextSchemaValidationError(f"{ctx}: expected exact keys ['ok'], got {sorted(keys)}")
    val = data.get("ok")
    if not isinstance(val, bool):
        raise TextSchemaValidationError(f"{ctx}: field 'ok' must be a boolean")
    return val


def validate_casting_brief_payload(data: dict[str, Any]) -> CastingBrief:
    """Strictly validate JSON object against the CastingBrief schema."""
    ctx = "CastingBrief"
    keys = set(data.keys())
    missing = CASTING_BRIEF_KEYS - keys
    if missing:
        raise TextSchemaValidationError(f"{ctx}: missing required fields: {sorted(missing)}")
    extra = keys - CASTING_BRIEF_KEYS
    if extra:
        raise TextSchemaValidationError(f"{ctx}: unexpected/forbidden fields: {sorted(extra)}")

    return CastingBrief(
        age_band=_validate_non_empty_str(data, "age_band", context=ctx),
        pitch=_validate_non_empty_str(data, "pitch", context=ctx),
        texture=_validate_non_empty_str(data, "texture", context=ctx),
        pace=_validate_non_empty_str(data, "pace", context=ctx),
        energy=_validate_non_empty_str(data, "energy", context=ctx),
        accent_family=_validate_non_empty_str(data, "accent_family", context=ctx),
        role=_validate_non_empty_str(data, "role", context=ctx),
        confidence=_validate_confidence(data, context=ctx),
        evidence=_validate_evidence(data, context=ctx),
    )


def validate_speech_revision_payload(
    data: dict[str, Any],
    *,
    model_id: str,
) -> SpeechRevisionProposal:
    """Strictly validate JSON object against the SpeechRevisionProposal schema."""
    ctx = "SpeechRevisionProposal"
    keys = set(data.keys())
    missing = SPEECH_REVISION_KEYS - keys
    if missing:
        raise TextSchemaValidationError(f"{ctx}: missing required fields: {sorted(missing)}")
    extra = keys - SPEECH_REVISION_KEYS
    if extra:
        raise TextSchemaValidationError(f"{ctx}: unexpected/forbidden fields: {sorted(extra)}")

    spoken_text = _validate_non_empty_str(data, "spoken_text", context=ctx)

    raw_labels = data.get("delivery_labels")
    if not isinstance(raw_labels, list):
        raise TextSchemaValidationError(f"{ctx}: 'delivery_labels' must be a list of strings")
    labels: list[str] = []
    for item in raw_labels:
        if not isinstance(item, str) or not item.strip():
            raise TextSchemaValidationError(
                f"{ctx}: every 'delivery_labels' entry must be a non-empty string"
            )
        labels.append(item.strip())

    raw_changes = data.get("changes")
    if not isinstance(raw_changes, list):
        raise TextSchemaValidationError(f"{ctx}: 'changes' must be a list of objects")
    changes: list[dict[str, str]] = []
    for item in raw_changes:
        if not isinstance(item, dict):
            raise TextSchemaValidationError(f"{ctx}: every entry in 'changes' must be a dict")
        normalized_change: dict[str, str] = {}
        for k, v in item.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise TextSchemaValidationError(
                    f"{ctx}: entries in 'changes' must have string keys and string values"
                )
            normalized_change[k] = v
        changes.append(normalized_change)

    return SpeechRevisionProposal(
        spoken_text=spoken_text,
        delivery_labels=tuple(labels),
        changes=tuple(changes),
        confidence=_validate_confidence(data, context=ctx),
        evidence=_validate_evidence(data, context=ctx),
        model_id=model_id,
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disables HTTP 3xx redirects so requests cannot bounce off-host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise SecurityError(
            f"HTTP redirect ({code}) rejected by text provider (redirects disabled)"
        )


def _attach_error_meta(
    err: ProviderError,
    *,
    error_code: str,
    http_status: int | None = None,
    retryable: bool = False,
) -> ProviderError:
    err.error_code = error_code  # type: ignore[attr-defined]
    err.http_status = http_status  # type: ignore[attr-defined]
    err.retryable = retryable  # type: ignore[attr-defined]
    return err


def _parse_server_error_payload(raw_detail: str) -> tuple[str | None, str | None]:
    if not raw_detail.strip():
        return None, None
    try:
        parsed = json.loads(raw_detail)
    except json.JSONDecodeError:
        return None, None
    if not isinstance(parsed, dict):
        return None, None
    err_obj = parsed.get("error")
    if not isinstance(err_obj, dict):
        return None, None
    raw_code = err_obj.get("code")
    raw_msg = err_obj.get("message")
    code = raw_code.strip() if isinstance(raw_code, str) and raw_code.strip() else None
    msg = raw_msg.strip() if isinstance(raw_msg, str) and raw_msg.strip() else None
    return code, msg


class OpenAICompatibleTextProvider:
    """HTTP OpenAI-compatible TextProvider (local Glimmer, llama-server, Ollama, or API)."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        provider_id: str = "openai-compatible-text",
        project_id: str = DEFAULT_PROJECT_ID,
        use_strict_json_schema: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        local_only: bool = True,
        allow_local_auth: bool = False,
        context_budget: ContextBudgetConfig | None = None,
        gpu_probe: GpuProbe | None = None,
        secret_store: SecretStore | None = None,
        secret_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.05,
        redactor: LogRedactor | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid base_url (expected http:// or https://): {base_url!r}")
        is_loopback = is_loopback_host(parsed.hostname)
        if local_only and not is_loopback:
            raise SecurityError(
                f"Non-loopback host {parsed.hostname!r} rejected when local_only=True "
                "(allowed: 127.0.0.1, localhost, ::1)"
            )

        clean_project = project_id.strip() if isinstance(project_id, str) else ""
        if not clean_project or any(ch in clean_project for ch in ("\r", "\n", "\x00")):
            raise ValueError(f"Invalid project_id: {project_id!r}")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ValueError(
                f"max_response_bytes must be a positive integer, got {max_response_bytes!r}"
            )

        self._base_url = cleaned
        self._is_loopback = is_loopback
        self._local_only = bool(local_only)
        self._allow_local_auth = bool(allow_local_auth)
        self._model_id = model_id
        self._provider_id = provider_id
        self._project_id = clean_project
        self._use_strict_json_schema = bool(use_strict_json_schema)
        self._max_tokens = max_tokens
        self._max_response_bytes = max_response_bytes
        self._context_budget = context_budget or ContextBudgetConfig()
        self._gpu_probe = gpu_probe
        self._secret_store = secret_store
        self._secret_key = secret_key
        self._timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._redactor = redactor or LogRedactor()
        self._logger = logger or _MODULE_LOGGER

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def project_id(self) -> str:
        return self._project_id

    @property
    def local_only(self) -> bool:
        return self._local_only

    @property
    def use_strict_json_schema(self) -> bool:
        return self._use_strict_json_schema

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def max_response_bytes(self) -> int:
        return self._max_response_bytes

    @property
    def context_budget(self) -> ContextBudgetConfig:
        return self._context_budget

    @property
    def redactor(self) -> LogRedactor:
        return self._redactor

    def _endpoint_url(self) -> str:
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/chat/completions"
        return f"{self._base_url}/v1/chat/completions"

    def _resolve_api_key(self) -> str | None:
        if self._secret_store is None or not self._secret_key:
            return None
        secret = self._secret_store.get_secret(self._secret_key)
        if secret:
            self._redactor.register_secret(secret)
        if self._is_loopback and not self._allow_local_auth:
            if secret:
                self._safe_log(
                    logging.WARNING,
                    "Suppressed API key header on local loopback endpoint "
                    "(set allow_local_auth=True only if local endpoint explicitly requires auth)",
                )
            return None
        return secret

    def _safe_log(self, level: int, message: str) -> None:
        self._logger.log(level, self._redactor.redact_text(message))

    def _build_response_format(
        self,
        *,
        schema_name: str,
        json_schema: dict[str, Any],
    ) -> dict[str, Any]:
        if self._use_strict_json_schema:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
        return {"type": "json_object"}

    def _open_request(self, req: urllib.request.Request) -> Any:
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if self._local_only or self._is_loopback:
            handlers.insert(0, urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        return opener.open(req, timeout=self._timeout_s)

    def _enforce_context_budget(
        self,
        *,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any],
        effective_max_tokens: int,
    ) -> int:
        cfg = self._context_budget
        output_reserve = max(cfg.output_reserve_tokens, effective_max_tokens)

        if cfg.requires_long_context_opt_in:
            if not cfg.allow_long_context_512k:
                raise ContextBudgetExceededError(
                    f"Target context window ({cfg.target_context_tokens} tokens) exceeds "
                    f"standard 32K ({DEFAULT_CONTEXT_TOKENS}) budget; explicit opt-in "
                    "(allow_long_context_512k=True) and live GpuProbe VRAM verification "
                    "are required.",
                    max_context_tokens=DEFAULT_CONTEXT_TOKENS,
                    output_reserve_tokens=output_reserve,
                    error_code="long_context_opt_in_required",
                )
            check_long_context_vram_budget(
                self._gpu_probe,
                cfg.target_context_tokens,
                cfg.base_model_mb,
                cfg.vision_enabled,
                cfg.assistant_enabled,
                cfg.safety_margin_mb,
                output_reserve_tokens=output_reserve,
            )

        active_limit = cfg.active_limit_tokens
        estimated_prompt = estimate_prompt_tokens(messages, response_format=response_format)
        total_needed = estimated_prompt + output_reserve
        if total_needed > active_limit:
            raise ContextBudgetExceededError(
                f"[context_length_exceeded] Estimated prompt ({estimated_prompt} tokens) + "
                f"output reserve ({output_reserve} tokens) = {total_needed} exceeds active "
                f"context limit ({active_limit} tokens); refusing silent truncation.",
                estimated_tokens=estimated_prompt,
                max_context_tokens=active_limit,
                output_reserve_tokens=output_reserve,
            )
        return output_reserve

    def _post_chat_completion(
        self,
        *,
        system_prompt: str,
        user_payload: dict[str, Any],
        schema_name: str,
        json_schema: dict[str, Any],
        max_tokens: int | None = None,
    ) -> str:
        url = self._endpoint_url()
        api_key = self._resolve_api_key()
        effective_max_tokens = self._max_tokens if max_tokens is None else max_tokens
        response_format = self._build_response_format(
            schema_name=schema_name,
            json_schema=json_schema,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True),
            },
        ]

        output_reserve = self._enforce_context_budget(
            messages=messages,
            response_format=response_format,
            effective_max_tokens=effective_max_tokens,
        )

        body = {
            "model": self._model_id,
            "temperature": 0.0,
            "stream": False,
            "n": 1,
            "max_tokens": effective_max_tokens,
            "response_format": response_format,
            "messages": messages,
        }
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")

        request_id = str(uuid.uuid4())
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Project": self._project_id,
            "X-Request-ID": request_id,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._safe_log(
            logging.DEBUG,
            f"POST {url} model={self._model_id} project={self._project_id} "
            f"request_id={request_id} task={user_payload.get('task')} "
            f"auth={'Bearer ' + api_key if api_key else 'none'}",
        )

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
            try:
                with self._open_request(req) as resp:
                    echoed_id = resp.headers.get("X-Request-ID")
                    if echoed_id is not None and echoed_id.strip() != request_id:
                        raise _attach_error_meta(
                            ProviderError(
                                f"[request_id_mismatch] Echoed X-Request-ID "
                                f"{echoed_id.strip()!r} does not match sent "
                                f"X-Request-ID {request_id!r}"
                            ),
                            error_code="request_id_mismatch",
                            retryable=False,
                        )

                    content_len_hdr = resp.headers.get("Content-Length")
                    if content_len_hdr is not None:
                        try:
                            declared_len = int(content_len_hdr.strip())
                        except ValueError:
                            declared_len = -1
                        if declared_len > self._max_response_bytes:
                            raise _attach_error_meta(
                                ProviderError(
                                    f"[response_too_large] Response Content-Length "
                                    f"({declared_len} bytes) exceeds max_response_bytes "
                                    f"({self._max_response_bytes})"
                                ),
                                error_code="response_too_large",
                                retryable=False,
                            )

                    raw_bytes = resp.read(self._max_response_bytes + 1)
                    if len(raw_bytes) > self._max_response_bytes:
                        raise _attach_error_meta(
                            ProviderError(
                                f"[response_too_large] Text LLM response exceeded "
                                f"max_response_bytes ({self._max_response_bytes})"
                            ),
                            error_code="response_too_large",
                            retryable=False,
                        )
                    raw_resp = raw_bytes.decode("utf-8", errors="replace")
                return self._extract_completion_content(raw_resp)
            except urllib.error.HTTPError as exc:
                status = exc.code
                raw_detail = ""
                try:
                    cap = min(self._max_response_bytes, 65536)
                    raw_detail = exc.read(cap).decode("utf-8", errors="replace")
                except Exception:
                    pass
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass

                parsed_code, parsed_msg = _parse_server_error_payload(raw_detail)
                resolved_code = parsed_code or _HTTP_STATUS_DEFAULT_CODES.get(
                    status, f"http_{status}"
                )
                safe_detail = self._redactor.redact_text(parsed_msg or raw_detail[:300])
                self._safe_log(
                    logging.WARNING,
                    f"Text LLM HTTP {status} [{resolved_code}] on attempt "
                    f"{attempt + 1}/{self._max_retries + 1}: {safe_detail}",
                )

                if resolved_code == "unsupported_schema" or status == 422:
                    raise _attach_error_meta(
                        TextSchemaValidationError(
                            self._redactor.redact_text(
                                f"[{resolved_code}] Text LLM rejected JSON schema "
                                f"(HTTP {status}): {safe_detail}"
                            )
                        ),
                        error_code=resolved_code,
                        http_status=status,
                        retryable=False,
                    ) from exc

                if resolved_code == "context_length_exceeded" or status == 413:
                    raise ContextBudgetExceededError(
                        self._redactor.redact_text(
                            f"[{resolved_code}] Text LLM context length exceeded "
                            f"(HTTP {status}): {safe_detail}"
                        ),
                        max_context_tokens=self._context_budget.active_limit_tokens,
                        output_reserve_tokens=output_reserve,
                        error_code=resolved_code,
                        http_status=status,
                    ) from exc

                is_retryable = (
                    resolved_code in _RETRYABLE_ERROR_CODES or status in _RETRYABLE_HTTP_CODES
                )
                last_exc = exc
                if is_retryable and attempt < self._max_retries:
                    time.sleep(self._retry_backoff_s * (2**attempt))
                    continue

                raise _attach_error_meta(
                    ProviderError(
                        self._redactor.redact_text(
                            f"[{resolved_code}] Text LLM request failed with HTTP {status}: "
                            f"{safe_detail}"
                        )
                    ),
                    error_code=resolved_code,
                    http_status=status,
                    retryable=is_retryable,
                ) from exc
            except OSError as exc:
                safe_err = self._redactor.redact_text(str(exc))
                self._safe_log(
                    logging.WARNING,
                    f"Text LLM transport error on attempt {attempt + 1}/{self._max_retries + 1}: "
                    f"{safe_err}",
                )
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(self._retry_backoff_s * (2**attempt))
                    continue
                err_code = "timeout" if isinstance(exc, TimeoutError) else "transport_error"
                raise _attach_error_meta(
                    ProviderError(
                        self._redactor.redact_text(
                            f"[{err_code}] Text LLM transport failed: {safe_err}"
                        )
                    ),
                    error_code=err_code,
                    retryable=True,
                ) from exc

        raise _attach_error_meta(
            ProviderError(
                self._redactor.redact_text(f"Text LLM request exhausted retries: {last_exc}")
            ),
            error_code="retries_exhausted",
            retryable=True,
        )

    @staticmethod
    def _extract_completion_content(raw_resp: str) -> str:
        try:
            payload = json.loads(raw_resp)
        except json.JSONDecodeError as exc:
            raise TextSchemaValidationError(
                f"Text LLM HTTP body is not valid JSON: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise TextSchemaValidationError("Text LLM HTTP body must be a JSON object")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise TextSchemaValidationError("Text LLM response missing non-empty 'choices' array")
        first = choices[0]
        if not isinstance(first, dict):
            raise TextSchemaValidationError("Text LLM response 'choices[0]' must be an object")

        finish_reason = first.get("finish_reason")
        if finish_reason != "stop":
            raise TextSchemaValidationError(
                f"Text LLM response rejected: finish_reason={finish_reason!r} "
                "(only finish_reason='stop' is accepted; partial outputs are never adopted)"
            )

        message = first.get("message")
        if not isinstance(message, dict):
            raise TextSchemaValidationError("Text LLM response missing 'choices[0].message'")

        refusal = message.get("refusal")
        if refusal is not None and (not isinstance(refusal, str) or refusal.strip()):
            raise TextSchemaValidationError(
                f"Text LLM response rejected due to model refusal: {refusal!r}"
            )

        if message.get("tool_calls"):
            raise TextSchemaValidationError(
                "Text LLM response rejected: unexpected tool_calls in structured text response"
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise TextSchemaValidationError(
                "Text LLM response missing non-empty string 'message.content'"
            )
        return content

    def probe(self, *, raise_on_error: bool = False) -> bool:
        """Send a tiny fictional boolean-schema probe to verify readiness and schema compliance."""
        try:
            content = self._post_chat_completion(
                system_prompt=(
                    'You are a readiness probe. Respond strictly with {"ok": true} '
                    "and no extra fields or prose."
                ),
                user_payload={"task": "probe", "ping": "ready_check"},
                schema_name="probe",
                json_schema=PROBE_JSON_SCHEMA,
                max_tokens=min(self._max_tokens, 64),
            )
            parsed = _parse_json_object(content, context="Probe")
            return validate_probe_payload(parsed)
        except (ProviderError, SecurityError) as exc:
            self._safe_log(logging.WARNING, f"Text LLM readiness probe failed: {exc}")
            if raise_on_error:
                raise
            return False

    def infer_casting_brief(self, npc_facts: dict[str, Any]) -> CastingBrief:
        scoped = scope_npc_facts(npc_facts)
        system_prompt = (
            "You are a constrained voice-casting analyst. Infer ONLY casting attributes "
            "from the provided factual NPC fields. Respond strictly with a single JSON object "
            "containing exact keys: age_band, pitch, texture, pace, energy, accent_family, "
            "role, confidence (0.0..1.0), evidence (non-empty list of factual field citations). "
            "Do not include prose or extra fields."
        )
        content = self._post_chat_completion(
            system_prompt=system_prompt,
            user_payload={"task": "casting_brief", "npc_facts": scoped},
            schema_name="casting_brief",
            json_schema=CASTING_BRIEF_JSON_SCHEMA,
        )
        parsed = _parse_json_object(content, context="CastingBrief")
        return validate_casting_brief_payload(parsed)

    def propose_speech_revision(
        self,
        *,
        source_text: str,
        deterministic_text: str,
        context_facts: dict[str, Any],
    ) -> SpeechRevisionProposal:
        scoped = scope_revision_context(context_facts)
        system_prompt = (
            "You are a speech-preparation editor. Propose minimal speech-safe revisions "
            "without altering lore facts or mutating source_text. Respond strictly with a "
            "single JSON object containing exact keys: spoken_text, delivery_labels, changes, "
            "confidence (0.0..1.0), evidence (non-empty list of strings). No prose or extra keys."
        )
        content = self._post_chat_completion(
            system_prompt=system_prompt,
            user_payload={
                "task": "speech_revision",
                "source_text": source_text,
                "deterministic_text": deterministic_text,
                "context_facts": scoped,
            },
            schema_name="speech_revision_proposal",
            json_schema=SPEECH_REVISION_JSON_SCHEMA,
        )
        parsed = _parse_json_object(content, context="SpeechRevisionProposal")
        return validate_speech_revision_payload(parsed, model_id=self._model_id)


__all__ = [
    "ALLOWED_NPC_FACT_KEYS",
    "ALLOWED_REVISION_CONTEXT_KEYS",
    "ASSISTANT_MODULE_VRAM_MB",
    "CASTING_BRIEF_JSON_SCHEMA",
    "CASTING_BRIEF_KEYS",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_CONTEXT_TOKENS",
    "DEFAULT_GLIMMER_BASE_MODEL_MB",
    "DEFAULT_LONG_CONTEXT_SAFETY_MARGIN_MB",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_OUTPUT_RESERVE_TOKENS",
    "DEFAULT_PROJECT_ID",
    "KV_CACHE_MB_PER_1K_TOKENS",
    "MAX_OPT_IN_CONTEXT_TOKENS",
    "OUTPUT_RESERVE_BASE_MB",
    "OUTPUT_RESERVE_MB_PER_1K_TOKENS",
    "PREFILL_BASE_ACTIVATIONS_MB",
    "PREFILL_MB_PER_1K_TOKENS",
    "PROBE_JSON_SCHEMA",
    "SPEECH_REVISION_JSON_SCHEMA",
    "SPEECH_REVISION_KEYS",
    "VISION_MODULE_VRAM_MB",
    "ContextBudgetConfig",
    "ContextBudgetExceededError",
    "LongContextVramEstimate",
    "OpenAICompatibleTextProvider",
    "check_long_context_vram_budget",
    "estimate_long_context_vram_mb",
    "estimate_prompt_tokens",
    "estimate_text_tokens",
    "is_loopback_host",
    "requires_human_review",
    "revision_status_for_confidence",
    "scope_npc_facts",
    "scope_revision_context",
    "validate_casting_brief_payload",
    "validate_probe_payload",
    "validate_speech_revision_payload",
]
