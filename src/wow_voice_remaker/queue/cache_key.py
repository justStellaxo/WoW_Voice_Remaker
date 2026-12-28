"""Canonical SHA-256 render cache key builder."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.domain import (
    DeliveryPlan,
    GameFlavor,
    canonical_json,
    sha256_text,
    validate_seed,
)


def _require_non_empty_str(field_name: str, value: Any) -> str:
    if isinstance(value, GameFlavor):
        cleaned = value.value
    elif isinstance(value, str):
        cleaned = value.strip()
    else:
        raise TypeError(f"{field_name} must be a string, got {type(value).__name__}")
    if not cleaned:
        raise ValueError(f"{field_name} must be non-empty")
    return cleaned


def _normalize_json_value(value: Any, *, path: str) -> Any:
    """Recursively copy and validate JSON-serializable values for canonical hashing."""
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains non-finite float: {value!r}")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"{path} mapping keys must be strings, got {type(k).__name__}"
                )
            normalized[k] = _normalize_json_value(v, path=f"{path}.{k}")
        return normalized
    if isinstance(value, list | tuple):
        return [
            _normalize_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray | memoryview):
        return [
            _normalize_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(value)
        ]
    raise TypeError(
        f"{path} contains non-JSON-serializable value of type {type(value).__name__}"
    )


def normalize_generation_params(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Use the same settings for the cache key, local synthesis and batch export."""
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise TypeError(f"generation_params must be a mapping or None, got {type(params).__name__}")
    normalized = _normalize_json_value(params, path="generation_params")
    if "seed" in normalized:
        validate_seed(normalized["seed"])
    return normalized


@dataclass(frozen=True, slots=True)
class RenderCacheKeyInput:
    """Exact acoustic and rendering inputs hashed into a render job cache key.

    Non-acoustic metadata (voice notes, display names, timestamps, UI flags) is
    intentionally excluded so cosmetic edits never invalidate rendered audio.
    """

    game_flavor: GameFlavor | str
    locale: str
    utterance_revision_hash: str
    voice_profile_revision_hash: str
    tts_provider_id: str
    tts_model_revision: str
    generation_params: Mapping[str, Any] | None
    mastering_preset_hash: str

    def __post_init__(self) -> None:
        flavor = _require_non_empty_str("game_flavor", self.game_flavor)
        locale = _require_non_empty_str("locale", self.locale)
        utt_hash = _require_non_empty_str(
            "utterance_revision_hash", self.utterance_revision_hash
        )
        vp_hash = _require_non_empty_str(
            "voice_profile_revision_hash", self.voice_profile_revision_hash
        )
        provider_id = _require_non_empty_str("tts_provider_id", self.tts_provider_id)
        model_rev = _require_non_empty_str("tts_model_revision", self.tts_model_revision)
        preset_hash = _require_non_empty_str(
            "mastering_preset_hash", self.mastering_preset_hash
        )

        norm_params = normalize_generation_params(self.generation_params)

        object.__setattr__(self, "game_flavor", flavor)
        object.__setattr__(self, "locale", locale)
        object.__setattr__(self, "utterance_revision_hash", utt_hash)
        object.__setattr__(self, "voice_profile_revision_hash", vp_hash)
        object.__setattr__(self, "tts_provider_id", provider_id)
        object.__setattr__(self, "tts_model_revision", model_rev)
        object.__setattr__(self, "generation_params", norm_params)
        object.__setattr__(self, "mastering_preset_hash", preset_hash)

    def to_dict(self) -> dict[str, Any]:
        """Return the exact 8-field canonical dictionary hashed for this render input."""
        return {
            "game_flavor": self.game_flavor,
            "locale": self.locale,
            "utterance_revision_hash": self.utterance_revision_hash,
            "voice_profile_revision_hash": self.voice_profile_revision_hash,
            "tts_provider_id": self.tts_provider_id,
            "tts_model_revision": self.tts_model_revision,
            "generation_params": self.generation_params,
            "mastering_preset_hash": self.mastering_preset_hash,
        }


def compute_render_cache_key(inp: RenderCacheKeyInput) -> str:
    """Compute the deterministic SHA-256 render cache key from canonical JSON."""
    if not isinstance(inp, RenderCacheKeyInput):
        raise TypeError(
            f"Expected RenderCacheKeyInput, got {type(inp).__name__}"
        )
    return sha256_text(canonical_json(inp.to_dict()))


def revision_cache_key(
    *,
    game_flavor: str,
    locale: str,
    spoken_text_sha256: str,
    delivery: DeliveryPlan,
    profile_hash: str,
    provider_id: str,
    model_revision: str,
    generation_params: Mapping[str, Any],
    preset_hash: str,
) -> str:
    """Derive the same acoustic identity at enqueue time and after a preset change."""
    revision_hash = spoken_text_sha256
    if delivery != DeliveryPlan():
        revision_hash = sha256_text(canonical_json({
            "spoken_text_sha256": spoken_text_sha256,
            "delivery": delivery.to_dict(),
        }))
    return compute_render_cache_key(RenderCacheKeyInput(
        game_flavor=game_flavor,
        locale=locale,
        utterance_revision_hash=revision_hash,
        voice_profile_revision_hash=profile_hash,
        tts_provider_id=provider_id,
        tts_model_revision=model_revision,
        generation_params=generation_params,
        mastering_preset_hash=preset_hash,
    ))


__all__ = ["RenderCacheKeyInput", "compute_render_cache_key", "revision_cache_key"]
