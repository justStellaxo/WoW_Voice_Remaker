"""Deterministic mock ASR provider for automated QC verification without AI models."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import ProviderError
from wow_voice_remaker.providers.contracts import ASRTranscript

VALID_ASR_MODES: frozenset[str] = frozenset(
    {
        "exact",
        "minor_drift",
        "mispronounced_entity",
        "hallucination_loop",
        "severe_mismatch",
    }
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def _corrupt_token(token: str) -> str:
    """Produce a deterministic mispronunciation split of a fantasy proper noun."""
    if len(token) >= 5:
        mid = len(token) // 2
        return f"{token[:mid]} {token[mid:].lower()}"
    if len(token) >= 3:
        return f"{token[:-1]}x"
    return f"{token}uh"


class MockASRProvider:
    """Deterministic ASRProvider supporting configurable QC test scenarios."""

    requires_reference_for_simulation = True

    def __init__(
        self,
        *,
        provider_id: str = "mock-asr-local",
        model_id: str = "mock-asr-v1",
        default_mode: str = "exact",
        mode_by_path: Mapping[str, str] | None = None,
        mode_by_utterance: Mapping[str, str] | None = None,
        entity_watchlist: Sequence[str] = (),
        entity_corruptions: Mapping[str, str] | None = None,
        custom_transcripts: Mapping[str, str] | None = None,
        require_file_exists: bool = False,
    ) -> None:
        self._validate_mode(default_mode)
        self._provider_id = provider_id
        self._model_id = model_id
        self._default_mode = default_mode
        self._mode_by_path: dict[str, str] = {}
        self._mode_by_utterance: dict[str, str] = {}
        self._entity_watchlist: tuple[str, ...] = tuple(entity_watchlist)
        self._entity_corruptions: dict[str, str] = dict(entity_corruptions or {})
        self._custom_transcripts: dict[str, str] = dict(custom_transcripts or {})
        self._require_file_exists = require_file_exists

        for key, mode in (mode_by_path or {}).items():
            self.set_mode_for_path(key, mode)
        for key, mode in (mode_by_utterance or {}).items():
            self.set_mode_for_utterance(key, mode)

    @staticmethod
    def _validate_mode(mode: str) -> None:
        if mode not in VALID_ASR_MODES:
            raise ValueError(
                f"Unsupported mock ASR mode {mode!r}; expected one of {sorted(VALID_ASR_MODES)}"
            )

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def set_default_mode(self, mode: str) -> None:
        self._validate_mode(mode)
        self._default_mode = mode

    def set_mode_for_path(self, path_or_name: Path | str, mode: str) -> None:
        self._validate_mode(mode)
        self._mode_by_path[str(path_or_name)] = mode

    def set_mode_for_utterance(self, utterance_key: str, mode: str) -> None:
        self._validate_mode(mode)
        self._mode_by_utterance[utterance_key] = mode

    def _resolve_mode(self, audio_path: Path) -> str:
        candidates = (
            str(audio_path),
            str(audio_path.resolve()) if audio_path.exists() else str(audio_path),
            audio_path.name,
            audio_path.stem,
        )
        for cand in candidates:
            if cand in self._mode_by_path:
                return self._mode_by_path[cand]
            if cand in self._mode_by_utterance:
                return self._mode_by_utterance[cand]
        for key, mode in self._mode_by_utterance.items():
            if key and key in audio_path.stem:
                return mode
        return self._default_mode

    def _resolve_custom_transcript(self, audio_path: Path) -> str | None:
        for cand in (str(audio_path), audio_path.name, audio_path.stem):
            if cand in self._custom_transcripts:
                return self._custom_transcripts[cand]
        return None

    def _apply_minor_drift(self, text: str) -> str:
        replacements = (
            (r"\bthe\b", "a"),
            (r"\bthis\b", "that"),
            (r"\byour\b", "our"),
            (r"\band\b", "or"),
        )
        for pattern, repl in replacements:
            updated, count = re.subn(pattern, repl, text, count=1, flags=re.IGNORECASE)
            if count > 0 and updated != text:
                return updated
        words = text.split()
        if len(words) >= 3:
            words[-1] = words[-1].rstrip(".!?") + "s"
            return " ".join(words)
        return f"{text} now".strip()

    def _apply_mispronounced_entity(self, text: str) -> str:
        # 1. Explicit corruption map wins first
        for entity, corrupted in self._entity_corruptions.items():
            pattern = re.compile(rf"\b{re.escape(entity)}\b", re.IGNORECASE)
            updated, count = pattern.subn(corrupted, text, count=1)
            if count > 0:
                return updated

        # 2. Configured watch-list entity
        for entity in sorted(self._entity_watchlist, key=len, reverse=True):
            pattern = re.compile(rf"\b{re.escape(entity)}\b", re.IGNORECASE)
            match = pattern.search(text)
            if match is not None:
                corrupted = _corrupt_token(match.group(0))
                return text[: match.start()] + corrupted + text[match.end() :]

        # 3. Fallback: corrupt a capitalized proper noun (preferring non-initial token)
        matches = list(_WORD_RE.finditer(text))
        proper_candidates = [m for m in matches[1:] if m.group(0)[0].isupper()]
        if not proper_candidates and matches:
            proper_candidates = [max(matches, key=lambda m: len(m.group(0)))]
        if proper_candidates:
            target = proper_candidates[0]
            corrupted = _corrupt_token(target.group(0))
            return text[: target.start()] + corrupted + text[target.end() :]
        return "kal tar"

    def _apply_hallucination_loop(self, text: str) -> str:
        words = [w.strip(",.!?;:\"'") for w in text.split() if w.strip(",.!?;:\"'")]
        if len(words) >= 4:
            tail_phrase = " ".join(words[-4:]).lower()
        elif len(words) >= 3:
            tail_phrase = " ".join(words[-3:]).lower()
        else:
            tail_phrase = "bring me the crystal"
        loop = f"{tail_phrase} {tail_phrase} {tail_phrase}"
        base = text.strip()
        return f"{base} {loop}".strip()

    def transcribe(
        self,
        audio_path: Path,
        locale: str,
        *,
        reference_text_hint: str | None = None,
    ) -> ASRTranscript:
        path = Path(audio_path)
        if self._require_file_exists and not path.is_file():
            raise ProviderError(f"Audio file not found for ASR transcription: {path}")

        custom = self._resolve_custom_transcript(path)
        if custom is not None:
            return ASRTranscript(
                text=custom,
                locale=locale,
                confidence=0.95,
                model_id=self._model_id,
                segments=({"start_ms": 0, "end_ms": 1000, "text": custom, "mode": "custom"},),
            )

        mode = self._resolve_mode(path)
        base_text = " ".join((reference_text_hint or "").split())

        if mode == "exact":
            transcript_text = base_text
            confidence = 0.98
        elif mode == "minor_drift":
            transcript_text = self._apply_minor_drift(base_text)
            confidence = 0.91
        elif mode == "mispronounced_entity":
            transcript_text = self._apply_mispronounced_entity(base_text)
            confidence = 0.89
        elif mode == "hallucination_loop":
            transcript_text = self._apply_hallucination_loop(base_text)
            confidence = 0.62
        elif mode == "severe_mismatch":
            transcript_text = (
                "static distortion unintelligible murmur unrelated harbor bell ringing"
            )
            confidence = 0.32
        else:  # pragma: no cover - guarded by _validate_mode
            raise ValueError(f"Unhandled mock ASR mode: {mode!r}")

        est_end_ms = max(500, int((len(transcript_text) / 15.0) * 1000))
        segment: dict[str, Any] = {
            "start_ms": 0,
            "end_ms": est_end_ms,
            "text": transcript_text,
            "mode": mode,
        }
        return ASRTranscript(
            text=transcript_text,
            locale=locale,
            confidence=confidence,
            model_id=self._model_id,
            segments=(segment,),
        )
