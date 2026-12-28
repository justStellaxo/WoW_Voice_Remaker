"""Pure-Python ASR/transcript quality checks: WER, CER, entity watch-list, repetition detection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import QCStatus
from wow_voice_remaker.providers.contracts import ASRProvider, ASRTranscript
from wow_voice_remaker.qc.signal_qc import QCCheckItem

# Standardized ASR/text QC codes
QC_ASR_WER_EXCEEDED = "QC_ASR_WER_EXCEEDED"
QC_ASR_WER_WARNING = "QC_ASR_WER_WARNING"
QC_ENTITY_MISPRONOUNCED = "QC_ENTITY_MISPRONOUNCED"
QC_REPETITION_DETECTED = "QC_REPETITION_DETECTED"

_NON_WORD_RE = re.compile(r"[^\w\s']+", re.UNICODE)
_APOSTROPHE_RE = re.compile(r"[’‘`]")


def normalize_for_comparison(text: str) -> str:
    """Normalize text for ASR scoring (lowercase, punctuation stripped, spaces collapsed)."""
    cleaned = _APOSTROPHE_RE.sub("'", text.casefold())
    cleaned = cleaned.replace("_", " ")
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    tokens = [tok.strip("'") for tok in cleaned.split()]
    tokens = [tok for tok in tokens if tok]
    return " ".join(tokens)


def _tokenize_words(text: str) -> list[str]:
    normalized = normalize_for_comparison(text)
    return normalized.split() if normalized else []


def _levenshtein(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(a), len(b))) memory."""
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev_row = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row.append(
                min(
                    prev_row[j] + 1,       # deletion
                    curr_row[j - 1] + 1,   # insertion
                    prev_row[j - 1] + cost,  # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute case- and punctuation-normalized Word Error Rate (WER)."""
    ref_words = _tokenize_words(reference)
    hyp_words = _tokenize_words(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute case- and punctuation-normalized Character Error Rate (CER)."""
    ref_norm = normalize_for_comparison(reference)
    hyp_norm = normalize_for_comparison(hypothesis)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return _levenshtein(ref_norm, hyp_norm) / len(ref_norm)


def check_entity_watchlist(
    reference: str,
    hypothesis: str,
    watchlist: Sequence[str],
) -> list[str]:
    """Return watch-list terms in `reference` that are missing or mangled in `hypothesis`."""
    if not watchlist:
        return []

    norm_ref = normalize_for_comparison(reference)
    norm_hyp = normalize_for_comparison(hypothesis)
    if not norm_ref:
        return []

    missing: list[str] = []
    seen: set[str] = set()
    for term in watchlist:
        norm_term = normalize_for_comparison(term)
        if not norm_term or norm_term in seen:
            continue
        seen.add(norm_term)

        pattern = re.compile(rf"(?<!\w){re.escape(norm_term)}(?!\w)")
        ref_count = len(pattern.findall(norm_ref))
        if ref_count == 0:
            continue
        hyp_count = len(pattern.findall(norm_hyp))
        if hyp_count < ref_count:
            missing.append(term)
    return missing


def detect_repetitions(
    hypothesis: str,
    min_ngram: int = 3,
    min_repeats: int = 3,
) -> list[str]:
    """Detect contiguous repeated n-gram hallucination loops in an ASR transcript."""
    if min_ngram < 1:
        raise ValueError(f"min_ngram must be >= 1, got {min_ngram}")
    if min_repeats < 2:
        raise ValueError(f"min_repeats must be >= 2, got {min_repeats}")

    words = _tokenize_words(hypothesis)
    total = len(words)
    if total < min_ngram * min_repeats:
        return []

    max_ngram = min(16, total // min_repeats)
    covered = [False] * total
    detected: list[str] = []
    seen_phrases: set[str] = set()

    for n in range(max_ngram, min_ngram - 1, -1):
        idx = 0
        while idx + n * min_repeats <= total:
            if any(covered[idx : idx + n]):
                idx += 1
                continue
            ngram = words[idx : idx + n]
            repeats = 1
            pos = idx + n
            while pos + n <= total and words[pos : pos + n] == ngram:
                repeats += 1
                pos += n
            if repeats >= min_repeats:
                phrase = " ".join(ngram)
                if phrase not in seen_phrases:
                    seen_phrases.add(phrase)
                    detected.append(phrase)
                for k in range(idx, pos):
                    covered[k] = True
                idx = pos
            else:
                idx += 1

    return detected


@dataclass(frozen=True, slots=True)
class TextQCReport:
    """Aggregate report emitted by `TextQCAnalyzer`."""

    reference_text: str
    hypothesis_text: str
    wer: float
    cer: float
    missing_entities: tuple[str, ...]
    repeated_phrases: tuple[str, ...]
    qc_status: QCStatus
    checks: tuple[QCCheckItem, ...]
    transcript: ASRTranscript | None = None
    skipped: bool = False

    @property
    def passed(self) -> bool:
        return self.qc_status != QCStatus.FAILED

    @property
    def failed_codes(self) -> tuple[str, ...]:
        return tuple(c.code for c in self.checks if not c.passed)

    @property
    def warning_codes(self) -> tuple[str, ...]:
        return tuple(c.code for c in self.checks if c.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_text": self.reference_text,
            "hypothesis_text": self.hypothesis_text,
            "wer": self.wer,
            "cer": self.cer,
            "missing_entities": list(self.missing_entities),
            "repeated_phrases": list(self.repeated_phrases),
            "qc_status": self.qc_status.value,
            "passed": self.passed,
            "failed_codes": list(self.failed_codes),
            "warning_codes": list(self.warning_codes),
            "skipped": self.skipped,
            "asr_model_id": self.transcript.model_id if self.transcript is not None else None,
            "asr_confidence": self.transcript.confidence if self.transcript is not None else None,
            "checks": [c.to_dict() for c in self.checks],
        }


class TextQCAnalyzer:
    """Runs ASR transcription (optional) and transcript-level fidelity checks."""

    def __init__(
        self,
        asr_provider: ASRProvider | None = None,
        watchlist: Sequence[str] = (),
        *,
        max_wer: float = 0.15,
        warn_wer: float = 0.05,
        min_repetition_ngram: int = 3,
        min_repetition_repeats: int = 3,
    ) -> None:
        if warn_wer < 0.0 or max_wer < warn_wer:
            raise ValueError(
                f"Expected 0.0 <= warn_wer <= max_wer, got warn_wer={warn_wer}, max_wer={max_wer}"
            )
        self.asr_provider = asr_provider
        self.watchlist: tuple[str, ...] = tuple(watchlist)
        self.max_wer = float(max_wer)
        self.warn_wer = float(warn_wer)
        self.min_repetition_ngram = int(min_repetition_ngram)
        self.min_repetition_repeats = int(min_repetition_repeats)

    def _merge_watchlist(self, extra_watchlist: Sequence[str]) -> tuple[str, ...]:
        merged: list[str] = []
        seen: set[str] = set()
        for term in (*self.watchlist, *extra_watchlist):
            clean = term.strip()
            key = clean.casefold()
            if clean and key not in seen:
                seen.add(key)
                merged.append(clean)
        return tuple(merged)

    def analyze_transcript(
        self,
        reference_text: str,
        hypothesis_text: str,
        *,
        watchlist: Sequence[str] = (),
        transcript: ASRTranscript | None = None,
    ) -> TextQCReport:
        """Evaluate a transcript hypothesis against expected spoken text."""
        wer = compute_wer(reference_text, hypothesis_text)
        cer = compute_cer(reference_text, hypothesis_text)
        combined_watchlist = self._merge_watchlist(watchlist)
        missing_entities = check_entity_watchlist(
            reference_text, hypothesis_text, combined_watchlist
        )
        repeated_phrases = detect_repetitions(
            hypothesis_text,
            min_ngram=self.min_repetition_ngram,
            min_repeats=self.min_repetition_repeats,
        )

        checks: list[QCCheckItem] = []

        # 1. WER check
        if wer > self.max_wer:
            checks.append(
                QCCheckItem(
                    category="asr",
                    code=QC_ASR_WER_EXCEEDED,
                    passed=False,
                    severity="fail",
                    measured_value=f"{wer:.4f}",
                    threshold_value=f"<={self.max_wer:.4f}",
                    details={
                        "wer": wer,
                        "cer": cer,
                        "reference": reference_text,
                        "hypothesis": hypothesis_text,
                    },
                )
            )
        elif wer > self.warn_wer:
            checks.append(
                QCCheckItem(
                    category="asr",
                    code=QC_ASR_WER_WARNING,
                    passed=True,
                    severity="warning",
                    measured_value=f"{wer:.4f}",
                    threshold_value=f"<={self.warn_wer:.4f}",
                    details={
                        "wer": wer,
                        "cer": cer,
                        "reference": reference_text,
                        "hypothesis": hypothesis_text,
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="asr",
                    code="QC_ASR_WER_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{wer:.4f}",
                    threshold_value=f"<={self.warn_wer:.4f}",
                    details={"wer": wer, "cer": cer},
                )
            )

        # 2. Entity watch-list check
        if missing_entities:
            checks.append(
                QCCheckItem(
                    category="text",
                    code=QC_ENTITY_MISPRONOUNCED,
                    passed=False,
                    severity="fail",
                    measured_value=",".join(missing_entities),
                    threshold_value="0 missing",
                    details={"missing_entities": list(missing_entities)},
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="text",
                    code="QC_ENTITY_WATCHLIST_OK",
                    passed=True,
                    severity="info",
                    measured_value="0",
                    threshold_value="0 missing",
                    details={"watchlist_size": len(combined_watchlist)},
                )
            )

        # 3. Hallucination / n-gram repetition check
        if repeated_phrases:
            checks.append(
                QCCheckItem(
                    category="text",
                    code=QC_REPETITION_DETECTED,
                    passed=False,
                    severity="fail",
                    measured_value=str(len(repeated_phrases)),
                    threshold_value="0",
                    details={"repeated_phrases": list(repeated_phrases)},
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="text",
                    code="QC_REPETITION_OK",
                    passed=True,
                    severity="info",
                    measured_value="0",
                    threshold_value="0",
                )
            )

        if any(not c.passed for c in checks):
            qc_status = QCStatus.FAILED
        elif any(c.severity == "warning" for c in checks):
            qc_status = QCStatus.WARNING
        else:
            qc_status = QCStatus.PASSED

        return TextQCReport(
            reference_text=reference_text,
            hypothesis_text=hypothesis_text,
            wer=wer,
            cer=cer,
            missing_entities=tuple(missing_entities),
            repeated_phrases=tuple(repeated_phrases),
            qc_status=qc_status,
            checks=tuple(checks),
            transcript=transcript,
            skipped=False,
        )

    def analyze(
        self,
        audio_path: Path | str,
        reference_text: str,
        *,
        locale: str = "enUS",
        watchlist: Sequence[str] = (),
    ) -> TextQCReport:
        """Transcribe `audio_path` with configured `ASRProvider` and evaluate text QC."""
        if self.asr_provider is None:
            return TextQCReport(
                reference_text=reference_text,
                hypothesis_text="",
                wer=0.0,
                cer=0.0,
                missing_entities=(),
                repeated_phrases=(),
                qc_status=QCStatus.PASSED,
                checks=(),
                transcript=None,
                skipped=True,
            )

        # A real recognition pass must be independent of the script under test.
        # Only deterministic simulators need the expected text as input.
        simulate = getattr(self.asr_provider, "requires_reference_for_simulation", False) is True
        transcript = self.asr_provider.transcribe(
            Path(audio_path), locale, reference_text_hint=reference_text if simulate else None,
        )
        return self.analyze_transcript(
            reference_text,
            transcript.text,
            watchlist=watchlist,
            transcript=transcript,
        )


__all__ = [
    "QC_ASR_WER_EXCEEDED",
    "QC_ASR_WER_WARNING",
    "QC_ENTITY_MISPRONOUNCED",
    "QC_REPETITION_DETECTED",
    "TextQCAnalyzer",
    "TextQCReport",
    "check_entity_watchlist",
    "compute_cer",
    "compute_wer",
    "detect_repetitions",
    "normalize_for_comparison",
]
