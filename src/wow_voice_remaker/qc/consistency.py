"""Compare the clips of one voice profile with each other.

The comparison is relative. It can point at a clip that differs from its
siblings, but it cannot prove that two clips share a speaker.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Protocol

from wow_voice_remaker.qc.acoustics import (
    MIN_PACE_CHARACTERS,
    AcousticFinding,
    AcousticReport,
    count_letters,
)

ACOUSTIC_PROFILE_SPREAD = "ACOUSTIC_PROFILE_SPREAD"

COMPARED = "compared"
NOT_ENOUGH_DATA = "not_enough_data"
MIN_PROFILE_CLIPS = 6

_ROBUST_SIGMAS = 3.5
_MIN_COMPARED_VOICED_MS = 400
_SHORT_VOICED_MS = 1000
_QUESTION_RISE_SEMITONES = 3.0
_QUESTION_MARKS = ("?", "\uff1f")  # Including the full-width form.


class SpeakerEmbedder(Protocol):
    """Optional local model that turns a clip into a speaker vector. None is bundled."""

    @property
    def model_id(self) -> str: ...

    def embed(self, audio_path: Path) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class ProfileClip:
    """One analyzed clip, with a speaker vector if an embedder is installed."""

    clip_id: str
    report: AcousticReport
    spoken_text: str = ""
    speaker_vector: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class _Metric:
    name: str
    unit: str
    minimum: float  # Smallest deviation worth a hint, uncalibrated.
    direction: int  # 1 higher only, -1 lower only, 0 both.
    message: str
    short_extra: float = 0.0
    display: Callable[[float], float] = lambda value: value


_METRICS = (
    _Metric(
        "pitch_median_hz", "semitones", 4.0, 0,
        "Typical pitch differs from the other clips of this voice.",
        short_extra=2.0, display=lambda value: 2.0 ** (value / 12.0),
    ),
    _Metric(
        "spectral_balance", "dB", 3.0, 1,
        "Tone colour differs from the other clips. Compare the voice and recording character.",
        short_extra=2.0,
    ),
    _Metric(
        "speaking_rate_chars_per_s", "log2 ratio", 0.6, 0,
        "Pace differs from the other clips of this voice.", display=lambda value: 2.0 ** value,
    ),
    _Metric(
        "snr_estimate_db", "dB", 12.0, -1, "Pauses are noisier than in the other clips.",
    ),
    _Metric(
        "harmonicity_estimate_db", "dB", 6.0, -1,
        "Voiced speech is noisier or rougher than in the other clips.",
    ),
    _Metric(
        "decay_rt60_estimate_ms", "ms", 300.0, 1,
        "Speech fades more slowly than in the other clips. Listen for reverb.",
    ),
    _Metric(
        "speaker_similarity", "cosine", 0.15, -1,
        "The speaker model places this clip apart from the other clips.",
    ),
)


@dataclass(frozen=True, slots=True)
class MetricSummary:
    """Distribution of one measure. Only `spread` and `tolerance` use `unit`."""

    status: str
    clips: int
    unit: str
    median: float | None = None
    lowest: float | None = None
    highest: float | None = None
    spread: float | None = None
    tolerance: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "clips": self.clips,
            "spread_unit": self.unit,
            "median": self.median,
            "lowest": self.lowest,
            "highest": self.highest,
            "spread": self.spread,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True, slots=True)
class ProfileConsistency:
    """Comparison result for one voice. Outliers are advisory."""

    status: str
    clips: int
    minimum_clips: int
    metrics: dict[str, MetricSummary]
    findings: tuple[AcousticFinding, ...]
    outliers: dict[str, tuple[AcousticFinding, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "clips": self.clips,
            "minimum_clips": self.minimum_clips,
            "metrics": {name: item.to_dict() for name, item in self.metrics.items()},
            "findings": [item.to_dict() for item in self.findings],
            "outliers": {
                clip: [item.to_dict() for item in found] for clip, found in self.outliers.items()
            },
        }


def _is_question(text: str) -> bool:
    return text.rstrip(" \t\r\n\"'”’»)]*").endswith(_QUESTION_MARKS)


def _speaker_similarities(clips: Sequence[ProfileClip]) -> dict[str, float]:
    """Cosine similarity of each vector to the mean direction of all other vectors."""
    vectors = {}
    for clip in clips:
        vector = clip.speaker_vector
        if vector is None:
            continue
        length = math.sqrt(sum(value * value for value in vector))
        if not length or not math.isfinite(length):
            raise ValueError(f"Invalid speaker vector for clip {clip.clip_id!r}")
        vectors[clip.clip_id] = [value / length for value in vector]
    if len(vectors) < 2:
        return {}
    if len({len(vector) for vector in vectors.values()}) != 1:
        raise ValueError("Speaker vectors must come from the same model")
    total = [sum(column) for column in zip(*vectors.values(), strict=True)]
    result = {}
    for clip_id, vector in vectors.items():
        rest = [a - b for a, b in zip(total, vector, strict=True)]
        length = math.sqrt(sum(value * value for value in rest))
        result[clip_id] = (
            sum(a * b for a, b in zip(rest, vector, strict=True)) / length if length else 0.0
        )
    return result


def _collect(clips: Sequence[ProfileClip]) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, float]] = {metric.name: {} for metric in _METRICS}
    voiced = [c for c in clips if c.report.voiced_ms >= _MIN_COMPARED_VOICED_MS]
    for clip in voiced:
        report = clip.report
        if report.pitch_median_hz is not None:
            values["pitch_median_hz"][clip.clip_id] = 12.0 * math.log2(report.pitch_median_hz)
        if report.harmonicity_estimate_db is not None:
            values["harmonicity_estimate_db"][clip.clip_id] = report.harmonicity_estimate_db
    for clip in clips:
        report = clip.report
        pace = report.speaking_rate_chars_per_s
        if pace and count_letters(clip.spoken_text) >= MIN_PACE_CHARACTERS:
            values["speaking_rate_chars_per_s"][clip.clip_id] = math.log2(pace)
        if report.snr_estimate_db is not None:
            # Differences between nearly silent pauses are inaudible.
            values["snr_estimate_db"][clip.clip_id] = min(report.snr_estimate_db, 60.0)
        if report.decay_rt60_estimate_ms is not None:
            values["decay_rt60_estimate_ms"][clip.clip_id] = float(report.decay_rt60_estimate_ms)
    spectra = {c.clip_id: c.report.spectrum_db for c in voiced if c.report.spectrum_db}
    if spectra:
        typical = [median(band) for band in zip(*spectra.values(), strict=True)]
        for clip_id, spectrum in spectra.items():
            squared = sum((a - b) ** 2 for a, b in zip(spectrum, typical, strict=True))
            values["spectral_balance"][clip_id] = math.sqrt(squared / len(typical))
    values["speaker_similarity"] = _speaker_similarities(clips)
    return values


def compare_profile_clips(
    clips: Sequence[ProfileClip], *, minimum_clips: int = MIN_PROFILE_CLIPS
) -> ProfileConsistency:
    """Find clips outside the usual range of their own voice profile.

    The range is the median plus or minus 3.5 robust standard deviations,
    with a fixed minimum so that a very uniform voice does not flag intonation.
    """
    if minimum_clips < 3:
        raise ValueError("A comparison needs at least three clips")
    by_id = {clip.clip_id: clip for clip in clips}
    if len(by_id) != len(clips):
        raise ValueError("Clip IDs must be distinct")

    collected = _collect(clips)
    metrics: dict[str, MetricSummary] = {}
    findings: list[AcousticFinding] = []
    outliers: dict[str, list[AcousticFinding]] = {}
    for metric in _METRICS:
        values = collected[metric.name]
        if metric.name == "speaker_similarity" and not values:
            continue
        if not values:
            metrics[metric.name] = MetricSummary(NOT_ENOUGH_DATA, 0, metric.unit)
            continue
        center = median(values.values())
        # 1.4826 scales the median absolute deviation to a normal standard deviation.
        spread = 1.4826 * median(abs(value - center) for value in values.values())
        tolerance = max(metric.minimum, _ROBUST_SIGMAS * spread)
        enough = len(values) >= minimum_clips
        metrics[metric.name] = MetricSummary(
            status=COMPARED if enough else NOT_ENOUGH_DATA,
            clips=len(values),
            unit=metric.unit,
            median=round(metric.display(center), 2),
            lowest=round(metric.display(min(values.values())), 2),
            highest=round(metric.display(max(values.values())), 2),
            spread=round(spread, 2),
            tolerance=round(tolerance, 2) if enough else None,
        )
        if not enough:
            continue
        # Two alternating voices widen the range until neither stands out. Both
        # are then equally far from the typical spectrum, which has no spread.
        observed, limit = spread, 2.0 * metric.minimum / _ROBUST_SIGMAS
        if metric.name == "spectral_balance" and center > metric.minimum:
            observed, limit = center, metric.minimum
        if observed > limit:
            findings.append(AcousticFinding(
                ACOUSTIC_PROFILE_SPREAD, metric.name, round(observed, 2), round(limit, 2),
                "Clips vary too much for a reliable outlier search. Listen for mixed voices.",
            ))
        for clip_id, value in values.items():
            clip = by_id[clip_id]
            deviation = value - center
            allowed = tolerance
            if clip.report.voiced_ms < _SHORT_VOICED_MS:
                allowed += metric.short_extra
            if (
                metric.name == "pitch_median_hz" and deviation > 0
                and _is_question(clip.spoken_text)
            ):
                allowed += _QUESTION_RISE_SEMITONES
            size = abs(deviation) if metric.direction == 0 else deviation * metric.direction
            if size > allowed:
                outliers.setdefault(clip_id, []).append(AcousticFinding(
                    f"ACOUSTIC_{metric.name.upper()}_OUTLIER", metric.name,
                    round(metric.display(value), 2), round(metric.display(center), 2),
                    metric.message,
                ))

    return ProfileConsistency(
        status=(
            COMPARED if any(m.status == COMPARED for m in metrics.values()) else NOT_ENOUGH_DATA
        ),
        clips=len(clips),
        minimum_clips=minimum_clips,
        metrics=metrics,
        findings=tuple(findings),
        outliers={clip_id: tuple(found) for clip_id, found in outliers.items()},
    )


__all__ = [
    "ACOUSTIC_PROFILE_SPREAD",
    "COMPARED",
    "MIN_PROFILE_CLIPS",
    "MetricSummary",
    "NOT_ENOUGH_DATA",
    "ProfileClip",
    "ProfileConsistency",
    "SpeakerEmbedder",
    "compare_profile_clips",
]
