"""Pure-Python acoustic estimates for reviewing speech masters.

These numbers support a listening decision. No limit in this module has been
calibrated on real speech, so nothing here changes a QC status.
"""

from __future__ import annotations

import array
import math
import operator
import struct
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import median
from typing import Any

from wow_voice_remaker.audio.pcm import IncompletePCMError, _decode_pcm_samples
from wow_voice_remaker.domain import AudioMasteringError

ACOUSTIC_LOW_SNR = "ACOUSTIC_LOW_SNR"
ACOUSTIC_SLOW_DECAY = "ACOUSTIC_SLOW_DECAY"

# Uncalibrated listening hints, deliberately far from ordinary clean speech.
LOW_SNR_HINT_DB = 25.0
SLOW_DECAY_HINT_MS = 600.0

MAX_ANALYSIS_SECONDS = 600
DIGITAL_FLOOR_DBFS = -120.0
_FRAME_SECONDS = 0.010
_MIN_PAUSE_FRAMES = 10
_MIN_CONTRAST_DB = 5.0
_CLEAR_CONTRAST_DB = 12.0
_STEADY_NOISE_DB = 1.5
_SPEECH_RANGE_DB = 45.0

# Fewer letters or digits say little about the speaking rate.
MIN_PACE_CHARACTERS = 10

PITCH_MIN_HZ = 60.0
PITCH_MAX_HZ = 500.0
_PITCH_RATE_HZ = 8000
_PITCH_WINDOW_SECONDS = 0.030
_PITCH_HOP_SECONDS = 0.015
_VOICED_CORRELATION = 0.60
_MIN_VOICED_RUN = 3
MIN_VOICED_SECONDS = 0.15
# Long narration: track evenly spread one-second stretches to bound the cost.
MAX_PITCH_SECONDS = 8

# Band centres of the long-term spectrum, limited by the lowest analysis rate.
SPECTRUM_BANDS_HZ = (150, 300, 450, 650, 900, 1200, 1550, 1950, 2400, 2900)
_SPECTRUM_LAGS = 32

try:  # Python 3.12+
    _dot = math.sumprod
except AttributeError:  # pragma: no cover - Python 3.11

    def _dot(p: Sequence[int], q: Sequence[int], /) -> int:
        return sum(map(operator.mul, p, q))


@dataclass(frozen=True, slots=True)
class AcousticFinding:
    """A hint for the reviewer. It never affects approval, export or a QC status."""

    code: str
    metric: str
    measured: float
    reference: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": "advisory",
            "metric": self.metric,
            "measured": self.measured,
            "reference": self.reference,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class AcousticReport:
    """Estimates for one clip. `None` means that the clip did not allow a measurement."""

    duration_ms: int
    sample_rate_hz: int
    channels: int
    leading_silence_ms: int | None
    trailing_silence_ms: int | None
    speech_level_dbfs: float | None
    noise_floor_dbfs: float | None
    snr_estimate_db: float | None
    pause_ms: int
    decay_rt60_estimate_ms: int | None
    decay_events: int
    pitch_median_hz: float | None
    pitch_p25_hz: float | None
    pitch_p75_hz: float | None
    pitch_iqr_semitones: float | None
    voiced_ms: int
    harmonicity_estimate_db: float | None
    speaking_rate_chars_per_s: float | None
    spectrum_db: tuple[float, ...] | None

    @property
    def findings(self) -> tuple[AcousticFinding, ...]:
        found = []
        if self.snr_estimate_db is not None and self.snr_estimate_db < LOW_SNR_HINT_DB:
            found.append(AcousticFinding(
                ACOUSTIC_LOW_SNR, "snr_estimate_db", self.snr_estimate_db, LOW_SNR_HINT_DB,
                "Pauses are loud compared with the speech. Listen for background noise.",
            ))
        decay = self.decay_rt60_estimate_ms
        if decay is not None and decay > SLOW_DECAY_HINT_MS:
            found.append(AcousticFinding(
                ACOUSTIC_SLOW_DECAY, "decay_rt60_estimate_ms", decay, SLOW_DECAY_HINT_MS,
                "Speech fades slowly into pauses. Listen for reverb or long fades.",
            ))
        return tuple(found)

    def to_dict(self) -> dict[str, Any]:
        spectrum = None
        if self.spectrum_db is not None:
            spectrum = {
                str(hz): value
                for hz, value in zip(SPECTRUM_BANDS_HZ, self.spectrum_db, strict=True)
            }
        return {
            "duration_ms": self.duration_ms,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "leading_silence_ms": self.leading_silence_ms,
            "trailing_silence_ms": self.trailing_silence_ms,
            "speech_level_dbfs": self.speech_level_dbfs,
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "snr_estimate_db": self.snr_estimate_db,
            "pause_ms": self.pause_ms,
            "decay_rt60_estimate_ms": self.decay_rt60_estimate_ms,
            "decay_events": self.decay_events,
            "pitch_median_hz": self.pitch_median_hz,
            "pitch_p25_hz": self.pitch_p25_hz,
            "pitch_p75_hz": self.pitch_p75_hz,
            "pitch_iqr_semitones": self.pitch_iqr_semitones,
            "voiced_ms": self.voiced_ms,
            "harmonicity_estimate_db": self.harmonicity_estimate_db,
            "speaking_rate_chars_per_s": self.speaking_rate_chars_per_s,
            "spectrum_db": spectrum,
            "findings": [item.to_dict() for item in self.findings],
        }


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _to_db(power: float) -> float:
    return max(DIGITAL_FLOOR_DBFS, 10.0 * math.log10(power)) if power > 0 else DIGITAL_FLOOR_DBFS


def _read_loudest_channel(path: Path) -> tuple[array.array, int, int, int]:
    """Return one channel without a mean. Averaging could cancel opposite phases."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames, compression, _ = wav.getparams()
            if (
                compression != "NONE" or channels <= 0 or rate < _PITCH_RATE_HZ
                or width not in (1, 2, 3, 4)
            ):
                raise AudioMasteringError("Acoustic analysis requires PCM WAV at 8 kHz or above")
            if frames > rate * MAX_ANALYSIS_SECONDS:
                raise AudioMasteringError("Clip is too long for acoustic analysis")
            samples: array.array = array.array("h" if width < 3 else "i")
            # The declared length is untrusted. Read one second at a time.
            for start in range(0, frames, rate):
                count = min(rate, frames - start)
                raw = wav.readframes(count)
                if len(raw) != count * channels * width:
                    raise IncompletePCMError("Truncated WAV data before the declared frame count")
                samples.extend(_decode_pcm_samples(raw, width))
    except (wave.Error, EOFError, OSError, struct.error) as exc:
        raise AudioMasteringError(f"Failed to read WAV for acoustic analysis: {exc}") from exc

    best, best_energy = array.array("i"), -1.0
    for index in range(channels):
        channel = samples[index::channels] if channels > 1 else samples
        if not channel:
            break
        mean = round(sum(channel) / len(channel))
        channel = array.array("q", [value - mean for value in channel])
        energy = _dot(channel, channel) if channels > 1 else 0
        if energy > best_energy:
            best, best_energy = channel, energy
    return best, rate, channels, 1 << (8 * width - 1)


def _frame_levels(samples: array.array, frame: int, full_scale: int) -> list[float]:
    scale = 1.0 / (frame * float(full_scale) ** 2)
    levels = []
    for start in range(0, len(samples) - frame + 1, frame):
        block = samples[start:start + frame]
        levels.append(_to_db(_dot(block, block) * scale))
    return levels


def _quietest_stretch(levels: Sequence[float]) -> float:
    """Level that the quietest 100 ms never exceed. A percentile misses rare pauses."""
    last = max(1, len(levels) - _MIN_PAUSE_FRAMES + 1)
    return min(max(levels[start:start + _MIN_PAUSE_FRAMES]) for start in range(last))


def _mean_level(levels: Sequence[float]) -> float:
    return _to_db(sum(10.0 ** (level / 10.0) for level in levels) / len(levels))


def _runs(flags: Sequence[bool], minimum: int) -> list[tuple[int, int]]:
    """Return half-open ranges of at least `minimum` consecutive true values."""
    edges = [i for i, (a, b) in enumerate(pairwise((False, *flags, False))) if a != b]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= minimum]


def _find_speech(levels: Sequence[float]) -> tuple[list[tuple[int, int]], float]:
    """Return the frame ranges with speech and the level that separates them from pauses."""
    loud = _percentile(sorted(levels), 0.95) if levels else DIGITAL_FLOOR_DBFS
    if loud <= -60.0:
        return [], DIGITAL_FLOOR_DBFS
    quiet = max(_quietest_stretch(levels), loud - 75.0)
    contrast = loud - quiet
    if contrast < _MIN_CONTRAST_DB:
        limit = DIGITAL_FLOOR_DBFS  # No visible pause. Treat the whole clip as speech.
    elif contrast < _CLEAR_CONTRAST_DB:
        # Loud noise or softly spoken syllables? Only noise keeps a steady level.
        limit = quiet + contrast / 2
        soft = sorted(level for level in levels if level < limit)
        if _percentile(soft, 0.75) - _percentile(soft, 0.25) > _STEADY_NOISE_DB:
            limit = DIGITAL_FLOOR_DBFS
    else:
        limit = max(quiet + 0.25 * contrast, loud - _SPEECH_RANGE_DB)
    return _runs([level >= limit for level in levels], 3), limit


def count_letters(text: str) -> int:
    """Count the letters and digits that a speaking rate refers to."""
    return sum(character.isalnum() for character in text)


def measure_speech_seconds(path: Path | str) -> tuple[float, float]:
    """Return the time from first to last speech and the length of the clip.

    This is the time behind `speaking_rate_chars_per_s`, without the slower pitch analysis.
    """
    samples, rate, _, full_scale = _read_loudest_channel(Path(path))
    frame = round(rate * _FRAME_SECONDS)
    speech, _ = _find_speech(_frame_levels(samples, frame, full_scale))
    spoken = (speech[-1][1] - speech[0][0]) * frame / rate if speech else 0.0
    return spoken, len(samples) / rate


def _decay_ms(
    levels: Sequence[float], start: int, stop: int, limit: int, noise_dbfs: float
) -> float | None:
    """Extrapolate RT60 from the backward-integrated fall before one pause.

    `start` bounds the search for the last speech peak, the pause covers
    `stop` to `limit`. A dry stop still needs a few milliseconds.
    """
    top = stop - 1
    for index in range(stop - 1, start - 1, -1):
        if levels[index] > levels[top]:
            top = index
        elif levels[index] < levels[top] - 6.0:
            break
    drop = levels[top] - max(noise_dbfs, -90.0)
    if drop < 20.0:
        return None
    # Skip a sustained vowel: the fall begins at the last frame near its peak.
    first = max(i for i in range(top, stop) if levels[i] >= levels[top] - 3.0)

    noise = 10.0 ** (noise_dbfs / 10.0)
    powers = [max(0.0, 10.0 ** (level / 10.0) - noise) for level in levels[first:limit]]
    remaining = list(accumulate(reversed(powers)))[::-1]
    if remaining[0] <= 0:
        return None
    curve = [_to_db(value / remaining[0]) for value in remaining]

    def crossing(level: float) -> float | None:
        for i, (before, after) in enumerate(pairwise(curve)):
            if after <= level:
                return i + (before - level) / (before - after)
        return None

    span = 20.0 if drop >= 35.0 else 10.0
    begin, end = crossing(-5.0), crossing(-5.0 - span)
    if begin is None or end is None:
        return None
    return (end - begin) * (60.0 / span)


def _pitch_track(
    samples: array.array, rate: int, active: Sequence[bool], frame: int
) -> tuple[list[float], tuple[float, ...] | None, float | None, float]:
    """Track the fundamental with normalized correlation on a reduced sample rate.

    Returns sorted pitches, relative band levels, harmonicity and voiced seconds.
    """
    factor = max(1, rate // _PITCH_RATE_HZ)
    if factor > 1:
        usable = len(samples) - len(samples) % factor
        signal = list(map(sum, zip(*(samples[i:usable:factor] for i in range(factor)),
                                   strict=True)))
    else:
        signal = list(samples)
    low_rate = rate / factor
    window = round(_PITCH_WINDOW_SECONDS * low_rate)
    hop = round(_PITCH_HOP_SECONDS * low_rate)
    shortest = int(low_rate / PITCH_MAX_HZ)
    longest = math.ceil(low_rate / PITCH_MIN_HZ) + 1
    energy = list(accumulate((value * value for value in signal), initial=0))

    every = max(1.0, len(signal) / low_rate / MAX_PITCH_SECONDS)
    track: list[tuple[int, float, float] | None] = []
    for start in range(0, len(signal) - window - longest, hop):
        if start / low_rate % every >= 1.0:
            if track and track[-1]:
                track.append(None)
            continue
        middle = (start + window // 2) * factor // frame
        track.append(None)
        if middle >= len(active) or not active[middle]:
            continue
        block = signal[start:start + window]
        own = energy[start + window] - energy[start]
        if not own:
            continue
        scores = []
        for lag in range(shortest - 1, longest + 1):
            shifted = start + lag
            other = energy[shifted + window] - energy[shifted]
            product = _dot(block, signal[shifted:shifted + window]) if other else 0
            scores.append(product / math.sqrt(own * other) if other else 0.0)
        peaks = [
            i for i in range(1, len(scores) - 1)
            if scores[i] >= _VOICED_CORRELATION and scores[i - 1] < scores[i] >= scores[i + 1]
        ]
        if not peaks:
            continue
        # A whole number of periods correlates just as well. Take the first strong peak.
        best = max(scores[i] for i in peaks)
        index = next(i for i in peaks if scores[i] >= 0.9 * best)
        left, mid, right = scores[index - 1:index + 2]
        curvature = left - 2.0 * mid + right
        offset = 0.5 * (left - right) / curvature if curvature else 0.0
        peak = min(mid - 0.25 * (left - right) * offset, 1.0)
        track[-1] = (start, low_rate / (shortest - 1 + index + offset), peak)

    # Isolated periodic frames also occur in noise. Require a short stable contour.
    voiced: list[tuple[int, float, float]] = []
    run: list[tuple[int, float, float]] = []
    for item in (*track, None):
        if item and run and abs(math.log2(item[1] / run[-1][1])) < 0.2:
            run.append(item)
            continue
        if len(run) >= _MIN_VOICED_RUN:
            voiced.extend(run)
        run = [item] if item else []
    voiced_seconds = len(voiced) * hop / low_rate
    if voiced_seconds < MIN_VOICED_SECONDS:
        return [], None, None, voiced_seconds

    # Average level-normalized autocorrelation over voiced frames, then read the
    # smoothed (Parzen) spectrum at a few bands. This avoids a Fourier transform.
    correlation = [0.0] * _SPECTRUM_LAGS
    for start, _, _ in voiced:
        block = signal[start:start + window]
        own = energy[start + window] - energy[start]
        for lag in range(_SPECTRUM_LAGS):
            correlation[lag] += _dot(block[:window - lag], block[lag:]) / own
    spectrum = []
    for hz in SPECTRUM_BANDS_HZ:
        total = correlation[0]
        for lag in range(1, _SPECTRUM_LAGS):
            x = lag / _SPECTRUM_LAGS
            taper = 1 - 6 * x * x * (1 - x) if x <= 0.5 else 2 * (1 - x) ** 3
            total += 2 * taper * correlation[lag] * math.cos(2 * math.pi * hz * lag / low_rate)
        spectrum.append(10.0 * math.log10(max(total / correlation[0], 1e-6)))
    mean = sum(spectrum) / len(spectrum)
    # The correlation peak is the periodic share of the energy.
    periodic = min(median(item[2] for item in voiced), 0.9999)
    return (
        sorted(item[1] for item in voiced),
        tuple(round(value - mean, 2) for value in spectrum),
        round(10.0 * math.log10(periodic / (1.0 - periodic)), 1),
        voiced_seconds,
    )


def analyze_acoustics(path: Path | str, spoken_text: str = "") -> AcousticReport:
    """Estimate noise, decay, pitch and pace of one PCM WAV master."""
    samples, rate, channels, full_scale = _read_loudest_channel(Path(path))
    frame = round(rate * _FRAME_SECONDS)
    frame_ms = 1000.0 * frame / rate
    levels = _frame_levels(samples, frame, full_scale)

    leading = trailing = noise = snr = speech_level = None
    decays: list[float] = []
    pause_frames = 0
    pitches: list[float] = []
    spectrum = harmonicity = None
    voiced_seconds = 0.0
    pace = None

    speech, limit = _find_speech(levels)
    if speech:
        begin, end = speech[0][0], speech[-1][1]
        leading = round(begin * frame_ms)
        trailing = round((len(levels) - end) * frame_ms)
        active = [False] * len(levels)
        for a, b in speech:
            active[a:b] = [True] * (b - a)
        spoken_levels = [
            level for level, on in zip(levels, active, strict=True) if on and level >= limit
        ]
        pauses = _runs([not on for on in active], _MIN_PAUSE_FRAMES)
        # Tails belong to the preceding sound. Measure the later half of each pause.
        background = [
            level for a, b in pauses for level in levels[(a + b) // 2 if a else a:b]
        ]
        speech_level = round(_mean_level(spoken_levels), 1)
        if background:
            pause_frames = sum(b - a for a, b in pauses)
            noise = median(background)
            clean = 10 ** (_mean_level(spoken_levels) / 10) - 10 ** (noise / 10)
            snr = round(_to_db(clean) - noise, 1) if clean > 0 else 0.0
            previous = 0
            for a, b in pauses:
                if a:
                    value = _decay_ms(levels, previous, a, b, noise)
                    if value is not None:
                        decays.append(value * frame_ms)
                previous = b
        pitches, spectrum, harmonicity, voiced_seconds = _pitch_track(
            samples, rate, active, frame
        )
        characters = count_letters(spoken_text)
        if characters:
            pace = round(characters / ((end - begin) * frame / rate), 1)

    p25 = _percentile(pitches, 0.25) if pitches else None
    p75 = _percentile(pitches, 0.75) if pitches else None
    return AcousticReport(
        duration_ms=round(len(samples) * 1000 / rate),
        sample_rate_hz=rate,
        channels=channels,
        leading_silence_ms=leading,
        trailing_silence_ms=trailing,
        speech_level_dbfs=speech_level,
        noise_floor_dbfs=round(noise, 1) if noise is not None else None,
        snr_estimate_db=snr,
        pause_ms=round(pause_frames * frame_ms),
        decay_rt60_estimate_ms=round(median(decays)) if decays else None,
        decay_events=len(decays),
        pitch_median_hz=round(median(pitches), 1) if pitches else None,
        pitch_p25_hz=round(p25, 1) if p25 else None,
        pitch_p75_hz=round(p75, 1) if p75 else None,
        pitch_iqr_semitones=round(12 * math.log2(p75 / p25), 2) if p25 and p75 else None,
        voiced_ms=round(voiced_seconds * 1000),
        harmonicity_estimate_db=harmonicity,
        speaking_rate_chars_per_s=pace,
        spectrum_db=spectrum,
    )


__all__ = [
    "ACOUSTIC_LOW_SNR",
    "ACOUSTIC_SLOW_DECAY",
    "AcousticFinding",
    "AcousticReport",
    "MIN_PACE_CHARACTERS",
    "analyze_acoustics",
    "count_letters",
    "measure_speech_seconds",
]
