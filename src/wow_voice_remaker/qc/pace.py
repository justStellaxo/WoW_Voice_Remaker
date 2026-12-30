"""Decide how much a clip must be slowed down to match the pace of its voice.

Engines ignore words such as "slow and sparing" in a voice description. The limits come
from measured clips. Nobody has judged them by ear yet.
"""

from __future__ import annotations

from pathlib import Path

from wow_voice_remaker.qc.acoustics import (
    MIN_PACE_CHARACTERS,
    count_letters,
    measure_speech_seconds,
)
from wow_voice_remaker.qc.signal_qc import SignalQCThresholds, _compute_duration_bounds_ms

# Highest letters and digits per second, from first to last speech. A pace without an entry
# has no limit.
MAX_LETTERS_PER_SECOND = {"slow": 11.5, "measured": 14.5}
MIN_TEMPO = 0.8  # Stronger stretching sounds processed.
_NEGLIGIBLE_TEMPO = 0.97
_DURATION_RESERVE_MS = 1000  # For the silence that mastering adds.


def tempo_for_pace(master_wav: Path | str, spoken_text: str, pace: str | None) -> float:
    """Return the tempo factor for mastering. 1.0 leaves the clip as it is."""
    limit = MAX_LETTERS_PER_SECOND.get(pace or "")
    letters = count_letters(spoken_text)
    if limit is None or letters < MIN_PACE_CHARACTERS:
        return 1.0
    spoken_s, clip_s = measure_speech_seconds(master_wav)
    if not spoken_s:
        return 1.0
    # Never stretch a clip beyond the length that quality control accepts for its text.
    longest_ms = _compute_duration_bounds_ms(spoken_text, SignalQCThresholds())[1]
    tempo = max(
        MIN_TEMPO, limit * spoken_s / letters,
        clip_s * 1000 / max(1, longest_ms - _DURATION_RESERVE_MS),
    )
    return round(tempo, 3) if tempo <= _NEGLIGIBLE_TEMPO else 1.0


__all__ = ["MAX_LETTERS_PER_SECOND", "MIN_TEMPO", "tempo_for_pace"]
