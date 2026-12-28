"""Clips are compared only with the distribution of their own voice profile."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from wow_voice_remaker.qc.acoustics import AcousticReport
from wow_voice_remaker.qc.consistency import (
    ACOUSTIC_PROFILE_SPREAD,
    COMPARED,
    NOT_ENOUGH_DATA,
    ProfileClip,
    compare_profile_clips,
)

SPECTRUM = (9.0, 10.3, 9.3, 6.0, 3.0, -1.0, -6.0, -6.5, -11.5, -12.5)
BASE = AcousticReport(
    duration_ms=3500, sample_rate_hz=24000, channels=1, leading_silence_ms=300,
    trailing_silence_ms=200, speech_level_dbfs=-18.0, noise_floor_dbfs=-75.0,
    snr_estimate_db=57.0, pause_ms=600, decay_rt60_estimate_ms=130, decay_events=2,
    pitch_median_hz=205.0, pitch_p25_hz=175.0, pitch_p75_hz=225.0, pitch_iqr_semitones=4.3,
    voiced_ms=2000, harmonicity_estimate_db=12.5, speaking_rate_chars_per_s=13.5,
    spectrum_db=SPECTRUM,
)
STATEMENT = "The road to the harbor is safe again."
QUESTION = "Have you found all twelve lanterns?"


def voice(count: int, hz: float = 205.0) -> list[ProfileClip]:
    rng = random.Random(count)
    return [
        ProfileClip(f"clip-{index}", replace(
            BASE,
            pitch_median_hz=hz * 2 ** (rng.uniform(-1.2, 1.2) / 12),
            speaking_rate_chars_per_s=rng.uniform(12, 17),
            snr_estimate_db=rng.uniform(50, 80),
            decay_rt60_estimate_ms=rng.randrange(90, 370),
            harmonicity_estimate_db=rng.uniform(11, 14.5),
            spectrum_db=tuple(value + rng.uniform(-1, 1) for value in SPECTRUM),
        ), STATEMENT)
        for index in range(count)
    ]


def changed(text: str = STATEMENT, **values: object) -> ProfileClip:
    return ProfileClip("odd", replace(BASE, **values), text)


class VoiceConsistencyTests(unittest.TestCase):
    def codes(self, clip: ProfileClip, count: int = 9) -> list[str]:
        result = compare_profile_clips([*voice(count), clip])
        self.assertLessEqual(set(result.outliers), {"odd"})
        return [item.code for item in result.outliers.get("odd", ())]

    def test_too_few_clips_are_described_but_never_flagged(self) -> None:
        result = compare_profile_clips([*voice(4), changed(pitch_median_hz=95.0)])
        self.assertEqual(result.status, NOT_ENOUGH_DATA)
        self.assertEqual((result.outliers, result.findings), ({}, ()))
        pitch = result.metrics["pitch_median_hz"]
        self.assertEqual((pitch.status, pitch.clips, pitch.tolerance), (NOT_ENOUGH_DATA, 5, None))
        self.assertEqual(pitch.lowest, 95.0)
        self.assertEqual(compare_profile_clips([]).status, NOT_ENOUGH_DATA)

    def test_a_uniform_voice_has_no_hints(self) -> None:
        for count in (6, 12, 40):
            with self.subTest(count=count):
                result = compare_profile_clips(voice(count))
                self.assertEqual(result.status, COMPARED)
                self.assertEqual((result.outliers, result.findings), ({}, ()))

    def test_ordinary_question_intonation_is_not_an_outlier(self) -> None:
        # The observed voice used 200 and 211 Hz in statements and 229 Hz in a question.
        self.assertEqual(self.codes(changed(QUESTION, pitch_median_hz=229.0)), [])
        # Five semitones up: accepted as a question, worth a listen as a statement.
        raised = 205.0 * 2 ** (5.5 / 12)
        self.assertEqual(self.codes(changed(QUESTION, pitch_median_hz=raised)), [])
        self.assertEqual(self.codes(changed('"' + QUESTION[:-1] + '\uff1f"',
                                            pitch_median_hz=raised)), [])
        self.assertEqual(
            self.codes(changed(pitch_median_hz=raised)), ["ACOUSTIC_PITCH_MEDIAN_HZ_OUTLIER"]
        )
        # A question mark does not excuse a different, lower voice.
        self.assertEqual(
            self.codes(changed(QUESTION, pitch_median_hz=120.0)),
            ["ACOUSTIC_PITCH_MEDIAN_HZ_OUTLIER"],
        )

    def test_short_clips_get_more_room_or_no_comparison(self) -> None:
        raised = 205.0 * 2 ** (5 / 12)
        self.assertEqual(self.codes(changed(pitch_median_hz=raised, voiced_ms=700)), [])
        self.assertEqual(self.codes(changed(pitch_median_hz=100.0, voiced_ms=200)), [])
        self.assertTrue(self.codes(changed(pitch_median_hz=100.0, voiced_ms=700)))

    def test_each_measure_only_reports_the_unwanted_direction(self) -> None:
        cases = (
            ({"snr_estimate_db": 25.0}, "ACOUSTIC_SNR_ESTIMATE_DB_OUTLIER"),
            ({"snr_estimate_db": 110.0}, None),
            ({"decay_rt60_estimate_ms": 1200}, "ACOUSTIC_DECAY_RT60_ESTIMATE_MS_OUTLIER"),
            ({"decay_rt60_estimate_ms": 5}, None),
            ({"harmonicity_estimate_db": 1.0}, "ACOUSTIC_HARMONICITY_ESTIMATE_DB_OUTLIER"),
            ({"harmonicity_estimate_db": 30.0}, None),
            ({"speaking_rate_chars_per_s": 5.0}, "ACOUSTIC_SPEAKING_RATE_CHARS_PER_S_OUTLIER"),
            ({"spectrum_db": tuple(reversed(SPECTRUM))}, "ACOUSTIC_SPECTRAL_BALANCE_OUTLIER"),
        )
        for values, expected in cases:
            with self.subTest(values=values):
                self.assertEqual(self.codes(changed(**values)), [expected] if expected else [])

    def test_two_mixed_voices_are_reported_as_a_wide_profile(self) -> None:
        low = [replace(clip, clip_id=f"low-{clip.clip_id}") for clip in voice(8, 115.0)]
        result = compare_profile_clips([*voice(8), *low])
        self.assertEqual(result.outliers, {})
        self.assertEqual(
            [(item.code, item.metric) for item in result.findings],
            [(ACOUSTIC_PROFILE_SPREAD, "pitch_median_hz")],
        )
        dull = [
            replace(clip, clip_id=f"dull-{clip.clip_id}",
                    report=replace(clip.report, spectrum_db=tuple(reversed(SPECTRUM))))
            for clip in voice(8)
        ]
        result = compare_profile_clips([*voice(8), *dull])
        self.assertEqual([item.metric for item in result.findings], ["spectral_balance"])

    def test_missing_measures_do_not_count_as_evidence(self) -> None:
        clips = voice(8)
        silent = [
            replace(clip, report=replace(clip.report, snr_estimate_db=None))
            if index > 3 else clip for index, clip in enumerate(clips)
        ]
        result = compare_profile_clips(silent)
        self.assertEqual(result.metrics["snr_estimate_db"].status, NOT_ENOUGH_DATA)
        self.assertEqual(result.metrics["pitch_median_hz"].status, COMPARED)

    def test_optional_speaker_vectors_are_compared_with_the_other_clips(self) -> None:
        self.assertNotIn("speaker_similarity", compare_profile_clips(voice(8)).metrics)
        rng = random.Random(1)
        clips = [
            replace(clip, speaker_vector=(3.0, rng.uniform(-0.3, 0.3), 0.0))
            for clip in voice(8)
        ]
        other = replace(changed(), speaker_vector=(0.0, 0.2, 1.0))
        result = compare_profile_clips([*clips, other])
        self.assertEqual(
            [item.code for item in result.outliers["odd"]], ["ACOUSTIC_SPEAKER_SIMILARITY_OUTLIER"]
        )
        for vector in ((0.0, 0.0, 0.0), (1.0, 2.0)):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                compare_profile_clips([*clips, replace(other, speaker_vector=vector)])

    def test_invalid_comparisons_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compare_profile_clips(voice(6), minimum_clips=2)
        with self.assertRaises(ValueError):
            compare_profile_clips([*voice(6), *voice(6)])


if __name__ == "__main__":
    unittest.main()
