"""Acoustic estimates against generated signals with known pitch, noise and decay."""

from __future__ import annotations

import math
import random
import unittest
import wave
from pathlib import Path

from tests.helpers import temp_dir
from wow_voice_remaker.domain import AudioMasteringError
from wow_voice_remaker.qc.acoustics import (
    ACOUSTIC_LOW_SNR,
    ACOUSTIC_SLOW_DECAY,
    AcousticReport,
    analyze_acoustics,
)

VOWEL = (1.0, 0.6, 0.4, 0.25, 0.12)
STRONG_OCTAVE = (0.3, 1.0, 0.5, 0.2, 0.1)


def silence(seconds: float, rate: int) -> list[float]:
    return [0.0] * round(seconds * rate)


def tone(
    hz: float, seconds: float, rate: int, partials: tuple[float, ...] = VOWEL,
    glide_semitones: float = 0.0, gain: float = 0.12,
) -> list[float]:
    phase, count, out = 0.0, round(seconds * rate), []
    for index in range(count):
        phase += 2 * math.pi * hz * 2 ** (glide_semitones * (index / count - 0.5) / 12) / rate
        out.append(gain * sum(a * math.sin(n * phase) for n, a in enumerate(partials, 1)))
    return out


def rms(samples: list[float]) -> float:
    return math.sqrt(sum(value * value for value in samples) / len(samples))


class AcousticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path: Path = self.enterContext(temp_dir("wvr_acoustics_")) / "clip.wav"
        self.random = random.Random(20)

    def measure(
        self, *channels: list[float], rate: int = 24000, width: int = 2, text: str = ""
    ) -> AcousticReport:
        full = (1 << (8 * width - 1)) - 1
        with wave.open(str(self.path), "wb") as stream:
            stream.setparams((len(channels), width, rate, 0, "NONE", ""))
            stream.writeframes(b"".join(
                round(max(-1.0, min(1.0, value)) * full).to_bytes(width, "little", signed=True)
                for frame in zip(*channels, strict=True) for value in frame
            ))
        return analyze_acoustics(self.path, text)

    def noise(self, count: int, level: float) -> list[float]:
        return [self.random.gauss(0.0, level) for _ in range(count)]

    def noisy_speech(self, snr_db: float, rate: int = 24000) -> list[float]:
        voice = tone(180, 0.5, rate)
        gap = silence(0.3, rate)
        clip = [*gap, *voice, *gap, *voice, *gap]
        level = rms(voice) / 10 ** (snr_db / 20)
        return [a + b for a, b in zip(clip, self.noise(len(clip), level), strict=True)]

    def test_pitch_is_within_half_a_percent_across_formats(self) -> None:
        for rate, width in ((24000, 2), (44100, 2), (48000, 3)):
            for hz in (75, 110, 220, 440):
                for partials in (VOWEL, STRONG_OCTAVE):
                    with self.subTest(rate=rate, hz=hz, partials=partials):
                        gap = silence(0.15, rate)
                        report = self.measure(
                            [*gap, *tone(hz, 0.35, rate, partials), *gap], rate=rate, width=width
                        )
                        self.assertAlmostEqual(report.pitch_median_hz, hz, delta=0.005 * hz)
                        self.assertLess(report.pitch_iqr_semitones, 0.1)

    def test_pitch_spread_follows_a_glide(self) -> None:
        clip = [*silence(0.2, 24000), *tone(200, 1.0, 24000, glide_semitones=8.0),
                *silence(0.2, 24000)]
        report = self.measure(clip)
        self.assertAlmostEqual(report.pitch_median_hz, 200, delta=4)
        # The central half of an even eight semitone glide covers four semitones.
        self.assertAlmostEqual(report.pitch_iqr_semitones, 4.0, delta=0.3)

    def test_snr_is_within_one_decibel(self) -> None:
        for rate, width in ((24000, 2), (48000, 3)):
            for snr in (5, 10, 20, 30, 45):
                with self.subTest(rate=rate, snr=snr):
                    report = self.measure(self.noisy_speech(snr, rate), rate=rate, width=width)
                    self.assertAlmostEqual(report.snr_estimate_db, snr, delta=1.0)
                    self.assertAlmostEqual(report.pitch_median_hz, 180, delta=1)
                    self.assertAlmostEqual(report.leading_silence_ms, 300, delta=20)
                    codes = [item.code for item in report.findings]
                    self.assertEqual(ACOUSTIC_LOW_SNR in codes, snr < 25)

    def test_harmonicity_finds_noise_that_a_gate_removed_from_pauses(self) -> None:
        voice = tone(180, 0.8, 8000)
        gap = silence(0.3, 8000)
        for snr in (5, 10, 20):
            with self.subTest(snr=snr):
                level = rms(voice) / 10 ** (snr / 20)
                noisy = [a + b for a, b in zip(voice, self.noise(len(voice), level), strict=True)]
                report = self.measure([*gap, *noisy, *gap], rate=8000)
                self.assertGreater(report.snr_estimate_db, 45)
                self.assertAlmostEqual(report.harmonicity_estimate_db, snr, delta=1.0)

    def test_decay_matches_a_known_reverberation_time(self) -> None:
        rate = 24000
        voice = tone(180, 0.4, rate)
        for target in (200, 400, 800):
            tail = [
                self.random.gauss(0, 0.1) * 10 ** (-3 * index / rate / (target / 1000))
                for index in range(rate)
            ]
            for noise in (0.0, rms(voice) / 10 ** (45 / 20)):
                with self.subTest(target=target, noise=noise):
                    clip = [*silence(0.2, rate), *voice, *tail, *voice, *tail]
                    floor = self.noise(len(clip), noise)
                    report = self.measure([a + b for a, b in zip(clip, floor, strict=True)])
                    self.assertEqual(report.decay_events, 2)
                    self.assertAlmostEqual(
                        report.decay_rt60_estimate_ms, target, delta=0.15 * target
                    )
                    codes = [item.code for item in report.findings]
                    self.assertEqual(ACOUSTIC_SLOW_DECAY in codes, target > 600)

    def test_a_dry_stop_has_a_short_decay_despite_a_long_vowel(self) -> None:
        report = self.measure([*tone(150, 1.5, 24000), *silence(0.4, 24000)])
        self.assertLess(report.decay_rt60_estimate_ms, 40)
        self.assertEqual(report.findings, ())

    def test_silence_and_empty_clips_have_no_estimates(self) -> None:
        for clip in ([], silence(1.0, 24000), self.noise(24000, 0.0001)):
            with self.subTest(samples=len(clip)):
                report = self.measure(clip, text="Hello there")
                for value in (
                    report.pitch_median_hz, report.snr_estimate_db, report.speech_level_dbfs,
                    report.decay_rt60_estimate_ms, report.speaking_rate_chars_per_s,
                    report.leading_silence_ms, report.spectrum_db,
                ):
                    self.assertIsNone(value)
                self.assertEqual(report.findings, ())

    def test_short_clips_report_missing_measures_instead_of_guesses(self) -> None:
        for seconds in (0.004, 0.03, 0.12):
            with self.subTest(seconds=seconds):
                report = self.measure(tone(200, seconds, 24000))
                self.assertIsNone(report.pitch_median_hz)
                self.assertIsNone(report.snr_estimate_db)
                self.assertIsNone(report.decay_rt60_estimate_ms)

    def test_whispered_noise_has_no_pitch(self) -> None:
        breath, state = [], 0.0
        for value in self.noise(24000, 0.2):
            state = 0.8 * state + 0.2 * value
            breath.append(state)
        gap = silence(0.3, 24000)
        report = self.measure([*gap, *breath, *gap])
        self.assertIsNone(report.pitch_median_hz)
        self.assertIsNone(report.harmonicity_estimate_db)
        self.assertEqual((report.voiced_ms, report.leading_silence_ms), (0, 300))

    def test_continuous_speech_without_a_pause_has_no_noise_estimate(self) -> None:
        voice = tone(140, 2.0, 24000)
        swell = [
            value * (0.65 + 0.35 * math.sin(2 * math.pi * 4 * index / 24000))
            for index, value in enumerate(voice)
        ]
        report = self.measure(swell)
        self.assertIsNone(report.noise_floor_dbfs)
        self.assertEqual(report.pause_ms, 0)
        self.assertAlmostEqual(report.pitch_median_hz, 140, delta=1)

    def test_short_edges_of_a_long_clip_are_found_and_tracking_is_bounded(self) -> None:
        rate = 8000
        clip = [*silence(0.2, rate), *tone(160, 20.0, rate), *silence(0.25, rate)]
        report = self.measure(clip, rate=rate, text="a" * 200)
        self.assertEqual((report.leading_silence_ms, report.trailing_silence_ms), (200, 250))
        self.assertLess(report.voiced_ms, 9000)
        self.assertAlmostEqual(report.pitch_median_hz, 160, delta=1)
        self.assertAlmostEqual(report.speaking_rate_chars_per_s, 10.0, delta=0.1)

    def test_stereo_uses_the_louder_channel_without_phase_cancellation(self) -> None:
        clip = self.noisy_speech(30)
        mono = self.measure(clip)
        flipped = self.measure(clip, [-value for value in clip])
        one_sided = self.measure([0.1 * value for value in clip], clip)
        self.assertEqual(flipped.channels, 2)
        for report in (flipped, one_sided):
            self.assertEqual(report.pitch_median_hz, mono.pitch_median_hz)
            self.assertEqual(report.snr_estimate_db, mono.snr_estimate_db)

    def test_dc_offset_is_not_reported_as_noise(self) -> None:
        clip = [*silence(0.3, 24000), *tone(200, 0.6, 24000), *silence(0.3, 24000)]
        report = self.measure([value + 0.05 for value in clip])
        self.assertGreater(report.snr_estimate_db, 45)

    def test_damaged_or_unsupported_files_raise_a_domain_error(self) -> None:
        self.measure(tone(200, 0.5, 24000))
        raw = self.path.read_bytes()
        for payload in (b"", b"RIFF", raw[:-1000]):
            with self.subTest(size=len(payload)), self.assertRaises(AudioMasteringError):
                self.path.write_bytes(payload)
                analyze_acoustics(self.path)
        with self.assertRaises(AudioMasteringError):
            self.measure(tone(200, 0.5, 4000), rate=4000)
        with self.assertRaises(AudioMasteringError):
            analyze_acoustics(self.path.with_name("missing.wav"))


if __name__ == "__main__":
    unittest.main()
