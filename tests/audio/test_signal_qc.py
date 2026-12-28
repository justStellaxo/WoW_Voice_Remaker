"""Layer 4 integration tests: pure-Python PCM stats and 8-fault Signal QC matrix."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import unittest
import wave
from unittest.mock import patch

from tests.helpers import temp_dir
from wow_voice_remaker.audio.mastering import AudioMasteringPipeline, FFmpegTools
from wow_voice_remaker.audio.pcm import analyze_wav_pcm
from wow_voice_remaker.audio.presets import CLASSIC_VOICEOVER_MP3_64K
from wow_voice_remaker.domain import AudioMasteringError, QCStatus
from wow_voice_remaker.providers.contracts import SynthesisRequest
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.qc.signal_qc import (
    QC_CLIPPING_EXCEEDED,
    QC_DC_OFFSET_EXCEEDED,
    QC_DEAD_SILENCE,
    QC_DECODE_FAILED,
    QC_DURATION_TOO_LONG,
    QC_DURATION_TOO_SHORT,
    QC_EXCESSIVE_SILENCE_RATIO,
    QC_LOUDNESS_OUT_OF_RANGE,
    QC_TRUE_PEAK_EXCEEDED,
    SignalQCAnalyzer,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class TestPurePythonPCMStats(unittest.TestCase):
    def test_truncated_wav_fails_even_when_cut_at_a_frame_boundary(self) -> None:
        with temp_dir("wvr_pcm_") as tmp:
            path = tmp / "short.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((2, 2, 8000, 0, "NONE", ""))
                stream.writeframes(struct.pack("<hh", 123, 456) * 8000)
            raw = path.read_bytes()
            for cut in (1, 2, 4, 640, 32000):
                with self.subTest(cut=cut):
                    path.write_bytes(raw[:-cut])
                    with self.assertRaises(AudioMasteringError):
                        analyze_wav_pcm(path)
            # A consistent byte count can still describe half a stereo frame.
            unaligned = bytearray(raw[:-2])
            struct.pack_into("<I", unaligned, 4, len(unaligned) - 8)
            struct.pack_into("<I", unaligned, 40, len(unaligned) - 44)
            path.write_bytes(unaligned)
            with self.assertRaises(AudioMasteringError):
                analyze_wav_pcm(path)

    def test_opposite_stereo_dc_offsets_are_silent_and_do_not_cancel(self) -> None:
        with temp_dir("wvr_pcm_") as tmp:
            path = tmp / "dc.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((2, 2, 8000, 0, "NONE", ""))
                stream.writeframes(struct.pack("<hh", -8192, 4096) * 8100)
            stats = analyze_wav_pcm(path)
            self.assertEqual(stats.active_ratio, 0)
            self.assertEqual(stats.dc_offset, -0.25)
            self.assertEqual(stats.num_frames, 8100)

    def test_integer_formats_preserve_peaks_and_partial_window(self) -> None:
        with temp_dir("wvr_pcm_") as tmp:
            path = tmp / "formats.wav"
            for width in range(1, 5):
                with self.subTest(width=width):
                    peak = 1 << (width * 8 - 1)
                    offset = peak if width == 1 else 0
                    values = [0] * 160 + [-peak, peak - 1]
                    with wave.open(str(path), "wb") as stream:
                        stream.setparams((1, width, 8000, 0, "NONE", ""))
                        stream.writeframes(b"".join(
                            (v + offset).to_bytes(width, "little", signed=width != 1)
                            for v in values
                        ))
                    stats = analyze_wav_pcm(path)
                    self.assertEqual(stats.num_frames, 162)
                    self.assertEqual(stats.active_ratio, 0.5)
                    self.assertEqual(stats.peak_abs, 1)
                    self.assertEqual(stats.clipped_samples, 2)
                    self.assertAlmostEqual(stats.dc_offset, -1 / (peak * 162))

    def test_pcm_analysis_reads_bounded_blocks(self) -> None:
        with temp_dir("wvr_pcm_") as tmp:
            path = tmp / "blocks.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(struct.pack("<hh", 8192, -8192) * 160000)
            read = wave.Wave_read.readframes
            sizes = []

            def limited_read(stream: wave.Wave_read, frames: int) -> bytes:
                sizes.append(frames)
                return read(stream, frames)

            with patch.object(wave.Wave_read, "readframes", limited_read):
                stats = analyze_wav_pcm(path)
            self.assertLess(max(sizes), stats.num_frames)
            self.assertAlmostEqual(stats.rms_dbfs, 20 * math.log10(0.25))
            self.assertEqual(stats.duration_ms, 20000)

    def test_pcm_stats_without_audioop(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        text = "Well met, traveler! Bring news from the western ridge."

        with temp_dir("wvr_pcm_") as tmp:
            clean_wav = tmp / "clean.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="pcm-clean",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-pcm",
                    output_wav_path=clean_wav,
                )
            )
            stats = analyze_wav_pcm(clean_wav)
            self.assertEqual(stats.sample_rate_hz, 44100)
            self.assertEqual(stats.channels, 1)
            self.assertEqual(stats.sample_width, 2)
            self.assertGreater(stats.num_frames, 0)
            self.assertGreater(stats.duration_ms, 2000)
            self.assertEqual(stats.clipped_samples, 0)
            self.assertAlmostEqual(stats.clipped_ratio, 0.0, places=6)
            self.assertLess(abs(stats.dc_offset), 0.01)
            self.assertGreater(stats.active_ratio, 0.50)
            self.assertLess(stats.silence_ratio, 0.50)

            # Verify zero dependency on removed Python 3.13 stdlib `audioop`
            self.assertNotIn("audioop", sys.modules)

            # Corrupt WAV raises AudioMasteringError
            corrupt = tmp / "corrupt.wav"
            corrupt.write_bytes(b"RIFF\x00\x00BAD")
            with self.assertRaises(AudioMasteringError):
                analyze_wav_pcm(corrupt)

    def test_pcm_stats_detects_clipping_dc_silence_and_spike(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        text = "Inspect the watchtower signals and report to the captain."

        with temp_dir("wvr_pcm_faults_") as tmp:
            clip_wav = tmp / "clip.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-clip",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-1",
                    output_wav_path=clip_wav,
                    fault_inject="clipping",
                )
            )
            clip_stats = analyze_wav_pcm(clip_wav)
            self.assertGreater(clip_stats.clipped_ratio, 0.05)

            dc_wav = tmp / "dc.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-dc",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-1",
                    output_wav_path=dc_wav,
                    fault_inject="dc_offset",
                )
            )
            dc_stats = analyze_wav_pcm(dc_wav)
            self.assertGreater(abs(dc_stats.dc_offset), 0.15)

            dead_wav = tmp / "dead.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-dead",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-1",
                    output_wav_path=dead_wav,
                    fault_inject="dead_silence",
                )
            )
            dead_stats = analyze_wav_pcm(dead_wav)
            self.assertEqual(dead_stats.peak_abs, 0.0)
            self.assertTrue(math.isinf(dead_stats.peak_dbfs) and dead_stats.peak_dbfs < 0)
            self.assertEqual(dead_stats.silence_ratio, 1.0)


@unittest.skipUnless(HAS_FFMPEG, "System ffmpeg/ffprobe binaries are required for Layer 4 tests")
class TestSignalQCAnalyzer(unittest.TestCase):
    def test_short_pcm_is_not_repaired_by_decoding_the_remaining_frames(self) -> None:
        with temp_dir("wvr_sqc_") as tmp:
            path = tmp / "truncated.wav"
            SyntheticTTSProvider().synthesize(SynthesisRequest(
                job_id="short", text="Greetings, traveler!", output_wav_path=path,
                locale="enUS", voice_profile_id="tester",
            ))
            path.write_bytes(path.read_bytes()[:-32])
            report = SignalQCAnalyzer().analyze(path, is_mastered=False)
            self.assertIn(QC_DECODE_FAILED, report.failed_codes)

    def test_clean_mastered_and_raw_clips_pass_signal_qc(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        pipeline = AudioMasteringPipeline()
        analyzer = SignalQCAnalyzer()

        cases = [
            (
                "normal_quest",
                "Greetings, traveler! Carry this sealed ledger to the eastern watchpost "
                "before dusk.",
            ),
            ("short_greeting", "Well met!"),
        ]

        with temp_dir("wvr_sqc_clean_") as tmp:
            for name, spoken_text in cases:
                with self.subTest(case=name):
                    raw_wav = tmp / f"{name}.wav"
                    mastered_mp3 = tmp / f"{name}.mp3"
                    provider.synthesize(
                        SynthesisRequest(
                            job_id=f"clean-{name}",
                            text=spoken_text,
                            locale="enUS",
                            voice_profile_id=f"vp-{name}",
                            output_wav_path=raw_wav,
                        )
                    )

                    raw_report = analyzer.analyze(
                        raw_wav, spoken_text=spoken_text, is_mastered=False
                    )
                    self.assertEqual(raw_report.qc_status, QCStatus.PASSED, raw_report.failed_codes)
                    self.assertTrue(raw_report.passed)
                    self.assertEqual(raw_report.failed_codes, ())

                    pipeline.master_audio(raw_wav, mastered_mp3, CLASSIC_VOICEOVER_MP3_64K)
                    master_report = analyzer.analyze(
                        mastered_mp3, spoken_text=spoken_text, is_mastered=True
                    )
                    self.assertEqual(
                        master_report.qc_status, QCStatus.PASSED, master_report.failed_codes
                    )
                    self.assertTrue(master_report.passed)
                    self.assertEqual(master_report.failed_codes, ())

    def test_all_8_injected_acoustic_faults_rejected_with_exact_codes(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        analyzer = SignalQCAnalyzer()

        long_150_char_text = (
            "Listen closely, traveler: take this iron seal across the sunken bridge, "
            "deliver it to Marshal Aldric at the northern bastion, and return before dawn!"
        )
        short_3_word_text = "Hail, young traveler."
        standard_text = "Stand watch at the southern arch until the lantern bearer arrives."

        fault_matrix = [
            ("clipping", standard_text, False, (QC_CLIPPING_EXCEEDED, QC_TRUE_PEAK_EXCEEDED)),
            ("dc_offset", standard_text, False, (QC_DC_OFFSET_EXCEEDED,)),
            ("dead_silence", standard_text, False, (QC_DEAD_SILENCE,)),
            ("excessive_silence", standard_text, False, (QC_EXCESSIVE_SILENCE_RATIO,)),
            ("truncated_clip", long_150_char_text, False, (QC_DURATION_TOO_SHORT,)),
            ("runaway_duration", short_3_word_text, False, (QC_DURATION_TOO_LONG,)),
            ("loudness_spike", standard_text, False, (QC_LOUDNESS_OUT_OF_RANGE,)),
            ("corrupt_container", standard_text, True, (QC_DECODE_FAILED,)),
        ]

        with temp_dir("wvr_sqc_faults_") as tmp:
            for fault_key, spoken_text, is_mastered, expected_codes in fault_matrix:
                with self.subTest(fault=fault_key):
                    wav_path = tmp / f"fault_{fault_key}.wav"
                    provider.synthesize(
                        SynthesisRequest(
                            job_id=f"job-{fault_key}",
                            text=spoken_text,
                            locale="enUS",
                            voice_profile_id="vp-fault-test",
                            output_wav_path=wav_path,
                            fault_inject=fault_key,
                        )
                    )
                    report = analyzer.analyze(
                        wav_path,
                        spoken_text=spoken_text,
                        is_mastered=is_mastered,
                    )
                    self.assertEqual(report.qc_status, QCStatus.FAILED)
                    self.assertFalse(report.passed)
                    for code in expected_codes:
                        self.assertIn(
                            code,
                            report.failed_codes,
                            f"Fault {fault_key!r} did not emit {code}; got {report.failed_codes}",
                        )

            # Also confirm loudness_spike checked as mastered fails QC_LOUDNESS_OUT_OF_RANGE
            spike_wav = tmp / "fault_loudness_spike.wav"
            mastered_check = analyzer.analyze(
                spike_wav, spoken_text=standard_text, is_mastered=True
            )
            self.assertEqual(mastered_check.qc_status, QCStatus.FAILED)
            self.assertIn(QC_LOUDNESS_OUT_OF_RANGE, mastered_check.failed_codes)

    def test_mastered_mp3_loudness_out_of_range_and_true_peak_exceeded(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        analyzer = SignalQCAnalyzer()
        tools = FFmpegTools.resolve()
        text = "The iron gates hold firm against the winter gale along the pass."

        with temp_dir("wvr_sqc_mp3_") as tmp:
            raw_wav = tmp / "raw.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="job-mp3-bounds",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-bounds",
                    output_wav_path=raw_wav,
                )
            )

            # Too quiet mastered MP3 (-28 LUFS -> outside [-20, -12])
            quiet_mp3 = tmp / "quiet.mp3"
            subprocess.run(
                [
                    str(tools.ffmpeg_path),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(raw_wav),
                    "-af",
                    "volume=-16dB",
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    str(quiet_mp3),
                ],
                shell=False,
                check=True,
            )
            quiet_report = analyzer.analyze(quiet_mp3, spoken_text=text, is_mastered=True)
            self.assertEqual(quiet_report.qc_status, QCStatus.FAILED)
            self.assertIn(QC_LOUDNESS_OUT_OF_RANGE, quiet_report.failed_codes)

            # Over-driven MP3 exceeding -0.5 dBTP true peak and -12 LUFS
            hot_mp3 = tmp / "hot.mp3"
            subprocess.run(
                [
                    str(tools.ffmpeg_path),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(raw_wav),
                    "-af",
                    "volume=+10dB",
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    str(hot_mp3),
                ],
                shell=False,
                check=True,
            )
            hot_report = analyzer.analyze(hot_mp3, spoken_text=text, is_mastered=True)
            self.assertEqual(hot_report.qc_status, QCStatus.FAILED)
            self.assertIn(QC_TRUE_PEAK_EXCEEDED, hot_report.failed_codes)
            self.assertIn(QC_LOUDNESS_OUT_OF_RANGE, hot_report.failed_codes)


if __name__ == "__main__":
    unittest.main()
