"""Layer 4 integration tests: real FFmpeg/ffprobe mastering pipeline."""

from __future__ import annotations

import array
import dataclasses
import math
import shutil
import subprocess
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from tests.helpers import temp_dir, temp_workspace
from wow_voice_remaker.audio.mastering import (
    AudioMasteringPipeline,
    FFmpegTools,
    LoudnessStats,
    decode_to_wav,
    measure_loudness,
    probe_audio,
    verify_decode_back,
)
from wow_voice_remaker.audio.pcm import analyze_wav_pcm
from wow_voice_remaker.audio.presets import (
    ARCHIVE_OGG_Q4,
    CLASSIC_VOICEOVER_MP3_64K,
    LEGACY_112_MP3_CBR,
    LEGACY_243_MP3_CBR,
    LOSSLESS_FLAC,
    TBC_VOICEOVER_MP3_64K,
    MasteringPreset,
    get_preset,
    list_presets,
)
from wow_voice_remaker.domain import AudioMasteringError, sha256_file
from wow_voice_remaker.providers.contracts import SynthesisRequest
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.storage.artifact_store import ArtifactStore

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class TestMasteringPresets(unittest.TestCase):
    def test_builtin_presets_and_deterministic_hashes(self) -> None:
        presets = list_presets()
        preset_ids = {p.preset_id for p in presets}
        expected_ids = {
            "classic_voiceover_mp3_64k",
            "tbc_voiceover_mp3_64k",
            "forever_voiceover_mp3_64k",
            "legacy_112_mp3_cbr",
            "legacy_243_mp3_cbr",
            "archive_ogg_q4",
            "lossless_flac",
        }
        self.assertEqual(preset_ids, expected_ids)

        hashes = set()
        for preset_id in expected_ids:
            preset = get_preset(preset_id)
            self.assertEqual(preset.preset_id, preset_id)
            self.assertEqual(len(preset.preset_hash), 64)
            # Hash is strictly deterministic
            self.assertEqual(preset.preset_hash, get_preset(preset_id).preset_hash)
            hashes.add(preset.preset_hash)

        # Every preset (including classic vs tbc) has a distinct versioned hash
        self.assertEqual(len(hashes), len(expected_ids))

        # Mutating an acoustic parameter changes preset_hash
        modified = dataclasses.replace(CLASSIC_VOICEOVER_MP3_64K, target_lufs=-18.0)
        self.assertNotEqual(modified.preset_hash, CLASSIC_VOICEOVER_MP3_64K.preset_hash)

        with self.assertRaises(KeyError):
            get_preset("nonexistent_preset")

    def test_missing_ffmpeg_binary_raises(self) -> None:
        with self.assertRaises(AudioMasteringError):
            FFmpegTools.resolve(ffmpeg_path="/nonexistent/bin/ffmpeg-missing")


@unittest.skipUnless(HAS_FFMPEG, "System ffmpeg/ffprobe binaries are required for Layer 4 tests")
class TestFFmpegMasteringPipeline(unittest.TestCase):
    def test_failed_checks_and_archival_preserve_previous_delivery(self) -> None:
        with temp_dir("wvr_publish_") as tmp:
            src = tmp / "source.wav"
            dst = tmp / "result.mp3"
            store = ArtifactStore(tmp / "store")
            pipeline = AudioMasteringPipeline(artifact_store=store)
            SyntheticTTSProvider().synthesize(
                SynthesisRequest("job", "Listen to the bell.", "enUS", "voice", src)
            )
            for stage in ("decode", "archive"):
                with self.subTest(stage=stage):
                    dst.write_bytes(b"retained delivery")
                    if stage == "decode":
                        failure = patch(
                            "wow_voice_remaker.audio.mastering.verify_decode_back",
                            side_effect=[True, False],
                        )
                    else:
                        failure = patch.object(
                            store, "store_file", side_effect=OSError("disk full")
                        )
                    with failure, self.assertRaises((AudioMasteringError, OSError)):
                        pipeline.master_audio(src, dst, CLASSIC_VOICEOVER_MP3_64K)
                    self.assertEqual(dst.read_bytes(), b"retained delivery")
                    self.assertEqual(list(tmp.glob(".tmp-*")), [])

    def test_mastering_cannot_replace_the_source_wav(self) -> None:
        with temp_dir("wvr_same_") as tmp:
            src = tmp / "voice.wav"
            result = SyntheticTTSProvider().synthesize(
                SynthesisRequest("job", "Wait here.", "enUS", "voice", src)
            )
            with self.assertRaises(AudioMasteringError):
                AudioMasteringPipeline().master_audio(src, src, CLASSIC_VOICEOVER_MP3_64K)
            self.assertEqual(result.sha256, sha256_file(src))

    def test_peaks_raised_by_the_encoder_are_limited(self) -> None:
        rate = 48000
        beats = ((i * 110 / rate) % 1 for i in range(rate * 3))
        samples = array.array("h", (
            int(30000 * math.exp(-beat * 30) * math.sin(beat * 60)) for beat in beats
        ))
        peaks: list[float] = []

        def measure(path: Path, **options: object) -> LoudnessStats:
            stats = measure_loudness(path, **options)  # type: ignore[arg-type]
            if path.suffix == ".mp3":
                peaks.append(stats.input_tp)
                if len(peaks) == 2:  # The first encode of the second file
                    return dataclasses.replace(stats, input_tp=0.5)
            return stats

        with temp_dir("wvr_peaks_") as tmp:
            src = tmp / "beats.wav"
            with wave.open(str(src), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(samples.tobytes())
            with patch("wow_voice_remaker.audio.mastering.measure_loudness", measure):
                for name in ("fine.mp3", "too_loud.mp3"):
                    result = AudioMasteringPipeline().master_audio(
                        src, tmp / name, CLASSIC_VOICEOVER_MP3_64K
                    )
        fine, unlimited, limited = peaks  # A file within the limit is encoded only once
        self.assertEqual(fine, unlimited)
        # 2 dB above the target of -1.5 dBTP moves the ceiling to -3.5 dBTP.
        self.assertLess(limited, fine - 1.0)
        self.assertLess(limited, -2.5)
        self.assertEqual(result.measured_true_peak_dbtp, limited)

    def test_partial_decoder_output_is_never_published(self) -> None:
        def fail(cmd):
            Path(cmd[-1]).write_bytes(b"partial output")
            return subprocess.CompletedProcess(cmd, 1, stderr="interrupted")

        with temp_dir("wvr_decode_") as tmp:
            src = tmp / "source.mp3"
            src.write_bytes(b"mock source")
            dst = tmp / "decoded.wav"
            dst.write_bytes(b"previous")
            with (
                patch("wow_voice_remaker.audio.mastering._run_subprocess", side_effect=fail),
                self.assertRaises(AudioMasteringError),
            ):
                decode_to_wav(src, dst)
            self.assertEqual(dst.read_bytes(), b"previous")
            self.assertEqual(list(tmp.glob(".tmp-*")), [])

    def test_master_audio_across_sample_rates_24k_44k1_48k(self) -> None:
        pipeline = AudioMasteringPipeline()
        text = (
            "Hold fast, traveler! The eastern watchtower reports dark banners "
            "gathering along the ridge before dusk."
        )

        with temp_dir("wvr_master_sr_") as tmp:
            for sr in (24000, 44100, 48000):
                with self.subTest(sample_rate_hz=sr):
                    provider = SyntheticTTSProvider(sample_rate_hz=sr)
                    in_wav = tmp / f"input_{sr}.wav"
                    out_mp3 = tmp / f"delivery_{sr}.mp3"

                    synth = provider.synthesize(
                        SynthesisRequest(
                            job_id=f"job-{sr}",
                            text=text,
                            locale="enUS",
                            voice_profile_id="vp-commander-aldric",
                            output_wav_path=in_wav,
                        )
                    )
                    self.assertEqual(synth.sample_rate_hz, sr)

                    result = pipeline.master_audio(in_wav, out_mp3, CLASSIC_VOICEOVER_MP3_64K)

                    self.assertTrue(out_mp3.is_file())
                    self.assertEqual(result.output_path, out_mp3)
                    self.assertEqual(result.format, "mp3")
                    self.assertEqual(result.sample_rate_hz, 44100)
                    self.assertEqual(result.channels, 1)
                    self.assertTrue(result.decode_verified)
                    self.assertTrue(result.used_two_pass_loudnorm)
                    self.assertEqual(result.sha256, sha256_file(out_mp3))
                    self.assertEqual(result.byte_size, out_mp3.stat().st_size)

                    # Duration must match ffprobe measurement of the encoded file
                    probed = probe_audio(out_mp3)
                    self.assertEqual(result.duration_ms, probed.duration_ms)
                    self.assertEqual(probed.codec_name, "mp3")
                    self.assertTrue(verify_decode_back(out_mp3))

                    # Two-pass EBU R128 loudness & true peak targets
                    self.assertIsNotNone(result.measured_lufs)
                    self.assertIsNotNone(result.measured_true_peak_dbtp)
                    assert result.measured_lufs is not None
                    assert result.measured_true_peak_dbtp is not None
                    self.assertGreaterEqual(result.measured_lufs, -17.5)
                    self.assertLessEqual(result.measured_lufs, -14.5)
                    self.assertLessEqual(result.measured_true_peak_dbtp, -1.0)

    def test_silence_trim_shortens_padded_wav_without_eating_speech(self) -> None:
        pipeline = AudioMasteringPipeline()
        # Generous 500 ms head + 600 ms tail silence padding around speech
        provider = SyntheticTTSProvider(
            sample_rate_hz=44100,
            leading_silence_ms=500,
            trailing_silence_ms=600,
        )
        text = "By the ancient forge of the high peaks, bring word to the council!"

        with temp_dir("wvr_master_trim_") as tmp:
            in_wav = tmp / "padded.wav"
            out_flac = tmp / "trimmed.flac"
            decoded_wav = tmp / "decoded.wav"

            synth = provider.synthesize(
                SynthesisRequest(
                    job_id="job-trim",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-smith-borin",
                    output_wav_path=in_wav,
                )
            )
            raw_stats = analyze_wav_pcm(in_wav)
            expected_speech_ms = synth.duration_ms - 1100

            result = pipeline.master_audio(in_wav, out_flac, LOSSLESS_FLAC)
            decode_to_wav(out_flac, decoded_wav)
            master_stats = analyze_wav_pcm(decoded_wav)

            # Input had 1100 ms silence; preset leaves 40+80=120 ms -> must shorten by > 700 ms
            self.assertLess(result.duration_ms, result.input_duration_ms - 700)
            # Speech core must remain intact (not eaten)
            self.assertGreaterEqual(result.duration_ms, expected_speech_ms - 150)
            self.assertGreater(master_stats.active_ratio, raw_stats.active_ratio)

    def test_click_free_fades_taper_boundary_samples_smoothly(self) -> None:
        pipeline = AudioMasteringPipeline()
        sr = 44100
        duration_s = 1.5
        n_samples = int(sr * duration_s)

        # Create a hard-edged 220 Hz sine wave starting and ending at high amplitude (clicks!)
        samples = array.array("h")
        for i in range(n_samples):
            val = int(round(16000.0 * math.cos(2.0 * math.pi * 220.0 * i / sr)))
            samples.append(val)

        no_pad_preset = MasteringPreset(
            preset_id="test_fade_only_flac",
            version="1.0",
            display_name="Test Fade Check FLAC",
            target_flavor="lossless",
            format="flac",
            codec="flac",
            sample_rate_hz=44100,
            channels=1,
            bitrate_kbps=None,
            vbr_quality=None,
            trim_silence=False,
            fade_in_ms=20,
            fade_out_ms=25,
            lead_pad_ms=0,
            tail_pad_ms=0,
        )

        with temp_dir("wvr_master_fade_") as tmp:
            raw_wav = tmp / "hard_edges.wav"
            with wave.open(str(raw_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(samples.tobytes())

            out_flac = tmp / "faded.flac"
            decoded_wav = tmp / "faded_decoded.wav"

            pipeline.master_audio(raw_wav, out_flac, no_pad_preset)
            decode_to_wav(out_flac, decoded_wav)

            with wave.open(str(decoded_wav), "rb") as wf:
                pcm = array.array("h")
                pcm.frombytes(wf.readframes(wf.getnframes()))

            edge_window = int(sr * 0.002)  # first/last 2 ms
            mid_start = len(pcm) // 3
            mid_end = mid_start + int(sr * 0.2)

            start_peak = max(abs(s) for s in pcm[:edge_window])
            end_peak = max(abs(s) for s in pcm[-edge_window:])
            mid_peak = max(abs(s) for s in pcm[mid_start:mid_end])

            self.assertGreater(mid_peak, 2000)
            self.assertLess(start_peak, mid_peak * 0.20)
            self.assertLess(end_peak, mid_peak * 0.20)

    def test_all_builtin_presets_encode_and_archive_in_artifact_store(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        text = "The lantern burns steady at the northern watchpost, traveler."

        with temp_workspace("wvr_master_store_") as ws:
            store = ArtifactStore(ws.data_dir)
            pipeline = AudioMasteringPipeline(artifact_store=store)
            in_wav = ws.root / "source.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="job-presets",
                    text=text,
                    locale="enUS",
                    voice_profile_id="vp-archivist-lyra",
                    output_wav_path=in_wav,
                )
            )

            expected_codecs = {
                CLASSIC_VOICEOVER_MP3_64K: "mp3",
                TBC_VOICEOVER_MP3_64K: "mp3",
                LEGACY_112_MP3_CBR: "mp3",
                LEGACY_243_MP3_CBR: "mp3",
                ARCHIVE_OGG_Q4: "vorbis",
                LOSSLESS_FLAC: "flac",
            }
            for preset, expected_codec in expected_codecs.items():
                with self.subTest(preset_id=preset.preset_id):
                    out_file = ws.root / f"out_{preset.preset_id}.{preset.format}"
                    result = pipeline.master_audio(in_wav, out_file, preset)

                    self.assertTrue(out_file.is_file())
                    self.assertEqual(result.preset_id, preset.preset_id)
                    self.assertEqual(result.preset_hash, preset.preset_hash)
                    self.assertEqual(result.sample_rate_hz, 44100)
                    self.assertEqual(result.channels, 1)
                    self.assertTrue(result.decode_verified)
                    self.assertTrue(verify_decode_back(out_file))

                    probed = probe_audio(out_file)
                    self.assertEqual(probed.codec_name, expected_codec)
                    self.assertEqual(probed.duration_ms, result.duration_ms)

                    assert result.measured_lufs is not None
                    assert result.measured_true_peak_dbtp is not None
                    self.assertGreaterEqual(result.measured_lufs, -17.5)
                    self.assertLessEqual(result.measured_lufs, -14.5)
                    self.assertLessEqual(result.measured_true_peak_dbtp, -1.0)

                    self.assertIsNotNone(result.master_artifact)
                    self.assertIsNotNone(result.delivery_artifact)
                    assert result.master_artifact is not None
                    assert result.delivery_artifact is not None
                    self.assertTrue(
                        store.verify(result.master_artifact.rel_path, result.master_artifact.sha256)
                    )
                    self.assertTrue(
                        store.verify(
                            result.delivery_artifact.rel_path, result.delivery_artifact.sha256
                        )
                    )

    def test_short_clip_and_dead_silence_loudnorm_fallback(self) -> None:
        pipeline = AudioMasteringPipeline()
        provider = SyntheticTTSProvider(sample_rate_hz=44100)

        with temp_dir("wvr_master_short_") as tmp:
            # 90ms clip -> pass 1 loudnorm returns -inf integrated loudness
            short_wav = tmp / "short.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="job-short",
                    text="Hi.",
                    locale="enUS",
                    voice_profile_id="vp-short",
                    output_wav_path=short_wav,
                    fault_inject="truncated_clip",
                )
            )
            short_stats = measure_loudness(short_wav)
            self.assertFalse(short_stats.is_finite)

            short_mp3 = tmp / "short.mp3"
            short_res = pipeline.master_audio(short_wav, short_mp3, CLASSIC_VOICEOVER_MP3_64K)
            self.assertTrue(short_mp3.is_file())
            self.assertTrue(short_res.decode_verified)
            self.assertFalse(short_res.used_two_pass_loudnorm)
            self.assertGreater(short_res.duration_ms, 0)

            # All-zero silence -> must not crash or explode gain
            silent_wav = tmp / "silent.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="job-silent",
                    text="Quiet test clip.",
                    locale="enUS",
                    voice_profile_id="vp-silent",
                    output_wav_path=silent_wav,
                    fault_inject="dead_silence",
                )
            )
            silent_mp3 = tmp / "silent.mp3"
            silent_res = pipeline.master_audio(silent_wav, silent_mp3, CLASSIC_VOICEOVER_MP3_64K)
            self.assertTrue(silent_mp3.is_file())
            self.assertTrue(silent_res.decode_verified)
            self.assertFalse(silent_res.used_two_pass_loudnorm)

    def test_corrupt_container_raises_audio_mastering_error(self) -> None:
        pipeline = AudioMasteringPipeline()
        provider = SyntheticTTSProvider(sample_rate_hz=44100)

        with temp_dir("wvr_master_corrupt_") as tmp:
            corrupt_wav = tmp / "corrupt.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="job-corrupt",
                    text="Corrupt container test.",
                    locale="enUS",
                    voice_profile_id="vp-corrupt",
                    output_wav_path=corrupt_wav,
                    fault_inject="corrupt_container",
                )
            )

            self.assertFalse(verify_decode_back(corrupt_wav))
            with self.assertRaises(AudioMasteringError):
                probe_audio(corrupt_wav)
            with self.assertRaises(AudioMasteringError):
                measure_loudness(corrupt_wav)
            with self.assertRaises(AudioMasteringError):
                pipeline.master_audio(corrupt_wav, tmp / "out.mp3", CLASSIC_VOICEOVER_MP3_64K)


if __name__ == "__main__":
    unittest.main()
