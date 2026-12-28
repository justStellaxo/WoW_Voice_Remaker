"""Layer 3 tests for pure-Python SyntheticTTSProvider and all 8 injectable acoustic faults."""

from __future__ import annotations

import array
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from wow_voice_remaker.domain import DeliveryPlan, WorkerError, sha256_file
from wow_voice_remaker.providers.contracts import (
    DesignVoiceRequest,
    ExtractPromptRequest,
    SynthesisRequest,
    TTSProvider,
)
from wow_voice_remaker.providers.synthetic_tts import (
    ACOUSTIC_FAULTS,
    LEADING_SILENCE_MS,
    SUPPORTED_SAMPLE_RATES,
    TRAILING_SILENCE_MS,
    SyntheticTTSProvider,
)


def _read_pcm16_mono(path: Path) -> tuple[int, array.array]:
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        sr = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    return sr, samples


def _estimate_zcr_f0_hz(samples: array.array, sample_rate_hz: int, trim_ms: int = 400) -> float:
    trim = int((trim_ms / 1000.0) * sample_rate_hz)
    core = samples[trim : max(trim + 1, len(samples) - trim)]
    crossings = 0
    for idx in range(1, len(core)):
        if (core[idx - 1] < 0 <= core[idx]) or (core[idx - 1] >= 0 > core[idx]):
            crossings += 1
    duration_s = len(core) / sample_rate_hz
    return (crossings / 2.0) / max(duration_s, 1e-6)


class TestSyntheticTTSProvider(unittest.TestCase):
    def test_protocol_and_determinism(self) -> None:
        p1 = SyntheticTTSProvider()
        p2 = SyntheticTTSProvider()
        self.assertIsInstance(p1, TTSProvider)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            req_a = SynthesisRequest(
                job_id="det-1",
                text="Hold the northern gate, traveler, before dusk falls!",
                locale="enUS",
                voice_profile_id="marshal-aldric-v1",
                output_wav_path=root / "a.wav",
                delivery=DeliveryPlan(style="urgent", pace=1.05, energy=0.65),
                seed=1337,
                archetype_hints={"pitch": "low", "texture": "rough"},
            )
            req_b = SynthesisRequest(
                job_id="det-2",
                text="Hold the northern gate, traveler, before dusk falls!",
                locale="enUS",
                voice_profile_id="marshal-aldric-v1",
                output_wav_path=root / "b.wav",
                delivery=DeliveryPlan(style="urgent", pace=1.05, energy=0.65),
                seed=1337,
                archetype_hints={"pitch": "low", "texture": "rough"},
            )
            req_other_seed = SynthesisRequest(
                job_id="det-3",
                text="Hold the northern gate, traveler, before dusk falls!",
                locale="enUS",
                voice_profile_id="marshal-aldric-v1",
                output_wav_path=root / "c.wav",
                delivery=DeliveryPlan(style="urgent", pace=1.05, energy=0.65),
                seed=9999,
                archetype_hints={"pitch": "low", "texture": "rough"},
            )

            res_a = p1.synthesize(req_a)
            res_b = p2.synthesize(req_b)
            res_c = p1.synthesize(req_other_seed)

            self.assertEqual(res_a.sha256, res_b.sha256)
            self.assertEqual((root / "a.wav").read_bytes(), (root / "b.wav").read_bytes())
            self.assertNotEqual(res_a.sha256, res_c.sha256)
            self.assertEqual(res_a.duration_ms, res_c.duration_ms)

    def test_distinct_speaker_pitch_bands_and_silence_padding(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        text = "The lantern keepers watch the misty causeway until dawn breaks over the valley."

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            measured_f0: dict[str, float] = {}
            for band, expected_range in (
                ("low", (95.0, 145.0)),
                ("mid", (142.0, 222.0)),
                ("high", (205.0, 315.0)),
            ):
                wav_path = root / f"{band}.wav"
                provider.synthesize(
                    SynthesisRequest(
                        job_id=f"pitch-{band}",
                        text=text,
                        locale="enUS",
                        voice_profile_id=f"speaker-{band}",
                        output_wav_path=wav_path,
                        archetype_hints={"pitch": band, "texture": "smooth"},
                        seed=7,
                    )
                )
                sr, samples = _read_pcm16_mono(wav_path)
                self.assertEqual(sr, 44100)

                # Verify 280ms leading and 350ms trailing silence padding
                lead_n = int((LEADING_SILENCE_MS / 1000.0) * sr)
                trail_n = int((TRAILING_SILENCE_MS / 1000.0) * sr)
                self.assertTrue(all(s == 0 for s in samples[: lead_n - 5]))
                self.assertTrue(all(s == 0 for s in samples[-(trail_n - 5) :]))

                f0 = _estimate_zcr_f0_hz(samples, sr)
                measured_f0[band] = f0
                self.assertGreaterEqual(f0, expected_range[0], f"{band} f0={f0}")
                self.assertLessEqual(f0, expected_range[1], f"{band} f0={f0}")

            self.assertLess(measured_f0["low"], measured_f0["mid"])
            self.assertLess(measured_f0["mid"], measured_f0["high"])

    def test_delivery_styles_pace_and_short_greeting_minimum(self) -> None:
        provider = SyntheticTTSProvider()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Short greeting enforces >= 450 ms speech + 280 ms lead + 350 ms tail = 1080 ms
            short_res = provider.synthesize(
                SynthesisRequest(
                    job_id="short",
                    text="Hail!",
                    locale="enUS",
                    voice_profile_id="vp-greet",
                    output_wav_path=root / "short.wav",
                )
            )
            self.assertGreaterEqual(
                short_res.duration_ms,
                450 + LEADING_SILENCE_MS + TRAILING_SILENCE_MS - 5,
            )

            # Faster pace produces shorter duration than slower pace
            long_text = "Bring word to the citadel that the northern banners have assembled."
            slow = provider.synthesize(
                SynthesisRequest(
                    job_id="slow",
                    text=long_text,
                    locale="enUS",
                    voice_profile_id="vp-pace",
                    output_wav_path=root / "slow.wav",
                    delivery=DeliveryPlan(style="sad", pace=0.75, energy=0.35),
                )
            )
            fast = provider.synthesize(
                SynthesisRequest(
                    job_id="fast",
                    text=long_text,
                    locale="enUS",
                    voice_profile_id="vp-pace",
                    output_wav_path=root / "fast.wav",
                    delivery=DeliveryPlan(style="angry", pace=1.40, energy=0.85),
                )
            )
            self.assertGreater(slow.duration_ms, fast.duration_ms)

            # Verify all documented delivery styles and textures synthesize cleanly
            for style in ("neutral", "angry", "urgent", "sad", "mysterious", "warm"):
                for texture in ("smooth", "rough", "breathy", "resonant"):
                    out = root / f"{style}_{texture}.wav"
                    res = provider.synthesize(
                        SynthesisRequest(
                            job_id=f"{style}-{texture}",
                            text="May your blade stay keen, wanderer.",
                            locale="enUS",
                            voice_profile_id=f"vp-{style}-{texture}",
                            output_wav_path=out,
                            delivery=DeliveryPlan(style=style),
                            archetype_hints={"texture": texture},
                        )
                    )
                    self.assertTrue(out.is_file())
                    self.assertEqual(res.sha256, sha256_file(out))

    def test_multi_sample_rates_supported_and_invalid_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rate in SUPPORTED_SAMPLE_RATES:
                provider = SyntheticTTSProvider(sample_rate_hz=rate)
                self.assertEqual(provider.capabilities().native_sample_rate_hz, rate)
                out = root / f"rate_{rate}.wav"
                res = provider.synthesize(
                    SynthesisRequest(
                        job_id=f"rate-{rate}",
                        text="Testing multi-rate WAV generation.",
                        locale="enUS",
                        voice_profile_id="vp-rate",
                        output_wav_path=out,
                    )
                )
                sr, _ = _read_pcm16_mono(out)
                self.assertEqual(sr, rate)
                self.assertEqual(res.sample_rate_hz, rate)

        with self.assertRaises(ValueError):
            SyntheticTTSProvider(sample_rate_hz=16000)

    def test_all_8_injectable_acoustic_faults(self) -> None:
        self.assertEqual(len(ACOUSTIC_FAULTS), 8)
        provider = SyntheticTTSProvider(sample_rate_hz=24000)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. clipping (>5% clipped samples)
            p_clip = root / "clip.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-clip",
                    text="Stand aside before the forge erupts in flame!",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_clip,
                    fault_inject="clipping",
                )
            )
            _, clip_samples = _read_pcm16_mono(p_clip)
            clipped_ratio = sum(
                1 for s in clip_samples if s >= 32767 or s <= -32768
            ) / len(clip_samples)
            self.assertGreater(clipped_ratio, 0.05)

            # 2. dc_offset (~+5800 bias)
            p_dc = root / "dc.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-dc",
                    text="Listen closely to the hum beneath the stones.",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_dc,
                    fault_inject="dc_offset",
                )
            )
            _, dc_samples = _read_pcm16_mono(p_dc)
            mean_val = sum(dc_samples) / len(dc_samples)
            self.assertGreater(mean_val, 5000.0)

            # 3. dead_silence (all zeros)
            p_dead = root / "dead.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-dead",
                    text="Not a whisper escapes the vault.",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_dead,
                    fault_inject="dead_silence",
                )
            )
            _, dead_samples = _read_pcm16_mono(p_dead)
            self.assertTrue(all(s == 0 for s in dead_samples))

            # 4. excessive_silence (>75% silent)
            p_sil = root / "excess_silence.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-sil",
                    text="Long pauses interrupt every single word in this message.",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_sil,
                    fault_inject="excessive_silence",
                )
            )
            _, sil_samples = _read_pcm16_mono(p_sil)
            silent_ratio = sum(1 for s in sil_samples if abs(s) < 16) / len(sil_samples)
            self.assertGreater(silent_ratio, 0.75)
            self.assertTrue(any(abs(s) > 1000 for s in sil_samples))

            # 5. truncated_clip (~90 ms for a 150-char text)
            p_trunc = root / "trunc.wav"
            res_trunc = provider.synthesize(
                SynthesisRequest(
                    job_id="f-trunc",
                    text="A" * 150,
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_trunc,
                    fault_inject="truncated_clip",
                )
            )
            self.assertEqual(res_trunc.duration_ms, 90)

            # 6. runaway_duration (38 seconds for 3-word greeting)
            p_run = root / "runaway.wav"
            res_run = provider.synthesize(
                SynthesisRequest(
                    job_id="f-run",
                    text="Well met traveler",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_run,
                    fault_inject="runaway_duration",
                )
            )
            self.assertEqual(res_run.duration_ms, 38000)

            # 7. loudness_spike (~-2 dBFS raw RMS)
            p_loud = root / "loud.wav"
            provider.synthesize(
                SynthesisRequest(
                    job_id="f-loud",
                    text="Sound the alarm across the harbor walls!",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_loud,
                    fault_inject="loudness_spike",
                )
            )
            _, loud_samples = _read_pcm16_mono(p_loud)
            rms = math.sqrt(sum(s * s for s in loud_samples) / len(loud_samples)) / 32768.0
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
            self.assertGreater(rms_dbfs, -3.5)

            # 8. corrupt_container
            p_corrupt = root / "corrupt.wav"
            res_corrupt = provider.synthesize(
                SynthesisRequest(
                    job_id="f-corrupt",
                    text="Corrupted container test.",
                    locale="enUS",
                    voice_profile_id="vp-f",
                    output_wav_path=p_corrupt,
                    fault_inject="corrupt_container",
                )
            )
            self.assertEqual(p_corrupt.read_bytes(), b"RIFF\x00\x00BAD")
            self.assertEqual(res_corrupt.duration_ms, 0)
            with self.assertRaises(wave.Error):
                wave.open(str(p_corrupt), "rb")

            # Unknown fault rejected
            with self.assertRaises(WorkerError) as bad_fault:
                provider.synthesize(
                    SynthesisRequest(
                        job_id="f-bad",
                        text="Invalid fault test.",
                        locale="enUS",
                        voice_profile_id="vp-f",
                        output_wav_path=root / "bad.wav",
                        fault_inject="unknown_fault_xyz",
                    )
                )
            self.assertEqual(bad_fault.exception.code, "E_INVALID_PARAMS")

    def test_design_voice_and_extract_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_provider = SyntheticTTSProvider(reusable_prompt_extraction=False)
            ref_wav = root / "designed_ref.wav"
            d_res = default_provider.design_voice(
                DesignVoiceRequest(
                    request_id="dv-1",
                    description="Deep booming dwarven runesmith with rough weathered tone",
                    audition_text="Hammer and hearth keep the mountain strong.",
                    locale="enUS",
                    output_wav_path=ref_wav,
                    seed=12,
                )
            )
            self.assertTrue(ref_wav.is_file())
            self.assertEqual(d_res.sha256, sha256_file(ref_wav))

            with self.assertRaises(WorkerError) as unsupported:
                default_provider.extract_prompt(
                    ExtractPromptRequest(
                        reference_audio_path=ref_wav,
                        reference_transcript="Hammer and hearth.",
                        output_prompt_path=root / "prompt.json",
                    )
                )
            self.assertEqual(unsupported.exception.code, "E_UNSUPPORTED_CAPABILITY")

            prompt_provider = SyntheticTTSProvider(reusable_prompt_extraction=True)
            prompt_path = root / "prompt.json"
            p_res = prompt_provider.extract_prompt(
                ExtractPromptRequest(
                    reference_audio_path=ref_wav,
                    reference_transcript="Hammer and hearth.",
                    output_prompt_path=prompt_path,
                )
            )
            self.assertTrue(prompt_path.is_file())
            self.assertEqual(p_res.sha256, sha256_file(prompt_path))
            self.assertEqual(p_res.format_version, "1")


if __name__ == "__main__":
    unittest.main()
