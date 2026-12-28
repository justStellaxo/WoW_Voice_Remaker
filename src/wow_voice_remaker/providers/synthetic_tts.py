"""Pure-Python deterministic 16-bit PCM WAV synthetic TTS provider with fault injection."""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import sys
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from wow_voice_remaker.domain import (
    CapabilitySet,
    DeliveryPlan,
    WorkerError,
    canonical_json,
    sha256_bytes,
    sha256_file,
)
from wow_voice_remaker.providers.contracts import (
    DesignVoiceRequest,
    DesignVoiceResult,
    ExtractPromptRequest,
    ExtractPromptResult,
    SynthesisRequest,
    SynthesisResult,
)

SUPPORTED_SAMPLE_RATES: tuple[int, ...] = (24000, 44100, 48000)
DEFAULT_SAMPLE_RATE_HZ: int = 44100

LEADING_SILENCE_MS: int = 280
TRAILING_SILENCE_MS: int = 350

ACOUSTIC_FAULTS: frozenset[str] = frozenset(
    {
        "clipping",
        "dc_offset",
        "dead_silence",
        "excessive_silence",
        "truncated_clip",
        "runaway_duration",
        "loudness_spike",
        "corrupt_container",
    }
)

_WAVETABLE_SIZE = 4096
_CONTROL_BLOCK_SAMPLES = 64
_PCM16_MAX = 32767
_PCM16_MIN = -32768


@dataclass(frozen=True, slots=True)
class _SpeakerRecipe:
    f0_hz: float
    harmonics: tuple[float, float, float, float]
    noise_level: float
    base_syllable_hz: float
    vibrato_hz: float
    vibrato_depth: float


@dataclass(frozen=True, slots=True)
class _StyleModulation:
    f0_scale: float
    amp_base: float
    syllable_hz_scale: float
    harmonic_upper_scale: float
    vibrato_hz: float
    vibrato_depth: float
    tremolo_hz: float
    tremolo_depth: float
    noise_boost: float
    pause_scale: float


_STYLE_PRESETS: dict[str, _StyleModulation] = {
    "neutral": _StyleModulation(
        f0_scale=1.00,
        amp_base=0.50,
        syllable_hz_scale=1.00,
        harmonic_upper_scale=1.00,
        vibrato_hz=5.0,
        vibrato_depth=0.006,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        noise_boost=0.0,
        pause_scale=1.00,
    ),
    "angry": _StyleModulation(
        f0_scale=1.06,
        amp_base=0.62,
        syllable_hz_scale=1.18,
        harmonic_upper_scale=1.22,
        vibrato_hz=6.0,
        vibrato_depth=0.016,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        noise_boost=0.015,
        pause_scale=0.80,
    ),
    "urgent": _StyleModulation(
        f0_scale=1.04,
        amp_base=0.58,
        syllable_hz_scale=1.22,
        harmonic_upper_scale=1.12,
        vibrato_hz=5.6,
        vibrato_depth=0.010,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        noise_boost=0.008,
        pause_scale=0.72,
    ),
    "sad": _StyleModulation(
        f0_scale=0.94,
        amp_base=0.42,
        syllable_hz_scale=0.82,
        harmonic_upper_scale=0.78,
        vibrato_hz=4.2,
        vibrato_depth=0.010,
        tremolo_hz=3.5,
        tremolo_depth=0.12,
        noise_boost=0.008,
        pause_scale=1.25,
    ),
    "mysterious": _StyleModulation(
        f0_scale=0.96,
        amp_base=0.44,
        syllable_hz_scale=0.85,
        harmonic_upper_scale=0.82,
        vibrato_hz=4.4,
        vibrato_depth=0.009,
        tremolo_hz=4.0,
        tremolo_depth=0.15,
        noise_boost=0.018,
        pause_scale=1.20,
    ),
    "warm": _StyleModulation(
        f0_scale=0.99,
        amp_base=0.50,
        syllable_hz_scale=0.94,
        harmonic_upper_scale=0.65,
        vibrato_hz=4.8,
        vibrato_depth=0.008,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        noise_boost=0.0,
        pause_scale=1.05,
    ),
}


def _unit_float(digest: bytes, offset: int) -> float:
    return int.from_bytes(digest[offset : offset + 4], "big") / 0xFFFFFFFF


def _derive_speaker_recipe(
    voice_profile_id: str,
    archetype_hints: dict[str, str] | None = None,
) -> _SpeakerRecipe:
    hints = {
        str(k).strip().lower(): str(v).strip().lower() for k, v in (archetype_hints or {}).items()
    }
    key_payload = canonical_json({"voice_profile_id": voice_profile_id, "archetype_hints": hints})
    digest = hashlib.sha256(key_payload.encode("utf-8")).digest()

    u_pitch = _unit_float(digest, 0)
    u_h2 = _unit_float(digest, 4)
    u_h3 = _unit_float(digest, 8)
    u_h4 = _unit_float(digest, 12)
    u_noise = _unit_float(digest, 16)
    u_syl = _unit_float(digest, 20)
    u_vib = _unit_float(digest, 24)

    pitch_hint = hints.get("pitch", "")
    if pitch_hint == "low":
        f0_hz = 100.0 + u_pitch * 35.0
    elif pitch_hint in ("mid", "medium"):
        f0_hz = 150.0 + u_pitch * 60.0
    elif pitch_hint == "high":
        f0_hz = 220.0 + u_pitch * 80.0
    else:
        f0_hz = 95.0 + u_pitch * 215.0

    texture_hint = hints.get("texture", "")
    if texture_hint == "smooth":
        w2 = 0.18 + 0.06 * u_h2
        w3 = 0.05 + 0.04 * u_h3
        w4 = 0.015 + 0.02 * u_h4
        noise_level = 0.008 + 0.006 * u_noise
    elif texture_hint == "rough":
        w2 = 0.28 + 0.06 * u_h2
        w3 = 0.14 + 0.04 * u_h3
        w4 = 0.06 + 0.025 * u_h4
        noise_level = 0.032 + 0.016 * u_noise
    elif texture_hint == "breathy":
        w2 = 0.16 + 0.06 * u_h2
        w3 = 0.05 + 0.04 * u_h3
        w4 = 0.015 + 0.015 * u_h4
        noise_level = 0.050 + 0.022 * u_noise
    elif texture_hint == "resonant":
        w2 = 0.26 + 0.06 * u_h2
        w3 = 0.12 + 0.04 * u_h3
        w4 = 0.045 + 0.02 * u_h4
        noise_level = 0.012 + 0.008 * u_noise
    else:
        w2 = 0.18 + 0.14 * u_h2
        w3 = 0.06 + 0.10 * u_h3
        w4 = 0.02 + 0.05 * u_h4
        noise_level = 0.010 + 0.030 * u_noise

    return _SpeakerRecipe(
        f0_hz=f0_hz,
        harmonics=(1.0, w2, w3, w4),
        noise_level=noise_level,
        base_syllable_hz=4.4 + 1.2 * u_syl,
        vibrato_hz=4.5 + 1.2 * u_vib,
        vibrato_depth=0.005 + 0.005 * u_vib,
    )


def _build_wavetable(
    harmonics: tuple[float, float, float, float], upper_scale: float
) -> list[float]:
    w1, w2, w3, w4 = (
        harmonics[0],
        min(0.35, harmonics[1] * upper_scale),
        min(0.18, harmonics[2] * upper_scale),
        min(0.08, harmonics[3] * upper_scale),
    )
    two_pi = 2.0 * math.pi
    table = [0.0] * _WAVETABLE_SIZE
    peak = 0.0
    for idx in range(_WAVETABLE_SIZE):
        theta = (two_pi * idx) / _WAVETABLE_SIZE
        val = (
            w1 * math.sin(theta)
            + w2 * math.sin(2.0 * theta)
            + w3 * math.sin(3.0 * theta)
            + w4 * math.sin(4.0 * theta)
        )
        table[idx] = val
        abs_val = abs(val)
        if abs_val > peak:
            peak = abs_val
    inv_peak = 1.0 / peak if peak > 0.0 else 1.0
    return [v * inv_peak for v in table]


def _extract_pause_windows(
    clean_text: str,
    speech_duration_s: float,
    pause_scale: float,
) -> list[tuple[float, float]]:
    """Map punctuation marks inside text to brief deterministic dip windows in seconds."""
    n = len(clean_text)
    if n < 4:
        return []
    windows: list[tuple[float, float]] = []
    for idx, ch in enumerate(clean_text[:-1]):
        if ch in ",;:":
            half_w = 0.025 * pause_scale
        elif ch in ".!?\n":
            half_w = 0.045 * pause_scale
        else:
            continue
        center_s = ((idx + 1) / n) * speech_duration_s
        start_s = max(0.03, center_s - half_w)
        end_s = min(speech_duration_s - 0.03, center_s + half_w)
        if end_s > start_s:
            windows.append((start_s, end_s))
    return windows


def _compute_speech_duration_s(text: str, pace: float) -> float:
    clean_text = " ".join(text.split())
    clamped_pace = max(0.4, min(2.5, float(pace)))
    base_s = len(clean_text) / (15.0 * clamped_pace)
    return max(0.45, base_s)


def _clamp_pcm16(value: float) -> int:
    iv = int(round(value))
    if iv > _PCM16_MAX:
        return _PCM16_MAX
    if iv < _PCM16_MIN:
        return _PCM16_MIN
    return iv


def _write_wav_atomic(path: Path, sample_rate_hz: int, samples: array.array) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = samples
    if sys.byteorder == "big":
        pcm = array.array("h", samples)
        pcm.byteswap()
    tmp_path = path.parent / f".tmp-{uuid.uuid4().hex}-{path.name}"
    try:
        with wave.open(str(tmp_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate_hz)
            wav.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def _write_bytes_atomic(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp-{uuid.uuid4().hex}-{path.name}"
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return sha256_bytes(payload)


def _generate_speech_samples(
    *,
    sample_rate_hz: int,
    speech_duration_s: float,
    clean_text: str,
    recipe: _SpeakerRecipe,
    style: _StyleModulation,
    energy: float,
    seed_digest: bytes,
    fault_inject: str | None,
) -> array.array:
    n_samples = max(1, int(round(speech_duration_s * sample_rate_hz)))
    if fault_inject == "dead_silence":
        return array.array("h", [0]) * n_samples

    # For runaway_duration, synthesize a 2.0s speech cycle and tile cleanly so 38s runs fast.
    if fault_inject == "runaway_duration" and speech_duration_s > 4.0:
        cycle_samples = _generate_speech_samples(
            sample_rate_hz=sample_rate_hz,
            speech_duration_s=2.0,
            clean_text=clean_text or "Long synthetic speech cycle for runaway duration check.",
            recipe=recipe,
            style=style,
            energy=energy,
            seed_digest=seed_digest,
            fault_inject=None,
        )
        out = array.array("h")
        while len(out) < n_samples:
            remaining = n_samples - len(out)
            if remaining >= len(cycle_samples):
                out.extend(cycle_samples)
            else:
                out.extend(cycle_samples[:remaining])
        return out

    wavetable = _build_wavetable(recipe.harmonics, style.harmonic_upper_scale)
    two_pi = 2.0 * math.pi

    # Deterministic seed micro-variation while preserving core f0 identity
    u_phase = _unit_float(seed_digest, 0)
    u_syl_phase = _unit_float(seed_digest, 4)
    u_f0_micro = (_unit_float(seed_digest, 8) - 0.5) * 0.015  # +/- 0.75%

    clamped_energy = max(0.0, min(1.0, float(energy)))
    amp_scale = style.amp_base * (0.82 + 0.36 * clamped_energy)
    amp_scale = min(0.76, max(0.20, amp_scale))

    if fault_inject == "clipping":
        amp_scale *= 4.0

    base_f0 = recipe.f0_hz * style.f0_scale * (1.0 + u_f0_micro)
    syl_hz = max(3.5, min(6.5, recipe.base_syllable_hz * style.syllable_hz_scale))
    vib_hz = style.vibrato_hz if style.vibrato_hz > 0.0 else recipe.vibrato_hz
    vib_depth = max(recipe.vibrato_depth, style.vibrato_depth)
    noise_level = min(0.08, recipe.noise_level + style.noise_boost)

    pause_windows = _extract_pause_windows(clean_text, speech_duration_s, style.pause_scale)
    attack_s = min(0.015, speech_duration_s * 0.15)
    release_s = min(0.020, speech_duration_s * 0.20)

    # Deterministic LCG PRNG seeded from SHA-256 digest for breathiness noise
    rng_state = int.from_bytes(seed_digest[12:20], "big") or 0x9E3779B97F4A7C15
    lp_noise = 0.0

    phase = u_phase * _WAVETABLE_SIZE
    syl_phase = u_syl_phase * two_pi
    inv_sr = 1.0 / sample_rate_hz
    table_mask = _WAVETABLE_SIZE - 1

    samples = array.array("h", [0]) * n_samples
    dc_bias = 5800.0 if fault_inject == "dc_offset" else 0.0
    is_loudness_spike = fault_inject == "loudness_spike"
    is_excessive_silence = fault_inject == "excessive_silence"

    pause_idx = 0
    num_pauses = len(pause_windows)

    for block_start in range(0, n_samples, _CONTROL_BLOCK_SAMPLES):
        block_end = min(n_samples, block_start + _CONTROL_BLOCK_SAMPLES)
        t_mid = (block_start + 0.5 * (block_end - block_start)) * inv_sr

        if is_excessive_silence:
            # 160ms burst every 1000ms -> ~84% silence inside speech window
            if (t_mid % 1.0) >= 0.16:
                continue

        # Pitch contour: gentle declination + vibrato
        declination = (
            1.0
            + 0.025 * math.sin(two_pi * 0.45 * t_mid)
            - 0.04 * (t_mid / max(speech_duration_s, 0.1))
        )
        vibrato = 1.0 + vib_depth * math.sin(two_pi * vib_hz * t_mid)
        inst_f0 = max(60.0, base_f0 * declination * vibrato)
        phase_step = (inst_f0 * _WAVETABLE_SIZE) * inv_sr

        if is_loudness_spike:
            # Extreme raw RMS (~-1.8 dBFS) square-like burst
            spike_amp = 27800.0
            for idx in range(block_start, block_end):
                sample_raw = wavetable[int(phase) & table_mask]
                phase += phase_step
                shaped = math.tanh(12.0 * sample_raw)
                samples[idx] = _clamp_pcm16(shaped * spike_amp)
            continue

        # Syllabic envelope (keeps speech active while clearly modulated)
        env = 0.62 + 0.38 * (0.5 + 0.5 * math.sin(two_pi * syl_hz * t_mid + syl_phase))
        if style.tremolo_depth > 0.0 and style.tremolo_hz > 0.0:
            tremolo_wave = 0.5 + 0.5 * math.sin(two_pi * style.tremolo_hz * t_mid)
            env *= 1.0 - style.tremolo_depth * tremolo_wave

        # Punctuation dip windows
        while pause_idx < num_pauses and pause_windows[pause_idx][1] < t_mid:
            pause_idx += 1
        if pause_idx < num_pauses:
            p_start, p_end = pause_windows[pause_idx]
            if p_start <= t_mid <= p_end:
                env *= 0.08

        # Attack / release ramps
        if t_mid < attack_s and attack_s > 0.0:
            env *= t_mid / attack_s
        elif t_mid > (speech_duration_s - release_s) and release_s > 0.0:
            rem = max(0.0, speech_duration_s - t_mid)
            env *= rem / release_s

        gain = amp_scale * env * _PCM16_MAX
        noise_gain = noise_level * gain

        for idx in range(block_start, block_end):
            tone = wavetable[int(phase) & table_mask]
            phase += phase_step

            # Fast deterministic LCG noise -> 1-pole low-pass for breathiness without ZCR corruption
            rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            white = ((rng_state >> 33) / 0x7FFFFFFF) - 1.0
            lp_noise = 0.85 * lp_noise + 0.15 * white

            val = tone * gain + lp_noise * noise_gain + dc_bias
            samples[idx] = _clamp_pcm16(val)

    return samples


class SyntheticTTSProvider:
    """Deterministic pure-Python PCM WAV TTS provider for CPU-only testing and CI."""

    def __init__(
        self,
        *,
        provider_id: str = "synthetic-tts-local",
        model_revision: str = "synthetic-v1",
        sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
        reusable_prompt_extraction: bool = False,
        leading_silence_ms: int = LEADING_SILENCE_MS,
        trailing_silence_ms: int = TRAILING_SILENCE_MS,
    ) -> None:
        if sample_rate_hz not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                f"Unsupported sample_rate_hz={sample_rate_hz}; "
                f"expected one of {SUPPORTED_SAMPLE_RATES}"
            )
        self._provider_id = provider_id
        self._model_revision = model_revision
        self._sample_rate_hz = sample_rate_hz
        self._reusable_prompt_extraction = reusable_prompt_extraction
        self._leading_silence_ms = max(0, int(leading_silence_ms))
        self._trailing_silence_ms = max(0, int(trailing_silence_ms))

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    def capabilities(self) -> CapabilitySet:
        return CapabilitySet(
            voice_cloning=True,
            voice_design=True,
            reusable_prompt_extraction=self._reusable_prompt_extraction,
            instruction_style_control=True,
            multilingual_synthesis=True,
            batch_generation=True,
            streaming=False,
            pronunciation_controls=False,
            deterministic_seed=True,
            supported_languages=("enUS", "deDE", "frFR", "esES"),
            native_sample_rate_hz=self._sample_rate_hz,
            disclosures=(),
        )

    def estimate_speaker_f0_hz(
        self,
        voice_profile_id: str,
        archetype_hints: dict[str, str] | None = None,
    ) -> float:
        """Expose deterministic base f0 for introspection and verification."""
        return _derive_speaker_recipe(voice_profile_id, archetype_hints).f0_hz

    def synthesize(
        self,
        request: SynthesisRequest,
        *,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> SynthesisResult:
        started = time.monotonic()
        fault = request.fault_inject
        if fault is not None and fault not in ACOUSTIC_FAULTS:
            raise WorkerError(
                "E_INVALID_PARAMS",
                f"Unsupported acoustic fault_inject: {fault!r}",
                retryable=False,
                details={"fault_inject": fault},
            )

        output_path = Path(request.output_wav_path)
        warnings: list[str] = []

        if fault == "corrupt_container":
            warnings.append("fault_inject:corrupt_container")
            digest = _write_bytes_atomic(output_path, b"RIFF\x00\x00BAD")
            return SynthesisResult(
                output_wav_path=output_path,
                sha256=digest,
                sample_rate_hz=self._sample_rate_hz,
                channels=1,
                duration_ms=0,
                rtf=0.0,
                peak_vram_mb=0,
                warnings=tuple(warnings),
            )

        if fault is not None:
            warnings.append(f"fault_inject:{fault}")

        if progress_callback is not None:
            progress_callback(10, "preparing")

        clean_text = " ".join(request.text.split())
        delivery = request.delivery
        recipe = _derive_speaker_recipe(request.voice_profile_id, request.archetype_hints)
        style_key = delivery.style.strip().lower()
        style = _STYLE_PRESETS.get(style_key, _STYLE_PRESETS["neutral"])

        seed_payload = canonical_json(
            {
                "voice_profile_id": request.voice_profile_id,
                "text": request.text,
                "locale": request.locale,
                "delivery": delivery.to_dict(),
                "seed": request.seed,
                "archetype_hints": dict(sorted(request.archetype_hints.items())),
                "sample_rate_hz": self._sample_rate_hz,
            }
        )
        seed_digest = hashlib.sha256(seed_payload.encode("utf-8")).digest()

        if fault == "truncated_clip":
            speech_duration_s = 0.090
            lead_ms = 0
            trail_ms = 0
        elif fault == "runaway_duration":
            speech_duration_s = 38.0
            lead_ms = 0
            trail_ms = 0
        elif fault == "loudness_spike":
            speech_duration_s = _compute_speech_duration_s(clean_text, delivery.pace)
            lead_ms = 20
            trail_ms = 20
        elif fault == "excessive_silence":
            speech_duration_s = max(2.0, _compute_speech_duration_s(clean_text, delivery.pace))
            lead_ms = self._leading_silence_ms
            trail_ms = self._trailing_silence_ms
        else:
            speech_duration_s = _compute_speech_duration_s(clean_text, delivery.pace)
            lead_ms = self._leading_silence_ms
            trail_ms = self._trailing_silence_ms

        speech_pcm = _generate_speech_samples(
            sample_rate_hz=self._sample_rate_hz,
            speech_duration_s=speech_duration_s,
            clean_text=clean_text,
            recipe=recipe,
            style=style,
            energy=delivery.energy,
            seed_digest=seed_digest,
            fault_inject=fault,
        )

        if progress_callback is not None:
            progress_callback(75, "encoding_wav")

        lead_samples = int(round((lead_ms / 1000.0) * self._sample_rate_hz))
        trail_samples = int(round((trail_ms / 1000.0) * self._sample_rate_hz))
        pad_val = 5800 if fault == "dc_offset" else 0

        full_pcm = array.array("h")
        if lead_samples > 0:
            full_pcm.extend(array.array("h", [pad_val]) * lead_samples)
        full_pcm.extend(speech_pcm)
        if trail_samples > 0:
            full_pcm.extend(array.array("h", [pad_val]) * trail_samples)

        digest = _write_wav_atomic(output_path, self._sample_rate_hz, full_pcm)
        duration_ms = int(round((len(full_pcm) / self._sample_rate_hz) * 1000.0))
        elapsed = max(0.0, time.monotonic() - started)
        rtf = round(elapsed / max(duration_ms / 1000.0, 0.001), 4)

        if progress_callback is not None:
            progress_callback(100, "complete")

        return SynthesisResult(
            output_wav_path=output_path,
            sha256=digest,
            sample_rate_hz=self._sample_rate_hz,
            channels=1,
            duration_ms=duration_ms,
            rtf=rtf,
            peak_vram_mb=0,
            warnings=tuple(warnings),
        )

    def design_voice(self, request: DesignVoiceRequest) -> DesignVoiceResult:
        if not request.description.strip():
            raise WorkerError(
                "E_INVALID_PARAMS",
                "Voice design description must be non-empty",
                retryable=False,
            )
        audition_text = request.audition_text.strip() or (
            "Greetings, traveler. Stand firm, for dark tidings gather beyond the ridge."
        )
        derived_hints = dict(request.archetype_hints)
        desc_lower = request.description.lower()
        if "pitch" not in derived_hints:
            low_tokens = ("deep", "low", "baritone", "bass", "booming", "gravelly")
            high_tokens = ("high", "bright", "soprano", "light", "youthful")
            if any(tok in desc_lower for tok in low_tokens):
                derived_hints["pitch"] = "low"
            elif any(tok in desc_lower for tok in high_tokens):
                derived_hints["pitch"] = "high"
            else:
                derived_hints["pitch"] = "mid"
        if "texture" not in derived_hints:
            if any(tok in desc_lower for tok in ("gravelly", "rough", "raspy", "weathered")):
                derived_hints["texture"] = "rough"
            elif any(tok in desc_lower for tok in ("breathy", "whisper", "airy")):
                derived_hints["texture"] = "breathy"
            elif any(tok in desc_lower for tok in ("resonant", "commanding", "rich")):
                derived_hints["texture"] = "resonant"
            else:
                derived_hints["texture"] = "smooth"

        desc_digest = hashlib.sha256(request.description.strip().encode("utf-8")).hexdigest()[:16]
        profile_key = f"voice-design:{desc_digest}"
        synth_req = SynthesisRequest(
            job_id=request.request_id,
            text=audition_text,
            locale=request.locale,
            voice_profile_id=profile_key,
            output_wav_path=Path(request.output_wav_path),
            delivery=DeliveryPlan(
                style="neutral", pace=1.0, energy=0.55, instruction=request.description
            ),
            seed=request.seed,
            archetype_hints=derived_hints,
        )
        result = self.synthesize(synth_req)
        return DesignVoiceResult(
            output_wav_path=result.output_wav_path,
            sha256=result.sha256,
            sample_rate_hz=result.sample_rate_hz,
            duration_ms=result.duration_ms,
            reusable_prompt_path=None,
        )

    def extract_prompt(self, request: ExtractPromptRequest) -> ExtractPromptResult:
        if not self._reusable_prompt_extraction:
            raise WorkerError(
                "E_UNSUPPORTED_CAPABILITY",
                f"Provider {self._provider_id!r} does not support reusable prompt extraction",
                retryable=False,
                details={"capability": "reusable_prompt_extraction"},
            )
        ref_path = Path(request.reference_audio_path)
        if not ref_path.is_file():
            raise WorkerError(
                "E_INVALID_PARAMS",
                f"Reference audio file does not exist: {ref_path}",
                retryable=False,
            )
        ref_sha = sha256_file(ref_path)
        prompt_doc = {
            "format_version": "1",
            "provider_id": self._provider_id,
            "model_revision": self._model_revision,
            "reference_audio_sha256": ref_sha,
            "reference_transcript": request.reference_transcript,
            "sample_rate_hz": self._sample_rate_hz,
        }
        payload = (json.dumps(prompt_doc, sort_keys=True, indent=2) + "\n").encode("utf-8")
        out_path = Path(request.output_prompt_path)
        prompt_sha = _write_bytes_atomic(out_path, payload)
        return ExtractPromptResult(
            reusable_prompt_path=out_path,
            sha256=prompt_sha,
            format_version="1",
        )
