"""Pure-Python PCM WAV inspection and acoustic signal statistics (zero audioop)."""

from __future__ import annotations

import array
import math
import struct
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.domain import AudioMasteringError

_WINDOW_SECONDS = 0.020  # 20 ms activity analysis window


@dataclass(frozen=True, slots=True)
class PCMStats:
    """Acoustic statistics extracted directly from an uncompressed PCM WAV file."""

    sample_rate_hz: int
    channels: int
    sample_width: int
    num_frames: int
    duration_ms: int
    peak_abs: float
    peak_dbfs: float
    rms_dbfs: float
    clipped_samples: int
    clipped_ratio: float
    dc_offset: float
    active_ratio: float
    silence_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "sample_width": self.sample_width,
            "num_frames": self.num_frames,
            "duration_ms": self.duration_ms,
            "peak_abs": self.peak_abs,
            "peak_dbfs": self.peak_dbfs if math.isfinite(self.peak_dbfs) else None,
            "rms_dbfs": self.rms_dbfs if math.isfinite(self.rms_dbfs) else None,
            "clipped_samples": self.clipped_samples,
            "clipped_ratio": self.clipped_ratio,
            "dc_offset": self.dc_offset,
            "active_ratio": self.active_ratio,
            "silence_ratio": self.silence_ratio,
        }


def _decode_pcm_samples(raw_bytes: bytes, sample_width: int) -> tuple[array.array, float, int, int]:
    """Decode little-endian PCM bytes into signed integers plus (full_scale, max_pos, min_neg)."""
    if sample_width == 2:
        if len(raw_bytes) % 2 != 0:
            raise AudioMasteringError("Truncated 16-bit PCM frame payload in WAV file")
        samples = array.array("h")
        samples.frombytes(raw_bytes)
        if sys.byteorder == "big":
            samples.byteswap()
        return samples, 32768.0, 32767, -32768

    if sample_width == 1:
        # 8-bit WAV PCM is unsigned [0, 255] centered at 128
        samples = array.array("h", (b - 128 for b in raw_bytes))
        return samples, 128.0, 127, -128

    if sample_width == 3:
        if len(raw_bytes) % 3 != 0:
            raise AudioMasteringError("Truncated 24-bit PCM frame payload in WAV file")
        samples = array.array("i")
        unpack_from = struct.unpack_from
        for offset in range(0, len(raw_bytes), 3):
            b0, b1, b2 = unpack_from("<BBB", raw_bytes, offset)
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val)
        return samples, 8388608.0, 8388607, -8388608

    if sample_width == 4:
        if len(raw_bytes) % 4 != 0:
            raise AudioMasteringError("Truncated 32-bit PCM frame payload in WAV file")
        samples = array.array("i")
        samples.frombytes(raw_bytes)
        if sys.byteorder == "big":
            samples.byteswap()
        return samples, 2147483648.0, 2147483647, -2147483648

    raise AudioMasteringError(f"Unsupported PCM sample width: {sample_width} bytes")


def analyze_wav_pcm(
    path: Path | str,
    silence_threshold_dbfs: float = -45.0,
) -> PCMStats:
    """Inspect a PCM WAV file in pure Python and compute signal health statistics."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise AudioMasteringError(f"WAV file not found: {wav_path}")

    try:
        with wave.open(str(wav_path), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate_hz = wav.getframerate()
            declared_frames = wav.getnframes()
            comp_type = wav.getcomptype()
            raw_bytes = wav.readframes(declared_frames)
    except (wave.Error, EOFError, OSError, struct.error) as exc:
        raise AudioMasteringError(f"Failed to read WAV PCM from {wav_path}: {exc}") from exc

    if comp_type != "NONE":
        raise AudioMasteringError(f"Unsupported compressed WAV codec {comp_type!r} in {wav_path}")
    if channels <= 0 or sample_rate_hz <= 0 or sample_width <= 0:
        raise AudioMasteringError(
            f"Invalid WAV stream metadata in {wav_path}: "
            f"channels={channels}, sample_rate={sample_rate_hz}, sample_width={sample_width}"
        )

    samples, full_scale, max_pos, min_neg = _decode_pcm_samples(raw_bytes, sample_width)
    total_samples = len(samples)
    num_frames = total_samples // channels
    duration_ms = int(round((num_frames / sample_rate_hz) * 1000.0)) if num_frames > 0 else 0

    if total_samples == 0 or num_frames == 0:
        return PCMStats(
            sample_rate_hz=sample_rate_hz,
            channels=channels,
            sample_width=sample_width,
            num_frames=0,
            duration_ms=0,
            peak_abs=0.0,
            peak_dbfs=-math.inf,
            rms_dbfs=-math.inf,
            clipped_samples=0,
            clipped_ratio=0.0,
            dc_offset=0.0,
            active_ratio=0.0,
            silence_ratio=1.0,
        )

    # C-accelerated reductions on array.array
    max_val = max(samples)
    min_val = min(samples)
    raw_peak = max(abs(max_val), abs(min_val))
    peak_abs = min(1.0, raw_peak / full_scale)
    peak_dbfs = 20.0 * math.log10(peak_abs) if peak_abs > 0.0 else -math.inf

    clipped_samples = samples.count(max_pos) + samples.count(min_neg)
    clipped_ratio = clipped_samples / total_samples

    sample_sum = sum(samples)
    mean_sample = sample_sum / total_samples
    dc_offset = mean_sample / full_scale

    # Windowed 20 ms activity ratio using per-window AC variance so neither global
    # asymmetry nor pure DC bias corrupts silence detection, plus overall raw RMS.
    win_frames = max(1, int(round(sample_rate_hz * _WINDOW_SECONDS)))
    win_samples = win_frames * channels
    threshold_lin = 10.0 ** (silence_threshold_dbfs / 20.0)
    threshold_sq = (threshold_lin * full_scale) ** 2

    total_sq = 0.0
    active_windows = 0
    total_windows = 0

    for start in range(0, total_samples, win_samples):
        chunk = samples[start : start + win_samples]
        chunk_len = len(chunk)
        if chunk_len == 0:
            continue
        total_windows += 1
        win_mean = sum(chunk) / chunk_len
        chunk_sq = 0.0
        for s in chunk:
            chunk_sq += s * s
        total_sq += chunk_sq
        ac_var = (chunk_sq / chunk_len) - (win_mean * win_mean)
        if ac_var >= threshold_sq:
            active_windows += 1

    rms_norm = math.sqrt(total_sq / total_samples) / full_scale
    rms_dbfs = 20.0 * math.log10(rms_norm) if rms_norm > 0.0 else -math.inf

    active_ratio = active_windows / total_windows if total_windows > 0 else 0.0
    silence_ratio = max(0.0, min(1.0, 1.0 - active_ratio))

    return PCMStats(
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width=sample_width,
        num_frames=num_frames,
        duration_ms=duration_ms,
        peak_abs=peak_abs,
        peak_dbfs=peak_dbfs,
        rms_dbfs=rms_dbfs,
        clipped_samples=clipped_samples,
        clipped_ratio=clipped_ratio,
        dc_offset=dc_offset,
        active_ratio=active_ratio,
        silence_ratio=silence_ratio,
    )


__all__ = ["PCMStats", "analyze_wav_pcm"]
