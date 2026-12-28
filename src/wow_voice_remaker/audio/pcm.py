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
_MAX_WINDOW_BYTES = 1024 * 1024


class IncompletePCMError(AudioMasteringError):
    """The WAV declares more data than is present, or contains an incomplete frame."""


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


def _decode_pcm_samples(raw_bytes: bytes, sample_width: int) -> array.array:
    """Convert native-endian wave.readframes output to signed integers."""
    if sample_width == 2:
        if len(raw_bytes) % 2 != 0:
            raise AudioMasteringError("Truncated 16-bit PCM frame payload in WAV file")
        samples = array.array("h")
        samples.frombytes(raw_bytes)
        return samples

    if sample_width == 1:
        # 8-bit WAV PCM is unsigned [0, 255] centered at 128
        samples = array.array("h", (b - 128 for b in raw_bytes))
        return samples

    if sample_width == 3:
        if len(raw_bytes) % 3 != 0:
            raise AudioMasteringError("Truncated 24-bit PCM frame payload in WAV file")
        samples = array.array("i")
        for offset in range(0, len(raw_bytes), 3):
            sample = raw_bytes[offset : offset + 3]
            samples.append(int.from_bytes(sample, sys.byteorder, signed=True))
        return samples

    if sample_width == 4:
        if len(raw_bytes) % 4 != 0:
            raise AudioMasteringError("Truncated 32-bit PCM frame payload in WAV file")
        samples = array.array("i")
        samples.frombytes(raw_bytes)
        return samples

    raise AudioMasteringError(f"Unsupported PCM sample width: {sample_width} bytes")


def analyze_wav_pcm(
    path: Path | str,
    silence_threshold_dbfs: float = -45.0,
) -> PCMStats:
    """Inspect a PCM WAV file in pure Python and compute signal health statistics."""
    wav_path = Path(path)
    if not wav_path.is_file():
        raise AudioMasteringError(f"WAV file not found: {wav_path}")

    if not math.isfinite(silence_threshold_dbfs) or silence_threshold_dbfs > 0:
        raise AudioMasteringError("Silence threshold must be a finite, non-positive dBFS value")

    try:
        with wave.open(str(wav_path), "rb") as wav:
            return _analyze_stream(wav, silence_threshold_dbfs)
    except (wave.Error, EOFError, OSError, struct.error) as exc:
        raise AudioMasteringError(f"Failed to read WAV PCM from {wav_path}: {exc}") from exc


def _analyze_stream(wav: wave.Wave_read, silence_threshold_dbfs: float) -> PCMStats:
    channels, sample_width, sample_rate_hz, num_frames, comp_type, _ = wav.getparams()
    if comp_type != "NONE":
        raise AudioMasteringError(f"Unsupported compressed WAV codec {comp_type!r}")
    if channels <= 0 or sample_rate_hz <= 0 or sample_width not in (1, 2, 3, 4):
        raise AudioMasteringError(
            f"Invalid WAV stream metadata: channels={channels}, "
            f"sample_rate={sample_rate_hz}, sample_width={sample_width}"
        )

    # Read a single 20 ms window at a time. Never allocate a whole file
    # from an unverified length header, especially when QC runs in parallel.
    frame_bytes = channels * sample_width
    win_frames = max(1, round(sample_rate_hz * _WINDOW_SECONDS))
    if win_frames * frame_bytes > _MAX_WINDOW_BYTES:
        raise AudioMasteringError("Invalid PCM window size")
    full_scale = 1 << (8 * sample_width - 1)
    threshold_sq = (10.0 ** (silence_threshold_dbfs / 20.0) * full_scale) ** 2

    total_samples = num_frames * channels
    channel_sums = [0] * channels
    raw_peak = clipped_samples = total_sq = active_windows = total_windows = 0
    for start in range(0, num_frames, win_frames):
        frames = min(num_frames - start, win_frames)
        raw_bytes = wav.readframes(frames)
        if len(raw_bytes) != frames * frame_bytes:
            raise IncompletePCMError("Truncated WAV data before the declared frame count")
        samples = _decode_pcm_samples(raw_bytes, sample_width)
        raw_peak = max(raw_peak, max(samples), -min(samples))
        clipped_samples += samples.count(full_scale - 1) + samples.count(-full_scale)

        # A constant offset can differ between channels. Remove each mean
        # independently before measuring AC energy in this window.
        window_sq = sum(sample * sample for sample in samples)
        sum_of_squares = 0
        for channel in range(channels):
            channel_sum = sum(samples if channels == 1 else samples[channel::channels])
            channel_sums[channel] += channel_sum
            sum_of_squares += channel_sum * channel_sum
        ac_variance = (window_sq * frames - sum_of_squares) / (frames * len(samples))
        if ac_variance >= threshold_sq:
            active_windows += 1
        total_windows += 1
        total_sq += window_sq

    if wav.readframes(1):
        raise IncompletePCMError("Incomplete trailing PCM frame in WAV file")
    peak_abs = raw_peak / full_scale
    rms_norm = math.sqrt(total_sq / total_samples) / full_scale if total_samples else 0.0
    # Preserve the sign of the channel with the strongest DC bias.
    dc_offset = max(channel_sums, key=abs) / num_frames / full_scale if num_frames else 0.0
    active_ratio = active_windows / total_windows if total_windows else 0.0

    return PCMStats(
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        sample_width=sample_width,
        num_frames=num_frames,
        duration_ms=round(num_frames * 1000 / sample_rate_hz),
        peak_abs=peak_abs,
        peak_dbfs=20.0 * math.log10(peak_abs) if peak_abs else -math.inf,
        rms_dbfs=20.0 * math.log10(rms_norm) if rms_norm else -math.inf,
        clipped_samples=clipped_samples,
        clipped_ratio=clipped_samples / total_samples if total_samples else 0.0,
        dc_offset=dc_offset,
        active_ratio=active_ratio,
        silence_ratio=1.0 - active_ratio,
    )


__all__ = ["IncompletePCMError", "PCMStats", "analyze_wav_pcm"]
