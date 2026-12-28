"""Common mono PCM conversion and verification for model workers."""

from __future__ import annotations

import array
import math
import os
import sys
import uuid
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wow_voice_remaker.domain import SecurityError, sha256_file

if TYPE_CHECKING:
    from wow_voice_remaker.providers.contracts import SynthesisResult


def to_pcm16(raw_samples: Any) -> array.array:
    """Treat integer arrays as PCM, floating point arrays as normalized audio."""
    # Also embedded verbatim into the standalone runner. Keep imports in sync.
    obj = raw_samples
    if callable(getattr(obj, "detach", None)):
        obj = obj.detach()
    if callable(getattr(obj, "cpu", None)):
        obj = obj.cpu()
    if isinstance(obj, array.array) and obj.typecode == "h":
        if not obj:
            raise ValueError("Empty PCM audio")
        return obj
    if callable(getattr(obj, "tolist", None)):
        obj = obj.tolist()
    while isinstance(obj, (tuple, list)) and len(obj) == 1 and isinstance(obj[0], (tuple, list)):
        obj = obj[0]
    if not isinstance(obj, (tuple, list)) or not obj:
        raise ValueError("Expected non-empty mono audio")
    if all(isinstance(row, (tuple, list)) and len(row) == 1 for row in obj):
        obj = [row[0] for row in obj]
    if any(type(value) not in (int, float) for value in obj):
        raise ValueError("Expected a single channel of numeric samples")

    normalized = any(isinstance(value, float) for value in obj)
    pcm = array.array("h")
    for value in obj:
        if normalized:
            if not math.isfinite(value):
                raise ValueError("Non-finite audio sample")
            value = round(max(-1.0, min(1.0, value)) * 32768.0)
        pcm.append(max(-32768, min(32767, value)))
    return pcm


def write_wav_atomic(path: Path, samples: Any, sample_rate_hz: int) -> tuple[str, int, int, int]:
    """Write mono 16-bit PCM WAV atomically and return (sha256, rate, channels, duration_ms)."""
    pcm = to_pcm16(samples)
    if sample_rate_hz <= 0:
        raise ValueError("Expected a positive sample rate")
    if sys.byteorder == "big":
        pcm = array.array("h", pcm)
        pcm.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp-{uuid.uuid4().hex}-{path.name}"
    try:
        with tmp_path.open("xb") as stream, wave.open(stream, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate_hz)
            wav.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    duration_ms = round(len(pcm) * 1000 / sample_rate_hz)
    return sha256_file(path), sample_rate_hz, 1, duration_ms


def inspect_wav_file(path: Path) -> tuple[str, int, int, int]:
    """Check that the reported audio frames are present before caching a master."""
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()
        if rate <= 0 or frames <= 0:
            raise ValueError("Empty WAV file or invalid sample rate")
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != channels * wav.getsampwidth():
            raise ValueError("Truncated WAV data")
    return sha256_file(path), rate, channels, round(frames * 1000 / rate)


def verify_synthesis_result(path: Path, result: SynthesisResult) -> tuple[int, int, int]:
    """Accept only the requested WAV with matching audio and worker metadata."""
    if Path(result.output_wav_path).resolve() != path.resolve() or path.is_symlink():
        raise SecurityError("Worker returned an unexpected WAV path")
    digest, rate, channels, duration = inspect_wav_file(path)
    if (
        result.sha256 != digest
        or type(result.sample_rate_hz) is not int or result.sample_rate_hz != rate
        or type(result.channels) is not int or result.channels != channels
        or type(result.duration_ms) is not int or abs(result.duration_ms - duration) > 1
        or type(result.peak_vram_mb) is not int or result.peak_vram_mb < 0
        or type(result.rtf) not in (int, float) or not math.isfinite(result.rtf) or result.rtf < 0
    ):
        raise SecurityError("Worker result does not match the synthesized WAV")
    return rate, channels, duration
