"""Versioned audio mastering and encoding presets per target WoW client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.domain import canonical_json, sha256_text


@dataclass(frozen=True, slots=True)
class MasteringPreset:
    """Immutable mastering and encoding specification for a target WoW client."""

    preset_id: str
    version: str
    display_name: str
    target_flavor: str
    format: str
    codec: str
    sample_rate_hz: int = 44100
    channels: int = 1
    bitrate_kbps: int | None = 64
    vbr_quality: float | None = None
    cbr_strict: bool = False
    target_lufs: float = -16.0
    true_peak_dbtp: float = -1.5
    loudness_range_lra: float = 11.0
    trim_silence: bool = True
    trim_threshold_db: float = -45.0
    trim_min_duration_s: float = 0.05
    fade_in_ms: int = 12
    fade_out_ms: int = 15
    lead_pad_ms: int = 40
    tail_pad_ms: int = 80
    extra_ffmpeg_args: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.preset_id or not self.preset_id.strip():
            raise ValueError("preset_id must be non-empty")
        if not self.version or not self.version.strip():
            raise ValueError("version must be non-empty")
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {self.sample_rate_hz}")
        if self.channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {self.channels}")
        if self.bitrate_kbps is not None and self.bitrate_kbps <= 0:
            raise ValueError(f"bitrate_kbps must be positive, got {self.bitrate_kbps}")
        if self.fade_in_ms < 0 or self.fade_out_ms < 0:
            raise ValueError("fade durations must be >= 0")
        if self.lead_pad_ms < 0 or self.tail_pad_ms < 0:
            raise ValueError("pad durations must be >= 0")
        if self.trim_min_duration_s <= 0.0:
            raise ValueError("trim_min_duration_s must be > 0")

    def hash_payload(self) -> dict[str, Any]:
        """Return the canonical acoustic/encoding payload used to compute `preset_hash`."""
        return {
            "preset_id": self.preset_id,
            "version": self.version,
            "target_flavor": self.target_flavor,
            "format": self.format,
            "codec": self.codec,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "bitrate_kbps": self.bitrate_kbps,
            "vbr_quality": self.vbr_quality,
            "cbr_strict": self.cbr_strict,
            "target_lufs": self.target_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "loudness_range_lra": self.loudness_range_lra,
            "trim_silence": self.trim_silence,
            "trim_threshold_db": self.trim_threshold_db,
            "trim_min_duration_s": self.trim_min_duration_s,
            "fade_in_ms": self.fade_in_ms,
            "fade_out_ms": self.fade_out_ms,
            "lead_pad_ms": self.lead_pad_ms,
            "tail_pad_ms": self.tail_pad_ms,
            "extra_ffmpeg_args": list(self.extra_ffmpeg_args),
        }

    @property
    def preset_hash(self) -> str:
        """Deterministic SHA-256 digest of all versioned acoustic and encoding parameters."""
        return sha256_text(canonical_json(self.hash_payload()))

    def to_dict(self) -> dict[str, Any]:
        data = self.hash_payload()
        data["display_name"] = self.display_name
        data["notes"] = self.notes
        data["preset_hash"] = self.preset_hash
        return data


CLASSIC_VOICEOVER_MP3_64K = MasteringPreset(
    preset_id="classic_voiceover_mp3_64k",
    version="1.0",
    display_name="Classic Era VoiceOver MP3 (64 kbps Mono)",
    target_flavor="classic_era",
    format="mp3",
    codec="libmp3lame",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=64,
    vbr_quality=None,
    cbr_strict=False,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    notes="Modern Classic Era VoiceOver addon delivery preset.",
)

TBC_VOICEOVER_MP3_64K = MasteringPreset(
    preset_id="tbc_voiceover_mp3_64k",
    version="1.0",
    display_name="TBC Anniversary VoiceOver MP3 (64 kbps Mono)",
    target_flavor="tbc_anniversary",
    format="mp3",
    codec="libmp3lame",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=64,
    vbr_quality=None,
    cbr_strict=False,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    notes="Modern TBC Anniversary VoiceOver addon delivery preset.",
)

FOREVER_VOICEOVER_MP3_64K = MasteringPreset(
    preset_id="forever_voiceover_mp3_64k",
    version="1.0",
    display_name="WoW Forever VoiceOver MP3 (64 kbps Mono)",
    target_flavor="wow_forever",
    format="mp3",
    codec="libmp3lame",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=64,
    vbr_quality=None,
    cbr_strict=False,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    notes="Modern WoW Forever VoiceOver addon delivery preset.",
)

LEGACY_112_MP3_CBR = MasteringPreset(
    preset_id="legacy_112_mp3_cbr",
    version="1.0",
    display_name="Legacy 1.12.1 Strict CBR MP3 (64 kbps Mono)",
    target_flavor="legacy_1_12_1",
    format="mp3",
    codec="libmp3lame",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=64,
    vbr_quality=None,
    cbr_strict=True,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    extra_ffmpeg_args=("-abr", "0", "-reservoir", "0", "-id3v2_version", "0"),
    notes="Strict constant-bitrate MP3 without ID3v2 headers for legacy 1.12.1 audio engine.",
)

LEGACY_243_MP3_CBR = MasteringPreset(
    preset_id="legacy_243_mp3_cbr",
    version="1.0",
    display_name="Legacy 2.4.3 Strict CBR MP3 (64 kbps Mono)",
    target_flavor="legacy_2_4_3",
    format="mp3",
    codec="libmp3lame",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=64,
    vbr_quality=None,
    cbr_strict=True,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    extra_ffmpeg_args=("-abr", "0", "-reservoir", "0", "-id3v2_version", "0"),
    notes="Strict constant-bitrate MP3 without ID3v2 headers for legacy 2.4.3 audio engine.",
)

ARCHIVE_OGG_Q4 = MasteringPreset(
    preset_id="archive_ogg_q4",
    version="1.0",
    display_name="Archive OGG Vorbis (Q4 Mono 44.1 kHz)",
    target_flavor="archive",
    format="ogg",
    codec="libvorbis",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=None,
    vbr_quality=4.0,
    cbr_strict=False,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    notes="Compact OGG Vorbis archival/alternative delivery preset.",
)

LOSSLESS_FLAC = MasteringPreset(
    preset_id="lossless_flac",
    version="1.0",
    display_name="Lossless Mastered FLAC (Mono 44.1 kHz)",
    target_flavor="lossless",
    format="flac",
    codec="flac",
    sample_rate_hz=44100,
    channels=1,
    bitrate_kbps=None,
    vbr_quality=None,
    cbr_strict=False,
    target_lufs=-16.0,
    true_peak_dbtp=-1.5,
    loudness_range_lra=11.0,
    trim_silence=True,
    trim_threshold_db=-45.0,
    trim_min_duration_s=0.05,
    fade_in_ms=12,
    fade_out_ms=15,
    lead_pad_ms=40,
    tail_pad_ms=80,
    notes="Lossless FLAC mastered output for inspection and archiving.",
)

_BUILTIN_PRESETS: tuple[MasteringPreset, ...] = (
    CLASSIC_VOICEOVER_MP3_64K,
    TBC_VOICEOVER_MP3_64K,
    FOREVER_VOICEOVER_MP3_64K,
    LEGACY_112_MP3_CBR,
    LEGACY_243_MP3_CBR,
    ARCHIVE_OGG_Q4,
    LOSSLESS_FLAC,
)

_PRESETS_BY_ID: dict[str, MasteringPreset] = {p.preset_id: p for p in _BUILTIN_PRESETS}


def get_preset(preset_id: str) -> MasteringPreset:
    """Return a built-in mastering preset by ID, raising KeyError if unknown."""
    key = preset_id.strip()
    if key not in _PRESETS_BY_ID:
        available = ", ".join(sorted(_PRESETS_BY_ID))
        raise KeyError(f"Unknown mastering preset {preset_id!r}; available: {available}")
    return _PRESETS_BY_ID[key]


def list_presets() -> tuple[MasteringPreset, ...]:
    """Return all built-in mastering presets in deterministic order."""
    return _BUILTIN_PRESETS


__all__ = [
    "ARCHIVE_OGG_Q4",
    "CLASSIC_VOICEOVER_MP3_64K",
    "FOREVER_VOICEOVER_MP3_64K",
    "LEGACY_112_MP3_CBR",
    "LEGACY_243_MP3_CBR",
    "LOSSLESS_FLAC",
    "MasteringPreset",
    "TBC_VOICEOVER_MP3_64K",
    "get_preset",
    "list_presets",
]
