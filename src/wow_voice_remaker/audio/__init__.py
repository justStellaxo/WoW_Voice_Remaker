"""Real FFmpeg audio mastering pipeline, presets, and pure-Python PCM stats."""

from wow_voice_remaker.audio.mastering import (
    AudioMasteringPipeline,
    AudioProbeInfo,
    FFmpegTools,
    LoudnessStats,
    MasteringResult,
    decode_to_wav,
    measure_loudness,
    probe_audio,
    verify_decode_back,
)
from wow_voice_remaker.audio.pcm import PCMStats, analyze_wav_pcm
from wow_voice_remaker.audio.presets import (
    ARCHIVE_OGG_Q4,
    CLASSIC_VOICEOVER_MP3_64K,
    FOREVER_VOICEOVER_MP3_64K,
    LEGACY_112_MP3_CBR,
    LEGACY_243_MP3_CBR,
    LOSSLESS_FLAC,
    TBC_VOICEOVER_MP3_64K,
    MasteringPreset,
    get_preset,
    list_presets,
)

__all__ = [
    "ARCHIVE_OGG_Q4",
    "AudioMasteringPipeline",
    "AudioProbeInfo",
    "CLASSIC_VOICEOVER_MP3_64K",
    "FFmpegTools",
    "FOREVER_VOICEOVER_MP3_64K",
    "LEGACY_112_MP3_CBR",
    "LEGACY_243_MP3_CBR",
    "LOSSLESS_FLAC",
    "LoudnessStats",
    "MasteringPreset",
    "MasteringResult",
    "PCMStats",
    "TBC_VOICEOVER_MP3_64K",
    "analyze_wav_pcm",
    "decode_to_wav",
    "get_preset",
    "list_presets",
    "measure_loudness",
    "probe_audio",
    "verify_decode_back",
]
