"""Real FFmpeg/ffprobe audio mastering, loudness measurement, and verification."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.presets import MasteringPreset
from wow_voice_remaker.domain import AudioMasteringError, sha256_file
from wow_voice_remaker.storage.artifact_store import ArtifactStore, StoredArtifact

_LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.DOTALL)
_DEFAULT_SUBPROCESS_TIMEOUT_S = 120.0
_MAX_ENCODES = 3
_PEAK_TOLERANCE_DB = 0.5


def _parse_ffmpeg_float(raw: Any, field_name: str) -> float:
    if raw is None:
        raise AudioMasteringError(f"Missing numeric field {field_name!r} in FFmpeg output")
    text = str(raw).strip().lower()
    if text in ("-inf", "-infinity"):
        return -math.inf
    if text in ("inf", "+inf", "infinity", "+infinity"):
        return math.inf
    if text == "nan":
        return math.nan
    try:
        return float(text)
    except ValueError as exc:
        raise AudioMasteringError(
            f"Invalid float value for {field_name!r} in FFmpeg output: {raw!r}"
        ) from exc


@dataclass(frozen=True, slots=True)
class FFmpegTools:
    """Resolved paths to system `ffmpeg` and `ffprobe` binaries."""

    ffmpeg_path: Path = field(default_factory=lambda: _resolve_binary("ffmpeg", None))
    ffprobe_path: Path = field(default_factory=lambda: _resolve_binary("ffprobe", None))

    def __post_init__(self) -> None:
        object.__setattr__(self, "ffmpeg_path", _resolve_binary("ffmpeg", self.ffmpeg_path))
        object.__setattr__(self, "ffprobe_path", _resolve_binary("ffprobe", self.ffprobe_path))

    def audio_command(self) -> list[str]:
        """Keep FFmpeg from starting a full CPU filter pool for every concurrent clip."""
        return [str(self.ffmpeg_path), "-nostdin", "-filter_threads", "1", "-threads", "1"]

    @classmethod
    def resolve(
        cls,
        ffmpeg_path: Path | str | None = None,
        ffprobe_path: Path | str | None = None,
    ) -> FFmpegTools:
        return cls(
            ffmpeg_path=_resolve_binary("ffmpeg", ffmpeg_path),
            ffprobe_path=_resolve_binary("ffprobe", ffprobe_path),
        )


def _resolve_binary(name: str, override: Path | str | None) -> Path:
    if override is not None:
        candidate = Path(override)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        found = shutil.which(str(override))
        if found:
            return Path(found).resolve()
        raise AudioMasteringError(
            f"Configured {name} binary not found or not executable: {override}"
        )

    found = shutil.which(name)
    if not found:
        raise AudioMasteringError(f"Required system binary {name!r} was not found on PATH")
    return Path(found).resolve()


@dataclass(frozen=True, slots=True)
class AudioProbeInfo:
    """Container and audio stream metadata reported by `ffprobe`."""

    format_name: str
    codec_name: str
    duration_ms: int
    sample_rate_hz: int
    channels: int
    bit_rate: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_name": self.format_name,
            "codec_name": self.codec_name,
            "duration_ms": self.duration_ms,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "bit_rate": self.bit_rate,
        }


@dataclass(frozen=True, slots=True)
class LoudnessStats:
    """EBU R128 loudness measurements parsed from FFmpeg's `loudnorm` JSON summary."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float

    @property
    def is_finite(self) -> bool:
        return all(
            math.isfinite(v)
            for v in (
                self.input_i,
                self.input_tp,
                self.input_lra,
                self.input_thresh,
                self.target_offset,
            )
        )

    def can_use_linear_two_pass(self) -> bool:
        """Return True iff measured values fall within FFmpeg loudnorm two-pass bounds."""
        return (
            self.is_finite
            and -70.0 < self.input_i < 0.0
            and -99.0 < self.input_tp < 99.0
            and 0.0 <= self.input_lra <= 99.0
            and -99.0 <= self.input_thresh <= 0.0
            and -99.0 <= self.target_offset <= 99.0
        )

    def to_dict(self) -> dict[str, Any]:
        def _clean(val: float) -> float | None:
            return val if math.isfinite(val) else None

        return {
            "input_i": _clean(self.input_i),
            "input_tp": _clean(self.input_tp),
            "input_lra": _clean(self.input_lra),
            "input_thresh": _clean(self.input_thresh),
            "target_offset": _clean(self.target_offset),
            "is_finite": self.is_finite,
        }


@dataclass(frozen=True, slots=True)
class MasteringResult:
    """Verified result of mastering and encoding an audio file."""

    output_path: Path
    sha256: str
    byte_size: int
    format: str
    sample_rate_hz: int
    channels: int
    duration_ms: int
    measured_lufs: float | None
    measured_true_peak_dbtp: float | None
    input_duration_ms: int
    preset_id: str = ""
    preset_hash: str = ""
    master_artifact: StoredArtifact | None = None
    delivery_artifact: StoredArtifact | None = None
    decode_verified: bool = True
    used_two_pass_loudnorm: bool = True
    tempo: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "format": self.format,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "duration_ms": self.duration_ms,
            "measured_lufs": self.measured_lufs,
            "measured_true_peak_dbtp": self.measured_true_peak_dbtp,
            "input_duration_ms": self.input_duration_ms,
            "preset_id": self.preset_id,
            "preset_hash": self.preset_hash,
            "master_artifact_rel_path": (
                self.master_artifact.rel_path if self.master_artifact is not None else None
            ),
            "delivery_artifact_rel_path": (
                self.delivery_artifact.rel_path if self.delivery_artifact is not None else None
            ),
            "decode_verified": self.decode_verified,
            "used_two_pass_loudnorm": self.used_two_pass_loudnorm,
            "tempo": self.tempo,
        }


def _run_subprocess(
    cmd: list[str],
    *,
    timeout_s: float = _DEFAULT_SUBPROCESS_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioMasteringError(f"Command timed out after {timeout_s:.1f}s: {cmd[0]}") from exc
    except OSError as exc:
        raise AudioMasteringError(f"Failed to execute {cmd[0]}: {exc}") from exc


def probe_audio(
    path: Path | str,
    *,
    tools: FFmpegTools | None = None,
) -> AudioProbeInfo:
    """Inspect audio container and primary audio stream via `ffprobe`."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioMasteringError(f"Audio file does not exist: {audio_path}")

    resolved = tools or FFmpegTools.resolve()
    cmd = [
        str(resolved.ffprobe_path),
        "-v",
        "error",
        "-show_entries",
        (
            "format=format_name,duration,bit_rate:"
            "stream=codec_type,codec_name,sample_rate,channels,duration,bit_rate"
        ),
        "-of",
        "json",
        str(audio_path),
    ]
    proc = _run_subprocess(cmd)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise AudioMasteringError(f"ffprobe failed on {audio_path}: {detail}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AudioMasteringError(f"ffprobe returned invalid JSON for {audio_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise AudioMasteringError(f"Unexpected ffprobe JSON payload for {audio_path}")

    streams = payload.get("streams") or []
    audio_stream: dict[str, Any] | None = None
    for stream in streams:
        if isinstance(stream, dict) and stream.get("codec_type") == "audio":
            audio_stream = stream
            break
    if audio_stream is None:
        raise AudioMasteringError(f"No audio stream found in {audio_path}")

    fmt = payload.get("format") or {}
    format_name = str(fmt.get("format_name") or "").strip()
    codec_name = str(audio_stream.get("codec_name") or "").strip()
    if not format_name or not codec_name:
        raise AudioMasteringError(f"Incomplete format/codec metadata for {audio_path}")

    raw_sr = audio_stream.get("sample_rate")
    raw_ch = audio_stream.get("channels")
    try:
        sample_rate_hz = int(raw_sr)
        channels = int(raw_ch)
    except (TypeError, ValueError) as exc:
        raise AudioMasteringError(
            f"Invalid sample_rate ({raw_sr!r}) or channels ({raw_ch!r}) for {audio_path}"
        ) from exc

    if sample_rate_hz <= 0 or channels <= 0:
        raise AudioMasteringError(
            f"Non-positive sample_rate ({sample_rate_hz}) or channels ({channels}) for {audio_path}"
        )

    raw_dur = fmt.get("duration")
    if raw_dur in (None, "", "N/A"):
        raw_dur = audio_stream.get("duration")
    if raw_dur in (None, "", "N/A"):
        raise AudioMasteringError(f"Missing audio duration metadata for {audio_path}")
    try:
        duration_s = float(raw_dur)
    except (TypeError, ValueError) as exc:
        raise AudioMasteringError(f"Invalid audio duration {raw_dur!r} for {audio_path}") from exc
    if not math.isfinite(duration_s) or duration_s < 0.0:
        raise AudioMasteringError(
            f"Invalid non-finite/negative duration {duration_s} for {audio_path}"
        )

    # The container rate includes tags and padding, especially on short clips.
    raw_br = audio_stream.get("bit_rate")
    if raw_br in (None, "", "N/A"):
        raw_br = fmt.get("bit_rate")
    bit_rate: int | None = None
    if raw_br not in (None, "", "N/A"):
        try:
            bit_rate = int(raw_br)
        except (TypeError, ValueError):
            bit_rate = None

    return AudioProbeInfo(
        format_name=format_name,
        codec_name=codec_name,
        duration_ms=int(round(duration_s * 1000.0)),
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        bit_rate=bit_rate,
    )


def verify_decode_back(
    path: Path | str,
    *,
    tools: FFmpegTools | None = None,
) -> bool:
    """Decode the audio file to null via FFmpeg and require exit 0 plus empty stderr."""
    audio_path = Path(path)
    if not audio_path.is_file():
        return False

    resolved = tools or FFmpegTools.resolve()
    cmd = [
        *resolved.audio_command(),
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "null",
        "-",
    ]
    proc = _run_subprocess(cmd)
    return proc.returncode == 0 and proc.stderr.strip() == ""


def measure_loudness(
    path: Path | str,
    *,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.5,
    loudness_range_lra: float = 11.0,
    tools: FFmpegTools | None = None,
) -> LoudnessStats:
    """Measure integrated LUFS, true peak (dBTP), LRA, and offset via FFmpeg `loudnorm`."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioMasteringError(f"Audio file does not exist: {audio_path}")

    resolved = tools or FFmpegTools.resolve()
    filter_expr = (
        f"loudnorm=I={target_lufs:.2f}:TP={true_peak_dbtp:.2f}:"
        f"LRA={loudness_range_lra:.2f}:print_format=json"
    )
    cmd = [
        *resolved.audio_command(),
        "-hide_banner",
        "-nostats",
        "-i",
        str(audio_path),
        "-af",
        filter_expr,
        "-f",
        "null",
        "-",
    ]
    proc = _run_subprocess(cmd)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise AudioMasteringError(f"FFmpeg loudnorm measurement failed on {audio_path}: {detail}")

    matches = _LOUDNORM_JSON_RE.findall(proc.stderr)
    if not matches:
        raise AudioMasteringError(
            f"FFmpeg loudnorm did not emit JSON statistics for {audio_path}"
        )

    try:
        raw_stats = json.loads(matches[-1])
    except json.JSONDecodeError as exc:
        raise AudioMasteringError(
            f"Failed to parse FFmpeg loudnorm JSON for {audio_path}: {exc}"
        ) from exc

    return LoudnessStats(
        input_i=_parse_ffmpeg_float(raw_stats.get("input_i"), "input_i"),
        input_tp=_parse_ffmpeg_float(raw_stats.get("input_tp"), "input_tp"),
        input_lra=_parse_ffmpeg_float(raw_stats.get("input_lra"), "input_lra"),
        input_thresh=_parse_ffmpeg_float(raw_stats.get("input_thresh"), "input_thresh"),
        target_offset=_parse_ffmpeg_float(raw_stats.get("target_offset"), "target_offset"),
    )


def decode_to_wav(
    input_path: Path | str,
    output_wav: Path | str,
    *,
    sample_rate_hz: int | None = None,
    channels: int | None = None,
    tools: FFmpegTools | None = None,
) -> Path:
    """Decode any FFmpeg-readable audio file to uncompressed 16-bit PCM WAV."""
    src = Path(input_path)
    dst = Path(output_wav)
    if not src.is_file():
        raise AudioMasteringError(f"Audio file does not exist: {src}")

    if src.resolve() == dst.resolve():
        raise AudioMasteringError("Decoded output must be separate from its source")
    resolved = tools or FFmpegTools.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        *resolved.audio_command(),
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-vn",
        "-c:a",
        "pcm_s16le",
    ]
    if sample_rate_hz is not None:
        cmd.extend(["-ar", str(sample_rate_hz)])
    if channels is not None:
        cmd.extend(["-ac", str(channels)])
    temporary = dst.parent / f".tmp-{uuid.uuid4().hex}.wav"
    cmd.append(str(temporary))

    try:
        proc = _run_subprocess(cmd)
        if proc.returncode != 0 or not temporary.is_file():
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise AudioMasteringError(f"Failed to decode {src} to PCM WAV: {detail}")
        os.replace(temporary, dst)
    finally:
        temporary.unlink(missing_ok=True)
    return dst


class AudioMasteringPipeline:
    """Real FFmpeg mastering pipeline: trim, tempo, fade, pad, two-pass loudnorm, encode, verify."""

    def __init__(
        self,
        artifact_store: ArtifactStore | None = None,
        tools: FFmpegTools | None = None,
    ) -> None:
        self.artifact_store = artifact_store
        self.tools = tools or FFmpegTools.resolve()

    def _run_ffmpeg_checked(self, args: list[str], *, context: str) -> None:
        cmd = [*self.tools.audio_command(), "-y", "-v", "error", *args]
        proc = _run_subprocess(cmd)
        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit code {proc.returncode}"
            raise AudioMasteringError(f"FFmpeg {context} failed: {detail}")

    def _trim_silence(
        self,
        input_wav: Path,
        trimmed_wav: Path,
        *,
        input_duration_ms: int,
        preset: MasteringPreset,
    ) -> tuple[Path, int]:
        if not preset.trim_silence:
            return input_wav, input_duration_ms

        # Keep start_duration smaller than very short clips so speech is not eaten.
        eff_dur = min(
            preset.trim_min_duration_s,
            max(0.01, (input_duration_ms / 1000.0) * 0.2),
        )
        thr = preset.trim_threshold_db
        # Setting start_silence == start_duration prevents silenceremove from discarding
        # the leading/trailing `start_duration` slice of active speech.
        trim_once = (
            f"silenceremove=start_periods=1:start_duration={eff_dur:.4f}:"
            f"start_threshold={thr:.2f}dB:start_silence={eff_dur:.4f}:detection=rms"
        )
        af_trim = f"{trim_once},areverse,{trim_once},areverse"
        self._run_ffmpeg_checked(
            ["-i", str(input_wav), "-af", af_trim, "-c:a", "pcm_f32le", str(trimmed_wav)],
            context="silence trim",
        )

        # Guard against all-silent inputs collapsing to empty audio
        try:
            trimmed_probe = probe_audio(trimmed_wav, tools=self.tools)
        except AudioMasteringError:
            return input_wav, input_duration_ms
        if trimmed_probe.duration_ms < 20:
            return input_wav, input_duration_ms
        return trimmed_wav, trimmed_probe.duration_ms

    def _slow_down(self, source_wav: Path, slowed_wav: Path, *, tempo: float) -> tuple[Path, int]:
        """Stretch the clip without changing its pitch. Every FFmpeg build has `atempo`."""
        self._run_ffmpeg_checked(
            [
                "-i", str(source_wav), "-af", f"atempo={tempo:.3f}",
                "-c:a", "pcm_f32le", str(slowed_wav),
            ],
            context="tempo change",
        )
        return slowed_wav, probe_audio(slowed_wav, tools=self.tools).duration_ms

    def _apply_fades_and_padding(
        self,
        source_wav: Path,
        prepped_wav: Path,
        *,
        source_duration_ms: int,
        preset: MasteringPreset,
    ) -> Path:
        dur_s = source_duration_ms / 1000.0

        filters: list[str] = []
        if preset.fade_in_ms > 0 and dur_s > 0.002:
            fade_in_s = min(preset.fade_in_ms / 1000.0, dur_s * 0.4)
            if fade_in_s >= 0.0005:
                filters.append(f"afade=t=in:st=0:d={fade_in_s:.6f}")

        if preset.fade_out_ms > 0 and dur_s > 0.002:
            fade_out_s = min(preset.fade_out_ms / 1000.0, dur_s * 0.4)
            if fade_out_s >= 0.0005:
                fade_out_start = max(0.0, dur_s - fade_out_s)
                filters.append(f"afade=t=out:st={fade_out_start:.6f}:d={fade_out_s:.6f}")

        if preset.lead_pad_ms > 0:
            filters.append(f"adelay=delays={preset.lead_pad_ms}:all=1")

        if preset.tail_pad_ms > 0:
            filters.append(f"apad=pad_dur={preset.tail_pad_ms / 1000.0:.6f}")

        if not filters:
            return source_wav

        self._run_ffmpeg_checked(
            [
                "-i",
                str(source_wav),
                "-af",
                ",".join(filters),
                "-c:a",
                "pcm_f32le",
                str(prepped_wav),
            ],
            context="fade and padding",
        )
        return prepped_wav

    def _build_encode_args(
        self,
        *,
        input_path: Path,
        temp_output_path: Path,
        loudnorm_filter: str | None,
        preset: MasteringPreset,
        peak_ceiling_db: float | None = None,
    ) -> list[str]:
        # Do not publish source or engine names from WAV tags in delivery or blind audio.
        args = [
            "-i", str(input_path), "-vn", "-map_metadata", "-1",
            "-map_metadata:s:a", "-1", "-map_chapters", "-1",
        ]
        af_parts: list[str] = []
        if loudnorm_filter:
            af_parts.append(loudnorm_filter)
            # loudnorm upsamples internally to 192 kHz; explicitly resample back inside the
            # filtergraph before encoder setup (avoids FFmpeg 9+ FLAC blocksize overflow).
            if peak_ceiling_db is not None:
                # At 192 kHz the limiter also sees the peaks between two samples.
                limit = min(1.0, max(0.0625, 10 ** (peak_ceiling_db / 20)))
                af_parts.append(
                    f"aresample=192000,alimiter=limit={limit:.4f}:attack=2:release=50:level=false"
                )
            af_parts.append(f"aresample={preset.sample_rate_hz}")
        if preset.codec == "flac":
            af_parts.append("asetnsamples=n=4096:p=0")
        if af_parts:
            args.extend(["-af", ",".join(af_parts)])
        args.extend(
            [
                "-ar",
                str(preset.sample_rate_hz),
                "-ac",
                str(preset.channels),
                "-c:a",
                preset.codec,
            ]
        )
        if preset.codec == "flac":
            args.extend(["-frame_size", "4096"])
        if preset.bitrate_kbps is not None:
            args.extend(["-b:a", f"{preset.bitrate_kbps}k"])
        if preset.vbr_quality is not None:
            args.extend(["-q:a", f"{preset.vbr_quality:g}"])
        if preset.extra_ffmpeg_args:
            args.extend(preset.extra_ffmpeg_args)
        args.append(str(temp_output_path))
        return args

    def master_audio(
        self,
        input_wav: Path | str,
        output_path: Path | str,
        preset: MasteringPreset,
        *,
        archive: bool | None = None,
        tempo: float = 1.0,
    ) -> MasteringResult:
        """Run full FFmpeg mastering chain and verify the final encoded output.

        A `tempo` below 1.0 slows the delivery down. The archived master stays as it is.
        """
        if not 0.5 <= tempo <= 1.0:
            raise ValueError("tempo must be between 0.5 and 1.0")
        src_path = Path(input_wav)
        dst_path = Path(output_path)
        if src_path.resolve() == dst_path.resolve():
            raise AudioMasteringError("Mastered output must be separate from its source")

        # 1. Probe and decode-verify input WAV
        input_probe = probe_audio(src_path, tools=self.tools)
        if not verify_decode_back(src_path, tools=self.tools):
            raise AudioMasteringError(f"Input audio failed decode verification: {src_path}")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = dst_path.parent / f".tmp-{uuid.uuid4().hex}.{preset.format}"

        try:
            with tempfile.TemporaryDirectory(prefix="wvr_master_") as raw_tmp_dir:
                tmp_dir = Path(raw_tmp_dir)
                trimmed_wav, trimmed_duration_ms = self._trim_silence(
                    src_path,
                    tmp_dir / "trimmed.wav",
                    input_duration_ms=input_probe.duration_ms,
                    preset=preset,
                )
                if tempo < 1.0:
                    trimmed_wav, trimmed_duration_ms = self._slow_down(
                        trimmed_wav, tmp_dir / "slowed.wav", tempo=tempo
                    )
                prepped_wav = self._apply_fades_and_padding(
                    trimmed_wav,
                    tmp_dir / "prepped.wav",
                    source_duration_ms=trimmed_duration_ms,
                    preset=preset,
                )

                # 2. Pass 1: Measure loudness
                pass1 = measure_loudness(
                    prepped_wav,
                    target_lufs=preset.target_lufs,
                    true_peak_dbtp=preset.true_peak_dbtp,
                    loudness_range_lra=preset.loudness_range_lra,
                    tools=self.tools,
                )

                # 3. Pass 2: Linear loudnorm (or clean fallback for ultra-short / silent clips)
                used_two_pass = False
                loudnorm_filter: str | None
                if pass1.can_use_linear_two_pass():
                    used_two_pass = True
                    loudnorm_filter = (
                        f"loudnorm=I={preset.target_lufs:.2f}:"
                        f"TP={preset.true_peak_dbtp:.2f}:"
                        f"LRA={preset.loudness_range_lra:.2f}:"
                        f"measured_I={pass1.input_i:.2f}:"
                        f"measured_LRA={pass1.input_lra:.2f}:"
                        f"measured_TP={pass1.input_tp:.2f}:"
                        f"measured_thresh={pass1.input_thresh:.2f}:"
                        f"offset={pass1.target_offset:.2f}:"
                        "linear=true:print_format=none"
                    )
                elif math.isfinite(pass1.input_tp) and pass1.input_tp > -70.0:
                    # Clip has audio energy but is too short (<400ms) for R128 gating:
                    # single-pass loudnorm normalizes safely without crashing on -inf/nan.
                    loudnorm_filter = (
                        f"loudnorm=I={preset.target_lufs:.2f}:"
                        f"TP={preset.true_peak_dbtp:.2f}:"
                        f"LRA={preset.loudness_range_lra:.2f}"
                    )
                else:
                    # Dead-silent input: do not boost silence noise floor.
                    loudnorm_filter = None

                # Lossy encoding can raise peaks again. Measure the result and, if needed,
                # encode once more with the peaks limited by as much as they were too high.
                peak_ceiling_db: float | None = None
                for _ in range(_MAX_ENCODES):
                    encode_args = self._build_encode_args(
                        input_path=prepped_wav,
                        temp_output_path=tmp_output,
                        loudnorm_filter=loudnorm_filter,
                        preset=preset,
                        peak_ceiling_db=peak_ceiling_db,
                    )
                    self._run_ffmpeg_checked(
                        encode_args, context=f"mastering encode ({preset.preset_id})"
                    )
                    final_loudness = measure_loudness(
                        tmp_output,
                        target_lufs=preset.target_lufs,
                        true_peak_dbtp=preset.true_peak_dbtp,
                        loudness_range_lra=preset.loudness_range_lra,
                        tools=self.tools,
                    )
                    excess = final_loudness.input_tp - preset.true_peak_dbtp
                    if loudnorm_filter is None or not excess > _PEAK_TOLERANCE_DB:
                        break
                    if peak_ceiling_db is None:
                        peak_ceiling_db = preset.true_peak_dbtp
                    peak_ceiling_db -= excess

            # 4. Measure final encoded duration strictly from the encoded file
            final_probe = probe_audio(tmp_output, tools=self.tools)
            if (
                final_probe.sample_rate_hz != preset.sample_rate_hz
                or final_probe.channels != preset.channels
                or preset.format not in final_probe.format_name.split(",")
            ):
                raise AudioMasteringError("Encoded audio does not match the mastering preset")

            # 5. Decode-back verification on the encoded output
            decode_ok = verify_decode_back(tmp_output, tools=self.tools)
            if not decode_ok:
                raise AudioMasteringError(
                    f"Mastered audio failed decode-back verification: {dst_path}"
                )

            measured_lufs = (
                final_loudness.input_i if math.isfinite(final_loudness.input_i) else None
            )
            measured_tp = (
                final_loudness.input_tp if math.isfinite(final_loudness.input_tp) else None
            )

            digest = sha256_file(tmp_output)
            byte_size = tmp_output.stat().st_size

            # 6. Optional archival into ArtifactStore
            should_archive = self.artifact_store is not None if archive is None else bool(archive)
            master_artifact: StoredArtifact | None = None
            delivery_artifact: StoredArtifact | None = None
            if should_archive and self.artifact_store is not None:
                src_ext = src_path.suffix.lstrip(".").lower() or "wav"
                master_artifact = self.artifact_store.store_file("masters", src_path, ext=src_ext)
                delivery_artifact = self.artifact_store.store_file(
                    "delivery", tmp_output, ext=preset.format, expected_sha256=digest
                )

            # Publish only after every requested check and archival operation succeeds.
            os.replace(tmp_output, dst_path)
        finally:
            tmp_output.unlink(missing_ok=True)

        return MasteringResult(
            output_path=dst_path,
            sha256=digest,
            byte_size=byte_size,
            format=preset.format,
            sample_rate_hz=final_probe.sample_rate_hz,
            channels=final_probe.channels,
            duration_ms=final_probe.duration_ms,
            measured_lufs=measured_lufs,
            measured_true_peak_dbtp=measured_tp,
            input_duration_ms=input_probe.duration_ms,
            preset_id=preset.preset_id,
            preset_hash=preset.preset_hash,
            master_artifact=master_artifact,
            delivery_artifact=delivery_artifact,
            decode_verified=decode_ok,
            used_two_pass_loudnorm=used_two_pass,
            tempo=tempo,
        )


__all__ = [
    "AudioMasteringPipeline",
    "AudioProbeInfo",
    "FFmpegTools",
    "LoudnessStats",
    "MasteringResult",
    "decode_to_wav",
    "measure_loudness",
    "probe_audio",
    "verify_decode_back",
]
