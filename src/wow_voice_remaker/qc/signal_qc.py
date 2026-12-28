"""Automated audio signal quality control (decode, silence, clipping, DC, duration, loudness)."""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import (
    AudioProbeInfo,
    FFmpegTools,
    LoudnessStats,
    decode_to_wav,
    measure_loudness,
    probe_audio,
    verify_decode_back,
)
from wow_voice_remaker.audio.pcm import IncompletePCMError, PCMStats, analyze_wav_pcm
from wow_voice_remaker.domain import AudioMasteringError, QCStatus, sha256_file

# Standardized signal QC failure codes
QC_DECODE_FAILED = "QC_DECODE_FAILED"
QC_HASH_MISMATCH = "QC_HASH_MISMATCH"
QC_DEAD_SILENCE = "QC_DEAD_SILENCE"
QC_CLIPPING_EXCEEDED = "QC_CLIPPING_EXCEEDED"
QC_TRUE_PEAK_EXCEEDED = "QC_TRUE_PEAK_EXCEEDED"
QC_DC_OFFSET_EXCEEDED = "QC_DC_OFFSET_EXCEEDED"
QC_EXCESSIVE_SILENCE_RATIO = "QC_EXCESSIVE_SILENCE_RATIO"
QC_DURATION_TOO_SHORT = "QC_DURATION_TOO_SHORT"
QC_DURATION_TOO_LONG = "QC_DURATION_TOO_LONG"
QC_LOUDNESS_OUT_OF_RANGE = "QC_LOUDNESS_OUT_OF_RANGE"


@dataclass(frozen=True, slots=True)
class QCCheckItem:
    """Single structured automated quality-control check result."""

    category: str
    code: str
    passed: bool
    severity: str
    measured_value: str | None = None
    threshold_value: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "code": self.code,
            "passed": self.passed,
            "severity": self.severity,
            "measured_value": self.measured_value,
            "threshold_value": self.threshold_value,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class SignalQCThresholds:
    """Configurable signal-level quality thresholds."""

    max_clipped_ratio: float = 0.005  # 0.5% clipped samples
    mastered_max_true_peak_dbtp: float = -0.5
    raw_max_peak_dbfs: float = -0.1
    max_dc_offset: float = 0.05  # Full-scale ratio
    max_silence_ratio: float = 0.60
    silence_threshold_dbfs: float = -45.0
    dead_silence_peak_dbfs: float = -65.0
    dead_silence_rms_dbfs: float = -60.0
    min_duration_ms: int = 250
    max_duration_ms: int = 120_000
    min_chars_per_sec: float = 5.0
    max_chars_per_sec: float = 32.0
    short_clip_lower_slack_ms: int = 250
    short_clip_upper_slack_ms: int = 2500
    mastered_min_lufs: float = -20.0
    mastered_max_lufs: float = -12.0
    raw_max_rms_dbfs: float = -4.0


@dataclass(frozen=True, slots=True)
class SignalQCReport:
    """Aggregate report emitted by `SignalQCAnalyzer`."""

    audio_path: Path
    is_mastered: bool
    qc_status: QCStatus
    checks: tuple[QCCheckItem, ...]
    probe: AudioProbeInfo | None = None
    pcm_stats: PCMStats | None = None
    loudness: LoudnessStats | None = None

    @property
    def passed(self) -> bool:
        return self.qc_status != QCStatus.FAILED

    @property
    def failed_codes(self) -> tuple[str, ...]:
        return tuple(c.code for c in self.checks if not c.passed)

    @property
    def warning_codes(self) -> tuple[str, ...]:
        return tuple(c.code for c in self.checks if c.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_path": str(self.audio_path),
            "is_mastered": self.is_mastered,
            "qc_status": self.qc_status.value,
            "passed": self.passed,
            "failed_codes": list(self.failed_codes),
            "warning_codes": list(self.warning_codes),
            "checks": [c.to_dict() for c in self.checks],
            "probe": self.probe.to_dict() if self.probe is not None else None,
            "pcm_stats": self.pcm_stats.to_dict() if self.pcm_stats is not None else None,
            "loudness": self.loudness.to_dict() if self.loudness is not None else None,
        }


def _compute_duration_bounds_ms(
    spoken_text: str,
    thresholds: SignalQCThresholds,
) -> tuple[int, int]:
    min_ms = thresholds.min_duration_ms
    max_ms = thresholds.max_duration_ms

    clean_text = " ".join(spoken_text.split())
    if not clean_text:
        return min_ms, max_ms

    char_count = len(clean_text)
    text_min_ms = (
        int(round((char_count / thresholds.max_chars_per_sec) * 1000.0))
        - thresholds.short_clip_lower_slack_ms
    )
    min_bound = max(min_ms, text_min_ms)

    text_max_ms = (
        int(round((char_count / thresholds.min_chars_per_sec) * 1000.0))
        + thresholds.short_clip_upper_slack_ms
    )
    max_bound = min(max_ms, max(min_bound + 500, text_max_ms))
    return min_bound, max_bound


def _format_db(value: float) -> str:
    if not math.isfinite(value):
        return "-inf" if value < 0 else "inf"
    return f"{value:.2f}"


class SignalQCAnalyzer:
    """Inspects WAV or encoded audio files and emits machine-readable signal QC checks."""

    def __init__(
        self,
        thresholds: SignalQCThresholds | None = None,
        tools: FFmpegTools | None = None,
    ) -> None:
        self.thresholds = thresholds or SignalQCThresholds()
        self.tools = tools or FFmpegTools.resolve()

    def _inspect_pcm(self, audio_path: Path, probe: AudioProbeInfo) -> PCMStats:
        is_direct_wav = (
            audio_path.suffix.lower() == ".wav"
            and probe.codec_name.lower().startswith("pcm_")
        )
        if is_direct_wav:
            try:
                return analyze_wav_pcm(
                    audio_path,
                    silence_threshold_dbfs=self.thresholds.silence_threshold_dbfs,
                )
            except IncompletePCMError:
                # FFmpeg can decode the intact prefix into a shorter, apparently valid file.
                raise
            except AudioMasteringError:
                # Some PCM variants (e.g. float WAV) require FFmpeg.
                pass

        with tempfile.TemporaryDirectory(prefix="wvr_qc_pcm_") as raw_tmp:
            decoded_wav = decode_to_wav(
                audio_path,
                Path(raw_tmp) / "decoded.wav",
                tools=self.tools,
            )
            return analyze_wav_pcm(
                decoded_wav,
                silence_threshold_dbfs=self.thresholds.silence_threshold_dbfs,
            )

    def analyze(
        self,
        audio_path: Path | str,
        spoken_text: str = "",
        *,
        is_mastered: bool = True,
        expected_sha256: str | None = None,
    ) -> SignalQCReport:
        """Run all signal QC checks on an audio file and return a structured report."""
        path = Path(audio_path)
        t = self.thresholds
        checks: list[QCCheckItem] = []

        # 1. Container probe & decode-back verification
        if not path.is_file():
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DECODE_FAILED,
                    passed=False,
                    severity="fail",
                    measured_value="missing",
                    threshold_value="decodable",
                    details={"reason": f"Audio file does not exist: {path}"},
                )
            )
            return SignalQCReport(
                audio_path=path,
                is_mastered=is_mastered,
                qc_status=QCStatus.FAILED,
                checks=tuple(checks),
            )

        if expected_sha256 is not None and sha256_file(path) != expected_sha256:
            return SignalQCReport(
                audio_path=path,
                is_mastered=is_mastered,
                qc_status=QCStatus.FAILED,
                checks=(QCCheckItem(
                    category="signal", code=QC_HASH_MISMATCH, passed=False, severity="fail",
                    details={"reason": "Audio SHA-256 differs from the recorded artifact"},
                ),),
            )

        decode_ok = verify_decode_back(path, tools=self.tools)
        probe: AudioProbeInfo | None = None
        probe_error: str | None = None
        try:
            probe = probe_audio(path, tools=self.tools)
        except AudioMasteringError as exc:
            probe_error = str(exc)

        if not decode_ok or probe is None:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DECODE_FAILED,
                    passed=False,
                    severity="fail",
                    measured_value="decode_error",
                    threshold_value="decodable",
                    details={
                        "decode_ok": decode_ok,
                        "probe_error": probe_error,
                    },
                )
            )
            return SignalQCReport(
                audio_path=path,
                is_mastered=is_mastered,
                qc_status=QCStatus.FAILED,
                checks=tuple(checks),
                probe=probe,
            )

        try:
            pcm = self._inspect_pcm(path, probe)
            loudness = measure_loudness(path, tools=self.tools)
        except AudioMasteringError as exc:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DECODE_FAILED,
                    passed=False,
                    severity="fail",
                    measured_value="analysis_error",
                    threshold_value="decodable",
                    details={"reason": str(exc)},
                )
            )
            return SignalQCReport(
                audio_path=path,
                is_mastered=is_mastered,
                qc_status=QCStatus.FAILED,
                checks=tuple(checks),
                probe=probe,
            )

        checks.append(
            QCCheckItem(
                category="signal",
                code="QC_DECODE_OK",
                passed=True,
                severity="info",
                measured_value=f"{probe.format_name}/{probe.codec_name}",
                threshold_value="decodable",
                details=probe.to_dict(),
            )
        )

        # 2. Dead silence detection
        is_dead_silence = (
            pcm.num_frames == 0
            or pcm.peak_dbfs < t.dead_silence_peak_dbfs
            or pcm.rms_dbfs < t.dead_silence_rms_dbfs
        )
        if is_dead_silence:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DEAD_SILENCE,
                    passed=False,
                    severity="fail",
                    measured_value=(
                        f"peak={_format_db(pcm.peak_dbfs)}dBFS,"
                        f"rms={_format_db(pcm.rms_dbfs)}dBFS"
                    ),
                    threshold_value=(
                        f"peak>={t.dead_silence_peak_dbfs:.1f}dBFS,"
                        f"rms>={t.dead_silence_rms_dbfs:.1f}dBFS"
                    ),
                    details={
                        "peak_dbfs": pcm.peak_dbfs if math.isfinite(pcm.peak_dbfs) else None,
                        "rms_dbfs": pcm.rms_dbfs if math.isfinite(pcm.rms_dbfs) else None,
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_SIGNAL_PRESENT_OK",
                    passed=True,
                    severity="info",
                    measured_value=(
                        f"peak={_format_db(pcm.peak_dbfs)}dBFS,"
                        f"rms={_format_db(pcm.rms_dbfs)}dBFS"
                    ),
                    threshold_value=(
                        f"peak>={t.dead_silence_peak_dbfs:.1f}dBFS,"
                        f"rms>={t.dead_silence_rms_dbfs:.1f}dBFS"
                    ),
                )
            )

        # 3. Digital clipping check
        if pcm.clipped_ratio > t.max_clipped_ratio:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_CLIPPING_EXCEEDED,
                    passed=False,
                    severity="fail",
                    measured_value=f"{pcm.clipped_ratio:.6f}",
                    threshold_value=f"<={t.max_clipped_ratio:.6f}",
                    details={
                        "clipped_samples": pcm.clipped_samples,
                        "clipped_ratio": pcm.clipped_ratio,
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_CLIPPING_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{pcm.clipped_ratio:.6f}",
                    threshold_value=f"<={t.max_clipped_ratio:.6f}",
                    details={"clipped_samples": pcm.clipped_samples},
                )
            )

        # 4. Peak / True-Peak check
        if is_mastered:
            peak_val = loudness.input_tp if math.isfinite(loudness.input_tp) else pcm.peak_dbfs
            peak_limit = t.mastered_max_true_peak_dbtp
            peak_unit = "dBTP"
        else:
            peak_val = pcm.peak_dbfs
            peak_limit = t.raw_max_peak_dbfs
            peak_unit = "dBFS"

        if math.isfinite(peak_val) and peak_val > peak_limit:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_TRUE_PEAK_EXCEEDED,
                    passed=False,
                    severity="fail",
                    measured_value=f"{peak_val:.2f}{peak_unit}",
                    threshold_value=f"<={peak_limit:.2f}{peak_unit}",
                    details={
                        "measured_peak": peak_val,
                        "limit": peak_limit,
                        "unit": peak_unit,
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_TRUE_PEAK_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{_format_db(peak_val)}{peak_unit}",
                    threshold_value=f"<={peak_limit:.2f}{peak_unit}",
                )
            )

        # 5. DC offset check
        abs_dc = abs(pcm.dc_offset)
        if abs_dc > t.max_dc_offset:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DC_OFFSET_EXCEEDED,
                    passed=False,
                    severity="fail",
                    measured_value=f"{pcm.dc_offset:.4f}",
                    threshold_value=f"<={t.max_dc_offset:.4f}",
                    details={"dc_offset": pcm.dc_offset, "abs_dc_offset": abs_dc},
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_DC_OFFSET_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{pcm.dc_offset:.4f}",
                    threshold_value=f"<={t.max_dc_offset:.4f}",
                )
            )

        # 6. Excessive silence ratio check
        if pcm.silence_ratio > t.max_silence_ratio:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_EXCESSIVE_SILENCE_RATIO,
                    passed=False,
                    severity="fail",
                    measured_value=f"{pcm.silence_ratio:.4f}",
                    threshold_value=f"<={t.max_silence_ratio:.4f}",
                    details={
                        "silence_ratio": pcm.silence_ratio,
                        "active_ratio": pcm.active_ratio,
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_SILENCE_RATIO_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{pcm.silence_ratio:.4f}",
                    threshold_value=f"<={t.max_silence_ratio:.4f}",
                    details={"active_ratio": pcm.active_ratio},
                )
            )

        # 7. Duration plausibility check
        min_dur_ms, max_dur_ms = _compute_duration_bounds_ms(spoken_text, t)
        dur_ms = probe.duration_ms
        if dur_ms < min_dur_ms:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DURATION_TOO_SHORT,
                    passed=False,
                    severity="fail",
                    measured_value=f"{dur_ms}ms",
                    threshold_value=f">={min_dur_ms}ms",
                    details={
                        "duration_ms": dur_ms,
                        "min_duration_ms": min_dur_ms,
                        "max_duration_ms": max_dur_ms,
                        "text_length": len(" ".join(spoken_text.split())),
                    },
                )
            )
        elif dur_ms > max_dur_ms:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code=QC_DURATION_TOO_LONG,
                    passed=False,
                    severity="fail",
                    measured_value=f"{dur_ms}ms",
                    threshold_value=f"<={max_dur_ms}ms",
                    details={
                        "duration_ms": dur_ms,
                        "min_duration_ms": min_dur_ms,
                        "max_duration_ms": max_dur_ms,
                        "text_length": len(" ".join(spoken_text.split())),
                    },
                )
            )
        else:
            checks.append(
                QCCheckItem(
                    category="signal",
                    code="QC_DURATION_OK",
                    passed=True,
                    severity="info",
                    measured_value=f"{dur_ms}ms",
                    threshold_value=f"[{min_dur_ms}ms,{max_dur_ms}ms]",
                )
            )

        # 8. Loudness range check
        if is_mastered:
            if math.isfinite(loudness.input_i):
                if loudness.input_i < t.mastered_min_lufs or loudness.input_i > t.mastered_max_lufs:
                    checks.append(
                        QCCheckItem(
                            category="signal",
                            code=QC_LOUDNESS_OUT_OF_RANGE,
                            passed=False,
                            severity="fail",
                            measured_value=f"{loudness.input_i:.2f}LUFS",
                            threshold_value=(
                                f"[{t.mastered_min_lufs:.1f},{t.mastered_max_lufs:.1f}]LUFS"
                            ),
                            details={"measured_lufs": loudness.input_i},
                        )
                    )
                else:
                    checks.append(
                        QCCheckItem(
                            category="signal",
                            code="QC_LOUDNESS_OK",
                            passed=True,
                            severity="info",
                            measured_value=f"{loudness.input_i:.2f}LUFS",
                            threshold_value=(
                                f"[{t.mastered_min_lufs:.1f},{t.mastered_max_lufs:.1f}]LUFS"
                            ),
                        )
                    )
            elif is_dead_silence:
                checks.append(
                    QCCheckItem(
                        category="signal",
                        code=QC_LOUDNESS_OUT_OF_RANGE,
                        passed=False,
                        severity="fail",
                        measured_value="-infLUFS",
                        threshold_value=(
                            f"[{t.mastered_min_lufs:.1f},{t.mastered_max_lufs:.1f}]LUFS"
                        ),
                        details={"reason": "Dead silence yielded non-finite integrated loudness"},
                    )
                )
            elif pcm.rms_dbfs > t.raw_max_rms_dbfs:
                checks.append(
                    QCCheckItem(
                        category="signal",
                        code=QC_LOUDNESS_OUT_OF_RANGE,
                        passed=False,
                        severity="fail",
                        measured_value=f"{pcm.rms_dbfs:.2f}dBFS",
                        threshold_value=f"<={t.raw_max_rms_dbfs:.1f}dBFS",
                        details={"rms_dbfs": pcm.rms_dbfs},
                    )
                )
            else:
                checks.append(
                    QCCheckItem(
                        category="signal",
                        code="QC_LOUDNESS_OK",
                        passed=True,
                        severity="info",
                        measured_value=f"{_format_db(pcm.rms_dbfs)}dBFS",
                        threshold_value=f"<={t.raw_max_rms_dbfs:.1f}dBFS",
                        details={"note": "Short clip below EBU R128 gating window"},
                    )
                )
        else:
            if math.isfinite(pcm.rms_dbfs) and pcm.rms_dbfs > t.raw_max_rms_dbfs:
                checks.append(
                    QCCheckItem(
                        category="signal",
                        code=QC_LOUDNESS_OUT_OF_RANGE,
                        passed=False,
                        severity="fail",
                        measured_value=f"{pcm.rms_dbfs:.2f}dBFS",
                        threshold_value=f"<={t.raw_max_rms_dbfs:.1f}dBFS",
                        details={"rms_dbfs": pcm.rms_dbfs},
                    )
                )
            else:
                checks.append(
                    QCCheckItem(
                        category="signal",
                        code="QC_LOUDNESS_OK",
                        passed=True,
                        severity="info",
                        measured_value=f"{_format_db(pcm.rms_dbfs)}dBFS",
                        threshold_value=f"<={t.raw_max_rms_dbfs:.1f}dBFS",
                    )
                )

        if any(not item.passed for item in checks):
            qc_status = QCStatus.FAILED
        elif any(item.severity == "warning" for item in checks):
            qc_status = QCStatus.WARNING
        else:
            qc_status = QCStatus.PASSED

        return SignalQCReport(
            audio_path=path,
            is_mastered=is_mastered,
            qc_status=qc_status,
            checks=tuple(checks),
            probe=probe,
            pcm_stats=pcm,
            loudness=loudness,
        )


__all__ = [
    "QCCheckItem",
    "QC_CLIPPING_EXCEEDED",
    "QC_DC_OFFSET_EXCEEDED",
    "QC_DEAD_SILENCE",
    "QC_DECODE_FAILED",
    "QC_HASH_MISMATCH",
    "QC_DURATION_TOO_LONG",
    "QC_DURATION_TOO_SHORT",
    "QC_EXCESSIVE_SILENCE_RATIO",
    "QC_LOUDNESS_OUT_OF_RANGE",
    "QC_TRUE_PEAK_EXCEEDED",
    "SignalQCAnalyzer",
    "SignalQCReport",
    "SignalQCThresholds",
]
