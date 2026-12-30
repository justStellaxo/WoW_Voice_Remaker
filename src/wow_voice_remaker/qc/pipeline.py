"""Combined automated QC pipeline with SQLite persistence and approval gating."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    JobState,
    QCStatus,
    RemakerError,
    canonical_json,
    utc_now_iso,
)
from wow_voice_remaker.qc.signal_qc import (
    QC_DECODE_FAILED,
    QC_HASH_MISMATCH,
    QCCheckItem,
    SignalQCAnalyzer,
    SignalQCReport,
)
from wow_voice_remaker.qc.text_qc import PronunciationWatchlist, TextQCAnalyzer, TextQCReport
from wow_voice_remaker.text.pronunciation import PronunciationDictionary


def _read_summary(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True, slots=True)
class QCReport:
    """Combined Signal + optional ASR/Text QC report persisted for an artifact."""

    artifact_id: str
    qc_status: QCStatus
    signal_report: SignalQCReport
    text_report: TextQCReport | None
    checks: tuple[QCCheckItem, ...]
    failed_codes: tuple[str, ...]
    warning_codes: tuple[str, ...]
    checked_at: str

    @property
    def passed(self) -> bool:
        return self.qc_status != QCStatus.FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "qc_status": self.qc_status.value,
            "passed": self.passed,
            "failed_codes": list(self.failed_codes),
            "warning_codes": list(self.warning_codes),
            "checked_at": self.checked_at,
            "signal_report": self.signal_report.to_dict(),
            "text_report": self.text_report.to_dict() if self.text_report is not None else None,
            "checks": [c.to_dict() for c in self.checks],
        }


class QCPipeline:
    """Runs automated signal + ASR QC, persists `qc_result` rows, and enforces approval gates."""

    def __init__(
        self,
        db: ProjectDatabase,
        signal_analyzer: SignalQCAnalyzer | None = None,
        text_analyzer: TextQCAnalyzer | None = None,
    ) -> None:
        self.db = db
        self.signal_analyzer = signal_analyzer
        self.text_analyzer = text_analyzer

    def project_watchlist(self, project_id: str, locale: str) -> PronunciationWatchlist:
        rules = PronunciationDictionary.load_from_db(self.db, project_id, locale=locale)
        return PronunciationWatchlist(
            (entry.term, entry.spoken_form) for entry in rules if entry.watchlist
        )

    def evaluate_artifact(
        self,
        artifact_id: str,
        audio_path: Path | str,
        spoken_text: str,
        *,
        locale: str = "enUS",
        is_mastered: bool = True,
        watchlist: Sequence[str] = (),
        replace_existing: bool = True,
    ) -> QCReport:
        """Evaluate an artifact's audio + optional ASR transcript and persist QC results."""
        artifact_row = self.db.fetchone(
            "SELECT id, project_id, sha256 FROM artifact WHERE id = ?",
            (artifact_id,),
        )
        if artifact_row is None:
            raise RemakerError(f"Artifact not found: {artifact_id!r}")

        project_id = str(artifact_row["project_id"])
        path = Path(audio_path)

        analyzer = self.signal_analyzer or SignalQCAnalyzer()
        signal_report = analyzer.analyze(
            path,
            spoken_text=spoken_text,
            is_mastered=is_mastered,
            expected_sha256=str(artifact_row["sha256"]),
        )

        text_report: TextQCReport | None = None
        if (
            self.text_analyzer is not None
            and QC_DECODE_FAILED not in signal_report.failed_codes
            and QC_HASH_MISMATCH not in signal_report.failed_codes
        ):
            text_report = self.text_analyzer.analyze(
                path,
                spoken_text,
                locale=locale,
                watchlist=watchlist,
                pronunciations=self.project_watchlist(project_id, locale),
            )

        return self.persist_analysis(
            artifact_id, signal_report, text_report, replace_existing=replace_existing
        )

    def _withdraw_job_approval(self, artifact_id: str) -> None:
        self.db.execute(
            """
            UPDATE render_job SET state = ?, updated_at = ?
            WHERE delivery_artifact_id = ? AND state = ?
            """,
            (JobState.SUCCEEDED.value, utc_now_iso(), artifact_id, JobState.APPROVED.value),
        )

    def _previous_text_checks(
        self, artifact_id: str, previous: dict[str, Any]
    ) -> tuple[QCCheckItem, ...]:
        # A caller may append checks for history. Retain only the latest set (the
        # three original WER, name and repetition checks on projects without a count).
        count = previous.get("asr_check_count", 3)
        rows = self.db.fetchall(
            """SELECT * FROM qc_result WHERE artifact_id = ?
               AND check_category IN ('asr', 'text')
               ORDER BY rowid DESC LIMIT ?""",
            (artifact_id, count),
        )
        return tuple(
            QCCheckItem(
                category=row["check_category"], code=row["check_code"],
                passed=bool(row["passed"]), severity=row["severity"],
                measured_value=row["measured_value"], threshold_value=row["threshold_value"],
                details=_read_summary(row["details_json"]),
            )
            for row in reversed(rows)
        )

    def persist_analysis(
        self,
        artifact_id: str,
        signal_report: SignalQCReport,
        text_report: TextQCReport | None,
        *,
        replace_existing: bool = True,
    ) -> QCReport:
        """Store automated checks alongside the latest human review and override history."""
        checked_at = utc_now_iso()
        with self.db.transaction():
            artifact = self.db.fetchone(
                "SELECT approval_status, qc_summary_json FROM artifact WHERE id = ?",
                (artifact_id,),
            )
            if artifact is None:
                raise RemakerError(f"Artifact not found: {artifact_id!r}")
            previous = _read_summary(artifact["qc_summary_json"])
            prior_mode = previous.get("asr_mode")
            if prior_mode is None:
                prior_mode = "legacy" if previous.get("wer") is not None else "none"

            # A narrower recheck must not erase a recognition result or clear its gate.
            if text_report is not None and (
                text_report.skipped
                or (text_report.asr_mode == "simulated" and prior_mode not in ("simulated", "none"))
            ):
                text_report = None
            if text_report is not None:
                text_checks = text_report.checks
                transcript = text_report.transcript
                text_summary = {
                    "asr_mode": text_report.asr_mode,
                    "asr_checked_at": checked_at,
                    "asr_check_count": len(text_checks),
                    "asr_model_id": transcript.model_id if transcript is not None else None,
                    "transcript": text_report.hypothesis_text,
                    "wer": text_report.wer,
                    "cer": text_report.cer,
                }
            else:
                text_checks = (
                    self._previous_text_checks(artifact_id, previous)
                    if prior_mode != "none" else ()
                )
                text_summary = {
                    "asr_mode": prior_mode,
                    "asr_checked_at": previous.get(
                        "asr_checked_at", previous.get("checked_at") if text_checks else None
                    ),
                    "asr_check_count": len(text_checks),
                    "asr_model_id": previous.get("asr_model_id"),
                    "transcript": previous.get("transcript"),
                    "wer": previous.get("wer"),
                    "cer": previous.get("cer"),
                }

            all_checks = signal_report.checks + text_checks
            failed_codes = tuple(c.code for c in all_checks if not c.passed)
            warning_codes = tuple(c.code for c in all_checks if c.severity == "warning")

            if failed_codes:
                qc_status = QCStatus.FAILED
            elif warning_codes:
                qc_status = QCStatus.WARNING
            else:
                qc_status = QCStatus.PASSED

            summary = {
                "qc_status": qc_status.value,
                "checked_at": checked_at,
                "total_checks": len(all_checks),
                "failed_codes": list(failed_codes),
                "warning_codes": list(warning_codes),
                "duration_ms": (
                    signal_report.probe.duration_ms if signal_report.probe is not None else None
                ),
                "measured_lufs": (
                    signal_report.loudness.input_i
                    if signal_report.loudness is not None
                    and math.isfinite(signal_report.loudness.input_i)
                    else None
                ),
                "measured_true_peak_dbtp": (
                    signal_report.loudness.input_tp
                    if signal_report.loudness is not None
                    and math.isfinite(signal_report.loudness.input_tp)
                    else None
                ),
                **text_summary,
            }

            next_approval = str(artifact["approval_status"])
            new_warning = qc_status == QCStatus.WARNING and (
                previous.get("qc_status") != QCStatus.WARNING.value
                or previous.get("warning_codes") != list(warning_codes)
                or previous.get("transcript") != text_summary["transcript"]
            )
            if qc_status == QCStatus.FAILED or new_warning:
                if next_approval == ApprovalStatus.APPROVED.value:
                    next_approval = ApprovalStatus.NEEDS_REVIEW.value
                self._withdraw_job_approval(artifact_id)

            for key in ("approval", "rejection", "pace", "tempo"):
                if key in previous:
                    summary[key] = previous[key]

            if replace_existing:
                if text_report is None:
                    self.db.execute(
                        "DELETE FROM qc_result WHERE artifact_id = ? AND check_category = 'signal'",
                        (artifact_id,),
                    )
                else:
                    self.db.execute(
                        "DELETE FROM qc_result WHERE artifact_id = ? "
                        "AND check_category != 'review'",
                        (artifact_id,),
                    )
            new_checks = all_checks if text_report is not None else signal_report.checks
            for item in new_checks:
                self.db.execute(
                    """
                    INSERT INTO qc_result (
                        id, artifact_id, check_category, check_code, passed,
                        severity, measured_value, threshold_value, details_json, checked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"qcr-{uuid.uuid4().hex[:16]}",
                        artifact_id,
                        item.category,
                        item.code,
                        1 if item.passed else 0,
                        item.severity,
                        item.measured_value,
                        item.threshold_value,
                        canonical_json(item.details),
                        checked_at,
                    ),
                )
            self.db.execute(
                """
                UPDATE artifact
                SET qc_status = ?, qc_summary_json = ?, approval_status = ?
                WHERE id = ?
                """,
                (
                    qc_status.value,
                    canonical_json(summary),
                    next_approval,
                    artifact_id,
                ),
            )

        return QCReport(
            artifact_id=artifact_id,
            qc_status=qc_status,
            signal_report=signal_report,
            text_report=text_report,
            checks=all_checks,
            failed_codes=failed_codes,
            warning_codes=warning_codes,
            checked_at=checked_at,
        )

    def approve_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        *,
        allow_warning: bool = True,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        """Approve an artifact after enforcing QC gating (refuses failed without override)."""
        reviewer = reviewed_by.strip()
        if not reviewer:
            raise RemakerError("reviewed_by must be a non-empty reviewer identifier")

        row = self.db.fetchone(
            "SELECT id, qc_status, qc_summary_json, approval_status FROM artifact WHERE id = ?",
            (artifact_id,),
        )
        if row is None:
            raise RemakerError(f"Artifact not found: {artifact_id!r}")

        qc_status = QCStatus(str(row["qc_status"]))
        reason = (override_reason or "").strip()

        if qc_status == QCStatus.FAILED and not reason:
            raise RemakerError(
                f"Refusing to approve QC-failed artifact {artifact_id!r} without an explicit "
                "non-empty override_reason"
            )
        if qc_status == QCStatus.PENDING and not reason:
            raise RemakerError(
                f"Refusing to approve artifact {artifact_id!r} with pending QC without an "
                "explicit non-empty override_reason"
            )
        if qc_status == QCStatus.WARNING and not allow_warning and not reason:
            raise RemakerError(
                f"Refusing to approve QC-warning artifact {artifact_id!r} when "
                "allow_warning=False without an explicit non-empty override_reason"
            )

        now = utc_now_iso()
        summary = _read_summary(row["qc_summary_json"])
        overridden = bool(reason) and qc_status in (
            QCStatus.FAILED,
            QCStatus.PENDING,
            QCStatus.WARNING,
        )
        summary["approval"] = {
            "reviewed_by": reviewer,
            "approved_at": now,
            "qc_status_at_approval": qc_status.value,
            "overridden": overridden,
            "override_reason": reason or None,
        }

        with self.db.transaction():
            self.db.execute(
                """
                UPDATE artifact
                SET approval_status = ?, qc_summary_json = ?
                WHERE id = ?
                """,
                (
                    ApprovalStatus.APPROVED.value,
                    canonical_json(summary),
                    artifact_id,
                ),
            )
            if overridden:
                self.db.execute(
                    """
                    INSERT INTO qc_result (
                        id, artifact_id, check_category, check_code, passed,
                        severity, measured_value, threshold_value, details_json, checked_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"qcr-{uuid.uuid4().hex[:16]}",
                        artifact_id,
                        "review",
                        "QC_MANUAL_OVERRIDE",
                        1,
                        "warning",
                        qc_status.value,
                        "manual_override",
                        canonical_json(
                            {
                                "reviewed_by": reviewer,
                                "override_reason": reason,
                                "prior_qc_status": qc_status.value,
                            }
                        ),
                        now,
                    ),
                )

        return {
            "artifact_id": artifact_id,
            "qc_status": qc_status.value,
            "approval_status": ApprovalStatus.APPROVED.value,
            "reviewed_by": reviewer,
            "approved_at": now,
            "overridden": overridden,
            "override_reason": reason or None,
        }

    def reject_artifact(
        self,
        artifact_id: str,
        reviewed_by: str,
        reason: str,
    ) -> dict[str, Any]:
        """Mark an artifact rejected with reviewer provenance."""
        reviewer = reviewed_by.strip()
        clean_reason = reason.strip()
        if not reviewer:
            raise RemakerError("reviewed_by must be non-empty")
        if not clean_reason:
            raise RemakerError("Rejection reason must be non-empty")

        row = self.db.fetchone(
            "SELECT id, qc_status, qc_summary_json FROM artifact WHERE id = ?",
            (artifact_id,),
        )
        if row is None:
            raise RemakerError(f"Artifact not found: {artifact_id!r}")

        now = utc_now_iso()
        summary = _read_summary(row["qc_summary_json"])
        summary["rejection"] = {
            "reviewed_by": reviewer,
            "rejected_at": now,
            "reason": clean_reason,
        }

        with self.db.transaction():
            self.db.execute(
                "UPDATE artifact SET approval_status = ?, qc_summary_json = ? WHERE id = ?",
                (ApprovalStatus.REJECTED.value, canonical_json(summary), artifact_id),
            )
            self._withdraw_job_approval(artifact_id)

        return {
            "artifact_id": artifact_id,
            "qc_status": str(row["qc_status"]),
            "approval_status": ApprovalStatus.REJECTED.value,
            "reviewed_by": reviewer,
            "rejected_at": now,
            "reason": clean_reason,
        }

    def get_qc_results(self, artifact_id: str) -> list[dict[str, Any]]:
        """Fetch persisted `qc_result` rows for an artifact."""
        rows = self.db.fetchall(
            """
            SELECT id, artifact_id, check_category, check_code, passed, severity,
                   measured_value, threshold_value, details_json, checked_at
            FROM qc_result
            WHERE artifact_id = ?
            ORDER BY checked_at ASC, id ASC
            """,
            (artifact_id,),
        )
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["passed"] = bool(item["passed"])
            if item["details_json"]:
                try:
                    item["details"] = json.loads(str(item["details_json"]))
                except json.JSONDecodeError:
                    item["details"] = {}
            else:
                item["details"] = {}
            results.append(item)
        return results


__all__ = ["QCPipeline", "QCReport"]
