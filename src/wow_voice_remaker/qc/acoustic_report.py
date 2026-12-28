"""Advisory acoustic report for the rendered masters of a project.

The report reads the project and never writes to it. Consistency describes a
set of clips and goes stale when one of them changes, so it is not stored with
a single artifact.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    AudioMasteringError,
    JobState,
    RemakerError,
    sha256_file,
    utc_now_iso,
)
from wow_voice_remaker.qc.acoustics import AcousticReport, analyze_acoustics
from wow_voice_remaker.qc.consistency import (
    MIN_PROFILE_CLIPS,
    ProfileClip,
    SpeakerEmbedder,
    compare_profile_clips,
)

_MIN_PARALLEL_CLIPS = 16

REPORT_NOTE = (
    "Uncalibrated estimates for listening review. They do not change QC, approval or export."
)

_Task = tuple[str, str, str]


def _analyze_master(task: _Task) -> tuple[AcousticReport | None, str | None]:
    """Top-level so that worker processes can import it."""
    path, digest, text = task
    try:
        if sha256_file(Path(path)) != digest:
            return None, "Master SHA-256 differs from the recorded artifact"
        return analyze_acoustics(path, text), None
    except (AudioMasteringError, OSError) as exc:
        # Messages can contain the workspace path, the report only names the cause.
        return None, "Master is missing" if isinstance(exc, FileNotFoundError) else (
            "Master could not be analyzed as PCM WAV"
        )


def build_acoustic_report(
    db: ProjectDatabase,
    project_id: str,
    resolve_path: Callable[[str], Path],
    *,
    voice_profile_id: str | None = None,
    minimum_clips: int = MIN_PROFILE_CLIPS,
    workers: int = 1,
    embedder: SpeakerEmbedder | None = None,
) -> dict[str, Any]:
    """Analyze current masters and compare the clips of each voice profile."""
    if voice_profile_id is not None and db.fetchone(
        "SELECT id FROM voice_profile WHERE project_id = ? AND id = ?",
        (project_id, voice_profile_id),
    ) is None:
        raise RemakerError(f"Voice profile not found in this project: {voice_profile_id!r}")

    rows = db.fetchall(
        """
        SELECT rj.id AS job_id, rj.voice_profile_id, rj.delivery_artifact_id,
               vp.slug, vp.version, vp.display_name,
               ur.spoken_text, u.id AS utterance_id, u.speaker_key,
               m.rel_path, m.sha256, d.approval_status
        FROM render_job rj
        JOIN artifact m ON m.id = rj.master_artifact_id AND m.project_id = rj.project_id
        JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
        JOIN utterance u ON u.id = ur.utterance_id AND u.project_id = rj.project_id
        JOIN voice_profile vp ON vp.id = rj.voice_profile_id AND vp.project_id = rj.project_id
        LEFT JOIN artifact d ON d.id = rj.delivery_artifact_id AND d.project_id = rj.project_id
        WHERE rj.project_id = ? AND rj.state IN (?, ?) AND m.kind = 'masters'
          AND (? IS NULL OR rj.voice_profile_id = ?)
        ORDER BY vp.slug, vp.version, u.id, rj.created_at, rj.id
        """,
        (project_id, JobState.SUCCEEDED.value, JobState.APPROVED.value,
         voice_profile_id, voice_profile_id),
    )
    # A take that the reviewer already rejected must not define the usual voice.
    current = [row for row in rows if row["approval_status"] != ApprovalStatus.REJECTED.value]
    # Duplicate jobs can share one master. Count identical audio of a voice once.
    unique: dict[tuple[str, str], Any] = {}
    for row in current:
        unique.setdefault((str(row["voice_profile_id"]), str(row["sha256"])), row)
    selected = list(unique.values())

    tasks: Sequence[_Task] = [
        (str(resolve_path(str(row["rel_path"]))), str(row["sha256"]), str(row["spoken_text"]))
        for row in selected
    ]
    if workers > 1 and len(tasks) >= _MIN_PARALLEL_CLIPS:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_analyze_master, tasks, chunksize=4))
    else:
        results = [_analyze_master(task) for task in tasks]

    profiles: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[ProfileClip]] = {}
    unreadable = []
    for row, task, (report, error) in zip(selected, tasks, results, strict=True):
        profile_id = str(row["voice_profile_id"])
        profile = profiles.setdefault(profile_id, {
            "voice_profile_id": profile_id,
            "slug": row["slug"],
            "version": row["version"],
            "display_name": row["display_name"],
            "clips": [],
        })
        if report is None:
            unreadable.append({"job_id": row["job_id"], "error": error})
            continue
        profile["clips"].append({
            "job_id": row["job_id"],
            "delivery_artifact_id": row["delivery_artifact_id"],
            "utterance_id": row["utterance_id"],
            "speaker_key": row["speaker_key"],
            "master_sha256": row["sha256"],
            "spoken_text": row["spoken_text"],
            "acoustics": report.to_dict(),
        })
        vector = tuple(embedder.embed(Path(task[0]))) if embedder is not None else None
        grouped.setdefault(profile_id, []).append(
            ProfileClip(str(row["job_id"]), report, str(row["spoken_text"]), vector)
        )

    hints = 0
    for profile_id, profile in profiles.items():
        comparison = compare_profile_clips(
            grouped.get(profile_id, ()), minimum_clips=minimum_clips
        )
        profile["consistency"] = comparison.to_dict()
        hints += len(comparison.findings) + sum(map(len, comparison.outliers.values()))
        hints += sum(len(clip["acoustics"]["findings"]) for clip in profile["clips"])

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "advisory": True,
        "calibrated": False,
        "note": REPORT_NOTE,
        "speaker_model_id": embedder.model_id if embedder is not None else None,
        "analyzed_clips": sum(len(profile["clips"]) for profile in profiles.values()),
        "rejected_clips_skipped": len(rows) - len(current),
        "finding_count": hints,
        "unreadable": unreadable,
        "profiles": list(profiles.values()),
    }


__all__ = [
    "build_acoustic_report",
]
