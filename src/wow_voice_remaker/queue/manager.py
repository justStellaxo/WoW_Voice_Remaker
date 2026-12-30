"""Persistent SQLite render queue with cache deduplication and crash-safe lease recovery."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.worker_wav import verify_synthesis_result
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    ConfigError,
    ContentType,
    DeliveryPlan,
    JobState,
    QCStatus,
    SecurityError,
    WorkerError,
    canonical_json,
    strict_json_object,
    utc_now_iso,
)
from wow_voice_remaker.providers.contracts import SynthesisRequest, SynthesisResult, TTSProvider
from wow_voice_remaker.queue.cache_key import normalize_generation_params, revision_cache_key
from wow_voice_remaker.security.secrets import LogRedactor
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.assignment import (
    AssignmentResolution,
    AssignmentResolver,
    VoiceKey,
    voice_key,
)
from wow_voice_remaker.voices.cultures import culture_delivery
from wow_voice_remaker.voices.delivery import SELECTED_ANCHOR_JOIN, anchored_delivery
from wow_voice_remaker.voices.registry import VoiceRegistry, voice_is_eligible

_EXCLUDED_DYNAMIC_STATUS = "excluded_dynamic"
_CANCELLABLE_STATES: frozenset[str] = frozenset(
    {
        JobState.PENDING.value,
        JobState.RUNNING.value,
        JobState.FAILED.value,
    }
)


def _format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw.strip())
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class QueueBuildReport:
    """Summary returned by `RenderQueueManager.build_queue`."""

    created: int
    cache_hits: int
    skipped_excluded: int
    total_considered: int
    skipped_progress: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "created": self.created,
            "cache_hits": self.cache_hits,
            "skipped_excluded": self.skipped_excluded,
            "skipped_progress": self.skipped_progress,
            "total_considered": self.total_considered,
        }


@dataclass(frozen=True, slots=True)
class QueueRunReport:
    """Summary returned by `RenderQueueManager.run_batch`.

    Disjoint outcome invariant: `processed == succeeded + cache_hits + failed + cancelled`.
    """

    processed: int
    succeeded: int
    cache_hits: int
    failed: int
    cancelled: int
    paused: bool
    reclaimed_stale: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "processed": self.processed,
            "succeeded": self.succeeded,
            "cache_hits": self.cache_hits,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "paused": self.paused,
            "reclaimed_stale": self.reclaimed_stale,
        }


@dataclass(frozen=True, slots=True)
class QueueStatusSummary:
    """Per-state counts and total number of render jobs for a project."""

    counts_by_state: dict[str, int]
    total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "counts_by_state": dict(self.counts_by_state),
            "total": self.total,
        }


class RenderQueueManager:
    """SQLite-backed render job queue with content-addressed caching and lease recovery."""

    def __init__(self, db: ProjectDatabase, artifact_store: ArtifactStore) -> None:
        self.db = db
        self.artifact_store = artifact_store
        self.registry = VoiceRegistry(db)
        self.resolver = AssignmentResolver(db)

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single render_job row by ID, or None if not found."""
        row = self.db.fetchone("SELECT * FROM render_job WHERE id = ?", (job_id,))
        return dict(row) if row is not None else None

    def list_jobs(
        self,
        project_id: str,
        *,
        state: JobState | str | None = None,
    ) -> list[dict[str, Any]]:
        """List render jobs for a project, optionally filtered by state."""
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]
        if state is not None:
            job_state = state if isinstance(state, JobState) else JobState(state)
            clauses.append("state = ?")
            params.append(job_state.value)
        sql = (
            "SELECT * FROM render_job WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at ASC, id ASC"
        )
        return [dict(r) for r in self.db.fetchall(sql, params)]

    def status(self, project_id: str) -> QueueStatusSummary:
        """Return counts of render jobs by canonical `JobState` and total count."""
        counts: dict[str, int] = {state.value: 0 for state in JobState}
        rows = self.db.fetchall(
            """
            SELECT state, COUNT(*) AS cnt
            FROM render_job
            WHERE project_id = ?
            GROUP BY state
            """,
            (project_id,),
        )
        for row in rows:
            state_key = str(row["state"])
            counts[state_key] = int(row["cnt"])
        return QueueStatusSummary(counts_by_state=counts, total=sum(counts.values()))

    # ------------------------------------------------------------------
    # Internal cache & artifact helpers
    # ------------------------------------------------------------------

    def _find_intact_cached_master_artifact(
        self,
        project_id: str,
        cache_key: str,
        *,
        profile_id: str,
        delivery: DeliveryPlan,
        revision_id: str | None = None,
        preset_id: str | None = None,
    ) -> str | None:
        """Find a verified master, optionally requiring a link to this exact revision."""
        rows = self.db.execute(
            """
            SELECT a.id AS artifact_id, a.rel_path, a.sha256, ur.delivery_plan_json
            FROM render_job rj
            JOIN artifact a ON a.id = rj.master_artifact_id AND a.project_id = rj.project_id
            JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
            WHERE rj.project_id = ? AND rj.cache_key = ?
              AND rj.voice_profile_id = ?
              AND (? IS NULL OR rj.utterance_revision_id = ?)
              AND (? IS NULL OR rj.mastering_preset_id = ?)
              AND rj.state IN (?, ?) AND a.kind = 'masters'
              AND a.approval_status != ?
            ORDER BY rj.updated_at DESC, rj.id DESC
            """,
            (
                project_id, cache_key, profile_id, revision_id, revision_id, preset_id, preset_id,
                JobState.APPROVED.value, JobState.SUCCEEDED.value, ApprovalStatus.REJECTED.value,
            ),
        )
        try:
            for row in rows:
                # Older databases used the text alone, even for non-neutral delivery.
                plan = DeliveryPlan.from_dict(strict_json_object(row["delivery_plan_json"]))
                if plan != delivery:
                    continue
                try:
                    if self.artifact_store.verify(str(row["rel_path"]), str(row["sha256"])):
                        return str(row["artifact_id"])
                except SecurityError:
                    continue
        finally:
            rows.close()
        return None

    def _has_active_job_for_cache_key(
        self, project_id: str, cache_key: str, profile_id: str, revision_id: str
    ) -> bool:
        row = self.db.fetchone(
            """
            SELECT id FROM render_job
            WHERE project_id = ? AND cache_key = ?
              AND voice_profile_id = ? AND utterance_revision_id = ?
              AND state IN (?, ?)
            LIMIT 1
            """,
            (project_id, cache_key, profile_id, revision_id,
             JobState.PENDING.value, JobState.RUNNING.value),
        )
        return row is not None

    def _resolve_verified_artifact_path(
        self,
        project_id: str,
        kind: str,
        sha256_hex: str | None,
    ) -> Path | None:
        if not sha256_hex:
            return None
        row = self.db.fetchone(
            """
            SELECT rel_path, sha256
            FROM artifact
            WHERE project_id = ? AND kind = ? AND sha256 = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (project_id, kind, sha256_hex),
        )
        if row is None:
            return None
        rel_path = str(row["rel_path"])
        try:
            if self.artifact_store.verify(rel_path, str(row["sha256"])):
                return self.artifact_store.resolve_path(rel_path)
        except SecurityError:
            return None
        return None

    # ------------------------------------------------------------------
    # Queue construction
    # ------------------------------------------------------------------

    def build_queue(
        self,
        project_id: str,
        *,
        provider_id: str,
        model_revision: str,
        mastering_preset_id: str,
        mastering_preset_hash: str,
        generation_params: Mapping[str, Any] | None = None,
        max_attempts: int = 3,
        only_approved_revisions: bool = False,
        game_flavor: str | None = None,
        skip_progress: bool = False,
    ) -> QueueBuildReport:
        """Enqueue render jobs for latest active utterance revisions with cache deduplication.

        With `game_flavor`, lines of the project's other game versions are left alone.
        With `skip_progress`, quest progress lines get no job, because the player never plays them.
        """
        if self.db.get_project(project_id) is None:
            raise KeyError(f"Project not found: {project_id!r}")

        clean_provider = provider_id.strip()
        clean_model_rev = model_revision.strip()
        clean_preset_id = mastering_preset_id.strip()
        clean_preset_hash = mastering_preset_hash.strip()
        if not clean_provider:
            raise ValueError("provider_id must be non-empty")
        if not clean_model_rev:
            raise ValueError("model_revision must be non-empty")
        if not clean_preset_id:
            raise ValueError("mastering_preset_id must be non-empty")
        if not clean_preset_hash:
            raise ValueError("mastering_preset_hash must be non-empty")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

        norm_gen_params = normalize_generation_params(generation_params)
        gen_params_json = canonical_json(norm_gen_params)

        if only_approved_revisions:
            rev_filter_sql = "AND ur2.approval_status = ?"
            query_params: tuple[Any, ...] = (ApprovalStatus.APPROVED.value, project_id)
        else:
            rev_filter_sql = "AND ur2.approval_status != ?"
            query_params = (ApprovalStatus.REJECTED.value, project_id)

        rows = self.db.fetchall(
            f"""
            SELECT
                u.id AS utterance_id,
                u.game_flavor AS game_flavor,
                u.locale AS locale,
                u.content_type AS content_type,
                u.npc_id AS npc_id,
                u.speaker_key AS speaker_key,
                u.effective_source_text AS source_text,
                ur.id AS revision_id,
                ur.spoken_text AS spoken_text,
                ur.spoken_text_sha256 AS spoken_text_sha256,
                ur.delivery_plan_json AS delivery_plan_json,
                ur.dynamic_var_status AS dynamic_var_status
            FROM effective_utterance u
            JOIN current_utterance_revision ur ON ur.id = (
                SELECT ur2.id
                FROM current_utterance_revision ur2
                WHERE ur2.utterance_id = u.id
                  {rev_filter_sql}
                ORDER BY ur2.revision_number DESC
                LIMIT 1
            )
            WHERE u.project_id = ? AND (? IS NULL OR u.game_flavor = ?)
            ORDER BY u.created_at ASC, u.id ASC
            """,
            (*query_params, game_flavor, game_flavor),
        )

        created = 0
        cache_hits = 0
        skipped_excluded = 0
        skipped_progress = 0
        total_considered = 0

        resolutions: dict[VoiceKey, AssignmentResolution] = {}
        profile_cache: dict[str, dict[str, Any]] = {}
        now = utc_now_iso()

        with self.db.transaction():
            resolver = self.resolver.for_batch(project_id) if rows else self.resolver
            for row in rows:
                total_considered += 1

                if skip_progress and row["content_type"] == ContentType.PROGRESS.value:
                    skipped_progress += 1
                    continue

                if (
                    row["dynamic_var_status"] == _EXCLUDED_DYNAMIC_STATUS
                    or not row["spoken_text"].strip()
                ):
                    skipped_excluded += 1
                    continue

                key = voice_key(row["npc_id"], row["speaker_key"], row["source_text"])
                resolution = resolutions.get(key)
                if resolution is None:
                    resolution = resolutions[key] = resolver.resolve_line(project_id, key)

                profile_id = resolution.voice_profile_id
                profile = profile_cache.get(profile_id)
                if profile is None:
                    profile = self.registry.require_profile(profile_id)
                    profile_cache[profile_id] = profile

                delivery = DeliveryPlan.from_dict(strict_json_object(row["delivery_plan_json"]))
                anchor = profile["delivery_anchors"].get(delivery.style.strip().lower(), {})
                if (
                    resolution.needs_reassignment
                    or profile["project_id"] != project_id
                    or not voice_is_eligible(
                        profile, allow_preview=not anchor.get("reference_audio_sha256")
                    )
                ):
                    skipped_excluded += 1
                    continue

                revision_id = str(row["revision_id"])
                cache_key = revision_cache_key(
                    game_flavor=str(row["game_flavor"]),
                    locale=str(row["locale"]),
                    spoken_text_sha256=str(row["spoken_text_sha256"]),
                    delivery=delivery,
                    profile_hash=str(profile["profile_revision_hash"]),
                    provider_id=clean_provider,
                    model_revision=clean_model_rev,
                    generation_params=norm_gen_params,
                    preset_hash=clean_preset_hash,
                )

                # Every revision needs its own job for approval and export, even
                # when synthesis can reuse another revision's master later.
                if self._find_intact_cached_master_artifact(
                    project_id, cache_key, profile_id=profile_id,
                    revision_id=revision_id, delivery=delivery, preset_id=clean_preset_id,
                ) is not None:
                    cache_hits += 1
                    continue

                if self._has_active_job_for_cache_key(
                    project_id, cache_key, profile_id, revision_id
                ):
                    continue

                job_id = f"rjob-{uuid.uuid4().hex[:16]}"
                self.db.execute(
                    """
                    INSERT INTO render_job (
                        id, project_id, utterance_revision_id, voice_profile_id,
                        provider_id, model_revision, generation_params_json,
                        mastering_preset_id, cache_key, state, attempt_count,
                        max_attempts, lease_owner, lease_expires_at,
                        error_code, error_message,
                        master_artifact_id, delivery_artifact_id,
                        created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?, 0,
                        ?, NULL, NULL,
                        NULL, NULL,
                        NULL, NULL,
                        ?, ?
                    )
                    """,
                    (
                        job_id,
                        project_id,
                        str(row["revision_id"]),
                        profile_id,
                        clean_provider,
                        clean_model_rev,
                        gen_params_json,
                        clean_preset_id,
                        cache_key,
                        JobState.PENDING.value,
                        int(max_attempts),
                        now,
                        now,
                    ),
                )
                created += 1

        return QueueBuildReport(
            created=created,
            cache_hits=cache_hits,
            skipped_excluded=skipped_excluded,
            total_considered=total_considered,
            skipped_progress=skipped_progress,
        )

    # ------------------------------------------------------------------
    # Crash recovery / stale lease reclamation
    # ------------------------------------------------------------------

    def reclaim_stale_jobs(
        self,
        project_id: str,
        *,
        now_iso: str | None = None,
        force_all_running: bool = False,
    ) -> list[str]:
        """Reclaim expired (or all, on crash recovery) `running` render jobs.

        Jobs whose `attempt_count >= max_attempts` transition to `failed` with
        `error_code = 'E_MAX_ATTEMPTS'`; all other reclaimed jobs return to `pending`
        with lease metadata cleared.
        """
        effective_now = now_iso.strip() if now_iso else utc_now_iso()
        now_dt = _parse_utc_iso(effective_now)
        reclaimed: list[str] = []

        with self.db.transaction():
            rows = self.db.fetchall(
                """
                SELECT id, attempt_count, max_attempts, lease_expires_at
                FROM render_job
                WHERE project_id = ? AND state = ?
                ORDER BY created_at ASC, id ASC
                """,
                (project_id, JobState.RUNNING.value),
            )

            for row in rows:
                lease_expires_raw = row["lease_expires_at"]
                if not force_all_running and lease_expires_raw is not None:
                    if _parse_utc_iso(str(lease_expires_raw)) > now_dt:
                        continue

                job_id = str(row["id"])
                attempt_count = int(row["attempt_count"])
                max_attempts = int(row["max_attempts"])

                if attempt_count >= max_attempts:
                    self.db.execute(
                        """
                        UPDATE render_job
                        SET state = ?,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            error_code = ?,
                            error_message = ?,
                            updated_at = ?
                        WHERE id = ? AND state = ?
                        """,
                        (
                            JobState.FAILED.value,
                            "E_MAX_ATTEMPTS",
                            (
                                f"Render job exhausted max_attempts ({max_attempts}) "
                                "during stale lease recovery"
                            ),
                            effective_now,
                            job_id,
                            JobState.RUNNING.value,
                        ),
                    )
                else:
                    self.db.execute(
                        """
                        UPDATE render_job
                        SET state = ?,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            updated_at = ?
                        WHERE id = ? AND state = ?
                        """,
                        (
                            JobState.PENDING.value,
                            effective_now,
                            job_id,
                            JobState.RUNNING.value,
                        ),
                    )
                reclaimed.append(job_id)

        return reclaimed

    # ------------------------------------------------------------------
    # Queue execution
    # ------------------------------------------------------------------

    def _select_pending_batch(
        self,
        project_id: str,
        *,
        limit: int,
        exclude_job_ids: set[str],
        identity: tuple[str, str] | None = None,
    ) -> list[tuple[str, str, str]]:
        provider, revision = identity or (None, None)
        cursor = self.db.execute(
            """
            SELECT id, provider_id, model_revision
            FROM render_job rj
            WHERE project_id = ? AND state = ?
              AND (? IS NULL OR (rj.provider_id = ? AND rj.model_revision = ?))
              AND NOT EXISTS (
                  SELECT 1 FROM render_job other
                  WHERE other.project_id = rj.project_id AND other.cache_key = rj.cache_key
                    AND other.voice_profile_id = rj.voice_profile_id AND other.state = ?
              )
            ORDER BY created_at ASC, id ASC
            """,
            (
                project_id, JobState.PENDING.value, provider, provider, revision,
                JobState.RUNNING.value,
            ),
        )
        selected: list[tuple[str, str, str]] = []
        for row in cursor:
            job_id = str(row["id"])
            if job_id in exclude_job_ids:
                continue
            selected.append((job_id, str(row["provider_id"]), str(row["model_revision"])))
            if len(selected) >= limit:
                break
        cursor.close()
        return selected

    def has_matching_work(self, project_id: str, identity: tuple[str, str]) -> bool:
        """Check the selected worker before opening a model or reserving any GPU memory."""
        if self._select_pending_batch(
            project_id, limit=1, exclude_job_ids=set(), identity=identity
        ):
            return True
        if self._select_pending_batch(project_id, limit=1, exclude_job_ids=set()):
            raise ValueError(f"No pending job matches provider and revision {identity}")
        return False

    def _lease_job(
        self,
        job_id: str,
        *,
        lease_owner: str,
        lease_ttl_seconds: int,
    ) -> dict[str, Any] | None:
        now_dt = datetime.now(UTC)
        now_iso = _format_utc_iso(now_dt)
        expires_iso = _format_utc_iso(now_dt + timedelta(seconds=lease_ttl_seconds))

        with self.db.transaction():
            # Recheck before spending an attempt, including cache-only jobs.
            ctx = self.db.fetchone(
                f"""
                SELECT vp.*, ur.approval_status AS text_status, ur.dynamic_var_status,
                       ur.spoken_text,
                       va.reference_audio_sha256 AS anchor_audio_sha256,
                       va.style_params_json AS anchor_params
                FROM render_job j
                JOIN voice_profile vp ON vp.id = j.voice_profile_id AND vp.project_id = j.project_id
                JOIN current_utterance_revision ur ON ur.id = j.utterance_revision_id
                JOIN utterance u ON u.id = ur.utterance_id AND u.project_id = j.project_id
                {SELECTED_ANCHOR_JOIN}
                WHERE j.id = ? AND j.state = 'pending'
                """,
                (job_id,),
            )
            if (
                ctx is None or not voice_is_eligible(
                    dict(ctx), allow_preview=not ctx["anchor_audio_sha256"]
                )
                or ctx["text_status"] == ApprovalStatus.REJECTED
                or ctx["dynamic_var_status"] == _EXCLUDED_DYNAMIC_STATUS
                or not ctx["spoken_text"].strip()
            ):
                self.db.execute(
                    """
                    UPDATE render_job
                    SET state = 'cancelled', error_code = 'E_SOURCE_INVALIDATED',
                        error_message = 'Text or voice is no longer eligible', updated_at = ?
                    WHERE id = ? AND state = 'pending'
                    """,
                    (now_iso, job_id),
                )
                return None
            cur = self.db.execute(
                """
                UPDATE render_job
                SET state = ?,
                    attempt_count = attempt_count + 1,
                    lease_owner = ?,
                    lease_expires_at = ?,
                    updated_at = ?
                WHERE id = ? AND state = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM render_job other
                      WHERE other.project_id = render_job.project_id
                        AND other.cache_key = render_job.cache_key
                        AND other.voice_profile_id = render_job.voice_profile_id
                        AND other.state = ?
                  )
                """,
                (
                    JobState.RUNNING.value,
                    lease_owner,
                    expires_iso,
                    now_iso,
                    job_id,
                    JobState.PENDING.value,
                    JobState.RUNNING.value,
                ),
            )
            if cur.rowcount != 1:
                return None

            row = self.db.fetchone(
                """
                SELECT
                    rj.id AS job_id,
                    rj.project_id AS project_id,
                    rj.utterance_revision_id AS utterance_revision_id,
                    rj.voice_profile_id AS voice_profile_id,
                    rj.provider_id AS provider_id,
                    rj.model_revision AS model_revision,
                    rj.generation_params_json AS generation_params_json,
                    rj.mastering_preset_id AS mastering_preset_id,
                    rj.cache_key AS cache_key,
                    rj.attempt_count AS attempt_count,
                    rj.max_attempts AS max_attempts,
                    ur.spoken_text AS spoken_text,
                    ur.delivery_plan_json AS delivery_plan_json,
                    u.locale AS locale,
                    vp.archetype_id AS archetype_id,
                    vp.design_instruction AS design_instruction,
                    vp.reference_audio_sha256 AS reference_audio_sha256,
                    vp.reference_transcript AS reference_transcript,
                    vp.reusable_prompt_sha256 AS reusable_prompt_sha256
                FROM render_job rj
                JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
                JOIN utterance u ON u.id = ur.utterance_id
                JOIN voice_profile vp ON vp.id = rj.voice_profile_id
                WHERE rj.id = ?
                """,
                (job_id,),
            )
            if row is None:
                return None
            job = dict(row)
            job["anchor_params"] = ctx["anchor_params"]
            anchor_audio = ctx["anchor_audio_sha256"]
            if anchor_audio:
                # A base prompt and transcript describe a specific recording.
                if job["reference_audio_sha256"] != anchor_audio:
                    job["reference_transcript"] = None
                job["reference_audio_sha256"] = anchor_audio
                job["reusable_prompt_sha256"] = None
            return job

    def _build_synthesis_request(
        self,
        job_ctx: Mapping[str, Any],
        output_wav_path: Path,
    ) -> SynthesisRequest:
        project_id = str(job_ctx["project_id"])
        gen_params = normalize_generation_params(
            strict_json_object(job_ctx["generation_params_json"])
        )
        seed = gen_params.get("seed", 0)

        raw_fault = gen_params.get("fault_inject")
        fault_inject = str(raw_fault) if isinstance(raw_fault, str) and raw_fault else None

        extra_params = {
            k: v for k, v in gen_params.items() if k not in ("seed", "fault_inject")
        }

        delivery_data = strict_json_object(job_ctx["delivery_plan_json"])
        anchor = job_ctx.get("anchor_params")
        delivery = anchored_delivery(
            DeliveryPlan.from_dict(delivery_data),
            strict_json_object(anchor) if anchor is not None else {},
        )

        archetype_hints: dict[str, str] = {}
        if job_ctx.get("archetype_id"):
            archetype_hints["archetype_id"] = str(job_ctx["archetype_id"])

        ref_audio_path = self._resolve_verified_artifact_path(
            project_id, "references", job_ctx.get("reference_audio_sha256")
        )
        prompt_path = self._resolve_verified_artifact_path(
            project_id, "cache", job_ctx.get("reusable_prompt_sha256")
        )

        if job_ctx.get("reference_audio_sha256") and ref_audio_path is None:
            raise SecurityError("Voice reference is missing or has changed")
        if job_ctx.get("reusable_prompt_sha256") and prompt_path is None:
            raise SecurityError("Reusable voice prompt is missing or has changed")
        design = str(job_ctx.get("design_instruction") or "").strip()
        style = delivery.instruction.strip()
        if ref_audio_path is not None or prompt_path is not None:
            # The recording already carries the accent. Engines that clone from its transcript
            # would lose that by receiving a style text, so only remind the others.
            design = (
                culture_delivery(self.db.db_path, job_ctx.get("archetype_id"), design)
                if style or not job_ctx.get("reference_transcript") else ""
            )
        if design and job_ctx["provider_id"] != "synthetic-tts-local":
            delivery = replace(delivery, instruction=" ".join((design, style)).strip())

        return SynthesisRequest(
            job_id=str(job_ctx["job_id"]),
            text=str(job_ctx["spoken_text"]),
            locale=str(job_ctx["locale"]),
            voice_profile_id=str(job_ctx["voice_profile_id"]),
            output_wav_path=output_wav_path,
            delivery=delivery,
            seed=seed,
            reference_audio_path=ref_audio_path,
            reference_transcript=job_ctx.get("reference_transcript"),
            reusable_prompt_path=prompt_path,
            archetype_hints=archetype_hints,
            extra_params=extra_params,
            fault_inject=fault_inject,
        )

    def _complete_with_cached_master(
        self,
        job_id: str,
        cached_master_artifact_id: str,
        lease_owner: str,
    ) -> str:
        """Transition a running job to `succeeded` using a verified cached master artifact.

        Never transitions automatically to `approved`. Returns resulting state category:
        `'cache_hit'` or `'cancelled'`.
        """
        now = utc_now_iso()
        with self.db.transaction():
            cur = self.db.execute(
                """
                UPDATE render_job
                SET state = ?,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    master_artifact_id = ?,
                    updated_at = ?
                WHERE id = ? AND state = ? AND lease_owner = ?
                """,
                (
                    JobState.SUCCEEDED.value,
                    cached_master_artifact_id,
                    now,
                    job_id,
                    JobState.RUNNING.value,
                    lease_owner,
                ),
            )
            if cur.rowcount == 1:
                return "cache_hit"
        return "cancelled"

    def _complete_with_synthesized_master(
        self,
        *,
        project_id: str,
        job_id: str,
        lease_owner: str,
        wav_path: Path,
        sample_rate_hz: int,
        channels: int,
        duration_ms: int,
    ) -> str:
        """Store master WAV, insert `artifact` row, and mark job `succeeded` (never `approved`)."""
        pre_state = self.db.fetchone(
            "SELECT state FROM render_job WHERE id = ? AND lease_owner = ?",
            (job_id, lease_owner),
        )
        if pre_state is None or str(pre_state["state"]) != JobState.RUNNING.value:
            return "cancelled"

        stored = self.artifact_store.store_file("masters", wav_path, ext="wav")
        artifact_id = f"art-{uuid.uuid4().hex[:16]}"
        now = utc_now_iso()

        with self.db.transaction():
            state_row = self.db.fetchone(
                "SELECT state FROM render_job WHERE id = ? AND lease_owner = ?",
                (job_id, lease_owner),
            )
            if state_row is None or str(state_row["state"]) != JobState.RUNNING.value:
                return "cancelled"

            self.db.execute(
                """
                INSERT INTO artifact (
                    id, project_id, kind, rel_path, sha256, byte_size, format,
                    sample_rate_hz, channels, duration_ms,
                    qc_status, qc_summary_json, approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    artifact_id,
                    project_id,
                    "masters",
                    stored.rel_path,
                    stored.sha256,
                    stored.byte_size,
                    "wav",
                    int(sample_rate_hz),
                    int(channels),
                    int(duration_ms),
                    QCStatus.PENDING.value,
                    ApprovalStatus.DRAFT.value,
                    now,
                ),
            )
            self.db.execute(
                """
                UPDATE render_job
                SET state = ?,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    master_artifact_id = ?,
                    updated_at = ?
                WHERE id = ? AND state = ? AND lease_owner = ?
                """,
                (
                    JobState.SUCCEEDED.value,
                    artifact_id,
                    now,
                    job_id,
                    JobState.RUNNING.value,
                    lease_owner,
                ),
            )
        return "succeeded"

    def _record_job_error(
        self,
        *,
        leased: Mapping[str, Any],
        lease_owner: str,
        exc: Exception,
    ) -> str:
        """A cancelled or re-leased job can no longer be changed by this attempt."""
        next_state = JobState.FAILED
        unavailable = isinstance(exc, WorkerError) and exc.code == "E_MODEL_LOAD"
        if isinstance(exc, WorkerError):
            error_code = exc.code
            error_message = exc.message
            if unavailable:
                # Lazy imports can fail after a successful worker handshake.
                # Fixing the runtime must not require retrying every line.
                next_state = JobState.PENDING
            elif exc.code == "E_CANCELLED":
                next_state = JobState.CANCELLED
            elif exc.retryable and leased["attempt_count"] < leased["max_attempts"]:
                next_state = JobState.PENDING
        else:
            error_code = "E_SYNTHESIS_FAILED"
            error_message = f"{type(exc).__name__}: {exc}"

        with self.db.transaction():
            cur = self.db.execute(
                """
                UPDATE render_job
                SET state = ?, lease_owner = NULL, lease_expires_at = NULL,
                    attempt_count = MAX(0, attempt_count - ?),
                    error_code = ?, error_message = ?, updated_at = ?
                WHERE id = ? AND state = ? AND lease_owner = ?
                """,
                (
                    next_state.value,
                    int(unavailable),
                    error_code,
                    LogRedactor().redact_text(error_message),
                    utc_now_iso(),
                    leased["job_id"],
                    JobState.RUNNING.value,
                    lease_owner,
                ),
            )
        if not cur.rowcount or next_state == JobState.CANCELLED:
            return "cancelled"
        return "model_unavailable" if unavailable else "failed"

    def run_batch(
        self,
        project_id: str,
        tts_provider: TTSProvider,
        *,
        additional_providers: Sequence[TTSProvider] = (),
        batch_size: int = 16,
        max_jobs: int | None = None,
        lease_owner: str = "worker-1",
        lease_ttl_seconds: int = 300,
        should_pause: Callable[[], bool] | None = None,
        reclaim_stale: bool = True,
    ) -> QueueRunReport:
        """Run at most one synthesis at a time per independent provider.

        The caller owns provider lifetimes. Only synthesis leaves the database thread.
        Pausing stops new leases and lets jobs already in flight finish.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if max_jobs is not None and (type(max_jobs) is not int or max_jobs < 0):
            raise ValueError(f"max_jobs must be >= 0 or None, got {max_jobs}")
        if type(lease_ttl_seconds) is not int or lease_ttl_seconds < 1:
            raise ValueError(f"lease_ttl_seconds must be >= 1, got {lease_ttl_seconds}")
        clean_owner = lease_owner.strip()
        if not clean_owner:
            raise ValueError("lease_owner must be non-empty")

        providers = (tts_provider, *additional_providers)
        if len({id(p) for p in providers}) != len(providers):
            raise ValueError("Parallel synthesis requires separate provider instances")
        # A restarted process may reuse the same label while an expired attempt is finishing.
        owner = f"{clean_owner}:{uuid.uuid4().hex}"
        reclaimed_stale = len(self.reclaim_stale_jobs(project_id)) if reclaim_stale else 0
        available = list(providers[:batch_size])
        counts: Counter[str] = Counter()
        attempted: set[str] = set()
        mismatched = False
        load_error: str | None = None
        identity: tuple[str, str] | None = None
        paused = False
        staging_dir = self.artifact_store.resolve_path("cache")
        staging_dir.mkdir(parents=True, exist_ok=True)
        pending: dict[Future[SynthesisResult], tuple[TTSProvider, dict[str, Any], Path]] = {}

        def finish(
            job: dict[str, Any], path: Path, get_result: Callable[[], SynthesisResult]
        ) -> None:
            nonlocal load_error
            try:
                result = get_result()
                rate, channels, duration = verify_synthesis_result(path, result)
                outcome = self._complete_with_synthesized_master(
                    project_id=project_id,
                    job_id=job["job_id"],
                    lease_owner=owner,
                    wav_path=path,
                    sample_rate_hz=rate,
                    channels=channels,
                    duration_ms=duration,
                )
            except Exception as exc:
                outcome = self._record_job_error(leased=job, lease_owner=owner, exc=exc)
                if outcome == "model_unavailable":
                    load_error = LogRedactor().redact_text(str(exc))
            finally:
                path.unlink(missing_ok=True)
            counts[outcome] += 1

        def collect_ready() -> None:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                provider, job, path = pending.pop(future)
                available.append(provider)
                finish(job, path, future.result)

        parallel = len(available) > 1
        with ThreadPoolExecutor(max_workers=len(available)) as pool:
            try:
                while not paused and not load_error and (
                    max_jobs is None or len(attempted) < max_jobs
                ):
                    limit = batch_size
                    if max_jobs is not None:
                        limit = min(limit, max_jobs - len(attempted))
                    batch = self._select_pending_batch(
                        project_id, limit=limit, exclude_job_ids=attempted, identity=identity,
                    )
                    if not batch:
                        if pending:
                            # A sibling job may now be able to reuse a completed master.
                            collect_ready()
                            continue
                        if mismatched and not attempted:
                            raise ValueError(
                                f"No pending job matches provider and revision {identity}"
                            )
                        break
                    for job_id, provider_id, model_revision in batch:
                        if not available:
                            collect_ready()
                        if load_error:
                            break
                        if should_pause is not None and should_pause():
                            paused = True
                            break
                        if identity is None:
                            identities = {(p.provider_id, p.model_revision) for p in providers}
                            if len(identities) != 1:
                                raise ValueError("Workers must share a provider and model revision")
                            identity = identities.pop()
                        if (provider_id, model_revision) != identity:
                            mismatched = True
                            continue
                        leased = self._lease_job(
                            job_id, lease_owner=owner, lease_ttl_seconds=lease_ttl_seconds
                        )
                        if leased is None:
                            continue
                        attempted.add(job_id)
                        tmp = staging_dir / f".synth-{uuid.uuid4().hex}.wav"
                        try:
                            cached = self._find_intact_cached_master_artifact(
                                project_id, leased["cache_key"],
                                profile_id=leased["voice_profile_id"],
                                delivery=DeliveryPlan.from_dict(
                                    strict_json_object(leased["delivery_plan_json"])
                                ),
                            )
                            if cached is not None:
                                result = self._complete_with_cached_master(job_id, cached, owner)
                                counts[result] += 1
                                continue
                            request = self._build_synthesis_request(leased, tmp)
                        except Exception as exc:
                            counts[self._record_job_error(
                                leased=leased, lease_owner=owner, exc=exc
                            )] += 1
                            continue
                        if parallel:
                            worker = available.pop()
                            future = pool.submit(worker.synthesize, request)
                            pending[future] = (worker, leased, tmp)
                        else:
                            # Keep injected providers on the caller thread in serial mode.
                            finish(leased, tmp, lambda req=request: tts_provider.synthesize(req))
            finally:
                while pending:
                    collect_ready()

        if load_error:
            raise ConfigError(f"{load_error}. Check the worker runtime and model installation.")
        return QueueRunReport(
            processed=sum(counts.values()),
            succeeded=counts["succeeded"],
            cache_hits=counts["cache_hit"],
            failed=counts["failed"],
            cancelled=counts["cancelled"],
            paused=paused,
            reclaimed_stale=reclaimed_stale,
        )

    # ------------------------------------------------------------------
    # Control actions: cancel, retry, approve
    # ------------------------------------------------------------------

    def cancel_job(self, job_id: str, *, project_id: str | None = None) -> bool:
        """Cancel a `pending`, `running`, or `failed` render job. Returns True if cancelled."""
        now = utc_now_iso()
        with self.db.transaction():
            row = self.db.fetchone(
                "SELECT state FROM render_job WHERE id = ? AND (? IS NULL OR project_id = ?)",
                (job_id, project_id, project_id),
            )
            if row is None:
                return False
            current_state = str(row["state"])
            if current_state not in _CANCELLABLE_STATES:
                return False

            cur = self.db.execute(
                """
                UPDATE render_job
                SET state = ?,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    error_code = COALESCE(error_code, ?),
                    error_message = COALESCE(error_message, ?),
                    updated_at = ?
                WHERE id = ? AND state = ?
                """,
                (
                    JobState.CANCELLED.value,
                    "E_CANCELLED",
                    "Render job cancelled",
                    now,
                    job_id,
                    current_state,
                ),
            )
            return cur.rowcount == 1

    def retry_failed(self, project_id: str) -> int:
        """Reset all `failed` render jobs in a project to `pending` with fresh attempt budgets."""
        now = utc_now_iso()
        with self.db.transaction():
            cur = self.db.execute(
                """
                UPDATE render_job
                SET state = ?,
                    attempt_count = 0,
                    lease_owner = NULL,
                    lease_expires_at = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE project_id = ? AND state = ?
                """,
                (
                    JobState.PENDING.value,
                    now,
                    project_id,
                    JobState.FAILED.value,
                ),
            )
            return int(cur.rowcount)

    def mark_approved(
        self,
        job_id: str,
        delivery_artifact_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly promote a `succeeded` render job to `approved`."""
        now = utc_now_iso()
        with self.db.transaction():
            row = self.db.fetchone(
                "SELECT * FROM render_job WHERE id = ?",
                (job_id,),
            )
            if row is None:
                raise KeyError(f"Render job not found: {job_id!r}")

            current_state = str(row["state"])
            if current_state not in (JobState.SUCCEEDED.value, JobState.APPROVED.value):
                raise ValueError(
                    f"Cannot approve render job {job_id!r} in state {current_state!r}; "
                    f"job must be in state {JobState.SUCCEEDED.value!r}"
                )

            if delivery_artifact_id is not None:
                art_row = self.db.fetchone(
                    "SELECT id, project_id FROM artifact WHERE id = ?",
                    (delivery_artifact_id,),
                )
                if art_row is None:
                    raise KeyError(
                        f"Delivery artifact not found: {delivery_artifact_id!r}"
                    )
                if str(art_row["project_id"]) != str(row["project_id"]):
                    raise ValueError(
                        f"Delivery artifact {delivery_artifact_id!r} does not belong to "
                        f"project {row['project_id']!r}"
                    )
                self.db.execute(
                    """
                    UPDATE render_job
                    SET state = ?,
                        delivery_artifact_id = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        JobState.APPROVED.value,
                        delivery_artifact_id,
                        now,
                        job_id,
                    ),
                )
            else:
                self.db.execute(
                    """
                    UPDATE render_job
                    SET state = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        JobState.APPROVED.value,
                        now,
                        job_id,
                    ),
                )

            updated = self.db.fetchone("SELECT * FROM render_job WHERE id = ?", (job_id,))
            assert updated is not None
            return dict(updated)


__all__ = [
    "QueueBuildReport",
    "QueueRunReport",
    "QueueStatusSummary",
    "RenderQueueManager",
]
