"""Layer 1 unit tests for the persistent SQLite render queue and crash recovery."""

from __future__ import annotations

import json
import threading
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import patch

from tests.helpers import temp_workspace
from wow_voice_remaker.config import ProjectPaths, cpu_worker_count
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    AssignmentScope,
    ConfigError,
    CreationMethod,
    GameFlavor,
    JobState,
    ProfileStatus,
    ProjectConfig,
    QCStatus,
    WorkerError,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.providers.contracts import SynthesisRequest, SynthesisResult
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.queue import (
    QueueBuildReport,
    QueueRunReport,
    QueueStatusSummary,
    RenderQueueManager,
)
from wow_voice_remaker.services.studio_service import StudioService
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.assignment import AssignmentResolver
from wow_voice_remaker.voices.registry import VoiceRegistry


class _ScriptedTTSProvider(SyntheticTTSProvider):
    """SyntheticTTSProvider with programmable per-call hooks and fault injection."""

    def __init__(self, handler: Any | None = None) -> None:
        super().__init__()
        self.calls: list[SynthesisRequest] = []
        self._handler = handler

    def synthesize(self, request: SynthesisRequest, **kwargs: Any) -> SynthesisResult:
        self.calls.append(request)
        if self._handler is not None:
            override = self._handler(request, len(self.calls))
            if override is not None:
                return override
        return super().synthesize(request, **kwargs)


class TestRenderQueue(unittest.TestCase):
    def setUp(self) -> None:
        self._ws_ctx = temp_workspace(prefix="wvr_queue_")
        self.paths: ProjectPaths = self._ws_ctx.__enter__()
        self.db = ProjectDatabase(self.paths.db_path)
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-q",
                name="Render Queue Test",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.paths.root,
        )
        self.store = ArtifactStore(self.paths.data_dir)
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)
        self.queue = RenderQueueManager(self.db, self.store)

        self.source_id = "src-q"
        self.db.execute(
            """
            INSERT INTO corpus_source (
                id, project_id, adapter_id, source_name, upstream_revision,
                game_flavor, locale, import_sha256, license_notes,
                stats_json, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.source_id,
                self.project_id,
                "voiceover_csv",
                "queue_fixture",
                "v1",
                GameFlavor.CLASSIC_ERA.value,
                "enUS",
                sha256_text("queue-fixture"),
                "Original synthetic fixture",
                "{}",
                utc_now_iso(),
            ),
        )

        self.profile = self.registry.create_profile(
            self.project_id,
            slug="highland_commander",
            display_name="Highland Commander",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic voice.",
            design_instruction="Steady commanding highland voice.",
            status=ProfileStatus.APPROVED,
            reviewed_by="director",
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.NARRATOR,
            "narrator",
            self.profile["id"],
        )

        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale,
                name, race, sex, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "npc-1",
                self.project_id,
                GameFlavor.CLASSIC_ERA.value,
                "creature",
                3001,
                "enUS",
                "Captain Aldric",
                "human",
                "male",
                self.source_id,
            ),
        )

        self.preset_id = "classic_voiceover_mp3_64k"
        self.preset_hash = sha256_text("classic_voiceover_mp3_64k:v1")

    def tearDown(self) -> None:
        self.db.close()
        self._ws_ctx.__exit__(None, None, None)

    def _add_utterance(
        self,
        utt_id: str,
        text: str,
        *,
        rev_id: str | None = None,
        revision_number: int = 1,
        dynamic_var_status: str = "none",
        approval_status: ApprovalStatus = ApprovalStatus.DRAFT,
        delivery_plan: dict[str, Any] | None = None,
        content_type: str = "accept",
    ) -> str:
        now = utc_now_iso()
        actual_rev_id = rev_id or f"rev-{utt_id}-{revision_number}"
        with self.db.transaction():
            existing_utt = self.db.fetchone("SELECT id FROM utterance WHERE id = ?", (utt_id,))
            if existing_utt is None:
                self.db.execute(
                    """
                    INSERT INTO utterance (
                        id, project_id, game_flavor, locale, content_type,
                        source_identifier, npc_id, speaker_key, source_text,
                        source_text_sha256, raw_payload_json, source_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        utt_id,
                        self.project_id,
                        GameFlavor.CLASSIC_ERA.value,
                        "enUS",
                        content_type,
                        f"quest:{utt_id}",
                        "npc-1",
                        "classic_era:creature:3001",
                        text,
                        sha256_text(text),
                        "{}",
                        self.source_id,
                        now,
                    ),
                )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    actual_rev_id,
                    utt_id,
                    revision_number,
                    text,
                    sha256_text(text),
                    "det-v1.0",
                    json.dumps(delivery_plan or {}),
                    "[]",
                    dynamic_var_status,
                    approval_status.value,
                    now,
                ),
            )
        return actual_rev_id

    def _build_default(self, **overrides: Any) -> QueueBuildReport:
        params: dict[str, Any] = {
            "provider_id": "synthetic-tts-local",
            "model_revision": "synthetic-v1",
            "mastering_preset_id": self.preset_id,
            "mastering_preset_hash": self.preset_hash,
            "generation_params": {"seed": 100},
            "max_attempts": 3,
        }
        params.update(overrides)
        return self.queue.build_queue(self.project_id, **params)

    def test_generation_controls_checked_before_build_or_lease(self) -> None:
        for value in (True, None, "20", 0.1, 2**64, -(2**63) - 1):
            with self.subTest(seed=value), self.assertRaises(ValueError):
                self._build_default(generation_params={"seed": value})
        for value in (True, 1.5):
            with self.subTest(max_attempts=value), self.assertRaises(ValueError):
                self._build_default(max_attempts=value)
            for name in ("batch_size", "max_jobs", "lease_ttl_seconds"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.queue.run_batch(self.project_id, _ScriptedTTSProvider(), **{name: value})
        self._add_utterance("u1", "An original line.")
        provider = _ScriptedTTSProvider()
        for seed in (-(2**63), 2**64 - 1):
            self.assertEqual(self._build_default(generation_params={"seed": seed}).created, 1)
            self.queue.run_batch(self.project_id, provider)
            self.assertEqual(provider.calls[-1].seed, seed)

    def test_invalid_saved_settings_cannot_render_with_silent_defaults(self) -> None:
        self._add_utterance("u1", "An original line.")
        self._build_default()
        self.db.execute(
            "UPDATE render_job SET generation_params_json = ?", ('{"seed":7,"seed":9}',)
        )
        provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, provider)
        self.assertFalse(provider.calls)
        self.assertEqual(len(self.queue.list_jobs(self.project_id, state=JobState.FAILED)), 1)

    def test_revocation_aborts_pending_and_inflight_jobs(self) -> None:
        for i in range(2):
            self._add_utterance(f"u{i}", f"An original line {i}.")
        self.assertEqual(self._build_default().created, 2)

        def revoke(request: SynthesisRequest, number: int) -> None:
            self.registry.update_profile_metadata(self.profile["id"], rights_status="withdrawn")

        provider = _ScriptedTTSProvider(revoke)
        self.queue.run_batch(self.project_id, provider)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(self.queue.list_jobs(self.project_id, state=JobState.CANCELLED)), 2)
        self.assertFalse(self.db.fetchall("SELECT * FROM artifact"))
        self.assertEqual(self._build_default().created, 0)
        updated = self.registry.require_profile(self.profile["id"])
        self.assertEqual(updated["status"], "draft")
        self.assertIsNone(updated["approved_at"])
        self.assertIsNone(updated["reviewed_by"])

    def test_retired_or_unapproved_reference_is_never_leased(self) -> None:
        self._add_utterance("u1", "Count the lanterns.")
        self._build_default()
        self.db.execute(
            "UPDATE voice_profile SET status='draft', reference_audio_sha256=? WHERE id=?",
            (sha256_text("invented reference"), self.profile["id"]),
        )
        provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, provider)
        job, = self.queue.list_jobs(self.project_id)
        self.assertEqual((job["state"], job["attempt_count"]), ("cancelled", 0))
        self.assertEqual(self._build_default().created, 0)
        self.registry.retire_profile(self.profile["id"])
        self.assertEqual(self._build_default().created, 0)
        self.assertFalse(provider.calls)

    def test_legacy_approval_without_consent_cannot_reuse_cache(self) -> None:
        self._add_utterance("u1", "Hold the line.")
        self._build_default()
        provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, provider)
        self._add_utterance("u2", "Hold the line.")
        self._build_default()
        self.db.execute("UPDATE voice_profile SET consent_notes=' '")
        result = self.queue.run_batch(self.project_id, provider)
        self.assertEqual((result.succeeded, result.cache_hits), (0, 0))
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(self._build_default().cache_hits, 0)

    def test_worker_must_supply_an_intact_master_with_matching_metadata(self) -> None:
        for i in range(3):
            self._add_utterance(f"u{i}", f"Spoken line {i}.")
        self._build_default()
        synth = SyntheticTTSProvider()

        def misreport(request: SynthesisRequest, number: int) -> SynthesisResult:
            result = synth.synthesize(request)
            if number == 1:
                return replace(result, sha256="0" * 64)
            if number == 2:
                return replace(result, sample_rate_hz=result.sample_rate_hz + 1)
            request.output_wav_path.write_bytes(request.output_wav_path.read_bytes()[:-4])
            return result

        report = self.queue.run_batch(self.project_id, _ScriptedTTSProvider(misreport))
        self.assertEqual((report.succeeded, report.failed), (0, 3))
        self.assertFalse(self.db.fetchall("SELECT * FROM artifact"))
        self.assertFalse(list((self.paths.data_dir / "masters").rglob("*.wav")))

    def test_same_line_needs_distinct_jobs_but_only_one_master(self) -> None:
        rev_ids = {self._add_utterance(f"u{i}", "Welcome, friend.") for i in range(5)}
        self.assertEqual(self._build_default().created, len(rev_ids))
        self.assertEqual(self._build_default().created, 0)
        providers = [_ScriptedTTSProvider() for _ in range(3)]
        run = self.queue.run_batch(
            self.project_id, providers[0], additional_providers=providers[1:], batch_size=3
        )
        self.assertEqual((run.processed, run.succeeded, run.cache_hits), (5, 1, 4))
        self.assertEqual(sum(len(p.calls) for p in providers), 1)
        jobs = self.queue.list_jobs(self.project_id, state=JobState.SUCCEEDED)
        self.assertEqual({j["utterance_revision_id"] for j in jobs}, rev_ids)
        self.assertEqual(len({j["master_artifact_id"] for j in jobs}), 1)
        self.assertEqual(self._build_default().cache_hits, 5)

        self._add_utterance("u1", "Welcome, friend.", revision_number=2)
        rebuilt = self._build_default()
        self.assertEqual((rebuilt.created, rebuilt.cache_hits), (1, 4))
        self.assertEqual(self.queue.run_batch(self.project_id, providers[0]).cache_hits, 1)
        self.assertEqual(sum(len(p.calls) for p in providers), 1)

    def test_delivery_change_renders_a_fresh_master(self) -> None:
        text = "Keep the lantern burning."
        self._add_utterance("u1", text)
        self._build_default()
        provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, provider)
        self._add_utterance("u1", text, revision_number=2, delivery_plan={"pace": 1.4})
        self.assertEqual(self._build_default().created, 1)
        self.assertEqual(self.queue.run_batch(self.project_id, provider).succeeded, 1)
        jobs = self.queue.list_jobs(self.project_id)
        self.assertEqual(len({j["cache_key"] for j in jobs}), 2)
        self.assertEqual(provider.calls[-1].delivery.pace, 1.4)

    def test_delivery_anchor_applies_only_to_the_matching_style(self) -> None:
        self.registry.set_delivery_anchor(self.profile["id"], "urgent", style_params={
            "pace": 1.2, "energy": 0.9, "instruction": "Call out.", "tags": ["strong"],
        })
        self.registry.approve_profile(self.profile["id"], reviewed_by="director")
        self._add_utterance("u1", "Stand back!", delivery_plan={
            "style": "urgent", "pace": 1.1, "instruction": "Brief pause.", "tags": ["pause"],
        })
        self._add_utterance("u2", "Hello.")
        self._build_default()
        provider = _ScriptedTTSProvider()
        self.assertEqual(self.queue.run_batch(self.project_id, provider).succeeded, 2)
        plans = {req.text: req.delivery for req in provider.calls}
        self.assertEqual(plans["Stand back!"].pace, 1.1)
        self.assertEqual(plans["Stand back!"].energy, 0.9)
        self.assertEqual(plans["Stand back!"].instruction, "Call out. Brief pause.")
        self.assertEqual(plans["Stand back!"].tags, ("strong", "pause"))
        self.assertEqual(plans["Hello."].energy, 0.5)
        self.assertEqual(self._build_default().cache_hits, 2)

    def test_anchor_recording_needs_approval_and_never_uses_an_unrelated_transcript(self) -> None:
        anchor = self.store.store_bytes("references", b"fixture", "wav")
        self.db.execute(
            """INSERT INTO artifact
               (id, project_id, kind, rel_path, sha256, byte_size, format,
                qc_status, approval_status, created_at)
               VALUES ('anchor', ?, 'references', ?, ?, ?, 'wav', 'pass','approved', ?)""",
            (self.project_id, anchor.rel_path, anchor.sha256, anchor.byte_size, utc_now_iso()),
        )
        self.registry.set_delivery_anchor(
            self.profile["id"], "neutral", reference_audio_sha256=anchor.sha256
        )
        self._add_utterance("u1", "Watch your step.")
        with self.subTest("draft"):
            self.assertEqual(self._build_default().created, 0)
        self.db.execute(
            "UPDATE voice_profile SET reference_transcript='Different recording' WHERE id=?",
            (self.profile["id"],),
        )
        self.registry.approve_profile(self.profile["id"], reviewed_by="director")
        self._build_default()
        provider = _ScriptedTTSProvider()
        self.assertEqual(self.queue.run_batch(self.project_id, provider).succeeded, 1)
        (request,) = provider.calls
        path = self.store.resolve_path(anchor.rel_path)
        self.assertEqual(request.reference_audio_path, path)
        self.assertIsNone(request.reference_transcript)
        self.assertIsNone(request.reusable_prompt_path)
        path.write_bytes(b"changed")
        self._add_utterance("u2", "Start over.")
        self._build_default()
        self.assertEqual(self.queue.run_batch(self.project_id, provider).failed, 1)
        self.assertEqual(len(provider.calls), 1)

    def test_pending_provider_or_revision_mismatch_keeps_attempts_available(self) -> None:
        self._add_utterance("u1", "For the watch.")
        self._build_default(provider_id="other-engine")
        self._build_default(model_revision="other-version")
        provider = _ScriptedTTSProvider()
        with self.assertRaisesRegex(ValueError, "provider"):
            self.queue.run_batch(self.project_id, provider)
        self.assertFalse(provider.calls)
        self.assertEqual(self._build_default().created, 1)
        self.assertEqual(self.queue.run_batch(self.project_id, provider).processed, 1)
        waiting = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        self.assertEqual(len(waiting), 2)
        self.assertTrue(all(j["attempt_count"] == 0 for j in waiting))

    def test_model_load_failure_does_not_consume_entire_queue(self) -> None:
        for i in range(4):
            self._add_utterance(f"u{i}", f"Line {i}.")
        self._build_default(max_attempts=1)

        def unavailable(request, _):
            request.output_wav_path.write_bytes(b"partial output")
            raise WorkerError("E_MODEL_LOAD", "unavailable weights")

        provider = _ScriptedTTSProvider(unavailable)
        with self.assertRaisesRegex(ConfigError, "E_MODEL_LOAD"):
            self.queue.run_batch(self.project_id, provider)
        self.assertEqual(len(provider.calls), 1)
        self.assertFalse(provider.calls[0].output_wav_path.exists())
        pending = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        self.assertEqual(len(pending), 4)
        self.assertTrue(all(j["attempt_count"] == 0 and not j["lease_owner"] for j in pending))
        run = self.queue.run_batch(self.project_id, _ScriptedTTSProvider())
        self.assertEqual((run.succeeded, run.failed), (4, 0))

    def test_mixed_queue_filters_other_models_before_limiting_the_batch(self) -> None:
        self._add_utterance("u1", "For the watch.")
        for i in range(30):
            self._build_default(provider_id=f"other-engine-{i}")
        self._build_default()
        self.db.execute(
            "UPDATE render_job SET created_at='2001-01-01' WHERE provider_id LIKE 'other-%'"
        )
        with patch.object(
            self.queue, "_select_pending_batch", wraps=self.queue._select_pending_batch
        ) as select:
            result = self.queue.run_batch(self.project_id, _ScriptedTTSProvider(), max_jobs=1)
        self.assertEqual(result.succeeded, 1)
        self.assertLessEqual(select.call_count, 2)
        self.assertEqual(len(self.queue.list_jobs(self.project_id, state=JobState.PENDING)), 30)

    def test_parallel_load_errors_drain_running_work_and_leave_rest_pending(self) -> None:
        for i in range(6):
            self._add_utterance(f"u{i}", f"Line {i}.")
        self._build_default()
        barrier = threading.Barrier(2, timeout=5)

        def unavailable(request, _):
            barrier.wait()
            raise WorkerError("E_MODEL_LOAD", "unavailable weights")

        a = _ScriptedTTSProvider(unavailable)
        b = _ScriptedTTSProvider(unavailable)
        with self.assertRaisesRegex(ConfigError, "E_MODEL_LOAD"):
            self.queue.run_batch(self.project_id, a, additional_providers=[b])
        self.assertEqual((len(a.calls), len(b.calls)), (1, 1))
        pending = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        self.assertEqual(len(pending), 6)
        self.assertTrue(all(j["attempt_count"] == 0 and not j["lease_owner"] for j in pending))

    def test_two_runners_do_not_lease_the_same_audio_at_once(self) -> None:
        for i in range(2):
            self._add_utterance(f"u{i}", "Good morning!")
        self._build_default()
        first, second = self.queue.list_jobs(self.project_id)
        self.assertIsNotNone(self.queue._lease_job(
            first["id"], lease_owner="worker-a", lease_ttl_seconds=30
        ))
        self.assertIsNone(self.queue._lease_job(
            second["id"], lease_owner="worker-b", lease_ttl_seconds=30
        ))
        self.assertEqual(self.queue.run_batch(self.project_id, _ScriptedTTSProvider()).processed, 0)
        self.queue.cancel_job(first["id"])
        self.assertEqual(self.queue.run_batch(self.project_id, _ScriptedTTSProvider()).succeeded, 1)

    def test_progress_lines_are_left_out_only_on_request(self) -> None:
        self._add_utterance("u1", "Carry this lamp to the mill.")
        self._add_utterance("u2", "Is the lamp still lit?", content_type="progress")
        self._add_utterance(
            "u3", "Excluded line for $N.", dynamic_var_status="excluded_dynamic"
        )
        self.assertEqual(
            self._build_default(skip_progress=True),
            QueueBuildReport(
                created=1, cache_hits=0, skipped_excluded=1, total_considered=3,
                skipped_progress=1,
            ),
        )
        report = self._build_default()
        self.assertEqual((report.created, report.skipped_progress), (1, 0))

    def test_build_run_status_and_succeeded_never_auto_approves(self) -> None:
        self._add_utterance(
            "u1", "Stand guard by the eastern gate.", approval_status=ApprovalStatus.APPROVED
        )
        self._add_utterance(
            "u2", "Bring fresh lanterns to the watchtower.", approval_status=ApprovalStatus.DRAFT
        )
        # u2 gets a rejected revision 2; build_queue must still pick revision 1
        self._add_utterance(
            "u2",
            "Rejected draft text.",
            revision_number=2,
            approval_status=ApprovalStatus.REJECTED,
        )
        self._add_utterance(
            "u3",
            "Excluded dynamic line for $N.",
            dynamic_var_status="excluded_dynamic",
            approval_status=ApprovalStatus.APPROVED,
        )

        # only_approved_revisions=True considers u1 and u3 (u3 skipped_excluded)
        approved_only = self._build_default(only_approved_revisions=True)
        self.assertEqual(
            approved_only,
            QueueBuildReport(created=1, cache_hits=0, skipped_excluded=1, total_considered=2),
        )

        # Re-building with all active revisions adds only u2 (u1 already pending -> skipped dup)
        all_active = self._build_default(only_approved_revisions=False)
        self.assertEqual(
            all_active,
            QueueBuildReport(created=1, cache_hits=0, skipped_excluded=1, total_considered=3),
        )

        # Third build while still pending is strictly idempotent
        dup_build = self._build_default(only_approved_revisions=False)
        self.assertEqual(
            dup_build,
            QueueBuildReport(created=0, cache_hits=0, skipped_excluded=1, total_considered=3),
        )

        status_before = self.queue.status(self.project_id)
        self.assertEqual(status_before.total, 2)
        self.assertEqual(status_before.counts_by_state["pending"], 2)
        self.assertEqual(status_before.counts_by_state["approved"], 0)
        self.assertEqual(set(status_before.counts_by_state.keys()), {s.value for s in JobState})

        # Run batch with SyntheticTTSProvider
        provider = _ScriptedTTSProvider()
        run_rep = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(
            run_rep,
            QueueRunReport(
                processed=2,
                succeeded=2,
                cache_hits=0,
                failed=0,
                cancelled=0,
                paused=False,
                reclaimed_stale=0,
            ),
        )
        self.assertEqual(len(provider.calls), 2)

        # Every succeeded job has a verified master artifact, pending QC, draft approval,
        # and NEVER auto-transitions to 'approved'
        status_after = self.queue.status(self.project_id)
        self.assertEqual(status_after.counts_by_state["succeeded"], 2)
        self.assertEqual(status_after.counts_by_state["approved"], 0)

        succeeded_jobs = self.queue.list_jobs(self.project_id, state=JobState.SUCCEEDED)
        self.assertEqual(len(succeeded_jobs), 2)
        for job in succeeded_jobs:
            self.assertEqual(job["state"], JobState.SUCCEEDED.value)
            self.assertIsNone(job["lease_owner"])
            self.assertIsNone(job["lease_expires_at"])
            self.assertIsNotNone(job["master_artifact_id"])

            art_row = self.db.fetchone(
                "SELECT * FROM artifact WHERE id = ?", (job["master_artifact_id"],)
            )
            assert art_row is not None
            self.assertEqual(art_row["kind"], "masters")
            self.assertEqual(art_row["format"], "wav")
            self.assertEqual(art_row["qc_status"], QCStatus.PENDING.value)
            self.assertEqual(art_row["approval_status"], ApprovalStatus.DRAFT.value)
            self.assertGreater(int(art_row["duration_ms"]), 0)
            self.assertTrue(self.store.verify(str(art_row["rel_path"]), str(art_row["sha256"])))

        # Temporary staging wavs in cache/ were cleaned up
        leftover_synth = list(self.paths.cache_dir.glob(".synth-*"))
        self.assertEqual(leftover_synth, [])

        # Explicit approval transitions succeeded -> approved (and attaches delivery artifact)
        delivery_stored = self.store.store_bytes("delivery", b"ID3-fake-mp3", "mp3")
        deliv_art_id = "art-deliv-1"
        self.db.execute(
            """
            INSERT INTO artifact (
                id, project_id, kind, rel_path, sha256, byte_size, format,
                sample_rate_hz, channels, duration_ms, qc_status, approval_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                deliv_art_id,
                self.project_id,
                "delivery",
                delivery_stored.rel_path,
                delivery_stored.sha256,
                delivery_stored.byte_size,
                "mp3",
                44100,
                1,
                1800,
                QCStatus.PASSED.value,
                ApprovalStatus.APPROVED.value,
                utc_now_iso(),
            ),
        )
        approved_job = self.queue.mark_approved(
            succeeded_jobs[0]["id"], delivery_artifact_id=deliv_art_id
        )
        self.assertEqual(approved_job["state"], JobState.APPROVED.value)
        self.assertEqual(approved_job["delivery_artifact_id"], deliv_art_id)

        # Cannot approve a pending/cancelled/failed job
        self._add_utterance("u4", "Another line waiting in queue.")
        self._build_default()
        pending_job = self.queue.list_jobs(self.project_id, state=JobState.PENDING)[0]
        with self.assertRaises(ValueError):
            self.queue.mark_approved(pending_job["id"])

    def test_cache_hit_skip_when_intact_and_rerender_when_tampered_or_missing(self) -> None:
        self._add_utterance("u1", "First watchtower dispatch.")
        self._add_utterance("u2", "Second watchtower dispatch.")

        self._build_default()
        provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, provider)
        self.assertEqual(len(provider.calls), 2)

        jobs = self.queue.list_jobs(self.project_id, state=JobState.SUCCEEDED)
        self.queue.mark_approved(jobs[0]["id"])

        # Both intact (one approved, one succeeded) -> 2 cache hits, 0 created
        rep_intact = self._build_default()
        self.assertEqual(
            rep_intact,
            QueueBuildReport(created=0, cache_hits=2, skipped_excluded=0, total_considered=2),
        )

        # Tamper with job 0's master WAV bytes on disk
        art0 = self.db.fetchone(
            "SELECT rel_path, sha256 FROM artifact WHERE id = ?", (jobs[0]["master_artifact_id"],)
        )
        assert art0 is not None
        path0 = self.store.resolve_path(str(art0["rel_path"]))
        path0.write_bytes(b"TAMPERED-CORRUPT-BYTES")
        self.assertFalse(self.store.verify(str(art0["rel_path"]), str(art0["sha256"])))

        # Delete job 1's master WAV file on disk
        art1 = self.db.fetchone(
            "SELECT rel_path, sha256 FROM artifact WHERE id = ?", (jobs[1]["master_artifact_id"],)
        )
        assert art1 is not None
        path1 = self.store.resolve_path(str(art1["rel_path"]))
        path1.unlink()
        self.assertFalse(self.store.verify(str(art1["rel_path"]), str(art1["sha256"])))

        # Rebuild must detect BOTH missing/tampered masters and enqueue 2 fresh pending jobs!
        rep_broken = self._build_default()
        self.assertEqual(
            rep_broken,
            QueueBuildReport(created=2, cache_hits=0, skipped_excluded=0, total_considered=2),
        )

        # Running the queue must actually synthesize both (no stale cache hit) and heal disk!
        provider.calls.clear()
        run_rep = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(run_rep.processed, 2)
        self.assertEqual(run_rep.succeeded, 2)
        self.assertEqual(run_rep.cache_hits, 0)
        self.assertEqual(len(provider.calls), 2)

        # Both master files on disk now verify cleanly again!
        self.assertTrue(self.store.verify(str(art0["rel_path"]), str(art0["sha256"])))
        self.assertTrue(self.store.verify(str(art1["rel_path"]), str(art1["sha256"])))

        # Rebuilding again is back to 2/2 cache hits
        rep_healed = self._build_default()
        self.assertEqual(rep_healed.created, 0)
        self.assertEqual(rep_healed.cache_hits, 2)

    def test_pre_synthesis_cache_hit_during_run_batch_skips_provider_call(self) -> None:
        self._add_utterance("u1", "Hold steady at the pass.")
        self._build_default()
        first_provider = _ScriptedTTSProvider()
        self.queue.run_batch(self.project_id, first_provider)
        done_job = self.queue.list_jobs(self.project_id, state=JobState.SUCCEEDED)[0]
        self.queue.mark_approved(done_job["id"])

        # Simulate a concurrent/resumed pending job with the exact same cache_key
        now = utc_now_iso()
        dup_job_id = "rjob-concurrent-dup"
        self.db.execute(
            """
            INSERT INTO render_job (
                id, project_id, utterance_revision_id, voice_profile_id,
                provider_id, model_revision, generation_params_json,
                mastering_preset_id, cache_key, state, attempt_count,
                max_attempts, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 3, ?, ?)
            """,
            (
                dup_job_id,
                self.project_id,
                done_job["utterance_revision_id"],
                done_job["voice_profile_id"],
                done_job["provider_id"],
                done_job["model_revision"],
                done_job["generation_params_json"],
                done_job["mastering_preset_id"],
                done_job["cache_key"],
                JobState.PENDING.value,
                now,
                now,
            ),
        )

        second_provider = _ScriptedTTSProvider()
        run_rep = self.queue.run_batch(self.project_id, second_provider)
        self.assertEqual(len(second_provider.calls), 0)
        self.assertEqual(run_rep.processed, 1)
        self.assertEqual(run_rep.succeeded, 0)
        self.assertEqual(run_rep.cache_hits, 1)

        updated = self.queue.get_job(dup_job_id)
        assert updated is not None
        # Reused master artifact, transitioned to succeeded (NOT auto-approved)
        self.assertEqual(updated["state"], JobState.SUCCEEDED.value)
        self.assertEqual(updated["master_artifact_id"], done_job["master_artifact_id"])
        self.assertIsNone(updated["lease_owner"])
        self.assertIsNone(updated["lease_expires_at"])

    def test_crash_recovery_reclaim_stale_jobs_expired_exhausted_and_force_all(self) -> None:
        self._add_utterance("u1", "Line with active future lease.")
        self._add_utterance("u2", "Line with expired lease and retries left.")
        self._add_utterance("u3", "Line with expired lease and exhausted attempts.")
        self._build_default(max_attempts=3)

        jobs = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        j_active, j_expired, j_exhausted = jobs[0]["id"], jobs[1]["id"], jobs[2]["id"]

        now_dt = datetime.now(UTC)
        future_iso = (now_dt + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        past_iso = (now_dt - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        with self.db.transaction():
            self.db.execute(
                """
                UPDATE render_job
                SET state = 'running', attempt_count = 1, lease_owner = 'crashed-1',
                    lease_expires_at = ?
                WHERE id = ?
                """,
                (future_iso, j_active),
            )
            self.db.execute(
                """
                UPDATE render_job
                SET state = 'running', attempt_count = 1, lease_owner = 'crashed-2',
                    lease_expires_at = ?
                WHERE id = ?
                """,
                (past_iso, j_expired),
            )
            self.db.execute(
                """
                UPDATE render_job
                SET state = 'running', attempt_count = 3, lease_owner = 'crashed-3',
                    lease_expires_at = ?
                WHERE id = ?
                """,
                (past_iso, j_exhausted),
            )

        reclaimed = self.queue.reclaim_stale_jobs(self.project_id, now_iso=now_iso)
        self.assertEqual(reclaimed, [j_expired, j_exhausted])

        row_active = self.queue.get_job(j_active)
        row_expired = self.queue.get_job(j_expired)
        row_exhausted = self.queue.get_job(j_exhausted)
        assert row_active and row_expired and row_exhausted

        # Non-expired running lease untouched
        self.assertEqual(row_active["state"], JobState.RUNNING.value)
        self.assertEqual(row_active["lease_owner"], "crashed-1")

        # Expired job with attempts left -> reset to pending with cleared lease
        self.assertEqual(row_expired["state"], JobState.PENDING.value)
        self.assertEqual(row_expired["attempt_count"], 1)
        self.assertIsNone(row_expired["lease_owner"])
        self.assertIsNone(row_expired["lease_expires_at"])

        # Expired job at max_attempts -> failed with E_MAX_ATTEMPTS
        self.assertEqual(row_exhausted["state"], JobState.FAILED.value)
        self.assertEqual(row_exhausted["error_code"], "E_MAX_ATTEMPTS")
        self.assertIsNone(row_exhausted["lease_owner"])
        self.assertIsNone(row_exhausted["lease_expires_at"])

        # Cold restart with force_all_running=True reclaims the future-leased job too
        forced = self.queue.reclaim_stale_jobs(self.project_id, force_all_running=True)
        self.assertEqual(forced, [j_active])
        row_active_after = self.queue.get_job(j_active)
        assert row_active_after is not None
        self.assertEqual(row_active_after["state"], JobState.PENDING.value)
        self.assertIsNone(row_active_after["lease_owner"])

        # Also verify run_batch(reclaim_stale=True) automatically reclaims expired jobs first
        self.db.execute(
            """
            UPDATE render_job
            SET state = 'running', attempt_count = 1, lease_owner = 'dead-worker',
                lease_expires_at = ?
            WHERE id = ?
            """,
            (past_iso, j_expired),
        )
        provider = _ScriptedTTSProvider()
        run_rep = self.queue.run_batch(self.project_id, provider, reclaim_stale=True)
        self.assertEqual(run_rep.reclaimed_stale, 1)
        self.assertEqual(run_rep.processed, 2)
        self.assertEqual(run_rep.succeeded, 2)
        self.assertEqual(self.queue.get_job(j_expired)["attempt_count"], 2)  # type: ignore[index]

    def test_retryable_vs_non_retryable_failures_and_retry_failed(self) -> None:
        self._add_utterance("u_transient", "Transient CUDA OOM recovers on attempt 3.")
        self._add_utterance("u_exhaust", "Always times out until exhausted.")
        self._add_utterance("u_nonretry", "Non-retryable parameter failure.")
        self._add_utterance("u_unhandled", "Unexpected runtime error.")
        self._build_default(max_attempts=3)

        jobs = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        by_rev = {j["utterance_revision_id"]: j["id"] for j in jobs}
        j_transient = by_rev["rev-u_transient-1"]
        j_exhaust = by_rev["rev-u_exhaust-1"]
        j_nonretry = by_rev["rev-u_nonretry-1"]
        j_unhandled = by_rev["rev-u_unhandled-1"]

        attempts_seen: dict[str, int] = {}

        def fault_handler(req: SynthesisRequest, _call_num: int) -> SynthesisResult | None:
            attempts_seen[req.job_id] = attempts_seen.get(req.job_id, 0) + 1
            n = attempts_seen[req.job_id]
            if req.job_id == j_transient and n < 3:
                raise WorkerError("E_CUDA_OOM", f"Transient OOM #{n}", retryable=True)
            if req.job_id == j_exhaust:
                raise WorkerError("E_TIMEOUT", f"Timeout #{n}", retryable=True)
            if req.job_id == j_nonretry:
                raise WorkerError("E_INVALID_PARAMS", "Bad input", retryable=False)
            if req.job_id == j_unhandled:
                raise RuntimeError("Unexpected synthesis crash")
            return None

        flaky_provider = _ScriptedTTSProvider(handler=fault_handler)

        # Attempt 1: all 4 fail; transient & exhaust reset to pending,
        # nonretry & unhandled -> failed
        rep1 = self.queue.run_batch(self.project_id, flaky_provider)
        self.assertEqual(rep1.processed, 4)
        self.assertEqual(rep1.failed, 4)
        row_t1 = self.queue.get_job(j_transient)
        row_e1 = self.queue.get_job(j_exhaust)
        row_n1 = self.queue.get_job(j_nonretry)
        row_u1 = self.queue.get_job(j_unhandled)
        assert row_t1 and row_e1 and row_n1 and row_u1
        self.assertEqual(row_t1["state"], JobState.PENDING.value)
        self.assertEqual(row_t1["attempt_count"], 1)
        self.assertEqual(row_t1["error_code"], "E_CUDA_OOM")
        self.assertEqual(row_e1["state"], JobState.PENDING.value)
        self.assertEqual(row_n1["state"], JobState.FAILED.value)
        self.assertEqual(row_n1["error_code"], "E_INVALID_PARAMS")
        self.assertEqual(row_u1["state"], JobState.FAILED.value)
        self.assertEqual(row_u1["error_code"], "E_SYNTHESIS_FAILED")

        # Attempt 2: transient & exhaust fail again, both still < max_attempts (2 < 3) -> pending
        rep2 = self.queue.run_batch(self.project_id, flaky_provider)
        self.assertEqual(rep2.processed, 2)
        self.assertEqual(rep2.failed, 2)
        row_t2 = self.queue.get_job(j_transient)
        row_e2 = self.queue.get_job(j_exhaust)
        assert row_t2 and row_e2
        self.assertEqual(row_t2["state"], JobState.PENDING.value)
        self.assertEqual(row_e2["state"], JobState.PENDING.value)

        # Attempt 3: transient succeeds! exhaust hits attempt 3 == max_attempts -> failed!
        rep3 = self.queue.run_batch(self.project_id, flaky_provider)
        self.assertEqual(rep3.processed, 2)
        self.assertEqual(rep3.succeeded, 1)
        self.assertEqual(rep3.failed, 1)

        row_transient = self.queue.get_job(j_transient)
        row_exhaust = self.queue.get_job(j_exhaust)
        assert row_transient and row_exhaust
        self.assertEqual(row_transient["state"], JobState.SUCCEEDED.value)
        self.assertEqual(row_transient["attempt_count"], 3)
        self.assertIsNone(row_transient["error_code"])
        self.assertEqual(row_exhaust["state"], JobState.FAILED.value)
        self.assertEqual(row_exhaust["attempt_count"], 3)
        self.assertEqual(row_exhaust["error_code"], "E_TIMEOUT")

        # retry_failed resets all 3 failed jobs to pending with attempt_count=0
        reset_count = self.queue.retry_failed(self.project_id)
        self.assertEqual(reset_count, 3)
        for jid in (j_exhaust, j_nonretry, j_unhandled):
            row = self.queue.get_job(jid)
            assert row is not None
            self.assertEqual(row["state"], JobState.PENDING.value)
            self.assertEqual(row["attempt_count"], 0)
            self.assertIsNone(row["error_code"])
            self.assertIsNone(row["error_message"])

        # Healthy provider finishes all 3 cleanly
        healthy_provider = _ScriptedTTSProvider()
        rep_final = self.queue.run_batch(self.project_id, healthy_provider)
        self.assertEqual(rep_final.processed, 3)
        self.assertEqual(rep_final.succeeded, 3)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["succeeded"], 4)

    def test_parallel_synthesis_drains_on_pause_and_honors_job_limit(self) -> None:
        for index in range(7):
            self._add_utterance(f"u{index}", f"Report number {index}.")
        self._build_default()
        gate = threading.Barrier(3, timeout=10)
        threads: set[int] = set()

        def meet(_: SynthesisRequest, call: int) -> None:
            threads.add(threading.get_ident())
            if call == 1:
                gate.wait()

        providers = [_ScriptedTTSProvider(meet) for _ in range(3)]
        checks = iter([False, False, False, True])
        report = self.queue.run_batch(
            self.project_id,
            providers[0],
            additional_providers=providers[1:],
            should_pause=lambda: next(checks),
        )
        self.assertTrue(report.paused)
        self.assertEqual(len(threads), 3)
        self.assertEqual(report.processed, report.succeeded)
        self.assertEqual(report.succeeded, 3)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["running"], 0)
        self.assertEqual([len(p.calls) for p in providers], [1, 1, 1])

        resumed = self.queue.run_batch(
            self.project_id, providers[0], additional_providers=providers[1:], max_jobs=2
        )
        self.assertEqual(resumed.processed, 2)
        self.assertEqual(resumed.succeeded, 2)
        requests = [r for p in providers for r in p.calls]
        self.assertEqual(len({r.job_id for r in requests}), 5)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["pending"], 2)
        self.assertFalse(list(self.paths.cache_dir.glob(".synth-*")))

    def test_parallel_failures_are_isolated_and_retried_only_on_resume(self) -> None:
        for index in range(4):
            self._add_utterance(f"u{index}", f"Line {index}.")
        self._build_default()

        def inject(request: SynthesisRequest, _: int) -> None:
            if request.text == "Line 0.":
                raise WorkerError("E_TIMEOUT", "Busy", retryable=True)
            if request.text == "Line 1.":
                raise WorkerError("E_CANCELLED", "Stopped")

        providers = [_ScriptedTTSProvider(inject) for _ in range(2)]
        report = self.queue.run_batch(
            self.project_id, providers[0], additional_providers=providers[1:], batch_size=2
        )
        self.assertEqual(report, QueueRunReport(4, 2, 0, 1, 1, False, 0))
        self.assertEqual(sum(len(p.calls) for p in providers), 4)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["pending"], 1)
        self.assertEqual(self.queue.run_batch(self.project_id, SyntheticTTSProvider()).succeeded, 1)

    def test_expired_attempt_cannot_finish_or_fail_a_new_lease(self) -> None:
        for index in range(2):
            self._add_utterance(f"u{index}", f"Late {index}.")
        self._build_default()
        gate = threading.Barrier(2, timeout=10)

        def replace_lease(request: SynthesisRequest, _: int) -> None:
            gate.wait()
            # Simulate another process reclaiming the job before the old worker responds.
            with ProjectDatabase(self.paths.db_path) as db:
                db.execute(
                    "UPDATE render_job SET lease_owner = ?, attempt_count = 2 WHERE id = ?",
                    ("new-worker", request.job_id),
                )
            if request.text == "Late 1.":
                raise WorkerError("E_TIMEOUT", "Late error", retryable=True)

        report = self.queue.run_batch(
            self.project_id,
            _ScriptedTTSProvider(replace_lease),
            additional_providers=[_ScriptedTTSProvider(replace_lease)],
        )
        self.assertEqual(report, QueueRunReport(2, 0, 0, 0, 2, False, 0))
        for job in self.queue.list_jobs(self.project_id):
            self.assertEqual(job["lease_owner"], "new-worker")
            self.assertEqual(job["state"], "running")
            self.assertIsNone(job["master_artifact_id"])
            self.assertIsNone(job["error_code"])
        self.assertFalse(list(self.paths.cache_dir.glob(".synth-*")))

    def test_worker_budget_and_exclusive_custom_command(self) -> None:
        with patch("os.process_cpu_count", return_value=12, create=True):
            self.assertEqual(cpu_worker_count(), 8)
            self.assertEqual(cpu_worker_count(11), 11)
            self.assertEqual(cpu_worker_count(99), 12)
        with patch("os.process_cpu_count", return_value=1, create=True):
            self.assertEqual(cpu_worker_count(), 1)
        for invalid in [True, 0, -1, 2.5, "2"]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cpu_worker_count(invalid)
        provider = _ScriptedTTSProvider()
        with self.assertRaisesRegex(ValueError, "separate provider"):
            self.queue.run_batch(self.project_id, provider, additional_providers=[provider])
        with self.assertRaisesRegex(ValueError, "custom worker"):
            StudioService(self.paths.root).run_render_queue_subprocess(
                worker_command=["never-executed"], max_workers=2
            )

    def test_cooperative_pause_resume_and_max_jobs(self) -> None:
        for i in range(1, 7):
            self._add_utterance(f"u{i}", f"Watchtower order number {i}.")
        self._build_default()

        provider = _ScriptedTTSProvider()

        # Pause cooperatively after 2 jobs complete
        rep_paused = self.queue.run_batch(
            self.project_id,
            provider,
            batch_size=3,
            should_pause=lambda: len(provider.calls) >= 2,
        )
        self.assertTrue(rep_paused.paused)
        self.assertEqual(rep_paused.processed, 2)
        self.assertEqual(rep_paused.succeeded, 2)

        # Remaining 4 jobs must stay untouched pending with attempt_count=0 and no leases
        remaining_pending = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        self.assertEqual(len(remaining_pending), 4)
        for job in remaining_pending:
            self.assertEqual(job["attempt_count"], 0)
            self.assertIsNone(job["lease_owner"])
            self.assertIsNone(job["lease_expires_at"])

        # Resume with max_jobs=2
        rep_capped = self.queue.run_batch(
            self.project_id,
            provider,
            batch_size=2,
            max_jobs=2,
        )
        self.assertFalse(rep_capped.paused)
        self.assertEqual(rep_capped.processed, 2)
        self.assertEqual(rep_capped.succeeded, 2)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["pending"], 2)

        # Resume to completion
        rep_rest = self.queue.run_batch(self.project_id, provider, batch_size=2)
        self.assertFalse(rep_rest.paused)
        self.assertEqual(rep_rest.processed, 2)
        self.assertEqual(rep_rest.succeeded, 2)

        final_status = self.queue.status(self.project_id)
        self.assertEqual(final_status, QueueStatusSummary(
            counts_by_state={
                "pending": 0,
                "running": 0,
                "succeeded": 6,
                "failed": 0,
                "cancelled": 0,
                "approved": 0,
            },
            total=6,
        ))

    def test_cancel_job_pending_running_provider_and_concurrent(self) -> None:
        self._add_utterance("u1", "Will be cancelled while pending.")
        self._add_utterance("u2", "Provider returns E_CANCELLED.")
        self._add_utterance("u3", "Cancelled concurrently mid-synthesis.")
        self._add_utterance("u4", "Completes normally.")
        self._build_default()

        jobs = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        j1, j2, j3, j4 = [j["id"] for j in jobs]

        # Cancel pending job 1
        self.assertTrue(self.queue.cancel_job(j1))
        row_j1_pending = self.queue.get_job(j1)
        assert row_j1_pending is not None
        self.assertEqual(row_j1_pending["state"], JobState.CANCELLED.value)
        # Cancelling again or cancelling nonexistent ID returns False
        self.assertFalse(self.queue.cancel_job(j1))
        self.assertFalse(self.queue.cancel_job("rjob-does-not-exist"))

        def cancel_handler(req: SynthesisRequest, _n: int) -> SynthesisResult | None:
            if req.job_id == j2:
                raise WorkerError("E_CANCELLED", "Worker cancelled in flight", retryable=False)
            if req.job_id == j3:
                # Simulate external cancellation while running
                self.assertTrue(self.queue.cancel_job(j3))
                return None  # Let synthesis finish WAV, queue must NOT clobber cancelled state
            return None

        provider = _ScriptedTTSProvider(handler=cancel_handler)
        rep = self.queue.run_batch(self.project_id, provider)

        # j1 was skipped (already cancelled); j2 & j3 cancelled during run; j4 succeeded
        self.assertEqual(rep.processed, 3)
        self.assertEqual(rep.succeeded, 1)
        self.assertEqual(rep.cancelled, 2)
        self.assertEqual(rep.failed, 0)

        row_j1 = self.queue.get_job(j1)
        row_j2 = self.queue.get_job(j2)
        row_j3 = self.queue.get_job(j3)
        row_j4 = self.queue.get_job(j4)
        assert row_j1 and row_j2 and row_j3 and row_j4
        self.assertEqual(row_j1["state"], JobState.CANCELLED.value)
        self.assertEqual(row_j2["state"], JobState.CANCELLED.value)
        self.assertEqual(row_j3["state"], JobState.CANCELLED.value)
        self.assertEqual(row_j4["state"], JobState.SUCCEEDED.value)

        # Succeeded and approved jobs cannot be cancelled via cancel_job
        self.assertFalse(self.queue.cancel_job(j4))
        self.queue.mark_approved(j4)
        self.assertFalse(self.queue.cancel_job(j4))

    def test_exact_lease_boundary_orphan_narrator_and_synthesis_request_payload(self) -> None:
        now = utc_now_iso()
        # Insert an orphan narrator utterance (npc_id=NULL) with custom delivery plan
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "u_orphan",
                    self.project_id,
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "narrator",
                    "narrator:99",
                    "classic_era:narrator:0",
                    "Storm clouds gather over the ridge.",
                    sha256_text("Storm clouds gather over the ridge."),
                    "{}",
                    self.source_id,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, approval_status, created_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "rev-u_orphan-1",
                    "u_orphan",
                    "Storm clouds gather over the ridge.",
                    sha256_text("Storm clouds gather over the ridge."),
                    "det-v1.0",
                    json.dumps({"style": "urgent", "pace": 1.15, "energy": 0.85}),
                    "[]",
                    "none",
                    ApprovalStatus.APPROVED.value,
                    now,
                ),
            )

        build_rep = self._build_default(generation_params={"seed": 777, "mode": "dramatic"})
        self.assertEqual(build_rep.created, 1)
        self.assertEqual(build_rep.to_dict()["created"], 1)

        job = self.queue.list_jobs(self.project_id, state=JobState.PENDING)[0]
        # Set lease_expires_at == exact now_iso boundary -> must be reclaimed (<=)
        boundary_iso = "2026-12-27T12:00:00Z"
        self.db.execute(
            """
            UPDATE render_job
            SET state = 'running', attempt_count = 1, lease_owner = 'w-boundary',
                lease_expires_at = ?
            WHERE id = ?
            """,
            (boundary_iso, job["id"]),
        )
        reclaimed = self.queue.reclaim_stale_jobs(self.project_id, now_iso=boundary_iso)
        self.assertEqual(reclaimed, [job["id"]])

        provider = _ScriptedTTSProvider()
        run_rep = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(run_rep.succeeded, 1)
        self.assertEqual(run_rep.to_dict()["succeeded"], 1)
        self.assertEqual(len(provider.calls), 1)

        req = provider.calls[0]
        self.assertEqual(req.job_id, job["id"])
        self.assertEqual(req.text, "Storm clouds gather over the ridge.")
        self.assertEqual(req.locale, "enUS")
        self.assertEqual(req.voice_profile_id, self.profile["id"])
        self.assertEqual(req.seed, 777)
        self.assertEqual(req.delivery.style, "urgent")
        self.assertAlmostEqual(req.delivery.pace, 1.15)
        self.assertAlmostEqual(req.delivery.energy, 0.85)
        self.assertEqual(req.extra_params, {"mode": "dramatic"})

        # Parameter validation checks
        with self.assertRaises(KeyError):
            self.queue.build_queue(
                "missing-project",
                provider_id="synthetic-tts-local",
                model_revision="synthetic-v1",
                mastering_preset_id=self.preset_id,
                mastering_preset_hash=self.preset_hash,
            )
        with self.assertRaises(ValueError):
            self._build_default(max_attempts=0)
        with self.assertRaises(ValueError):
            self.queue.run_batch(self.project_id, provider, batch_size=0)
        with self.assertRaises(ValueError):
            self.queue.run_batch(self.project_id, provider, max_jobs=-1)
        with self.assertRaises(ValueError):
            self.queue.run_batch(self.project_id, provider, lease_ttl_seconds=0)


if __name__ == "__main__":
    unittest.main()
