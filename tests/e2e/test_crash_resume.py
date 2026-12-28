"""Layer 5 E2E test: mid-batch crash recovery, stale lease reclamation, and export idempotency."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path

from tests.helpers import fixture_path, recipe_path, temp_dir
from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import JobState
from wow_voice_remaker.providers.contracts import SynthesisRequest, SynthesisResult
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.services import StudioService

GOLDEN_DIR = fixture_path("vertical_slice", "golden_exports", "classic_era_voiceover")


class _CountingSyntheticTTSProvider(SyntheticTTSProvider):
    """Wraps `SyntheticTTSProvider` to count actual synthesis invocations."""

    def __init__(self) -> None:
        super().__init__()
        self.synthesize_calls: int = 0

    def synthesize(self, request: SynthesisRequest, **kwargs: object) -> SynthesisResult:
        self.synthesize_calls += 1
        return super().synthesize(request)


def _write_50_slice_csv(dest: Path) -> Path:
    src = fixture_path("vertical_slice", "voiceover_sample.csv")
    lines = src.read_text(encoding="utf-8").splitlines()
    dest.write_text("\n".join(lines[:51]) + "\n", encoding="utf-8")
    return dest


def _prepare_workspace(root: Path, csv_path: Path) -> StudioService:
    svc = StudioService.init_project(
        root,
        name="Crash Resume Test",
        game_flavor="classic_era",
        locale="enUS",
    )
    svc.apply_corpus(
        "voiceover_csv",
        csv_path,
        source_name="slice_50",
        upstream_revision="v1",
        license_notes="100% original synthetic test fixture",
    )
    svc.import_pronunciations(recipe_path("sample_pronunciations.json"))
    svc.prepare_text(auto_approve_deterministic=True, reviewed_by="crash-tester")
    svc.seed_archetypes(auto_approve=True, reviewed_by="crash-tester")
    svc.assign_voices()
    return svc


def _master_hashes_by_utterance_key(svc: StudioService) -> dict[str, str]:
    rows = svc.db.fetchall(
        """
        SELECT
            u.content_type || '|' || u.source_identifier || '|' || u.speaker_key AS ukey,
            a.sha256 AS master_sha256
        FROM render_job rj
        JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
        JOIN utterance u ON u.id = ur.utterance_id
        JOIN artifact a ON a.id = rj.master_artifact_id
        WHERE rj.project_id = ? AND rj.state IN ('succeeded', 'approved')
        """,
        (svc.project_id,),
    )
    return {str(r["ukey"]): str(r["master_sha256"]) for r in rows}


class TestCrashResumeIdempotency(unittest.TestCase):
    def test_crash_after_25_of_50_reclaims_stale_and_matches_uninterrupted_export(self) -> None:
        with temp_dir("wvr_crash_resume_") as tmp:
            csv_50 = _write_50_slice_csv(tmp / "voiceover_50.csv")

            # Prepare a single shared pre-queue project snapshot and clone it into Run A & Run B
            # so both uninterrupted and crash-recovered runs use identical voice_profile_id UUIDs.
            seed_root = tmp / "seed_proj"
            with _prepare_workspace(seed_root, csv_50):
                pass

            run_a_root = tmp / "run_a"
            run_b_root = tmp / "run_b"
            shutil.copytree(seed_root, run_a_root)
            shutil.copytree(seed_root, run_b_root)

            # --------------------------------------------------------------
            # Run A: Uninterrupted 50-job baseline synthesis
            # --------------------------------------------------------------
            with StudioService.open(run_a_root) as svc_a:
                qb_a = svc_a.build_render_queue(only_approved_revisions=True)
                self.assertEqual(qb_a.created, 50)
                qr_a = svc_a.run_render_queue(tts_provider=SyntheticTTSProvider())
                self.assertEqual(qr_a.succeeded, 50)
                self.assertEqual(qr_a.failed, 0)
                uninterrupted_master_hashes = _master_hashes_by_utterance_key(svc_a)
                self.assertEqual(len(uninterrupted_master_hashes), 50)

            # --------------------------------------------------------------
            # Run B: Halt after 25 jobs + leave 2 stale `running` jobs on crash
            # --------------------------------------------------------------
            with StudioService.open(run_b_root) as svc_b:
                qb_b = svc_b.build_render_queue(only_approved_revisions=True)
                self.assertEqual(qb_b.created, 50)

                first_half = svc_b.run_render_queue(
                    tts_provider=SyntheticTTSProvider(),
                    batch_size=10,
                    max_jobs=25,
                )
                self.assertEqual(first_half.succeeded, 25)
                self.assertEqual(first_half.processed, 25)

                # Simulate abrupt crash leaving 2 jobs stuck in `running` with expired leases
                pending_jobs = svc_b.list_render_jobs(state=JobState.PENDING)
                self.assertEqual(len(pending_jobs), 25)
                stale_ids = [pending_jobs[0]["id"], pending_jobs[1]["id"]]
                with svc_b.db.transaction():
                    for jid in stale_ids:
                        svc_b.db.execute(
                            """
                            UPDATE render_job
                            SET state = ?,
                                attempt_count = 1,
                                lease_owner = 'crashed-worker-pid-9999',
                                lease_expires_at = '2020-01-01T00:00:00Z'
                            WHERE id = ?
                            """,
                            (JobState.RUNNING.value, jid),
                        )

                status_at_crash = svc_b.queue_status()
                self.assertEqual(status_at_crash.counts_by_state["succeeded"], 25)
                self.assertEqual(status_at_crash.counts_by_state["running"], 2)
                self.assertEqual(status_at_crash.counts_by_state["pending"], 23)

            # --------------------------------------------------------------
            # Open a brand-new StudioService on the same SQLite DB & recover
            # --------------------------------------------------------------
            with StudioService.open(run_b_root) as svc_b_resumed:
                # Re-building queue confirms the 25 finished masters are verified cache hits
                rebuild_rep = svc_b_resumed.build_render_queue(only_approved_revisions=True)
                self.assertEqual(rebuild_rep.cache_hits, 25)
                self.assertEqual(rebuild_rep.created, 0)

                counting_tts = _CountingSyntheticTTSProvider()
                resumed_rep = svc_b_resumed.run_render_queue(
                    tts_provider=counting_tts,
                    batch_size=16,
                    reclaim_stale=True,
                )
                self.assertEqual(resumed_rep.reclaimed_stale, 2)
                self.assertEqual(resumed_rep.succeeded, 25)
                self.assertEqual(resumed_rep.failed, 0)
                # Only the 25 unfinished jobs (2 reclaimed + 23 pending) were synthesized!
                self.assertEqual(counting_tts.synthesize_calls, 25)

                final_status = svc_b_resumed.queue_status()
                self.assertEqual(final_status.counts_by_state["succeeded"], 50)
                self.assertEqual(final_status.counts_by_state["running"], 0)
                self.assertEqual(final_status.counts_by_state["pending"], 0)

                # All 50 master WAV files match uninterrupted Run A byte-for-byte!
                resumed_master_hashes = _master_hashes_by_utterance_key(svc_b_resumed)
                self.assertEqual(resumed_master_hashes, uninterrupted_master_hashes)

                # Master, QC, approve, and export all 50 recovered lines
                self.assertEqual(svc_b_resumed.master_succeeded_jobs()["mastered_count"], 50)
                self.assertEqual(
                    svc_b_resumed.run_qc(asr_provider=MockASRProvider())["failed"], 0
                )
                self.assertEqual(
                    svc_b_resumed.approve_passing_artifacts("tester")["approved_count"], 50
                )
                exp_b = svc_b_resumed.build_export(adapter_id="classic_era_voiceover")
                stage_b = Path(exp_b["staging_dir"])

                b_toc = (stage_b / "AI_VoiceOverData_Classic.toc").read_text(encoding="utf-8")
                b_lookup = (stage_b / "generated/lookup-data.lua").read_text(encoding="utf-8")
                b_lengths = parse_lua_assignments(
                    (stage_b / "generated/sound-length-data.lua").read_text(encoding="utf-8")
                )["AI_VoiceOverData_Classic_SoundLengths"]
                b_sounds = sorted(
                    p.relative_to(stage_b).as_posix()
                    for p in (stage_b / "generated/sounds").rglob("*.mp3")
                )

            # Verify exported TOC, Lua lookup table, sound lengths, and sound inventory
            # match the uninterrupted golden baseline identically!
            expected_toc = (GOLDEN_DIR / "AI_VoiceOverData_Classic.toc").read_text(
                encoding="utf-8"
            )
            expected_lookup = (GOLDEN_DIR / "lookup-data.lua").read_text(encoding="utf-8")
            expected_lengths = parse_lua_assignments(
                (GOLDEN_DIR / "sound-length-data.lua").read_text(encoding="utf-8")
            )["AI_VoiceOverData_Classic_SoundLengths"]

            self.assertEqual(b_toc, expected_toc)
            self.assertEqual(b_lookup, expected_lookup)
            self.assertEqual(set(b_lengths.keys()), set(expected_lengths.keys()))
            for sid, exp_dur in expected_lengths.items():
                self.assertAlmostEqual(float(b_lengths[sid]), float(exp_dur), delta=0.05)

            parsed_lookup = parse_lua_assignments(expected_lookup)[
                "AI_VoiceOverData_Classic_Lookup"
            ]
            expected_sounds = sorted(
                entry["path"]
                for bucket in ("quests", "gossip")
                for entry in parsed_lookup[bucket].values()
            )
            self.assertEqual(b_sounds, expected_sounds)
            self.assertEqual(len(b_sounds), 50)


if __name__ == "__main__":
    unittest.main()
