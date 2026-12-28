"""Approval state and file integrity across mastering, repeat QC and export."""

from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path

from tests.helpers import fixture_path, temp_dir
from wow_voice_remaker.domain import ExportValidationError, RemakerError
from wow_voice_remaker.providers.contracts import ASRTranscript
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.text import PronunciationDictionary, PronunciationEntry
from wow_voice_remaker.voices.registry import VoiceRegistry


class _RecordedTranscript:
    provider_id = "fixture"

    def __init__(self, words: str) -> None:
        self.words = words

    def transcribe(
        self, audio_path: Path, locale: str, *, reference_text_hint: str | None = None
    ) -> ASRTranscript:
        if reference_text_hint is not None:
            raise AssertionError("Recognition must not receive the script")
        return ASRTranscript(text=self.words, locale=locale, model_id="fixture-v1")


class TestReviewState(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("wvr_review_"))
        csv = tmp / "line.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        csv.write_text("\n".join(lines.splitlines()[:2]) + "\n", encoding="utf-8")
        svc = self.enterContext(StudioService.init_project(tmp / "project"))
        self.svc = svc
        svc.apply_corpus(
            "voiceover_csv", csv, source_name="one", upstream_revision="v1",
            license_notes="Original test fixture",
        )
        svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        svc.assign_voices()
        svc.build_render_queue()
        self.assertEqual(svc.run_render_queue().succeeded, 1)

    def _checked_delivery(self) -> str:
        result = self.svc.master_succeeded_jobs()
        self.assertEqual(result["mastered_count"], 1)
        self.assertEqual(self.svc.run_qc()["passed"], 1)
        return result["delivery_artifact_ids"][0]

    def _audio(self, artifact_id: str) -> Path:
        row = self.svc.db.fetchone("SELECT rel_path FROM artifact WHERE id=?", (artifact_id,))
        assert row
        return self.svc.artifact_store.resolve_path(row["rel_path"])

    def test_project_watchlist_scores_the_actual_spoken_form(self) -> None:
        svc = self.svc
        svc.master_succeeded_jobs()
        PronunciationDictionary([
            PronunciationEntry("Ost-Haven", "Osthaven"),
            PronunciationEntry("Garrick", "Gahr-ick", watchlist=False),
            PronunciationEntry("ridge", "crest", locale="deDE"),
        ]).save_to_db(svc.db, svc.project_id)
        spoken = svc.list_utterances()[0]["latest_spoken_text"]
        self.assertIn("Osthaven", spoken)
        written = spoken.replace("Osthaven", "Ost-Haven")
        self.assertEqual(svc.run_qc(asr_provider=_RecordedTranscript(written))["passed"], 1)
        summary = svc.list_qc_results()[0]["qc_summary"]
        self.assertEqual(summary["wer"], 0.0)
        self.assertEqual(summary["transcript"], written)
        wrong = spoken.replace("Osthaven", "Eastport")
        result = svc.run_qc(asr_provider=_RecordedTranscript(wrong), include_already_checked=True)
        self.assertIn("QC_ENTITY_MISPRONOUNCED", result["reports"][0]["failed_codes"])

    def test_signal_recheck_and_simulation_cannot_clear_a_transcript_failure(self) -> None:
        svc = self.svc
        aid, = svc.master_succeeded_jobs()["delivery_artifact_ids"]
        wrong = _RecordedTranscript("A completely different sentence.")
        initial = svc.run_qc(asr_provider=wrong)
        self.assertEqual(initial["failed"], 1)
        for provider in (None, MockASRProvider(), None):
            with self.subTest(provider=provider):
                result = svc.run_qc(asr_provider=provider, include_already_checked=True)
                self.assertEqual(result["failed"], 1)
                self.assertIn("QC_ASR_WER_EXCEEDED", result["reports"][0]["failed_codes"])
                summary = svc.list_qc_results()[0]["qc_summary"]
                self.assertEqual(summary["transcript"], wrong.words)
                self.assertEqual(summary["asr_model_id"], "fixture-v1")
                self.assertEqual(svc.approve_passing_artifacts("tester")["approved_count"], 0)
                with self.assertRaises(RemakerError):
                    svc.approve_artifact(aid, "reviewer")
                checks = svc.list_qc_results(artifact_id=aid)
                self.assertEqual(
                    sum(c["check_code"] == "QC_ASR_WER_EXCEEDED" for c in checks), 1
                )
        good = _RecordedTranscript(svc.list_utterances()[0]["latest_spoken_text"])
        self.assertEqual(
            svc.run_qc(asr_provider=good, include_already_checked=True)["passed"], 1
        )
        self.assertEqual(svc.approve_passing_artifacts("tester")["approved_count"], 1)

    def test_requesting_asr_checks_previously_signal_only_or_simulated_artifacts(self) -> None:
        svc = self.svc
        self._checked_delivery()
        self.assertEqual(svc.run_qc(asr_provider=MockASRProvider())["evaluated"], 1)
        self.assertEqual(svc.list_qc_results()[0]["qc_summary"]["asr_mode"], "simulated")
        wrong = _RecordedTranscript("Wrong words")
        self.assertEqual(svc.run_qc(asr_provider=wrong)["failed"], 1)
        self.assertEqual(svc.run_qc(asr_provider=wrong)["evaluated"], 0)

    def test_new_warning_reopens_approval_until_the_warning_has_been_reviewed(self) -> None:
        svc = self.svc
        aid = self._checked_delivery()
        svc.approve_artifact(aid, "reviewer")
        words = svc.list_utterances()[0]["latest_spoken_text"].split()
        words[0:2] = ["North", "west"]
        report = svc.run_qc(asr_provider=_RecordedTranscript(" ".join(words)))
        self.assertEqual(report["warning"], 1)
        self.assertEqual(svc.list_render_jobs()[0]["state"], "succeeded")
        self.assertEqual(svc.list_qc_results()[0]["approval_status"], "needs_review")
        self.assertEqual(svc.approve_passing_artifacts("tester")["approved_count"], 0)
        svc.approve_artifact(aid, "reviewer", allow_warning=True)
        self.assertEqual(svc.run_qc(include_already_checked=True)["warning"], 1)
        self.assertEqual(svc.list_render_jobs()[0]["state"], "approved")

    def test_pack_links_approved_files_without_private_review_notes_or_urls(self) -> None:
        svc = self.svc
        svc.approve_artifact(self._checked_delivery(), "listener")
        job, = svc.list_render_jobs()
        line, = svc.list_utterances()
        private_url = "https://corpus.invalid/lines?access=private-example#account"
        # Simulate the free-form consent and reviewer fields of a local project.
        with svc.db.transaction():
            svc.db.execute(
                "UPDATE voice_profile SET consent_notes=?, reviewed_by=? WHERE id=?",
                ("local consent record #4321", "reviewer@example.invalid", job["voice_profile_id"]),
            )
            svc.db.execute(
                "UPDATE corpus_source SET source_url=? WHERE id=?",
                (private_url, line["source_id"]),
            )
        build = svc.build_export()
        archive = svc.package_export(build["build_id"], svc.paths.root / "privacy.zip")
        with zipfile.ZipFile(archive) as package:
            path, = [name for name in package.namelist() if name.endswith("/manifest.json")]
            raw = package.read(path).decode("utf-8")
            for value in ("private-example", "reviewer@example.invalid", "local consent record"):
                with self.subTest(value=value):
                    self.assertNotIn(value, raw)
            manifest = json.loads(raw)
            audio, = [v for k, v in manifest["files"].items() if k.endswith(".mp3")]
            self.assertEqual(audio["profile_id"], job["voice_profile_id"])
            self.assertEqual(audio["source_id"], line["source_id"])
            self.assertEqual(audio["provider_id"], job["provider_id"])
            self.assertEqual(audio["model_revision"], job["model_revision"])
        profile = VoiceRegistry(svc.db).get_profile(job["voice_profile_id"])
        self.assertEqual(profile["consent_notes"], "local consent record #4321")
        self.assertEqual(profile["reviewed_by"], "reviewer@example.invalid")

    def test_conflict_requires_current_audio_and_exports_the_winning_source(self) -> None:
        svc = self.svc
        svc.approve_artifact(self._checked_delivery(), "listener")
        old_build = svc.build_export()
        alt = svc.paths.root / "new.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        alt.write_text(
            "\n".join(lines.splitlines()[:2]).replace("Well met", "At last") + "\n",
            encoding="utf-8",
        )
        source = svc.apply_corpus(
            "voiceover_csv", alt, source_name="alternate", upstream_revision="v2",
            license_notes="Original test fixture",
        )
        conflict, = svc.list_conflicts(status="open")
        svc.resolve_conflict(conflict.id, source.source_id, "editor")
        target = svc.paths.root / "selected.zip"
        with self.assertRaises(ExportValidationError):
            svc.package_export(old_build["build_id"], target)
        with self.assertRaises(ExportValidationError):
            svc.build_export()
        svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        self.assertTrue(svc.list_utterances()[0]["latest_spoken_text"].startswith("At last"))
        self.assertEqual(svc.build_render_queue().created, 1)
        self.assertEqual(svc.run_render_queue().succeeded, 1)
        svc.approve_artifact(self._checked_delivery(), "listener")
        current = svc.build_export()
        svc.package_export(current["build_id"], target)
        with zipfile.ZipFile(target) as package:
            manifest, = [name for name in package.namelist() if name.endswith("/manifest.json")]
            snapshots = json.loads(package.read(manifest))["corpus_snapshots"]
            self.assertEqual([item["source_id"] for item in snapshots], [source.source_id])
            self.assertIsNone(package.testzip())

    def test_staged_build_honors_later_rejection_and_voice_withdrawal(self) -> None:
        aid = self._checked_delivery()
        self.svc.approve_artifact(aid, "reviewer")
        build = self.svc.build_export()
        bid = build["build_id"]
        target = self.svc.paths.root / "blocked.zip"
        self.svc.reject_artifact(aid, "director", "Change this take")
        with self.assertRaises(ExportValidationError):
            self.svc.package_export(bid, target)
        self.assertFalse(target.exists())
        self.svc.approve_artifact(aid, "reviewer")
        job, = self.svc.list_render_jobs()
        VoiceRegistry(self.svc.db).update_profile_metadata(
            job["voice_profile_id"], rights_status="revoked"
        )
        with self.assertRaises(ExportValidationError):
            self.svc.build_export()
        with self.assertRaises(ExportValidationError):
            self.svc.package_export(bid, target)
        with self.assertRaises(ExportValidationError):
            self.svc.install_export(bid, self.svc.paths.root / "AddOns")
        self.assertFalse(target.exists())

    def test_bulk_approval_respects_human_rejection_and_preserves_audit(self) -> None:
        aid = self._checked_delivery()
        self.svc.approve_artifact(aid, "reviewer")
        self.svc.reject_artifact(aid, "director", "Change the emphasis")
        self.assertEqual(self.svc.approve_passing_artifacts("operator")["approved_count"], 0)
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "succeeded")
        self.assertEqual(self.svc.run_qc(include_already_checked=True)["passed"], 1)
        row = self.svc.list_qc_results()[0]
        self.assertEqual(row["approval_status"], "rejected")
        self.assertEqual(row["qc_summary"]["rejection"]["reason"], "Change the emphasis")
        self.assertEqual(row["qc_summary"]["approval"]["reviewed_by"], "reviewer")
        with self.assertRaises(ExportValidationError):
            self.svc.build_export()
        self.svc.approve_artifact(aid, "director")
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "approved")

    def test_changed_master_is_never_used_for_new_delivery(self) -> None:
        master = self._audio(self.svc.list_render_jobs()[0]["master_artifact_id"])
        with master.open("ab") as file:
            file.write(b"changed")
        result = self.svc.master_succeeded_jobs()
        self.assertEqual((result["mastered_count"], result["failed_count"]), (0, 1))
        self.assertIn("SHA-256", result["errors"][0]["error"])
        self.assertIsNone(self.svc.list_render_jobs()[0]["delivery_artifact_id"])

    def test_changed_delivery_invalidates_approval_and_needs_new_review(self) -> None:
        aid = self._checked_delivery()
        audio = self._audio(aid)
        original = audio.read_bytes()
        self.svc.approve_artifact(aid, "reviewer")
        audio.write_bytes(original + b"changed")
        with self.assertRaises(RemakerError):
            self.svc.approve_artifact(aid, "second", override_reason="Liked the original")
        report = self.svc.run_qc(include_already_checked=True)
        self.assertIn("QC_HASH_MISMATCH", report["reports"][0]["failed_codes"])
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "succeeded")
        audio.write_bytes(original)
        self.assertEqual(self.svc.run_qc(include_already_checked=True)["passed"], 1)
        self.assertEqual(self.svc.approve_passing_artifacts("operator")["approved_count"], 0)
        self.assertEqual(self.svc.list_qc_results()[0]["approval_status"], "needs_review")

    def test_remaster_detaches_previous_delivery_and_requires_a_new_review(self) -> None:
        first = self._checked_delivery()
        self.svc.approve_artifact(first, "listener")
        second = self.svc.master_succeeded_jobs(force_remaster=True)["delivery_artifact_ids"][0]
        self.assertNotEqual(first, second)
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "succeeded")
        self.assertEqual(self.svc.run_qc()["passed"], 1)
        third = self.svc.master_succeeded_jobs(force_remaster=True)["delivery_artifact_ids"][0]
        self.assertEqual(self.svc.run_qc()["passed"], 1)
        approved = self.svc.approve_passing_artifacts("listener")
        self.assertEqual(approved["approved_artifact_ids"], [third])
        self.assertEqual(self.svc.list_render_jobs()[0]["state"], "approved")

    def test_editing_a_voice_anchor_withdraws_existing_approvals_and_linked_jobs(self) -> None:
        self.svc.approve_artifact(self._checked_delivery(), "listener")
        (job,) = self.svc.list_render_jobs()
        profile_id = job["voice_profile_id"]
        build = self.svc.build_export()
        registry = VoiceRegistry(self.svc.db)
        registry.set_delivery_anchor(profile_id, "neutral", style_params={"pace": 1.15})
        with self.subTest("profile"):
            current = registry.require_profile(profile_id)
            self.assertEqual(current["status"], "draft")
            self.assertIsNone(current["approved_at"])
            self.assertIsNone(current["reviewed_by"])
        with self.subTest("previous job"):
            self.assertEqual(self.svc.list_render_jobs()[0]["state"], "cancelled")
        registry.approve_profile(profile_id, "director")
        with self.subTest("new build"), self.assertRaises(ExportValidationError):
            self.svc.build_export()
        with self.subTest("previous build"), self.assertRaises(ExportValidationError):
            self.svc.package_export(build["build_id"], self.svc.paths.root / "old.zip")
        self.assertEqual(self.svc.build_render_queue().created, 1)
        registry.set_delivery_anchor(profile_id, "NEUTRAL", style_params={"pace": 1.15})
        self.assertEqual(registry.require_profile(profile_id)["status"], "approved")
        self.assertEqual(self.svc.run_render_queue().succeeded, 1)

    def test_preset_switch_rekeys_the_job_for_the_actual_delivery(self) -> None:
        self.svc.approve_artifact(self._checked_delivery(), "listener")
        (before,) = self.svc.list_render_jobs()
        result = self.svc.master_succeeded_jobs("lossless_flac", force_remaster=True)
        self.assertEqual(result["mastered_count"], 1, result)
        (after,) = self.svc.list_render_jobs()
        self.assertEqual(after["master_artifact_id"], before["master_artifact_id"])
        self.assertEqual(after["mastering_preset_id"], "lossless_flac")
        self.assertEqual(after["state"], "succeeded")
        with self.subTest("original preset"):
            self.assertEqual(self.svc.build_render_queue().created, 1)
        with self.subTest("new preset"):
            rebuild = self.svc.build_render_queue(mastering_preset_id="lossless_flac")
            self.assertEqual((rebuild.cache_hits, rebuild.created), (1, 0))
        self.assertNotEqual(before["cache_key"], after["cache_key"])

    def test_an_old_mismatched_preset_key_cannot_hide_a_missing_delivery(self) -> None:
        self.svc.master_succeeded_jobs()
        self.svc.db.execute("UPDATE render_job SET mastering_preset_id='lossless_flac'")
        rebuild = self.svc.build_render_queue()
        self.assertEqual((rebuild.created, rebuild.cache_hits), (1, 0))
        run = self.svc.run_render_queue()
        self.assertEqual((run.cache_hits, run.succeeded), (1, 0))
        self.assertEqual(self.svc.master_succeeded_jobs()["mastered_count"], 1)

    def test_qc_recheck_keeps_manual_override_record(self) -> None:
        aid = self.svc.master_succeeded_jobs()["delivery_artifact_ids"][0]
        self.svc.approve_artifact(aid, "listener", override_reason="Reviewed offline")
        self.assertEqual(self.svc.run_qc()["passed"], 1)
        checks = self.svc.list_qc_results(artifact_id=aid)
        self.assertTrue(any(c["check_code"] == "QC_MANUAL_OVERRIDE" for c in checks))
        row = self.svc.list_qc_results()[0]
        self.assertEqual(row["qc_summary"]["approval"]["override_reason"], "Reviewed offline")
