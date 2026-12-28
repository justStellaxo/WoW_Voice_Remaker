"""Layer 4 integration tests: WER/CER math, MockASR 5 modes, DB persistence, approval gating."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from tests.helpers import temp_workspace
from wow_voice_remaker.audio.mastering import AudioMasteringPipeline
from wow_voice_remaker.audio.presets import CLASSIC_VOICEOVER_MP3_64K
from wow_voice_remaker.config import build_project_config
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import ApprovalStatus, QCStatus, RemakerError, utc_now_iso
from wow_voice_remaker.providers.contracts import SynthesisRequest
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.qc.pipeline import QCPipeline
from wow_voice_remaker.qc.signal_qc import QC_CLIPPING_EXCEEDED, SignalQCAnalyzer
from wow_voice_remaker.qc.text_qc import (
    QC_ASR_WER_EXCEEDED,
    QC_ASR_WER_WARNING,
    QC_ENTITY_MISPRONOUNCED,
    QC_REPETITION_DETECTED,
    PronunciationWatchlist,
    TextQCAnalyzer,
    check_entity_watchlist,
    compute_cer,
    compute_wer,
    detect_repetitions,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class TestTextQCMetrics(unittest.TestCase):
    def test_english_digit_formatting_does_not_change_the_transcript(self) -> None:
        analyzer = TextQCAnalyzer()
        reference = "Have you found all twelve lanterns by the old stone bridge?"
        heard = reference.replace("twelve", "12")
        report = analyzer.analyze_transcript(reference, heard)
        self.assertEqual((report.wer, report.cer), (0.0, 0.0))
        self.assertEqual(report.hypothesis_text, heard)
        self.assertGreater(compute_wer(reference, heard), 0)
        self.assertGreater(analyzer.analyze_transcript(reference, heard, locale="deDE").wer, 0)
        for spoken, digits in [("zero", "0"), ("forty", "40"), ("ninety-nine", "99")]:
            self.assertEqual(analyzer.analyze_transcript(digits, spoken, locale="en-GB").wer, 0)
        for incorrect in ["13", "012", "12th", "1 2", "12.5", "12:30", "A12"]:
            self.assertGreater(analyzer.analyze_transcript("twelve", incorrect).wer, 0)
        self.assertGreater(analyzer.analyze_transcript("one two", "1.2").wer, 0)

    def test_dialect_spellings_in_the_script_are_not_reading_errors(self) -> None:
        analyzer = TextQCAnalyzer()
        for script, heard in (
            ("Aye, ye'll need yer axe.", "Aye, ye'll need your axe."),
            ("Hey mon, da spirits be watchin' ya.", "Hey man, the spirits be watching you."),
            ("Bring 'em th' ol' keg o' ale.", "Bring them the old keg of ale."),
            ("'Tis gonna be cold.", "It is going to be cold."),
            ("The hunt is over.", "Da hunt is over."),
        ):
            with self.subTest(script=script):
                report = analyzer.analyze_transcript(script, heard)
                self.assertEqual((report.wer, report.hypothesis_text), (0.0, heard))
                self.assertGreater(compute_wer(script, heard), 0)
        self.assertGreater(analyzer.analyze_transcript("ye mon", "your moon").wer, 0.9)
        self.assertGreater(analyzer.analyze_transcript("Hol da", "Hol the", locale="deDE").wer, 0)

    def test_nonfinite_thresholds_cannot_silence_a_transcription_error(self) -> None:
        for invalid in [float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                TextQCAnalyzer(max_wer=invalid)
            with self.assertRaises(ValueError):
                TextQCAnalyzer(warn_wer=invalid)

    def test_scoring_recognizes_written_and_spoken_names_but_counts_every_mention(self) -> None:
        names = PronunciationWatchlist([
            ("Kaelthar", "Kayl-thar"), ("Kaelthar Keep", "Kayl-thar Keep")
        ])
        analyzer = TextQCAnalyzer()
        reference = "Find Kayl-thar outside Kayl-thar Keep."
        heard = "Find Kaelthar outside Kayl thar keep!"
        match = analyzer.analyze_transcript(reference, heard, pronunciations=names)
        self.assertEqual((match.wer, match.cer), (0.0, 0.0))
        self.assertEqual((match.reference_text, match.hypothesis_text), (reference, heard))
        missed = analyzer.analyze_transcript(
            reference, "Find the guard outside Kaelthar Keep.", pronunciations=names
        )
        self.assertEqual(missed.missing_entities, ("Kaelthar",))
        self.assertIn(QC_ENTITY_MISPRONOUNCED, missed.failed_codes)
        self.assertNotEqual(analyzer.analyze_transcript(reference, heard).wer, 0.0)

    def test_aliases_do_not_join_ambiguous_names_or_match_inside_words(self) -> None:
        names = PronunciationWatchlist([
            ("Dawn", "Don"), ("Donn", "Don"), ("Esta", "Est-ah")
        ])
        analyzer = TextQCAnalyzer()
        result = analyzer.analyze_transcript("Don", "Dawn", pronunciations=names)
        self.assertIn(QC_ENTITY_MISPRONOUNCED, result.failed_codes)
        result = analyzer.analyze_transcript("Est-ahl", "Estal", pronunciations=names)
        self.assertEqual(result.missing_entities, ())
        self.assertEqual(compute_wer("Für Éla", "Fu\u0308r E\u0301la"), 0.0)

    def test_scripted_repeat_is_not_a_hallucination(self) -> None:
        script = "Hold the line! Hold the line! Hold the line!"
        analyzer = TextQCAnalyzer()
        exact = analyzer.analyze_transcript(script, script)
        self.assertTrue(exact.passed)
        self.assertEqual(exact.repeated_phrases, ())
        loop = analyzer.analyze_transcript(script, script + " Hold the line!")
        self.assertIn(QC_REPETITION_DETECTED, loop.failed_codes)

    def test_wer_and_cer_math_and_normalization(self) -> None:
        self.assertEqual(
            compute_wer("Greetings, traveler! Stand firm.", "greetings traveler stand firm"),
            0.0,
        )
        self.assertEqual(
            compute_cer("Greetings, traveler!", "greetings traveler"),
            0.0,
        )
        # 1 substitution in 4 words => WER = 0.25
        self.assertAlmostEqual(
            compute_wer("Hold the northern gate", "Hold a northern gate"),
            0.25,
            places=6,
        )
        # 1 insertion in 4 words => WER = 0.25
        self.assertAlmostEqual(
            compute_wer("Hold the northern gate", "Hold the great northern gate"),
            0.25,
            places=6,
        )
        # 1 deletion in 4 words => WER = 0.25
        self.assertAlmostEqual(
            compute_wer("Hold the northern gate", "Hold northern gate"),
            0.25,
            places=6,
        )
        # Character edit distance: "cat" vs "hat" => 1/3
        self.assertAlmostEqual(compute_cer("cat", "hat"), 1.0 / 3.0, places=6)
        # Empty edge cases
        self.assertEqual(compute_wer("", ""), 0.0)
        self.assertEqual(compute_wer("", "extra"), 1.0)
        self.assertEqual(compute_cer("", ""), 0.0)
        self.assertEqual(compute_cer("", "x"), 1.0)

    def test_entity_watchlist_detection(self) -> None:
        ref = "Deliver this seal to Archivist Kaelthar at Sunspire Gate before nightfall."
        good_hyp = "deliver this seal to archivist kaelthar at sunspire gate before nightfall"
        bad_hyp = "deliver this seal to archivist kael thar at sunspire gate before nightfall"

        watchlist = ("Kaelthar", "Sunspire Gate", "UnmentionedPlace")
        self.assertEqual(check_entity_watchlist(ref, good_hyp, watchlist), [])
        self.assertEqual(check_entity_watchlist(ref, bad_hyp, watchlist), ["Kaelthar"])

        # Whole-word boundary check: "Valdris" must not falsely match "Valdrisian"
        self.assertEqual(
            check_entity_watchlist("Hail Valdris", "Hail Valdrisian", ["Valdris"]),
            ["Valdris"],
        )

    def test_repetition_hallucination_detection(self) -> None:
        loop_text = (
            "Take the ledger and bring me the crystal "
            "bring me the crystal bring me the crystal"
        )
        reps = detect_repetitions(loop_text, min_ngram=3, min_repeats=3)
        self.assertIn("bring me the crystal", reps)

        tri_loop = "hold the line hold the line hold the line"
        self.assertEqual(
            detect_repetitions(tri_loop, min_ngram=3, min_repeats=3),
            ["hold the line"],
        )

        normal_text = (
            "The guard of the north gate saw the rider on the north road before dusk."
        )
        self.assertEqual(detect_repetitions(normal_text, min_ngram=3, min_repeats=3), [])


class TestMockASRAll5Modes(unittest.TestCase):
    def test_all_5_mock_asr_modes(self) -> None:
        dummy_path = Path("/tmp/dummy_clip.mp3")

        # 1. exact -> PASSED
        exact_analyzer = TextQCAnalyzer(
            MockASRProvider(default_mode="exact"),
            watchlist=("Kaelthar",),
        )
        exact_rep = exact_analyzer.analyze(
            dummy_path,
            "Seek Archivist Kaelthar at the northern gate before dusk.",
        )
        self.assertEqual(exact_rep.qc_status, QCStatus.PASSED)
        self.assertEqual(exact_rep.wer, 0.0)
        self.assertEqual(exact_rep.cer, 0.0)
        self.assertEqual(exact_rep.failed_codes, ())
        self.assertEqual(exact_rep.warning_codes, ())

        # 2. minor_drift (1 word changed out of 12 -> WER = 0.0833 in (0.05, 0.15]) -> WARNING
        drift_text = (
            "Greetings traveler, carry the silver lantern and return before the night falls."
        )
        drift_analyzer = TextQCAnalyzer(MockASRProvider(default_mode="minor_drift"))
        drift_rep = drift_analyzer.analyze(dummy_path, drift_text)
        self.assertEqual(drift_rep.qc_status, QCStatus.WARNING)
        self.assertTrue(drift_rep.passed)
        self.assertEqual(drift_rep.failed_codes, ())
        self.assertIn(QC_ASR_WER_WARNING, drift_rep.warning_codes)
        self.assertGreater(drift_rep.wer, 0.05)
        self.assertLessEqual(drift_rep.wer, 0.15)

        # 3. mispronounced_entity (long sentence so WER < 0.05, yet watch-list still FAILS!)
        entity_text = (
            "Listen carefully to every single word I speak tonight across the high walls of our "
            "citadel, for you must carry this urgent sealed message directly to Archivist Kaelthar "
            "before the winter bells ring out over the harbor and the watchmen seal the eastern "
            "road until sunrise."
        )
        entity_asr = MockASRProvider(
            default_mode="mispronounced_entity",
            entity_watchlist=("Kaelthar",),
        )
        entity_analyzer = TextQCAnalyzer(entity_asr, watchlist=("Kaelthar",))
        entity_rep = entity_analyzer.analyze(dummy_path, entity_text)
        self.assertLess(entity_rep.wer, 0.05)
        self.assertEqual(entity_rep.qc_status, QCStatus.FAILED)
        self.assertFalse(entity_rep.passed)
        self.assertIn(QC_ENTITY_MISPRONOUNCED, entity_rep.failed_codes)
        self.assertEqual(entity_rep.missing_entities, ("Kaelthar",))

        # 4. hallucination_loop -> FAILED with QC_REPETITION_DETECTED
        loop_analyzer = TextQCAnalyzer(MockASRProvider(default_mode="hallucination_loop"))
        loop_rep = loop_analyzer.analyze(
            dummy_path,
            "Traveler, please bring me the crystal.",
        )
        self.assertEqual(loop_rep.qc_status, QCStatus.FAILED)
        self.assertIn(QC_REPETITION_DETECTED, loop_rep.failed_codes)
        self.assertTrue(len(loop_rep.repeated_phrases) >= 1)

        # 5. severe_mismatch -> FAILED with QC_ASR_WER_EXCEEDED
        severe_analyzer = TextQCAnalyzer(MockASRProvider(default_mode="severe_mismatch"))
        severe_rep = severe_analyzer.analyze(
            dummy_path,
            "Hold the line at the northern pass until reinforcements arrive.",
        )
        self.assertEqual(severe_rep.qc_status, QCStatus.FAILED)
        self.assertIn(QC_ASR_WER_EXCEEDED, severe_rep.failed_codes)
        self.assertGreater(severe_rep.wer, 0.30)


@unittest.skipUnless(HAS_FFMPEG, "System ffmpeg/ffprobe binaries are required for Layer 4 tests")
class TestQCPipelinePersistenceAndApprovalGating(unittest.TestCase):
    def _insert_artifact(
        self,
        db: ProjectDatabase,
        *,
        artifact_id: str,
        project_id: str,
        rel_path: str,
        sha256: str,
        byte_size: int,
        fmt: str,
        duration_ms: int,
    ) -> None:
        with db.transaction():
            db.execute(
                """
                INSERT INTO artifact (
                    id, project_id, kind, rel_path, sha256, byte_size, format,
                    sample_rate_hz, channels, duration_ms, qc_status, qc_summary_json,
                    approval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    artifact_id,
                    project_id,
                    "delivery",
                    rel_path,
                    sha256,
                    byte_size,
                    fmt,
                    44100,
                    1,
                    duration_ms,
                    QCStatus.PENDING.value,
                    None,
                    ApprovalStatus.DRAFT.value,
                    utc_now_iso(),
                ),
            )

    def test_qc_pipeline_persists_results_and_enforces_approval_gating(self) -> None:
        provider = SyntheticTTSProvider(sample_rate_hz=44100)
        mastering = AudioMasteringPipeline()
        signal_analyzer = SignalQCAnalyzer()

        with temp_workspace("wvr_qc_pipe_") as ws:
            with ProjectDatabase(ws.db_path) as db:
                db.migrate()
                cfg = build_project_config(name="QC Pipeline Test")
                project_id = db.ensure_project(cfg, ws.root)

                # Add a project pronunciation watch-list term in SQLite
                now = utc_now_iso()
                with db.transaction():
                    db.execute(
                        """
                        INSERT INTO pronunciation_entry (
                            id, project_id, locale, term, spoken_form,
                            case_sensitive, whole_word, watchlist, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, 0, 1, 1, ?, ?)
                        """,
                        ("pe-1", project_id, "enUS", "Kaelthar", "KAYL-thar", now, now),
                    )

                # Build clean mastered MP3s and one clipped WAV
                spoken_clean = (
                    "Greetings traveler, carry the silver lantern and return "
                    "before the night falls."
                )
                spoken_entity = (
                    "Carry this sealed scroll directly to Archivist Kaelthar at the high "
                    "watchtower before the winter bells sound over the harbor tonight."
                )

                clean_wav = ws.root / "clean.wav"
                clean_mp3 = ws.root / "clean.mp3"
                provider.synthesize(
                    SynthesisRequest(
                        job_id="pipe-clean",
                        text=spoken_clean,
                        locale="enUS",
                        voice_profile_id="vp-clean",
                        output_wav_path=clean_wav,
                    )
                )
                clean_res = mastering.master_audio(clean_wav, clean_mp3, CLASSIC_VOICEOVER_MP3_64K)

                drift_mp3 = ws.root / "drift.mp3"
                drift_mp3.write_bytes(clean_mp3.read_bytes())

                entity_wav = ws.root / "entity.wav"
                entity_mp3 = ws.root / "entity.mp3"
                provider.synthesize(
                    SynthesisRequest(
                        job_id="pipe-entity",
                        text=spoken_entity,
                        locale="enUS",
                        voice_profile_id="vp-entity",
                        output_wav_path=entity_wav,
                    )
                )
                entity_res = mastering.master_audio(
                    entity_wav, entity_mp3, CLASSIC_VOICEOVER_MP3_64K
                )

                clipped_wav = ws.root / "clipped.wav"
                clip_synth = provider.synthesize(
                    SynthesisRequest(
                        job_id="pipe-clipped",
                        text=spoken_clean,
                        locale="enUS",
                        voice_profile_id="vp-clipped",
                        output_wav_path=clipped_wav,
                        fault_inject="clipping",
                    )
                )

                self._insert_artifact(
                    db,
                    artifact_id="art-pass",
                    project_id=project_id,
                    rel_path="delivery/aa/clean.mp3",
                    sha256=clean_res.sha256,
                    byte_size=clean_res.byte_size,
                    fmt="mp3",
                    duration_ms=clean_res.duration_ms,
                )
                self._insert_artifact(
                    db,
                    artifact_id="art-warn",
                    project_id=project_id,
                    rel_path="delivery/bb/drift.mp3",
                    sha256=clean_res.sha256,
                    byte_size=clean_res.byte_size,
                    fmt="mp3",
                    duration_ms=clean_res.duration_ms,
                )
                self._insert_artifact(
                    db,
                    artifact_id="art-entity-fail",
                    project_id=project_id,
                    rel_path="delivery/cc/entity.mp3",
                    sha256=entity_res.sha256,
                    byte_size=entity_res.byte_size,
                    fmt="mp3",
                    duration_ms=entity_res.duration_ms,
                )
                self._insert_artifact(
                    db,
                    artifact_id="art-signal-fail",
                    project_id=project_id,
                    rel_path="masters/dd/clipped.wav",
                    sha256=clip_synth.sha256,
                    byte_size=clipped_wav.stat().st_size,
                    fmt="wav",
                    duration_ms=clip_synth.duration_ms,
                )
                self._insert_artifact(
                    db,
                    artifact_id="art-pending",
                    project_id=project_id,
                    rel_path="delivery/ee/pending.mp3",
                    sha256=clean_res.sha256,
                    byte_size=clean_res.byte_size,
                    fmt="mp3",
                    duration_ms=clean_res.duration_ms,
                )

                mock_asr = MockASRProvider(
                    default_mode="exact",
                    mode_by_path={
                        "clean.mp3": "exact",
                        "drift.mp3": "minor_drift",
                        "entity.mp3": "mispronounced_entity",
                    },
                    entity_watchlist=("Kaelthar",),
                )
                pipeline = QCPipeline(
                    db=db,
                    signal_analyzer=signal_analyzer,
                    text_analyzer=TextQCAnalyzer(mock_asr),
                )

                # 1. Passing artifact -> DB persisted, NOT auto-approved, then explicitly approved
                pass_report = pipeline.evaluate_artifact("art-pass", clean_mp3, spoken_clean)
                self.assertEqual(pass_report.qc_status, QCStatus.PASSED)
                row_pass = db.fetchone(
                    "SELECT qc_status, approval_status, qc_summary_json FROM artifact WHERE id = ?",
                    ("art-pass",),
                )
                assert row_pass is not None
                self.assertEqual(row_pass["qc_status"], "passed")
                self.assertEqual(row_pass["approval_status"], "draft")
                persisted_pass = pipeline.get_qc_results("art-pass")
                self.assertGreaterEqual(len(persisted_pass), 10)
                self.assertTrue(all(r["passed"] for r in persisted_pass))

                approved_pass = pipeline.approve_artifact("art-pass", reviewed_by="reviewer-1")
                self.assertEqual(approved_pass["approval_status"], "approved")
                self.assertFalse(approved_pass["overridden"])

                # 2. Warning artifact -> refused without allow_warning, allowed with it
                warn_report = pipeline.evaluate_artifact("art-warn", drift_mp3, spoken_clean)
                self.assertEqual(warn_report.qc_status, QCStatus.WARNING)
                self.assertIn(QC_ASR_WER_WARNING, warn_report.warning_codes)

                with self.assertRaises(RemakerError):
                    pipeline.approve_artifact(
                        "art-warn", reviewed_by="reviewer-1", allow_warning=False
                    )
                approved_warn = pipeline.approve_artifact(
                    "art-warn", reviewed_by="reviewer-1", allow_warning=True
                )
                self.assertEqual(approved_warn["approval_status"], "approved")

                # 3. DB watch-list entity failure -> fails via pronunciation_entry watchlist!
                entity_report = pipeline.evaluate_artifact(
                    "art-entity-fail", entity_mp3, spoken_entity
                )
                self.assertEqual(entity_report.qc_status, QCStatus.FAILED)
                self.assertIn(QC_ENTITY_MISPRONOUNCED, entity_report.failed_codes)

                # 4. Signal failure -> refused without override_reason, allowed with explicit reason
                sig_report = pipeline.evaluate_artifact(
                    "art-signal-fail", clipped_wav, spoken_clean, is_mastered=False
                )
                self.assertEqual(sig_report.qc_status, QCStatus.FAILED)
                self.assertIn(QC_CLIPPING_EXCEEDED, sig_report.failed_codes)

                # Refuse None and whitespace-only override reasons
                with self.assertRaises(RemakerError):
                    pipeline.approve_artifact("art-signal-fail", reviewed_by="reviewer-1")
                with self.assertRaises(RemakerError):
                    pipeline.approve_artifact(
                        "art-signal-fail", reviewed_by="reviewer-1", override_reason="   "
                    )

                row_still_draft = db.fetchone(
                    "SELECT approval_status FROM artifact WHERE id = ?", ("art-signal-fail",)
                )
                assert row_still_draft is not None
                self.assertEqual(row_still_draft["approval_status"], "draft")

                # Explicit non-empty override_reason succeeds and logs QC_MANUAL_OVERRIDE
                overridden = pipeline.approve_artifact(
                    "art-signal-fail",
                    reviewed_by="lead-audio",
                    override_reason="Intentional dramatic distortion approved for boss shout",
                )
                self.assertEqual(overridden["approval_status"], "approved")
                self.assertTrue(overridden["overridden"])

                row_after = db.fetchone(
                    "SELECT approval_status, qc_summary_json FROM artifact WHERE id = ?",
                    ("art-signal-fail",),
                )
                assert row_after is not None
                self.assertEqual(row_after["approval_status"], "approved")
                summary = json.loads(str(row_after["qc_summary_json"]))
                self.assertTrue(summary["approval"]["overridden"])
                self.assertEqual(
                    summary["approval"]["override_reason"],
                    "Intentional dramatic distortion approved for boss shout",
                )

                qc_rows_after = pipeline.get_qc_results("art-signal-fail")
                self.assertTrue(
                    any(r["check_code"] == "QC_MANUAL_OVERRIDE" for r in qc_rows_after)
                )

                # 5. Pending artifact refused without override reason
                with self.assertRaises(RemakerError):
                    pipeline.approve_artifact("art-pending", reviewed_by="reviewer-1")


if __name__ == "__main__":
    unittest.main()
