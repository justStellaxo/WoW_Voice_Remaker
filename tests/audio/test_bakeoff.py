"""Blind listening results must describe distinct, verifiable audio samples."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from tests.helpers import run_cli_capture, temp_dir
from wow_voice_remaker.domain import AudioMasteringError, RemakerError, sha256_file
from wow_voice_remaker.eval.bakeoff import BakeoffRunner
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider

HAS_FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


@unittest.skipUnless(HAS_FFMPEG, "Requires FFmpeg and FFprobe")
class BakeoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("studio-bakeoff-"))
        self.file = self.tmp / "corpus.json"
        self.item = {"id": "test", "text": "Good morning, friend."}
        self._write([self.item])
        self.runner = BakeoffRunner(min_seeds=1, asr_provider=MockASRProvider())
        self.engine = SyntheticTTSProvider()

    def _write(self, items) -> None:
        self.file.write_text(json.dumps({"items": items}), encoding="utf-8")

    def _run(self, engine=None, seeds=(71,), **kwargs):
        return self.runner.run(
            eval_corpus_path=self.file, output_dir=self.tmp / "run",
            engines={"private-engine": engine or self.engine}, seeds=seeds, **kwargs,
        )

    def test_acoustic_evidence_is_in_the_report_but_not_in_the_blind_packet(self) -> None:
        report = self._run(seeds=(1, 2, 3))
        summary = report.to_dict()["engine_summaries"][0]["acoustics"]
        self.assertEqual(summary["measured_samples"], 3)
        self.assertEqual((summary["advisory"], summary["calibrated"]), (True, False))
        self.assertLess(summary["median_take_pitch_range_semitones"], 0.5)
        takes = summary["takes_by_item"]["test"]
        self.assertEqual((takes["status"], takes["clips"]), ("not_enough_data", 3))
        expected = self.engine.estimate_speaker_f0_hz("bakeoff-test")
        for sample in report.samples:
            self.assertAlmostEqual(
                sample.acoustics.pitch_median_hz, expected, delta=0.05 * expected
            )
        key = json.loads(report.unblinding_key_path.read_text(encoding="utf-8"))
        self.assertIn("snr_estimate_db", key["samples"]["S0001"]["acoustics"])
        for path in (report.blind_json_path, report.blind_html_path):
            self.assertNotIn("acoustic", path.read_text(encoding="utf-8").lower())

    def test_failed_acoustic_estimates_keep_the_sample(self) -> None:
        with patch(
            "wow_voice_remaker.eval.bakeoff.analyze_acoustics",
            side_effect=AudioMasteringError("unsupported"),
        ):
            report = self._run()
        self.assertTrue(report.samples[0].succeeded)
        self.assertTrue(report.samples[0].signal_qc_passed)
        self.assertIsNone(report.samples[0].to_dict()["acoustics"])
        self.assertIsNone(report.engine_summaries[0].to_dict()["acoustics"])

    def test_duplicate_seeds_do_not_satisfy_the_minimum(self) -> None:
        self.runner = BakeoffRunner()
        provider = Mock(model_revision="test")
        with self.assertRaisesRegex(ValueError, "distinct"):
            self._run(provider, seeds=(5, 5, 5))
        provider.synthesize.assert_not_called()

    def test_unsupported_seeds_fail_before_synthesis(self) -> None:
        provider = Mock(model_revision="test")
        for seed in (True, 0.4, -(2**63) - 1, 2**64):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "(?i)seed"):
                self._run(provider, seeds=(seed,))
        provider.synthesize.assert_not_called()

    def test_items_and_filters_are_checked_before_rendering(self) -> None:
        provider = Mock(model_revision="test")
        for items in (
            [self.item, self.item], [None], [{}], [{"id": "bad", "text": " "}],
            [dict(self.item, watchlist_entities="name")], [dict(self.item, archetype=[])],
        ):
            with self.subTest(items=items), self.assertRaises(RemakerError):
                self._write(items)
                self._run(provider)
        self._write([self.item])
        with self.assertRaisesRegex(RemakerError, "missing"):
            self._run(provider, item_ids=["test", "missing"])
        provider.synthesize.assert_not_called()

    def test_absent_watchlist_terms_have_no_hit_rate_and_mock_scores_are_labeled(self) -> None:
        report = self._run()
        self.assertEqual(report.engine_summaries[0].succeeded_runs, 1)
        self.assertIsNone(report.engine_summaries[0].watchlist_hit_rate)
        self.assertEqual(report.to_dict()["asr_mode"], "simulated")
        key = json.loads(report.unblinding_key_path.read_text(encoding="utf-8"))
        self.assertEqual(key["asr_mode"], "simulated")

    def test_broken_metadata_is_not_offered_to_listeners(self) -> None:
        provider = Mock(model_revision="bad")

        def wrong_digest(req):
            return replace(self.engine.synthesize(req), sha256="0" * 64)

        provider.synthesize.side_effect = wrong_digest
        report = self._run(provider)
        self.assertFalse(report.samples[0].succeeded)
        self.assertIsNone(report.engine_summaries[0].watchlist_hit_rate)
        packet = json.loads(report.blind_json_path.read_text(encoding="utf-8"))
        self.assertEqual(packet["trials"][0]["candidates"], [])

    def test_embedded_provider_labels_are_removed_from_blind_audio(self) -> None:
        provider = Mock(model_revision="tagged")

        def tagged(req):
            result = self.engine.synthesize(req)
            out = req.output_wav_path
            wav = out.with_name("tagged.wav")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(out), "-c:a", "copy",
                 "-metadata", "title=private-engine", "-metadata", "artist=private-engine",
                 str(wav)], check=True,
            )
            wav.replace(out)
            return replace(result, sha256=sha256_file(out))

        provider.synthesize.side_effect = tagged
        report = self._run(provider)
        sample = report.samples[0]
        self.assertTrue(sample.succeeded, sample.error)
        delivery = report.output_dir / sample.audio_rel_path
        tags = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", str(delivery)]
        )
        self.assertNotIn(b"private-engine", tags)

    def test_rerun_cannot_overwrite_an_existing_listening_packet(self) -> None:
        original = self._run()
        sample = original.output_dir / original.samples[0].audio_rel_path
        files = [sample, original.unblinding_key_path, original.blind_json_path]
        hashes = [sha256_file(p) for p in files]
        self._write([dict(self.item, text="A different line.")])
        latest = self._run()
        self.assertNotEqual(original.output_dir, latest.output_dir)
        self.assertEqual(hashes, [sha256_file(p) for p in files])

    def test_parallel_synthetic_evaluation_keeps_audio_and_blind_order(self) -> None:
        baseline = self._run(seeds=(42, 43), max_workers=1)
        original = SyntheticTTSProvider.synthesize
        barrier = threading.Barrier(2, timeout=5)

        def concurrent(provider, request):
            barrier.wait()
            return original(provider, request)

        with (
            patch("wow_voice_remaker.eval.bakeoff.cpu_worker_count", return_value=2),
            patch.object(SyntheticTTSProvider, "synthesize", concurrent),
        ):
            parallel = self._run(seeds=(42, 43), max_workers=2)
        for report in (baseline, parallel):
            self.assertTrue(all(s.succeeded for s in report.samples))
        self.assertEqual(
            json.loads(baseline.blind_json_path.read_text(encoding="utf-8"))["trials"],
            json.loads(parallel.blind_json_path.read_text(encoding="utf-8"))["trials"],
        )
        for first, second in zip(baseline.samples, parallel.samples, strict=True):
            self.assertEqual(first.seed, second.seed)
            self.assertEqual(
                sha256_file(baseline.output_dir / first.audio_rel_path),
                sha256_file(parallel.output_dir / second.audio_rel_path),
            )

    def test_real_or_external_providers_are_never_shared_between_threads(self) -> None:
        provider = Mock(model_revision="external")
        with self.assertRaisesRegex(ValueError, "synthetic"):
            self._run(provider, seeds=(41, 42), max_workers=2)
        provider.synthesize.assert_not_called()

    def test_cli_accepts_a_worker_limit_with_and_without_a_project(self) -> None:
        from wow_voice_remaker.services import StudioService

        project = self.tmp / "studio"
        with StudioService.init_project(project):
            pass
        for project_args in ([], ["--project", str(project)]):
            with self.subTest(project=bool(project_args)):
                code, out, err = run_cli_capture([
                    "eval", "run", *project_args, "--corpus", str(self.file), "--workers", "2",
                    "--out", str(self.tmp / "run"), "--json",
                ])
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)["sample_count"], 6)

    def test_no_successful_audio_causes_cli_failure_and_a_report(self) -> None:
        with patch.object(SyntheticTTSProvider, "synthesize", side_effect=ValueError("offline")):
            code, out, _ = run_cli_capture([
                "eval", "run", "--corpus", str(self.file), "--out", str(self.tmp / "run"),
                "--json",
            ])
        self.assertNotEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["sample_count"], 6)
        self.assertTrue(all(r["failed_runs"] == 3 for r in data["engine_summaries"]))

    def test_missing_explicit_watchlist_is_not_ignored_by_cli(self) -> None:
        code, _, error = run_cli_capture([
            "eval", "run", "--corpus", str(self.file), "--watchlist", str(self.tmp / "lost.json"),
            "--out", str(self.tmp / "run"),
        ])
        self.assertNotEqual(code, 0)
        self.assertIn("lost.json", error)
