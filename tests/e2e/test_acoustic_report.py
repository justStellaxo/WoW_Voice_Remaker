"""The acoustic report must inform reviewers without changing any project state."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any
from unittest.mock import patch

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.audio.worker_wav import write_wav_atomic
from wow_voice_remaker.domain import RemakerError
from wow_voice_remaker.services import StudioService

RATE = 8000
CLIPS = 8


class AcousticReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_acoustic_report_"))
        csv = self.tmp / "lines.csv"
        lines = fixture_path("vertical_slice", "voiceover_sample.csv").read_text("utf-8")
        csv.write_text("\n".join(lines.splitlines()[:CLIPS + 1]) + "\n", encoding="utf-8")
        self.project = self.tmp / "project"
        self.svc = self.enterContext(StudioService.init_project(self.project))
        self.svc.apply_corpus(
            "voiceover_csv", csv, source_name="one", upstream_revision="v1",
            license_notes="Original test fixture",
        )
        self.svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.svc.assign_voices()
        self.svc.build_render_queue()
        self.svc.run_render_queue()
        rows = self.svc.db.fetchall(
            "SELECT id, master_artifact_id, voice_profile_id FROM render_job ORDER BY id"
        )
        self.assertEqual(len(rows), CLIPS)
        self.jobs = [str(row["id"]) for row in rows]
        self.masters = {str(row["id"]): str(row["master_artifact_id"]) for row in rows}
        self.profile = str(rows[0]["voice_profile_id"])
        # One voice for every line, with a master of known pitch behind each job.
        self.svc.db.execute("UPDATE render_job SET voice_profile_id = ?", (self.profile,))
        for index, job in enumerate(self.jobs):
            self.record(job, 200.0 + index)

    def record(self, job: str, hz: float) -> None:
        voice = [
            0.2 * math.sin(2 * math.pi * hz * i / RATE)
            + 0.1 * math.sin(4 * math.pi * hz * i / RATE)
            for i in range(round(1.2 * RATE))
        ]
        source = self.tmp / "master.wav"
        write_wav_atomic(source, [0.0] * 2000 + voice + [0.0] * 2000, RATE)
        stored = self.svc.artifact_store.store_file("masters", source, ext="wav")
        self.svc.db.execute(
            "UPDATE artifact SET rel_path = ?, sha256 = ? WHERE id = ?",
            (stored.rel_path, stored.sha256, self.masters[job]),
        )

    def state(self) -> list[Any]:
        return [
            [tuple(row) for row in self.svc.db.fetchall(f"SELECT * FROM {table} ORDER BY id")]
            for table in ("artifact", "render_job", "qc_result", "voice_profile")
        ]

    def test_a_deviating_clip_is_reported_and_nothing_is_written(self) -> None:
        self.record(self.jobs[4], 110.0)
        before = self.state()
        serial = self.svc.acoustic_report(max_workers=1)
        self.assertEqual(self.state(), before)
        (profile,) = serial["profiles"]
        self.assertEqual(serial["analyzed_clips"], CLIPS)
        self.assertEqual(profile["consistency"]["status"], "compared")
        # The tones ignore the length of the script, so only compare pitch here.
        found = [
            job for job, items in profile["consistency"]["outliers"].items()
            if any(item["code"] == "ACOUSTIC_PITCH_MEDIAN_HZ_OUTLIER" for item in items)
        ]
        self.assertEqual(found, [self.jobs[4]])
        self.assertTrue(serial["advisory"])
        self.assertFalse(serial["calibrated"])

        with (
            patch("wow_voice_remaker.services.studio_service.cpu_worker_count", return_value=2),
            patch("wow_voice_remaker.qc.acoustic_report._MIN_PARALLEL_CLIPS", 2),
        ):
            parallel = self.svc.acoustic_report()
        self.assertEqual(parallel["profiles"], serial["profiles"])

    def test_rejected_and_damaged_masters_do_not_define_the_voice(self) -> None:
        self.svc.db.execute(
            "UPDATE render_job SET delivery_artifact_id = master_artifact_id WHERE id = ?",
            (self.jobs[0],),
        )
        self.svc.db.execute(
            "UPDATE artifact SET approval_status = 'rejected' WHERE id = ?",
            (self.masters[self.jobs[0]],),
        )
        paths = [
            self.svc.artifact_store.resolve_path(self.svc.db.fetchone(
                "SELECT rel_path FROM artifact WHERE id = ?", (self.masters[job],)
            )["rel_path"])
            for job in self.jobs[1:3]
        ]
        paths[0].write_bytes(b"changed")
        paths[1].unlink()
        report = self.svc.acoustic_report(max_workers=1)
        self.assertEqual(report["rejected_clips_skipped"], 1)
        self.assertEqual(report["analyzed_clips"], CLIPS - 3)
        self.assertEqual({item["job_id"] for item in report["unreadable"]}, set(self.jobs[1:3]))
        self.assertNotIn(str(self.tmp), json.dumps(report))

    def test_identical_audio_is_counted_once(self) -> None:
        for job in self.jobs:
            self.record(job, 180.0)
        report = self.svc.acoustic_report(max_workers=1)
        self.assertEqual(report["analyzed_clips"], 1)
        self.assertEqual(report["profiles"][0]["consistency"]["status"], "not_enough_data")

    def test_cli_writes_the_report_and_selects_a_profile(self) -> None:
        self.record(self.jobs[7], 420.0)
        out = self.tmp / "acoustics.json"
        base = ["qc", "acoustics", "--project", str(self.project), "--workers", "1"]
        code, text, err = run_cli_capture([*base, "--out", str(out)])
        self.assertEqual(code, 0, err)
        self.assertIn(f"{self.jobs[7]} ACOUSTIC_PITCH_MEDIAN_HZ_OUTLIER", text)
        self.assertIn("Uncalibrated", text)
        saved = json.loads(out.read_text(encoding="utf-8"))
        code, text, err = run_cli_capture([*base, "--profile", self.profile, "--json"])
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(text)["profiles"], saved["profiles"])
        code, _, err = run_cli_capture([*base, "--profile", "missing"])
        self.assertEqual(code, 2)
        self.assertIn("missing", err)
        with self.assertRaises(RemakerError):
            self.svc.acoustic_report(voice_profile_id="missing")


if __name__ == "__main__":
    unittest.main()
