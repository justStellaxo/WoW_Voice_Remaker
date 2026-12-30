"""Clips that speak faster than the pace of their voice are slowed down while mastering."""

from __future__ import annotations

import shutil
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import run_cli_capture, temp_dir
from tests.unit.test_acoustics import silence, tone
from tests.unit.test_speech_cultures import small_catalog
from wow_voice_remaker.audio.mastering import AudioMasteringPipeline, decode_to_wav
from wow_voice_remaker.audio.presets import CLASSIC_VOICEOVER_MP3_64K
from wow_voice_remaker.audio.worker_wav import write_wav_atomic
from wow_voice_remaker.domain import sha256_file
from wow_voice_remaker.qc.acoustics import AcousticReport, analyze_acoustics
from wow_voice_remaker.qc.pace import MIN_TEMPO, tempo_for_pace
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.voices.cultures import parse_catalog

RATE = 24000
HZ = 150.0
LINE = "The old mill wheel turns again, and the river carries the news to every farm."
LETTERS = sum(character.isalnum() for character in LINE)


def record(path: Path, letters_per_second: float) -> Path:
    """Write eight even syllables that take as long as LINE needs at this rate."""
    part = LETTERS / letters_per_second / 15
    gap = silence(0.3, RATE)
    clip = tone(HZ, part, RATE)
    for _ in range(7):
        clip += silence(part, RATE) + tone(HZ, part, RATE)
    write_wav_atomic(path, [*gap, *clip, *gap], RATE)
    return path


class TempoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp: Path = self.enterContext(temp_dir("wvr_pace_"))

    def tempo(self, rate: float, pace: str | None, text: str = LINE) -> float:
        return tempo_for_pace(record(self.tmp / "clip.wav", rate), text, pace)

    def test_only_fast_clips_of_a_limited_pace_are_slowed_down(self) -> None:
        self.assertAlmostEqual(self.tempo(13.0, "slow"), 11.5 / 13.0, delta=0.01)
        self.assertAlmostEqual(self.tempo(16.0, "measured"), 14.5 / 16.0, delta=0.01)
        self.assertEqual(self.tempo(25.0, "slow"), MIN_TEMPO)
        for rate, pace in ((9.0, "slow"), (11.7, "slow"), (25.0, "brisk"), (25.0, None)):
            with self.subTest(rate=rate, pace=pace):
                self.assertEqual(self.tempo(rate, pace), 1.0)

    def test_short_and_silent_clips_stay_as_they_are(self) -> None:
        self.assertEqual(self.tempo(100.0, "slow", "Who? Me?"), 1.0)
        write_wav_atomic(self.tmp / "silent.wav", silence(1.0, RATE), RATE)
        self.assertEqual(tempo_for_pace(self.tmp / "silent.wav", LINE, "slow"), 1.0)

    def test_a_clip_is_not_stretched_beyond_the_longest_accepted_duration(self) -> None:
        clip = self.tmp / "long.wav"
        write_wav_atomic(clip, tone(HZ, 110.0, 8000), 8000)
        self.assertAlmostEqual(tempo_for_pace(clip, "a" * 1540, "slow"), 110 / 119, delta=0.001)

    def test_the_slug_names_the_culture(self) -> None:
        catalog = parse_catalog(small_catalog())
        for slug, culture in (
            ("culture.human.city.male_1", "human.city"), ("culture.dwarf.male_1", "dwarf"),
            ("culture.gnome.male_1", None), ("dwarf.male_1", None), ("", None),
        ):
            with self.subTest(slug=slug):
                found = catalog.culture_of_voice(slug)
                self.assertEqual(found.id if found else None, culture)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class MasteringPaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp: Path = self.enterContext(temp_dir("wvr_pace_"))

    def heard(self, delivery: Path) -> AcousticReport:
        return analyze_acoustics(decode_to_wav(delivery, self.tmp / "heard.wav"), LINE)

    def test_tempo_changes_the_length_but_not_the_pitch(self) -> None:
        source = record(self.tmp / "clip.wav", 14.0)
        before = sha256_file(source)
        pipeline = AudioMasteringPipeline()
        plain, same, slowed = (
            pipeline.master_audio(
                source, self.tmp / name, CLASSIC_VOICEOVER_MP3_64K, **options
            )
            for name, options in (
                ("plain.mp3", {}), ("same.mp3", {"tempo": 1.0}), ("slowed.mp3", {"tempo": 0.8}),
            )
        )
        self.assertEqual(plain.sha256, same.sha256)
        self.assertEqual((plain.tempo, slowed.to_dict()["tempo"]), (1.0, 0.8))
        self.assertAlmostEqual(slowed.duration_ms / plain.duration_ms, 1.25, delta=0.03)
        self.assertAlmostEqual(self.heard(slowed.output_path).pitch_median_hz, HZ, delta=2.0)
        self.assertAlmostEqual(slowed.measured_lufs, plain.measured_lufs, delta=1.0)
        self.assertEqual(sha256_file(source), before)
        for tempo in (0.4, 1.1, float("nan")):
            with self.subTest(tempo=tempo), self.assertRaises(ValueError):
                pipeline.master_audio(
                    source, self.tmp / "no.mp3", CLASSIC_VOICEOVER_MP3_64K, tempo=tempo
                )

    def test_a_project_applies_records_and_switches_off_the_pace(self) -> None:
        lines = self.tmp / "lines.csv"
        lines.write_text(
            "source,quest,text,id,name,locale,race,sex\n"
            f'accept,1,"{LINE}",11,Miller,enUS,human,male\n', encoding="utf-8",
        )
        svc = self.enterContext(StudioService.init_project(self.tmp / "project"))
        svc.apply_corpus("voiceover_csv", lines)
        svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
        svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        svc.assign_voices()
        svc.build_render_queue()
        self.assertEqual(svc.run_render_queue().succeeded, 1)
        (job,) = svc.list_render_jobs()
        # The same line of a slow voice, recorded faster than the slow limit.
        source = record(self.tmp / "fast.wav", 13.5)
        stored = svc.artifact_store.store_file("masters", source, ext="wav")
        svc.db.execute(
            "UPDATE artifact SET rel_path = ?, sha256 = ? WHERE id = ?",
            (stored.rel_path, stored.sha256, job["master_artifact_id"]),
        )

        def use_voice(slug: str, archetype: str | None = None) -> None:
            svc.db.execute(
                "UPDATE voice_profile SET slug = ?, archetype_id = ? WHERE id = ?",
                (slug, archetype, job["voice_profile_id"]),
            )

        def master(**options: Any) -> tuple[int, dict[str, Any], float]:
            result = svc.master_succeeded_jobs(**options)
            self.assertEqual((result["mastered_count"], result["errors"]), (1, []))
            self.assertEqual(svc.run_qc()["passed"], 1)
            (artifact,) = svc.list_qc_results()[-1:]
            path = svc.artifact_store.resolve_path(artifact["rel_path"])
            return (
                result["slowed_count"], artifact["qc_summary"],
                self.heard(path).speaking_rate_chars_per_s,
            )

        use_voice("culture.tauren.male_1")
        slowed, summary, rate = master()
        self.assertEqual((slowed, summary["pace"]), (1, "slow"))
        self.assertAlmostEqual(summary["tempo"], 11.5 / 13.5, delta=0.01)
        self.assertAlmostEqual(rate, 11.5, delta=0.3)
        self.assertEqual(sha256_file(svc.artifact_store.resolve_path(stored.rel_path)),
                         stored.sha256)

        for name, slug, archetype, expected in (
            ("brisk culture", "culture.dwarf.male_1", None, 0),
            ("unknown voice", "my_voice", None, 0),
            ("own voice with a slow archetype", "my_voice", "human_noble_elderly_m", 1),
        ):
            with self.subTest(name):
                use_voice(slug, archetype)
                self.assertEqual(master(force_remaster=True)[0], expected)

        slowed, summary, rate = master(force_remaster=True, keep_pace=True)
        self.assertEqual((slowed, "tempo" in summary), (0, False))
        self.assertAlmostEqual(rate, 13.5, delta=0.3)

        code, out, err = run_cli_capture(
            ["audio", "master", "--project", str(svc.paths.root), "--force", "--keep-pace"]
        )
        self.assertEqual((code, "slowed=0" in out), (0, True), err)


if __name__ == "__main__":
    unittest.main()
