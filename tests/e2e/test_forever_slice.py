"""Forever slice: capture import, carry-over from Classic Era, export, player check, bundle."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from tests.unit.test_player_probe import STAND_IN, LuaRuntime, write_player
from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import ExportValidationError, SecurityError, sha256_file
from wow_voice_remaker.export.bundle import NOTICE_FILE
from wow_voice_remaker.services import StudioService

GOLDEN = fixture_path("forever_slice", "golden_exports", "forever_voiceover")
CAPTURE = fixture_path("forever_slice", "capture_forever.lua")
CLASSIC_PRESET = "classic_voiceover_mp3_64k"


def _render(
    svc: StudioService, flavor: str, preset: str, *, skip_progress: bool = False
) -> int:
    created = svc.build_render_queue(
        mastering_preset_id=preset, game_flavor=flavor, skip_progress=skip_progress
    ).created
    svc.run_render_queue()
    svc.master_succeeded_jobs(max_workers=2)
    svc.run_qc()
    svc.approve_passing_artifacts("reviewer")
    return created


def _approve_scripts(svc: StudioService) -> None:
    svc.prepare_text(
        auto_approve_deterministic=True, reviewed_by="reviewer", skip_approved=True
    )
    svc.approve_revisions("reviewer", include_needs_review=True)


class ForeverSliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="wvr_forever_")
        cls.root = Path(cls._tmp.name) / "studio"
        with StudioService.init_project(cls.root, game_flavor="wow_forever") as svc:
            svc.apply_corpus(
                "voiceover_csv", fixture_path("forever_slice", "classic_lines.csv"),
                game_flavor="classic_era",
            )
            svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
            _approve_scripts(svc)
            svc.assign_voices()
            cls.classic_jobs = _render(svc, "classic_era", CLASSIC_PRESET)
            cls.imported = svc.apply_corpus("savedvariables_lua", CAPTURE)
            cls.preview = svc.carry_over("classic_era")
            cls.jobs_after_preview = len(svc.list_render_jobs())
            cls.carried = svc.carry_over("classic_era", apply=True)
            cls.again = svc.carry_over("classic_era", apply=True)
            _approve_scripts(svc)
            svc.assign_voices()
            cls.forever_jobs = _render(svc, "wow_forever", "forever_voiceover_mp3_64k")
            with cls.assertRaises(cls(), ExportValidationError):
                svc.build_export()
            cls.build = svc.build_export(allow_partial=True)
        cls.stage = Path(cls.build["staging_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_forever_case_"))

    def _service(self) -> StudioService:
        return self.enterContext(StudioService.open(self.root))

    def test_speakers_arrive_with_race_place_and_creature_type(self) -> None:
        svc = self._service()
        rows = {
            row["entity_id"]: dict(row) for row in svc.db.fetchall(
                "SELECT * FROM npc WHERE game_flavor = 'wow_forever' AND entity_type = 'creature'"
            )
        }
        facts = {key: json.loads(row["factual_meta_json"]) for key, row in rows.items()}
        self.assertEqual(
            [(rows[i]["race"], rows[i]["sex"], rows[i]["faction"]) for i in (96201, 96202, 96211)],
            [("skyborne", "female", "Neutral"), ("skyborne", "male", "Horde"),
             ("orc", "male", "Horde")],
        )
        self.assertEqual(facts[96201]["race_variant"], "High Order Skyborne")
        self.assertEqual(facts[96202]["subzones"], ["High Terrace"])
        self.assertEqual(facts[96203]["creature_type"], "Elemental")
        self.assertIsNone(rows[96203]["race"])
        self.assertEqual(json.loads(rows[96203]["zones_json"]), ["Cloudmere"])

    def test_captured_speakers_receive_their_speech_culture(self) -> None:
        with StudioService.init_project(self.tmp / "p", game_flavor="wow_forever") as svc:
            svc.apply_corpus("savedvariables_lua", CAPTURE)
            svc.seed_cultures(used_only=True)
            found = {
                entity_id: svc.explain_culture(f"wow_forever:creature:{entity_id}")["culture_id"]
                for entity_id in (96101, 96201, 96202, 96203, 96211)
            }
        self.assertEqual(found, {
            96101: None,  # The game states no race for many people. A display model map can.
            96201: "skyborne.high_order", 96202: "skyborne.windshaper",
            96203: "elemental", 96211: "orc",
        })

    def test_places_of_several_captures_are_combined(self) -> None:
        later = self.tmp / "later.lua"
        later.write_text(CAPTURE.read_text("utf-8").replace('"Old Well"', '"Rain Steps"'), "utf-8")
        with StudioService.init_project(self.tmp / "p", game_flavor="wow_forever") as svc:
            svc.apply_corpus("savedvariables_lua", CAPTURE)
            svc.apply_corpus("savedvariables_lua", later)
            row = svc.db.fetchone("SELECT factual_meta_json FROM npc WHERE entity_id = 96203")
            self.assertEqual(json.loads(row[0])["subzones"], ["Old Well", "Rain Steps"])
            self.assertEqual(svc.list_conflicts(), [])

    def test_only_unchanged_lines_are_carried_over(self) -> None:
        self.assertEqual(self.classic_jobs, 5)
        self.assertEqual(self.jobs_after_preview, 5)
        self.assertFalse(self.preview["applied"])
        for report in (self.preview, self.carried):
            # The captured text shows one $g wording and real line breaks.
            self.assertEqual((report["identical"], report["new"]), (3, 9))
            (changed,) = report["changed"]
            self.assertEqual(changed["content_type"], "complete")
            self.assertIn("cloud ships", changed["target_text"])
            self.assertIn("Every boat", changed["source_text"])
        self.assertEqual(self.carried["carried"], {
            "npc_facts": 1, "scripts": 3, "audio": 3, "audio_to_master": 0,
            "audio_other_voice": 0, "kept": 0, "source_not_approved": 0,
        })
        self.assertEqual(set(self.again["carried"].values()), {0})

        svc = self._service()
        rows = svc.db.fetchall(
            """
            SELECT u.game_flavor, u.content_type, r.spoken_text, r.evidence_json, r.reviewed_by,
                   a.id AS artifact, a.sha256, a.qc_status, j.mastering_preset_id AS preset
            FROM utterance u
            JOIN utterance_revision r ON r.utterance_id = u.id
            JOIN render_job j ON j.utterance_revision_id = r.id
            JOIN artifact a ON a.id = j.delivery_artifact_id
            WHERE u.speaker_key LIKE '%:creature:96101'
            """
        )
        lines = {(r["game_flavor"], r["content_type"]): dict(r) for r in rows}
        for event in ("accept", "progress", "gossip"):
            old, new = lines["classic_era", event], lines["wow_forever", event]
            self.assertEqual(
                (new["sha256"], new["spoken_text"], new["reviewed_by"], new["qc_status"]),
                (old["sha256"], old["spoken_text"], old["reviewed_by"], old["qc_status"]),
            )
            self.assertNotEqual(new["artifact"], old["artifact"])
            self.assertEqual(new["preset"], "forever_voiceover_mp3_64k")
            origin = json.loads(new["evidence_json"])["carried_from"]
            self.assertEqual(origin["game_flavor"], "classic_era")
        self.assertNotEqual(
            lines["wow_forever", "complete"]["sha256"], lines["classic_era", "complete"]["sha256"]
        )
        # Three carried lines needed no rendering.
        self.assertEqual(self.forever_jobs, 13 - 3)

    def test_command_line_shows_changes_without_writing_them(self) -> None:
        def count() -> int:
            with StudioService.open(self.root) as svc:
                return svc.db.fetchone("SELECT COUNT(*) FROM utterance_revision")[0]

        before = count()
        code, text, _ = run_cli_capture([
            "corpus", "carry-over", "--project", str(self.root), "--from", "classic_era",
        ])
        self.assertEqual(code, 0, text)
        self.assertIn("3 identical, 1 changed, 9 new", text)
        self.assertIn("complete quest:96001 wow_forever:creature:96101", text)
        code, text, _ = run_cli_capture([
            "text", "prepare", "--project", str(self.root), "--skip-approved",
        ])
        self.assertEqual(code, 0, text)
        self.assertIn("Prepared 0", text)
        code, text, _ = run_cli_capture([
            "corpus", "carry-over", "--project", str(self.root), "--from", "wow_forever",
        ])
        self.assertNotEqual(code, 0)
        self.assertEqual(count(), before)

    def test_a_reviewed_line_is_never_replaced(self) -> None:
        with StudioService.init_project(self.tmp / "p", game_flavor="wow_forever") as svc:
            svc.apply_corpus(
                "voiceover_csv", fixture_path("forever_slice", "classic_lines.csv"),
                game_flavor="classic_era",
            )
            svc.apply_corpus("savedvariables_lua", CAPTURE)
            svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
            line = svc.db.fetchone(
                "SELECT id FROM utterance WHERE game_flavor = 'wow_forever' "
                "AND content_type = 'progress'"
            )["id"]
            _approve_scripts(svc)
            svc.update_revision_text(line, "Still dark, friend?", "editor")
            carried = svc.carry_over("classic_era", apply=True)["carried"]
            # The edited line, and one approved with the captured $g wording.
            self.assertEqual((carried["kept"], carried["audio"]), (2, 0))
            detail = svc.get_utterance_detail(line)
            self.assertIn("Still dark, friend?", json.dumps(detail, default=str))

    def test_export_matches_the_expected_module(self) -> None:
        self.assertEqual(self.build["module_names"], ["AI_VoiceOverData_Forever"])
        for name in ("AI_VoiceOverData_Forever.toc", "Module.lua", "lookup-data.lua"):
            folder = self.stage / "generated" if name == "lookup-data.lua" else self.stage
            self.assertEqual(
                (folder / name).read_text("utf-8"), (GOLDEN / name).read_text("utf-8"), name
            )
        player = next(iter(parse_lua_assignments(
            (self.stage / "generated/lookup-data.lua").read_text("utf-8")
        ).values()))["player"]
        # Two sentries share a name and a text, and the client tells them apart by ID.
        self.assertEqual(len(player["GossipLookupByNPCID"]), 3)
        self.assertNotEqual(
            player["GossipLookupByNPCID"][96211], player["GossipLookupByNPCID"][96212]
        )

    def test_lines_the_player_cannot_reach_are_reported(self) -> None:
        # The second speaker who ends a quest, and the item text.
        self.assertEqual((self.build["exported_count"], self.build["missing_count"]), (11, 2))
        manifest = json.loads((self.stage / "generated/manifest.json").read_text("utf-8"))
        self.assertEqual(manifest["interface_version"], "16001")
        self.assertTrue(any("progress lines" in n for n in manifest["known_limitations"]))
        complete = [n for n in manifest["files"] if "q96002_complete" in n]
        self.assertEqual(complete, [
            "generated/sounds/quests/q96002_complete_creature_96201.mp3"
        ])

    def test_build_without_progress_lines_is_complete(self) -> None:
        csv = self.tmp / "lines.csv"
        lines = (
            "source,quest,text,id,name\n"
            "accept,1,Fetch the long ladder.,7,Guide\n"
            "progress,1,Is it too heavy?,7,Guide\n"
        )
        csv.write_text(lines, encoding="utf-8")
        preset = "forever_voiceover_mp3_64k"
        with StudioService.init_project(self.tmp / "p", game_flavor="wow_forever") as svc:
            svc.apply_corpus("voiceover_csv", csv)
            svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
            _approve_scripts(svc)
            svc.assign_voices()
            self.assertEqual(_render(svc, "wow_forever", preset, skip_progress=True), 1)
            for build in (svc.build_export(), svc.build_export(max_module_clips=1)):
                self.assertEqual(
                    (build["build_completeness"], build["exported_count"],
                     build["missing_count"], build["unplayed_progress_count"]),
                    ("complete", 1, 0, 1),
                )
            manifest = json.loads(
                (Path(build["staging_dir"]) / "generated/manifest.json").read_text("utf-8")
            )
            self.assertEqual(manifest["coverage"]["unplayed_progress_count"], 1)
            self.assertTrue(any("leaves out 1." in n for n in manifest["known_limitations"]))

            csv.write_text(lines + "accept,2,Bring it back.,7,Guide\n", encoding="utf-8")
            svc.apply_corpus("voiceover_csv", csv)
            _approve_scripts(svc)
            with self.assertRaisesRegex(ExportValidationError, "blocked: 1 utterance"):
                svc.build_export()

    def test_divided_build_installs_into_the_forever_client(self) -> None:
        svc = self._service()
        split = svc.build_export(allow_partial=True, max_module_clips=4)
        self.assertGreater(len(split["module_names"]), 2)
        addons = self.tmp / "World of Warcraft/_forever_/Interface/AddOns"
        addons.mkdir(parents=True)
        svc.install_export(split["build_id"], addons)
        self.assertEqual(sorted(p.name for p in addons.iterdir()), split["module_names"])
        for name in split["module_names"]:
            self.assertIn("## Interface: 16001", (addons / name / f"{name}.toc").read_text("utf-8"))

    @unittest.skipUnless(LuaRuntime, "Install the dev extra for Lua 5.1 integration")
    def test_bundle_holds_a_working_player_and_every_module(self) -> None:
        player = write_player(self.tmp / "AddOns")
        out = self.tmp / "bundle.zip"
        svc = self._service()
        build_id = self.build["build_id"]
        code, text, _ = run_cli_capture([
            "export", "check-player", "--project", str(self.root), "--build-id", build_id,
            "--player", str(player),
        ])
        self.assertEqual(code, 0, text)
        self.assertIn("plays 10 of 11", text)

        result = svc.bundle_export(build_id, player, out)
        self.assertEqual(result["addons"], ["AI_VoiceOver", "AI_VoiceOverData_Forever"])
        self.assertEqual(result["sha256"], sha256_file(out))
        with zipfile.ZipFile(out) as archive:
            names = archive.namelist()
            notice = archive.read(NOTICE_FILE).decode()
        self.assertIn("AI_VoiceOver/AI_VoiceOver.toc", names)
        self.assertEqual(sum(n.endswith(".mp3") for n in names), 11)
        self.assertEqual({n.split("/")[0] for n in names}, {*result["addons"], NOTICE_FILE})
        self.assertIn("11 in 1 module(s), partial build", notice)
        first = sha256_file(out)
        svc.bundle_export(build_id, player, out)
        self.assertEqual(sha256_file(out), first)

        shutil.rmtree(player)
        write_player(self.tmp / "AddOns", STAND_IN, interface="11509")
        out.unlink()
        with self.assertRaisesRegex(ExportValidationError, "16001"):
            svc.bundle_export(build_id, player, out)
        self.assertFalse(out.exists())
        with self.assertRaises(SecurityError):
            svc.bundle_export(build_id, player, player / "bundle.zip")


if __name__ == "__main__":
    unittest.main()
