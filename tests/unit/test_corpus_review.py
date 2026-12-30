"""Reviewers can page through conflicts and coverage gaps via service, CLI and API."""

from __future__ import annotations

import json
import unittest
import urllib.parse

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.domain import ConfigError, ExportValidationError
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.services import StudioService
from wow_voice_remaker.voices import InvalidationPlanner


class CorpusReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("studio-review-"))
        self.root = self.tmp / "project"
        self.svc = self.enterContext(
            StudioService.init_project(self.root, game_flavor="tbc_anniversary")
        )
        # Vanilla lines in the same workspace must stay out of the TBC numbers.
        self.svc.apply_corpus(
            "voiceover_csv", fixture_path("vertical_slice", "voiceover_sample.csv"),
            game_flavor="classic_era", source_id="vanilla",
        )
        self.svc.apply_corpus(
            "voiceover_csv", fixture_path("tbc_slice", "voiceover_tbc_sample.csv"),
            source_id="csv", source_name="VoiceOver lines",
        )
        self.svc.apply_corpus(
            "cmangos_extract", fixture_path("tbc_slice", "cmangos_tbc_extract_sample.json"),
            source_id="extract", source_name="World extract",
        )

    def _cli(self, *args: str):
        code, out, err = run_cli_capture(["corpus", *args, "--project", str(self.root)])
        self.assertEqual(code, 0, err)
        return out

    def _groups(self, group_by: str, **filters):
        page = self.svc.coverage_gaps(group_by=group_by, **filters)
        return {group["label"]: group for group in page["groups"]}

    def test_conflicts_name_the_speaker_event_and_both_sources(self) -> None:
        page = self.svc.conflict_page()
        self.assertEqual(page["total"], 2)
        subname, reward = page["conflicts"]
        self.assertEqual(
            [subname[k] for k in ("npc_name", "field_name", "existing_value", "incoming_value")],
            ["Lampwright Orsuun", "subname", "Warden of Lenses", "Keeper of the Last Lamp"],
        )
        self.assertEqual(
            [reward[k] for k in (
                "npc_name", "content_type", "source_identifier", "locale",
                "existing_source_name", "incoming_source_name",
            )],
            ["Loremaster Ilverane", "complete", "quest:9101", "enUS",
             "VoiceOver lines", "World extract"],
        )
        for filters, total in (
            ({"entity_kind": "npc"}, 1), ({"game_flavor": "classic_era"}, 0),
            ({"game_flavor": "tbc_anniversary", "locale": "enUS"}, 2), ({"locale": "en"}, 0),
            ({"locale": "deDE"}, 0), ({"status": "resolved"}, 0),
        ):
            with self.subTest(filters=filters):
                self.assertEqual(self.svc.conflict_page(**filters)["total"], total)
        second = self.svc.conflict_page(limit=1, offset=1)
        self.assertEqual((second["total"], second["conflicts"]), (2, [reward]))
        for bad in ({"limit": 0}, {"limit": 501}, {"offset": -1}, {"status": "closed"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.svc.conflict_page(**bad)

    def test_cli_lists_and_resolves_single_conflicts_or_a_source_order(self) -> None:
        listing = self._cli("conflicts")
        self.assertIn("Lampwright Orsuun", listing)
        self.assertIn("incoming extract (World extract): Keeper of the Last Lamp", listing)
        conflict_id = json.loads(self._cli("conflicts", "--json"))["conflicts"][0]["id"]
        self._cli("resolve", conflict_id, "--source", "csv", "--reviewer", "Ada")
        self.assertIn("Prepare the text again", self._cli("resolve", "--priority", "extract,csv"))
        self.assertIn("Conflicts 0-0 of 0", self._cli("conflicts"))
        done = self.svc.conflict_page(status="resolved")["conflicts"]
        self.assertEqual([c["winning_source_id"] for c in done], ["csv", "extract"])
        self.assertEqual(done[0]["resolved_by"], "Ada")
        with self.assertRaisesRegex(ConfigError, "typo"):
            self.svc.resolve_conflicts_by_priority(["csv", "typo"], "Ada")
        for wrong in ([], [conflict_id], ["--priority", "csv"], ["--source", "csv"]):
            with self.subTest(wrong=wrong):
                code, _, _ = run_cli_capture(
                    ["corpus", "resolve", *wrong, "--project", str(self.root)]
                )
                self.assertEqual(code, 2)

    def test_gaps_follow_the_work_from_import_to_approved_audio(self) -> None:
        totals = self.svc.coverage_gaps()["totals"]
        self.assertEqual(totals, {
            "lines": 14, "ready": 0, "excluded": 0,
            "missing": {"speaker": 1, "voice": 14, "script": 14, "audio": 14},
        })
        zones = self._groups("zone")
        self.assertEqual(zones["Umbral Shelf"]["lines"], 6)
        self.assertEqual(zones["Quor'Thalan"]["lines"], 3)
        self.assertEqual(zones["Shal'Veyra"]["lines"], 6)  # The loremaster visits two zones
        self.assertEqual(zones["No zone recorded"]["missing"]["speaker"], 1)
        self.assertEqual(self._groups("type")["gossip"]["lines"], 4)
        self.assertEqual(self._groups("source")["World extract"]["lines"], 4)
        self.assertEqual(self._groups("npc")["Loremaster Ilverane"]["lines"], 3)

        self.svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
        todo = [line["utterance_id"] for line in self.svc.coverage_gap_lines()["lines"]]
        self.svc.prepare_text(utterance_ids=todo, auto_approve_deterministic=True)
        totals = self.svc.coverage_gaps()["totals"]
        self.assertEqual(totals["missing"], {"speaker": 1, "voice": 0, "script": 0, "audio": 14})

        self.svc.build_render_queue()
        self.svc.run_render_queue(max_jobs=5)
        self.svc.master_succeeded_jobs(max_workers=2)
        self.svc.run_qc()
        self.assertEqual(self.svc.coverage_gaps()["totals"]["ready"], 0)
        self.svc.approve_passing_artifacts("reviewer")
        totals = self.svc.coverage_gaps()["totals"]
        self.assertEqual((totals["ready"], totals["missing"]["audio"]), (5, 9))
        # The player never plays progress lines, so they do not block the export.
        progress = self.svc.coverage_gap_lines(missing="audio", content_type="progress")["total"]
        with self.assertRaisesRegex(ExportValidationError, f"blocked: {9 - progress} utterance"):
            self.svc.build_export()

        # Lines behind a group carry the same filters and their selected text.
        page = self.svc.coverage_gap_lines(missing="audio", limit=4, offset=6)
        self.assertEqual((page["total"], len(page["lines"])), (9, 3))
        # Rejecting a voice makes its finished lines incomplete again.
        used = self.svc.db.fetchone(
            "SELECT voice_profile_id AS id FROM render_job WHERE state = 'approved'"
        )
        self.svc.db.execute(
            "UPDATE voice_profile SET status = 'draft', approved_at = NULL WHERE id = ?",
            (used["id"],),
        )
        self.assertGreater(self.svc.coverage_gaps()["totals"]["missing"]["voice"], 0)

    def test_the_narrator_reads_lines_that_only_describe_a_scene(self) -> None:
        extract = self.tmp / "scene.json"
        extract.write_text(json.dumps({
            "creatures": [{"entry": 5, "name": "Borin", "race": "dwarf", "sex": "male"}],
            "quests": [{
                "quest_id": 7, "starter_entity_id": 5,
                "accept_text": "<Borin looks up.> Sit down, $N.",
                "complete_text": "<Borin opens the letter and frowns.>",
            }],
        }), encoding="utf-8")
        with StudioService.init_project(self.tmp / "scene", game_flavor="wow_forever") as svc:
            svc.apply_corpus("cmangos_extract", extract)
            svc.seed_archetypes(auto_approve=True, reviewed_by="Test")
            svc.prepare_text(auto_approve_deterministic=True, reviewed_by="Test")
            svc.build_render_queue()
            jobs = {row["content_type"]: row for row in svc.db.fetchall(
                """
                SELECT u.id, u.content_type, r.spoken_text, j.voice_profile_id AS voice
                FROM render_job j JOIN utterance_revision r ON r.id = j.utterance_revision_id
                JOIN utterance u ON u.id = r.utterance_id
                """
            )}
            speaker = svc.explain_voice_assignment("wow_forever:creature:5").voice_profile_id
            narrator = svc.explain_voice_assignment("wow_forever:gameobject:5").voice_profile_id
            self.assertNotEqual(speaker, narrator)
            self.assertEqual(
                [(jobs[k]["spoken_text"], jobs[k]["voice"]) for k in ("accept", "complete")],
                [("Sit down, adventurer.", speaker),
                 ("Borin opens the letter and frowns.", narrator)],
            )
            plan = InvalidationPlanner(svc.db)
            self.assertEqual(
                plan.find_affected_utterances(svc.project_id, narrator), [jobs["complete"]["id"]]
            )

            # Coverage and the export must look for the audio under the same voices.
            svc.run_render_queue()
            svc.master_succeeded_jobs()
            svc.run_qc()
            svc.approve_passing_artifacts("Test", allow_warning=True)
            self.assertEqual(svc.coverage_gaps()["totals"]["ready"], 2)
            svc.build_export()  # Raises if a line has no audio under its voice

    def test_dynamic_exclusions_are_counted_apart(self) -> None:
        self.svc.prepare_text(policy="omit_dynamic")
        totals = self.svc.coverage_gaps()["totals"]
        self.assertGreater(totals["excluded"], 0)
        self.assertEqual(totals["missing"]["audio"], 14 - totals["excluded"])

    def test_cli_gaps_and_lines(self) -> None:
        self.assertIn("Umbral Shelf: 6 lines", self._cli("gaps"))
        lines = self._cli("gaps", "--lines", "--missing", "speaker")
        self.assertIn("tbc_anniversary:creature:2199 accept quest:9204 missing speaker", lines)
        page = json.loads(self._cli("gaps", "--by", "npc", "--zone", "Quor'Thalan", "--json"))
        self.assertEqual([g["label"] for g in page["groups"]], ["Loremaster Ilverane"])

    def test_api_pages_resolves_and_filters(self) -> None:
        server = StudioAPIServer(
            models_root=self.tmp / "models", secret_store=MemorySecretStore()
        )
        self.addCleanup(server.shutdown)
        server._dispatch("POST", "/api/project/open", {"project_root": str(self.root)})

        def get(path: str, **query):
            return server._dispatch("GET", f"{path}?{urllib.parse.urlencode(query)}", {})[1]

        page = get("/api/corpus/conflicts", limit=1)
        self.assertEqual((page["total"], len(page["conflicts"])), (2, 1))
        done = server._dispatch("POST", "/api/corpus/conflicts/resolve", {
            "conflict_id": page["conflicts"][0]["id"], "winning_source_id": "extract",
        })[1]
        self.assertEqual(done["resolved_count"], 1)
        done = server._dispatch(
            "POST", "/api/corpus/conflicts/resolve", {"source_priority": ["csv", "extract"]}
        )[1]
        self.assertEqual(done["resolved_count"], 1)
        self.assertEqual(get("/api/corpus/conflicts")["total"], 0)
        self.assertEqual(get("/api/corpus/conflicts", status="all")["total"], 2)
        for bad in ({}, {"conflict_id": "x"}, {"source_priority": "csv"}):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                server._dispatch("POST", "/api/corpus/conflicts/resolve", bad)

        gaps = get("/api/corpus/gaps", group_by="npc", zone="Umbral Shelf")
        self.assertEqual(gaps["group_count"], 3)
        lines = get("/api/corpus/gaps/lines", speaker_key="tbc_anniversary:gameobject:3001")
        self.assertIn("ring twice", lines["lines"][0]["source_text"])
        with self.assertRaises(ValueError):
            get("/api/corpus/gaps", group_by="mood")

    def test_statement_count_does_not_grow_with_the_corpus(self) -> None:
        calls = (
            self.svc.coverage_report, self.svc.coverage_gaps, self.svc.coverage_gap_lines,
            self.svc.conflict_page,
        )
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")

        def statements() -> list[int]:
            counts = []
            for call in calls:
                seen: list[str] = []
                self.svc.db.connect().set_trace_callback(seen.append)
                try:
                    call()
                finally:
                    self.svc.db.connect().set_trace_callback(None)
                counts.append(len(seen))
            return counts

        before = statements()
        bulk = self.tmp / "bulk.csv"
        for text in ("First.", "Second."):  # The second pass adds 2000 conflicts.
            bulk.write_text(
                "source,quest,text,id,name,race,sex,zone\n" + "".join(
                    f"accept,{i},{text},{i % 300 + 5000},Settler {i % 300},draenei,male,"
                    f"Field {i % 40}\n" for i in range(20000, 22000)
                ),
                encoding="utf-8",
            )
            self.svc.apply_corpus("voiceover_csv", bulk)
        self.assertEqual(self.svc.conflict_page()["total"], 2002)
        self.assertEqual(len(self.svc.conflict_page()["conflicts"]), 100)
        self.assertEqual(self.svc.coverage_gaps()["totals"]["lines"], 2014)
        self.assertEqual(statements(), before)
        self.assertLess(max(before), 25)


if __name__ == "__main__":
    unittest.main()
