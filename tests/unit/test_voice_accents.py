"""Accent sources, what engines can do with them, and checks that only people can confirm."""

from __future__ import annotations

import json
import unittest

from tests.helpers import run_cli_capture
from tests.unit.test_culture_casting import CultureWorkspace
from tests.unit.test_speech_cultures import small_catalog
from wow_voice_remaker.domain import RecipeValidationError
from wow_voice_remaker.security.secrets import MemorySecretStore
from wow_voice_remaker.server.api import StudioAPIServer
from wow_voice_remaker.voices.accents import (
    CHECKS_FILE,
    accent_support,
    parse_engines,
)
from wow_voice_remaker.voices.cultures import load_catalog, parse_catalog

QWEN = "qwen3-tts-1.7b-voicedesign"


class AccentSupportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engines = load_catalog().engines

    def state(self, engine: str, tag: str, source: str = "prompt", recording: bool = False) -> str:
        return accent_support(
            self.engines, engine, source=source, tag=tag, has_recording=recording
        ).state

    def test_a_failed_measurement_is_never_shown_as_a_working_accent(self) -> None:
        self.assertEqual(self.state(QWEN, "scottish accent"), "not_achievable")
        self.assertEqual(self.state(QWEN, "american accent"), "native")
        measured = accent_support(
            self.engines, QWEN, source="prompt", tag="scottish accent"
        ).explanation
        assumed = accent_support(
            self.engines, QWEN, source="prompt", tag="jamaican accent"
        ).explanation
        self.assertIn("was measured to ignore", measured)
        self.assertIn("was not measured", assumed)

    def test_no_engine_claims_an_accent_that_nobody_tested(self) -> None:
        for engine in self.engines.values():
            if "works" in (engine.results["prompt"], engine.results["tag"]):
                self.assertTrue(engine.measured, engine.engine_id)
        self.assertEqual(self.state("voxcpm2", "british accent"), "works")
        self.assertEqual(self.state("voxcpm2", "scottish accent"), "not_achievable")
        self.assertEqual(self.state("voxcpm2", "jamaican accent"), "untested")
        self.assertEqual(self.state("some-new-engine", "scottish accent"), "untested")

    def test_tags_and_recordings_follow_the_engine(self) -> None:
        self.assertEqual(self.state("omnivoice", "scottish accent", "tag"), "not_achievable")
        self.assertEqual(self.state("omnivoice", "british accent", "tag"), "untested")
        clone = "moss-tts-8b-v1.5"
        self.assertEqual(self.state(clone, "scottish accent"), "not_achievable")
        self.assertEqual(self.state(clone, "scottish accent", "reference"), "recording_missing")
        # A recording replaces whatever source the culture declares.
        self.assertEqual(self.state(clone, "scottish accent", recording=True), "untested")
        self.assertEqual(self.state(QWEN, "scottish accent", recording=True), "not_achievable")
        self.assertEqual(self.state(QWEN, ""), "not_needed")

    def test_engine_facts_are_validated(self) -> None:
        for entry in ({"prompt": "maybe"}, {"tags": "scottish"}, {"other": 1}, []):
            broken = {"x": entry}
            with self.subTest(broken=broken), self.assertRaises(RecipeValidationError):
                parse_engines(broken)

    def test_a_tag_source_puts_the_label_first(self) -> None:
        data = small_catalog()
        data["cultures"][4].update(accent_tag="scottish accent", accent_source="tag")
        data["cultures"][4]["voices"][1]["accent_source"] = "prompt"
        culture = parse_catalog(data).cultures["dwarf"]
        self.assertEqual(
            culture.design_prompt(culture.voices[0]),
            "Scottish accent. A rolling accent. Adult male. Character of dwarf.male_1.",
        )
        self.assertNotIn("Scottish", culture.design_prompt(culture.voices[1]))


class AccentCheckTests(CultureWorkspace):
    def setUp(self) -> None:
        super().setUp()
        self.seed()

    def accent(self, slug: str = "dwarf.male_1") -> dict[str, object]:
        for culture in self.svc.culture_overview()["cultures"]:
            for voice in culture["voices"]:
                if voice["slug"] == f"culture.{slug}":
                    return voice["accent"]
        raise AssertionError(slug)

    def test_every_voice_starts_unverified_and_approval_does_not_change_that(self) -> None:
        self.approve_all()
        self.assertEqual(self.accent()["status"], "unverified")

    def test_only_a_named_person_confirms_by_ear(self) -> None:
        slug = "culture.dwarf.male_1"
        for reviewer in ("", "system", "CLI"):
            with self.assertRaises(ValueError):
                self.svc.review_voice_accent(slug, "confirmed_by_ear", checked_by=reviewer)
        with self.assertRaises(ValueError):
            self.svc.review_voice_accent(slug, "measured", checked_by="classifier")
        with self.assertRaises(KeyError):
            self.svc.review_voice_accent("culture.elf", "unverified", checked_by="Kim")
        self.svc.review_voice_accent(
            slug, "measured", checked_by="classifier", matches=False, note="north american"
        )
        row = next(c for c in self.svc.culture_overview()["cultures"] if c["id"] == "dwarf")
        self.assertEqual(row["accent_mismatches"], 1)
        self.svc.review_voice_accent(slug, "confirmed_by_ear", checked_by="Kim")
        self.assertEqual((self.accent()["status"], self.accent()["checked_by"]),
                         ("confirmed_by_ear", "Kim"))
        self.assertEqual(self.accent("dwarf.female_1")["status"], "unverified")

    def test_a_changed_voice_needs_a_new_check(self) -> None:
        self.svc.review_voice_accent(
            "culture.dwarf.male_1", "confirmed_by_ear", checked_by="Kim"
        )
        self.svc.set_culture_speech("dwarf", accent="Another accent.")
        self.assertEqual(self.accent()["status"], "unverified")

    def test_a_damaged_file_is_reported(self) -> None:
        (self.svc.db.db_path.parent / CHECKS_FILE).write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(RecipeValidationError, "Accent checks"):
            self.svc.culture_overview()


class SurfaceTests(CultureWorkspace):
    """The same facts through the API and the command line."""

    def test_api(self) -> None:
        server = StudioAPIServer(secret_store=MemorySecretStore())
        self.addCleanup(server.shutdown)
        root = str(self.tmp / "workspace")
        server._dispatch("POST", "/api/project/open", {"project_root": root})

        def post(path: str, **body: object) -> dict:
            return server._dispatch("POST", path, body)[1]

        preview = post("/api/voices/cultures/seed", preview=True, used_only=True)["report"]
        self.assertTrue(preview["created"])
        self.assertEqual(self.svc.list_voice_profiles(), [])
        post("/api/voices/cultures/seed", used_only=True)
        overview = server._dispatch("GET", "/api/voices/cultures", {})[1]["overview"]
        dwarf = next(c for c in overview["cultures"] if c["id"] == "dwarf")
        self.assertEqual((dwarf["npcs"], dwarf["voices_approved"]), (1, 0))
        # The test engine of a new project cannot speak at all.
        self.assertEqual(overview["engine_id"], "synthetic-tts-local")
        self.assertEqual(dwarf["accent_support"]["state"], "not_achievable")
        self.assertIn("voxcpm2", {way["engine"] for way in dwarf["other_engines"]})
        voice = dwarf["voices"][0]
        with self.assertRaises(ValueError):
            post("/api/voices/accent", slug=voice["slug"], status="confirmed_by_ear",
                 checked_by="system")
        post("/api/voices/accent", slug=voice["slug"], status="confirmed_by_ear", checked_by="Kim")
        approved = post("/api/voices/approve", profile_id=voice["profile_id"], reviewed_by="Kim")
        self.assertEqual(approved["profile"]["status"], "approved")
        report = post("/api/voices/cultures/speech", culture_id="dwarf", accent="New.")["report"]
        self.assertIn(voice["slug"], report["updated"])
        speaker = server._dispatch(
            "GET", "/api/voices/cultures/speaker?speaker_key=classic_era:creature:13", {}
        )[1]["speaker"]
        self.assertEqual(speaker["culture_id"], "dwarf")
        self.assertEqual(speaker["voice"]["accent"]["status"], "unverified")

    def test_cli(self) -> None:
        project = ["--project", str(self.tmp / "workspace")]

        def run(*argv: str) -> str:
            code, out, err = run_cli_capture(["voices", argv[0], *project, *argv[1:]])
            self.assertEqual(code, 0, err)
            return out

        self.assertIn("Preview, nothing was changed", run("seed-cultures", "--preview"))
        self.assertIn("draft until somebody approves", run("seed-cultures", "--used-only"))
        listing = run("cultures")
        self.assertIn("ACCENT NOT ACHIEVABLE WITH THIS ENGINE", listing)
        self.assertIn("dwarf", listing)
        self.assertIn("the source does not state a race", listing)
        speaker = run("cultures", "--speaker", "classic_era:creature:13")
        self.assertIn("race 'dwarf'; no faction or place narrows it", speaker)
        self.assertIn("unverified", speaker)
        run("set-accent", "--culture", "dwarf", "--accent", "New sentence.")
        slug = json.loads(
            run("cultures", "--speaker", "classic_era:creature:13", "--json")
        )["voice"]["slug"]
        check = run("check-accent", "--voice", slug, "--status", "confirmed_by_ear",
                    "--reviewer", "Kim")
        self.assertIn("confirmed by ear by Kim", check)
        code, _, err = run_cli_capture([
            "voices", "check-accent", *project, "--voice", slug, "--status", "confirmed_by_ear",
            "--reviewer", "cli",
        ])
        self.assertEqual(code, 2)
        self.assertIn("Only a person", err)
        self.assertIn("Approved", run(
            "approve", "--voice-id", self.registry.get_profile_by_slug(
                self.svc.project_id, slug)["id"], "--reviewer", "Kim"))


if __name__ == "__main__":
    unittest.main()
