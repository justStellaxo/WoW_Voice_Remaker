"""Speech culture catalog: validation, evidence, and placing a speaker in a culture."""

from __future__ import annotations

import copy
import json
import re
import unittest
from dataclasses import replace
from typing import Any

from wow_voice_remaker.domain import RecipeValidationError
from wow_voice_remaker.voices.cultures import (
    SPEECH_MARKER,
    load_catalog,
    parse_catalog,
)

SOURCE = "https://example.org/accents"


def voice(voice_id: str, sex: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": voice_id, "name": voice_id, "sex": sex, "character": f"Character of {voice_id}.",
        **extra,
    }


def small_catalog() -> dict[str, Any]:
    """Two races, one region, one membership group, one city and one faction of its own race."""
    return {
        "schema_version": "1.0",
        "role_groups": {"martial": ["guard"], "trade": ["merchant"]},
        "cultures": [
            {
                "id": "human", "name": "Human", "match": {"races": ["human"]},
                "accent": "A plain accent.", "accent_strength": "light",
                "rhythm": "Even pacing.", "pace": "measured", "manner": "Direct.",
                "avoid": "Slang.",
                "evidence": {"level": "player_opinion", "sources": [SOURCE]},
                "voices": [
                    voice("human.male_1", "male"), voice("human.female_1", "female"),
                    voice("human.neutral_1", "neutral"),
                ],
            },
            {
                "id": "human.city", "name": "City", "parent": "human",
                "match": {
                    "home_factions": ["Stormwind"], "zones": ["Elwynn Forest"],
                    "subzones": ["Harbor Camp"],
                },
                "manner": "Orderly.", "evidence": {"level": "design_choice"},
                "voices": [
                    voice("human.city.male_1", "male"), voice("human.city.male_2", "male"),
                    voice("human.city.male_guard", "male", roles=["martial"]),
                    voice("human.city.male_elder", "male", age_band="elderly"),
                ],
            },
            {
                "id": "human.farm", "name": "Farmland", "parent": "human",
                "match": {"zones": ["Westfall"]},
                "accent": "A rural accent.", "manner": "Tired.",
                "evidence": {"level": "design_choice"},
                "voices": [voice("human.farm.female_1", "female")],
            },
            {
                "id": "human.outlaw", "name": "Outlaws", "parent": "human.farm",
                "match": {"factions": ["The Defias Brotherhood"]},
                "manner": "Bitter.", "evidence": {"level": "design_choice"},
                "voices": [voice("human.outlaw.male_1", "male")],
            },
            {
                "id": "dwarf", "name": "Dwarf", "match": {
                    "races": ["dwarf"], "zones": ["Loch Modan"], "factions": ["Stone Clan"],
                    "factions_identify_race": True,
                },
                "accent": "A rolling accent.", "accent_strength": "strong",
                "rhythm": "Bouncing.", "pace": "brisk", "manner": "Hearty.", "avoid": "Jokes.",
                "evidence": {"level": "wiki", "sources": [SOURCE]},
                "voices": [voice("dwarf.male_1", "male"), voice("dwarf.female_1", "female")],
            },
        ],
    }


class TestShippedCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog()

    def test_every_culture_offers_both_sexes_and_a_complete_description(self) -> None:
        for culture in self.catalog.cultures.values():
            with self.subTest(culture=culture.id):
                self.assertLessEqual({"male", "female"}, {v.sex for v in culture.voices})
                self.assertTrue(culture.accent and culture.rhythm and culture.avoid)
                self.assertLessEqual({"male", "female"}, set(culture.tendencies))
                for starter in culture.voices:
                    self.assertEqual(
                        culture.design_prompt(starter).count(culture.accent), 1
                    )
                    self.assertNotIn("accent", starter.character.lower())

    def test_playable_races_have_enough_voices_for_a_capital(self) -> None:
        for culture_id in (
            "human.stormwind", "dwarf", "gnome", "night_elf", "orc", "tauren", "troll", "forsaken",
            "skyborne", "goblin",
        ):
            voices = self.catalog.cultures[culture_id].voices
            for sex in ("male", "female"):
                own = [v for v in voices if v.sex == sex]
                with self.subTest(culture=culture_id, sex=sex):
                    self.assertGreaterEqual(len(own), 7)
                    self.assertEqual({v.age_band for v in own}, {"young", "adult", "elderly"})

    def test_descriptions_never_imitate_a_person_or_character(self) -> None:
        for culture in self.catalog.cultures.values():
            characters = [v.character for v in culture.voices]
            for text in (culture.way_of_speaking, culture.manner, *characters):
                self.assertIsNone(
                    re.search(r"sounds? like|in the style of [A-Z]|voiced by|impression of", text),
                    text,
                )

    def test_factual_claims_name_a_source_and_guesses_are_marked(self) -> None:
        cultures = self.catalog.cultures
        self.assertEqual(cultures["dwarf"].evidence, "wiki")
        self.assertEqual(cultures["human.westfall"].evidence, "design_choice")
        for skyborne in ("skyborne", "skyborne.high_order", "skyborne.windshaper"):
            self.assertEqual(cultures[skyborne].evidence, "design_choice")
        for culture in cultures.values():
            self.assertTrue(culture.evidence_note, culture.id)

    def test_known_speakers_reach_the_expected_culture(self) -> None:
        cases = (
            ({"race": "dwarf", "faction": "Stormwind", "zones": ["Westfall"]}, "dwarf"),
            ({"race": "human", "faction": "Stormwind", "zones": ["Westfall"]}, "human.westfall"),
            ({"race": "human", "zones": ["Westfall", "Elwynn Forest"]}, "human"),
            ({"race": "human", "faction": "Defias Brotherhood"}, "human.defias"),
            ({"race": "troll", "zones": ["Durotar"]}, "troll"),
            ({"race": None, "faction": "Bloodscalp"}, "troll.gurubashi"),
            ({"race": "undead", "zones": ["Tirisfal Glades"]}, "forsaken"),
            ({"race": "human", "zones": ["Tirisfal Glades"]}, "human.lordaeron"),
            ({"race": "skyborne", "faction": "Alliance"}, "skyborne.high_order"),
            ({"race": "skyborne", "faction": "Horde"}, "skyborne.windshaper"),
            ({"race": "skyborne"}, "skyborne"),
        )
        for facts, expected in cases:
            with self.subTest(**facts):
                self.assertEqual(self.catalog.identify(**facts).culture_id, expected)


class TestIdentify(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = parse_catalog(small_catalog())

    def test_most_specific_fact_wins(self) -> None:
        identify = self.catalog.identify
        member = identify(race="human", faction="Defias Brotherhood", zones=["Elwynn Forest"])
        self.assertEqual((member.culture_id, member.basis), ("human.outlaw", "faction"))
        camp = identify(race="human", zones=["Westfall"], subzones=["Harbor Camp"])
        self.assertEqual((camp.culture_id, camp.basis), ("human.city", "subzone"))
        resident = identify(race="human", faction="Stormwind", zones=["Westfall"])
        self.assertEqual((resident.culture_id, resident.basis), ("human.farm", "zone"))
        citizen = identify(race="human", faction="stormwind", zones=["Unknown Vale"])
        self.assertEqual((citizen.culture_id, citizen.basis), ("human.city", "home_faction"))
        self.assertIn("'stormwind'", citizen.explanation)

    def test_a_place_never_changes_the_race(self) -> None:
        match = self.catalog.identify(race="dwarf", faction="Stormwind", zones=["Westfall"])
        self.assertEqual((match.culture_id, match.basis), ("dwarf", "race"))

    def test_places_that_disagree_use_what_they_share(self) -> None:
        match = self.catalog.identify(race="human", zones=["Westfall", "Elwynn Forest"])
        self.assertEqual(match.culture_id, "human")
        self.assertIn("human.city, human.farm", match.explanation)
        # A place that means nothing for this race does not count as a second opinion.
        match = self.catalog.identify(race="human", zones=["Westfall", "Loch Modan"])
        self.assertEqual(match.culture_id, "human.farm")

    def test_missing_facts_are_reported_instead_of_guessed(self) -> None:
        for faction in (None, "Stormwind", "Defias Brotherhood"):
            match = self.catalog.identify(race=None, faction=faction, zones=["Westfall"])
            self.assertEqual((match.culture_id, match.basis), (None, "race_missing"))
        self.assertEqual(self.catalog.identify(race="ogre").basis, "race_unknown")
        self.assertEqual(
            self.catalog.identify(race=None, faction="Stone Clan").culture_id, "dwarf"
        )

    def test_children_inherit_and_override_the_way_of_speaking(self) -> None:
        cultures = self.catalog.cultures
        self.assertEqual(cultures["human.city"].accent, "A plain accent.")
        self.assertEqual(cultures["human.outlaw"].way_of_speaking, "A rural accent. Even pacing.")
        self.assertEqual(
            self.catalog.chain("human.outlaw"), ("human.outlaw", "human.farm", "human")
        )

    def test_a_description_names_accent_then_age_and_sex_then_character(self) -> None:
        culture = self.catalog.cultures["dwarf"]
        for sex, age_band, words in (
            ("male", "adult", "Adult male. "), ("female", "adult", "Adult woman. "),
            ("male", "elderly", "Elderly male. "), ("female", "elderly", "Elderly woman. "),
            ("male", "young", "Young adult male. "), ("female", "young", "Young adult woman. "),
            ("neutral", "adult", ""), ("neutral", "elderly", ""),
        ):
            starter = replace(culture.voices[0], sex=sex, age_band=age_band)
            with self.subTest(sex=sex, age_band=age_band):
                self.assertEqual(
                    culture.design_prompt(starter),
                    f"A rolling accent. {words}Character of dwarf.male_1.",
                )


class TestValidation(unittest.TestCase):
    def test_broken_catalogs_name_the_problem(self) -> None:
        def change(edit: Any) -> dict[str, Any]:
            data = copy.deepcopy(small_catalog())
            edit(data["cultures"])
            return data

        cases = {
            "already leads to human.city": lambda c: c[2]["match"].update(zones=["elwynn  forest"]),
            "already leads to human": lambda c: c[4]["match"].update(races=["human"]),
            "needs a source URL": lambda c: c[4].update(evidence={"level": "wiki"}),
            "must be an https URL": lambda c: c[4]["evidence"].update(sources=["http://x.org"]),
            "'level' must be one of": lambda c: c[4]["evidence"].update(level="fact"),
            "must be defined before it": lambda c: c[1].update(parent="gnome"),
            "is defined twice": lambda c: c.append(copy.deepcopy(c[4])),
            "id must start with 'dwarf.'": lambda c: c[4]["voices"][0].update(id="elf.male"),
            "belongs to the culture": lambda c: c[4]["voices"][0].update(
                character=f"A man. {SPEECH_MARKER} odd."
            ),
            "unknown field(s) actor": lambda c: c[4]["voices"][0].update(actor="Someone"),
            "must name its races": lambda c: c[4]["match"].pop("races"),
            "'accent' must be non-empty": lambda c: c[4].pop("accent"),
        }
        for message, edit in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(RecipeValidationError, re.escape(message)):
                    parse_catalog(change(edit))

    def test_example_round_trips_as_json(self) -> None:
        self.assertEqual(len(parse_catalog(json.loads(json.dumps(small_catalog()))).cultures), 5)


if __name__ == "__main__":
    unittest.main()
