"""Unit tests for deterministic 6-stage text normalization, WoW tokens, and pronunciations."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.helpers import recipe_path
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    DynamicVarPolicy,
    GameFlavor,
    ProjectConfig,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.recipes.registry import load_pronunciations
from wow_voice_remaker.text import (
    RULESET_VERSION,
    NeutralSubstitutions,
    NormalizationResult,
    PronunciationDictionary,
    PronunciationEntry,
    TextNormalizer,
    TextPreparationService,
    analyze_tokens,
    normalize_text,
    resolve_dynamic_tokens,
    split_sentences,
    strip_presentation_markup,
)
from wow_voice_remaker.text.wow_tokens import is_stage_direction


class TestSamplePronunciationsRecipe(unittest.TestCase):
    def test_sample_pronunciations_file_loads_via_registry_and_dictionary(self) -> None:
        sample_file = recipe_path("sample_pronunciations.json")
        self.assertTrue(sample_file.is_file())

        # Validated by recipes/registry.py
        registry_entries = load_pronunciations(sample_file)
        self.assertGreaterEqual(len(registry_entries), 15)

        # Loaded into PronunciationDictionary
        pron_dict = PronunciationDictionary.from_json_file(sample_file)
        expected_terms = {
            "Kaelthar",
            "Veylshade",
            "Drakmoor",
            "Osthaven",
            "Zulveth",
            "Valdris",
            "Aethelgard",
            "Thalor",
            "Vorgak",
        }
        present_terms = {entry.term for entry in pron_dict.entries}
        self.assertTrue(expected_terms.issubset(present_terms))

        for entry in pron_dict.entries:
            self.assertEqual(entry.locale, "enUS")
            self.assertTrue(entry.spoken_form)
            self.assertIsNotNone(entry.ipa)
            self.assertTrue(entry.notes)


class TestWowTokensAndPolicies(unittest.TestCase):
    def test_non_english_speech_keeps_local_words_without_english_expansions(self) -> None:
        rules = PronunciationDictionary([PronunciationEntry("Kelm", "Kellm", locale="deDE")])
        raw = "Hallo $N. |cffffffffKelm|r braucht 2g 20s und 50% Fortschritt."
        result = normalize_text(raw, locale="deDE", pronunciation_dict=rules)
        self.assertEqual(result.spoken_text, "Hallo $N. Kellm braucht 2g 20s und 50% Fortschritt.")
        self.assertEqual(result.unsupported_tokens, ("$N",))
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")
        localized = normalize_text(
            raw, locale="deDE", pronunciation_dict=rules,
            neutral_substitutions=NeutralSubstitutions(player_name="Reisende"),
        )
        self.assertEqual(localized.spoken_text,
                         "Hallo Reisende. Kellm braucht 2g 20s und 50% Fortschritt.")
        self.assertEqual(localized.dynamic_var_status, "resolved_neutral")
        for locale in ("enUS", "en-GB", "en"):
            self.assertEqual(normalize_text("Hi $N, 5g.", locale=locale).spoken_text,
                             "Hi adventurer, 5 gold.")

    def test_translated_variants_do_not_claim_an_english_fallback(self) -> None:
        text = "Grüße, $GBruder:Schwester;!"
        result = normalize_text(text, locale="deDE", policy=DynamicVarPolicy.VARIANT_EXPAND)
        self.assertEqual(result.variants, {
            "sex=male": "Grüße, Bruder!", "sex=female": "Grüße, Schwester!",
        })
        self.assertFalse(result.variant_metadata["has_neutral_fallback"])
        self.assertNotIn("neutral_fallback_text", result.variant_metadata)
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")
        omitted = normalize_text(text, locale="deDE", policy=DynamicVarPolicy.OMIT_DYNAMIC)
        self.assertEqual(omitted.dynamic_var_status, "excluded_dynamic")

    def test_colored_gender_branches_and_embedded_player_name(self) -> None:
        raw = "Hail $G|cffff0000Lord|r:|cff00ff00Lady|r;! $GMy son $N:My daughter $N;."
        result = normalize_text(raw, policy=DynamicVarPolicy.VARIANT_EXPAND)
        self.assertEqual(result.dynamic_var_status, "variant_expanded")
        self.assertEqual(result.spoken_text, "Hail traveler! Comrade.")
        self.assertEqual(result.variants["sex=male"], "Hail Lord! My son adventurer.")
        self.assertEqual(result.variants["sex=female"], "Hail Lady! My daughter adventurer.")
        for token in analyze_tokens(raw).found_tokens:
            self.assertEqual(token.raw, raw[token.start:token.end])

    def test_unresolved_branch_and_positional_fields_stay_visible_for_review(self) -> None:
        raw = "Bring $Gthe %s:the {title}; for %1$c. $N!"
        result = normalize_text(raw, policy=DynamicVarPolicy.VARIANT_EXPAND)
        self.assertEqual(result.unsupported_tokens, ("%s", "{title}", "%1$c"))
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")
        self.assertIn("%1$c", result.spoken_text)
        self.assertIn("the %s", result.variants["sex=male"])
        self.assertIn("the {title}", result.variants["sex=female"])

    def test_visible_text_only_and_literal_pipe_escapes(self) -> None:
        raw = "Read |Hitem:$N:$Z|h[$N]|h. |Ticon:$N:%s|t"
        analysis = analyze_tokens(raw)
        self.assertEqual(analysis.unsupported_tokens, ())
        resolved = resolve_dynamic_tokens(raw, analysis)
        self.assertEqual(resolved.text, "Read |Hitem:$N:$Z|h[adventurer]|h. |Ticon:$N:%s|t")
        self.assertEqual(len(resolved.transformations), 1)
        self.assertEqual(normalize_text(raw).spoken_text, "Read adventurer.")
        raw = "Use ||n, ||Ticon||t, ||cffffffffText||r.|||nNext"
        self.assertEqual(strip_presentation_markup(raw)[0],
                         "Use |n, |Ticon|t, |cffffffffText|r.|\nNext")
        self.assertEqual([t.raw for t in analyze_tokens(raw).found_tokens], ["|n"])

    def test_analyze_supported_dynamic_and_formatting_tokens(self) -> None:
        raw = (
            "|cffffd100Greetings, $N!|r As a $r $c, take "
            "|cff0070dd|Hitem:1042:0:0|h[Blade of Kaelthar]|h|r, $Gbrother:sister;."
            "$B$BReport by dusk.|n|TInterface\\Icons\\INV_Misc_Coin_01:16|t"
        )
        analysis = analyze_tokens(raw)
        self.assertTrue(analysis.has_dynamic_vars)
        self.assertTrue(analysis.has_gender_conditional)
        self.assertEqual(analysis.unsupported_tokens, ())

        kinds = {tok.kind for tok in analysis.found_tokens}
        self.assertEqual(
            kinds,
            {
                "color_code",
                "player_name",
                "player_race",
                "player_class",
                "hyperlink",
                "gender_conditional",
                "line_break",
                "texture",
            },
        )

    def test_detect_unsupported_dynamic_variables(self) -> None:
        raw = "Alert $S in zone $Z: tell <name> that %s owes %1$d silver to {guild} ($Gbroken)."
        analysis = analyze_tokens(raw)
        self.assertTrue(analysis.has_dynamic_vars)
        for token in ("$S", "$Z", "<name>", "%s", "%1$d", "{guild}", "$Gbroken"):
            self.assertIn(token, analysis.unsupported_tokens)

    def test_stage_directions_are_not_spoken(self) -> None:
        for source, spoken in (
            ("<Borin sniffs the jar.>$B$BGood, $N. Take a seat.", "Good, adventurer. Take a seat."),
            ("So you <hic> found it... *hic* my keg!", "So you found it... my keg!"),
            ("Bring it *before* dusk. <$n nods.>", "Bring it before dusk."),
            ("<The page is blank.>", "The page is blank."),
            ("<The cat looks at $n.>$b<It yawns.>", "The cat looks at adventurer. It yawns."),
            ("You look like |5$r, or |5elf.", "You look like a traveler, or an elf."),
        ):
            with self.subTest(source=source):
                result = normalize_text(source)
                self.assertEqual(result.spoken_text, spoken)
                self.assertEqual(result.unsupported_tokens, ())
        self.assertTrue(is_stage_direction("<The page is blank.>$B <It smells.>"))
        for line in ("<He nods.> Good.", "Good.", "<name>", "$N..."):
            self.assertFalse(is_stage_direction(line), line)

    def test_counters_of_the_game_server_need_review(self) -> None:
        result = normalize_text("We have $2085w out of $2086w bandages.")
        self.assertEqual(result.unsupported_tokens, ("$2085w", "$2086w"))
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")

    def test_plain_text_and_percent_numbers_have_no_false_positive_dynamic_vars(self) -> None:
        raw = "There is a 50% chance the road to Osthaven holds until dusk (5 < 10)."
        analysis = analyze_tokens(raw)
        self.assertFalse(analysis.has_dynamic_vars)
        self.assertEqual(analysis.unsupported_tokens, ())

    def test_pronunciation_entry_cannot_hide_a_new_placeholder(self) -> None:
        rules = PronunciationDictionary([PronunciationEntry("Kelm", "$N")])
        result = normalize_text("Hail Kelm.", pronunciation_dict=rules)
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")
        self.assertEqual(result.unsupported_tokens, ("$N",))

    def test_strict_neutral_policy_substitutions_and_logs(self) -> None:
        raw = "$N, a proud $R $C! Well met, $Gbrother:sister; and $Glord:lady;."
        analysis = analyze_tokens(raw)
        res = resolve_dynamic_tokens(raw, analysis, policy=DynamicVarPolicy.STRICT_NEUTRAL)
        self.assertEqual(res.dynamic_var_status, "resolved_neutral")
        self.assertEqual(res.variants, {})
        self.assertEqual(
            res.text,
            "Adventurer, a proud traveler champion! Well met, comrade and traveler.",
        )
        rule_ids = [entry["rule_id"] for entry in res.transformations]
        self.assertIn("wow_token_player_name", rule_ids)
        self.assertIn("wow_token_player_race", rule_ids)
        self.assertIn("wow_token_player_class", rule_ids)
        self.assertIn("wow_token_gender_neutral", rule_ids)

    def test_strict_neutral_supports_custom_neutral_map(self) -> None:
        custom = NeutralSubstitutions(
            player_name="wayfarer",
            player_class="hero",
            player_race="kin",
            default_gender_neutral="ally",
            gender_neutral_map={("knight", "dame"): "champion"},
        )
        raw = "Hail $n ($r $c), brave $Gknight:dame; and $Gscout:ranger;!"
        res = resolve_dynamic_tokens(
            raw,
            analyze_tokens(raw),
            policy=DynamicVarPolicy.STRICT_NEUTRAL,
            neutral_substitutions=custom,
        )
        self.assertEqual(res.text, "Hail wayfarer (kin hero), brave champion and ally!")

    def test_omit_dynamic_policy_marks_excluded_dynamic(self) -> None:
        raw = "Greetings, $N! Bring word to $Gbrother:sister;."
        result = normalize_text(raw, policy=DynamicVarPolicy.OMIT_DYNAMIC)
        self.assertEqual(result.dynamic_var_status, "excluded_dynamic")
        self.assertEqual(result.variants, {})
        self.assertIn("$N", result.spoken_text)
        self.assertIn("$Gbrother:sister;", result.spoken_text)
        self.assertTrue(
            any(e["rule_id"] == "dynamic_policy_omit" for e in result.transformation_log)
        )

    def test_omit_dynamic_policy_does_not_exclude_static_markup_only(self) -> None:
        raw = "|cffffd100Take |Hitem:77|h[Lantern of Osthaven]|h.|r$B|TIcon:16|t"
        result = normalize_text(raw, policy=DynamicVarPolicy.OMIT_DYNAMIC)
        self.assertEqual(result.dynamic_var_status, "none")
        self.assertEqual(result.spoken_text, "Take Lantern of Osthaven.")

    def test_variant_expand_policy_emits_male_female_and_neutral_metadata(self) -> None:
        pron_dict = PronunciationDictionary.from_json_file(
            recipe_path("sample_pronunciations.json")
        )
        raw = "|cffffd100Stand tall, $Gbrother:sister; of Valdris!|r Take 5g, $N."
        result = normalize_text(
            raw,
            policy=DynamicVarPolicy.VARIANT_EXPAND,
            pronunciation_dict=pron_dict,
        )
        self.assertEqual(result.dynamic_var_status, "variant_expanded")
        self.assertEqual(
            result.spoken_text,
            "Stand tall, comrade of Vahl-driss! Take 5 gold, adventurer.",
        )
        self.assertEqual(
            result.variants,
            {
                "sex=male": "Stand tall, brother of Vahl-driss! Take 5 gold, adventurer.",
                "sex=female": "Stand tall, sister of Vahl-driss! Take 5 gold, adventurer.",
            },
        )
        self.assertEqual(result.variant_metadata["fallback"], "neutral")
        self.assertTrue(result.variant_metadata["has_neutral_fallback"])
        self.assertEqual(result.variant_metadata["neutral_fallback_text"], result.spoken_text)

    def test_variant_expand_multiple_gender_conditionals_and_lowercase_g(self) -> None:
        raw = "$gBrother:Sister;, tell $Ghim:her; the news."
        result = normalize_text(raw, policy=DynamicVarPolicy.VARIANT_EXPAND)
        self.assertEqual(result.dynamic_var_status, "variant_expanded")
        self.assertEqual(result.spoken_text, "Comrade, tell them the news.")
        self.assertEqual(result.variants["sex=male"], "Brother, tell him the news.")
        self.assertEqual(result.variants["sex=female"], "Sister, tell her the news.")

    def test_strip_presentation_markup_nested_colors_links_textures_breaks(self) -> None:
        raw = (
            "|cff0070dd|Hitem:999:0|h[Aegis of Aethelgard]|h|r "
            "and |Hspell:42|hWard Pulse|h "
            "|TInterface\\Icons\\Spell_Ward:16:16|t"
            "$B|cffff0000Watch out!|r|nNext line || pipe"
        )
        stripped, logs = strip_presentation_markup(raw)
        self.assertIn("Aegis of Aethelgard", stripped)
        self.assertIn("Ward Pulse", stripped)
        self.assertNotIn("|H", stripped)
        self.assertNotIn("|c", stripped)
        self.assertNotIn("|r", stripped)
        self.assertNotIn("|T", stripped)
        self.assertNotIn("[", stripped)
        self.assertIn("Watch out!", stripped)
        self.assertIn("Next line | pipe", stripped)
        self.assertGreaterEqual(len(logs), 5)


class TestPronunciationDictionary(unittest.TestCase):
    def test_exact_lowercase_rule_and_fallback_remain_independent(self) -> None:
        exact = PronunciationEntry("seal", "mark", case_sensitive=True)
        fallback = PronunciationEntry("SEAL", "animal")
        for entries in [(exact, fallback), (fallback, exact)]:
            rules = PronunciationDictionary(entries)
            self.assertEqual(len(rules), 2)
            self.assertEqual(rules.get("seal"), exact)
            self.assertEqual(rules.apply("Seal seal SEAL")[0], "animal mark animal")
            self.assertTrue(rules.remove("seal"))
            self.assertEqual(rules.get("seal"), fallback)
            self.assertEqual(rules.apply("seal Seal")[0], "animal animal")

    def test_substitution_uses_the_matching_rule_including_word_boundaries(self) -> None:
        rules = PronunciationDictionary([
            PronunciationEntry("Ember", "City", case_sensitive=True),
            PronunciationEntry("ember", "Fire", whole_word=False),
            PronunciationEntry("sail", "Boat"),
        ])
        result, logs = rules.apply("Ember Emberwood ſail")
        self.assertEqual(result, "City Firewood Boat")
        self.assertEqual(
            [log["rule_id"] for log in logs],
            ["pronunciation:Ember", "pronunciation:ember", "pronunciation:sail"],
        )

    def test_changing_case_mode_replaces_identical_spelling(self) -> None:
        rules = PronunciationDictionary([PronunciationEntry("Ember", "old")])
        rules.add(PronunciationEntry("Ember", "new", case_sensitive=True))
        self.assertEqual(rules.apply("Ember ember")[0], "new ember")
        self.assertEqual(len(rules), 1)
        rules.add(PronunciationEntry("Ember", "both"))
        self.assertEqual(rules.apply("Ember ember")[0], "both both")
        self.assertEqual(len(rules), 1)

    def test_duplicate_json_fields_do_not_change_the_selected_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pronunciation.json"
            path.write_text(
                '[{"term":"seal","spoken_form":"mark","case_sensitive":true,'
                '"case_sensitive":false}]',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                PronunciationDictionary.from_json_file(path)

    def test_reimport_case_variant_updates_unicode_spelling_in_only_one_locale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ProjectDatabase(root / "project.sqlite3") as db:
                db.migrate()
                db.ensure_project(ProjectConfig(project_id="proj-1", name="Test"), root)
                PronunciationDictionary([
                    PronunciationEntry("öden", "old"),
                    PronunciationEntry("öDEN", "exact", case_sensitive=True),
                    PronunciationEntry("öden", "other", locale="deDE"),
                ]).save_to_db(db, "proj-1")
                PronunciationDictionary([PronunciationEntry("Öden", "new")]).save_to_db(
                    db, "proj-1"
                )
                rules = PronunciationDictionary.load_from_db(db, "proj-1")
                self.assertEqual(rules.apply("öden Öden öDEN")[0], "new new exact")
                self.assertEqual(rules.apply("öden", locale="deDE")[0], "other")
                terms = db.fetchall("SELECT term FROM pronunciation_entry")
                self.assertCountEqual([row["term"] for row in terms], ["Öden", "öDEN", "öden"])

    def test_word_boundary_protection_valdris_vs_valdrisian(self) -> None:
        pron_dict = PronunciationDictionary(
            [
                PronunciationEntry(
                    term="Valdris",
                    spoken_form="Vahl-driss",
                    ipa="ˈvɑːl.drɪs",
                    case_sensitive=False,
                    whole_word=True,
                )
            ]
        )
        text = "The envoy from VALDRIS met the Valdrisian council and Valdris's guard."
        updated, logs = pron_dict.apply(text, locale="enUS")
        self.assertEqual(
            updated,
            "The envoy from Vahl-driss met the Valdrisian council and Vahl-driss's guard.",
        )
        self.assertEqual(len(logs), 2)

    def test_whole_word_false_allows_substring_replacement(self) -> None:
        pron_dict = PronunciationDictionary(
            [
                PronunciationEntry(
                    term="Valdris",
                    spoken_form="Vahl-driss",
                    whole_word=False,
                    case_sensitive=False,
                )
            ]
        )
        updated, _ = pron_dict.apply("Valdrisian banners rise over Valdris.", locale="enUS")
        self.assertEqual(updated, "Vahl-drissian banners rise over Vahl-driss.")

    def test_longest_match_first_and_no_double_replacement(self) -> None:
        pron_dict = PronunciationDictionary(
            [
                PronunciationEntry(term="Kaelthar", spoken_form="Kayl-thar"),
                PronunciationEntry(term="Kaelthar Keep", spoken_form="Citadel of Kayl-thar"),
                PronunciationEntry(term="Citadel", spoken_form="Sit-ah-dell"),
            ]
        )
        updated, logs = pron_dict.apply("March from Kaelthar Keep toward Kaelthar.", locale="enUS")
        self.assertEqual(updated, "March from Citadel of Kayl-thar toward Kayl-thar.")
        self.assertEqual(
            [entry["rule_id"] for entry in logs],
            ["pronunciation:Kaelthar Keep", "pronunciation:Kaelthar"],
        )

    def test_case_sensitive_entry_respects_case(self) -> None:
        pron_dict = PronunciationDictionary(
            [
                PronunciationEntry(
                    term="Veyl",
                    spoken_form="Vayl",
                    case_sensitive=True,
                    whole_word=True,
                )
            ]
        )
        updated, logs = pron_dict.apply("Veyl watches over veyl lanterns.", locale="enUS")
        self.assertEqual(updated, "Vayl watches over veyl lanterns.")
        self.assertEqual(len(logs), 1)

    def test_json_roundtrip_and_db_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = PronunciationDictionary.from_json_file(
                recipe_path("sample_pronunciations.json")
            )
            export_path = root / "exported_pronunciations.json"
            original.to_json_file(export_path)
            reloaded_json = PronunciationDictionary.from_json_file(export_path)
            self.assertEqual(len(reloaded_json), len(original))
            self.assertEqual(reloaded_json.get("Valdris"), original.get("Valdris"))

            with ProjectDatabase(root / "project.sqlite3") as db:
                db.migrate()
                db.ensure_project(ProjectConfig(project_id="proj-1", name="Test"), root)

                saved_count = original.save_to_db(db, "proj-1")
                self.assertEqual(saved_count, len(original))

                # Update one entry and verify idempotent upsert
                original.add(
                    PronunciationEntry(
                        term="Valdris",
                        spoken_form="Vahl-drees",
                        ipa="ˈvɑːl.driːs",
                        notes="Updated accent",
                    )
                )
                original.save_to_db(db, "proj-1")

                from_db = PronunciationDictionary.load_from_db(db, "proj-1", locale="enUS")
                self.assertEqual(len(from_db), len(original))
                valdris = from_db.get("Valdris")
                self.assertIsNotNone(valdris)
                assert valdris is not None
                self.assertEqual(valdris.spoken_form, "Vahl-drees")
                self.assertEqual(valdris.notes, "Updated accent")

    def test_locale_isolation_remove_and_watchlist(self) -> None:
        pron_dict = PronunciationDictionary(
            [
                PronunciationEntry(term="Valdris", spoken_form="Vahl-driss", locale="enUS"),
                PronunciationEntry(
                    term="Osthaven", spoken_form="Ost-hah-fen", locale="deDE", watchlist=False
                ),
            ]
        )
        # enUS rule must not affect deDE text
        de_text, de_logs = pron_dict.apply("Valdris und Osthaven", locale="deDE")
        self.assertEqual(de_text, "Valdris und Ost-hah-fen")
        self.assertEqual(len(de_logs), 1)
        self.assertEqual(pron_dict.watchlist_terms(locale="enUS"), ("Valdris",))
        self.assertEqual(pron_dict.watchlist_terms(locale="deDE"), ())

        self.assertTrue(pron_dict.remove("valdris", locale="enUS"))
        self.assertIsNone(pron_dict.get("Valdris", locale="enUS"))


class TestSixStageNormalizationPipeline(unittest.TestCase):
    def test_regiment_numerals_preserve_possessives_and_first_person(self) -> None:
        result = normalize_text(
            "Regiment VII returned. Find regiment VII's satchels. The regiment I joined."
        )
        self.assertEqual(
            result.spoken_text,
            "Regiment 7 returned. Find regiment 7's satchels. The regiment I joined.",
        )
        self.assertEqual(
            [
                step["before"]
                for step in result.transformation_log
                if step["rule_id"] == "roman_rank"
            ],
            ["Regiment VII", "regiment VII"],
        )

    def test_currency_false_positive_guards_and_variants(self) -> None:
        raw = "Pack 20kg crates in 100sec; reward is 1,200g 50s, or 12g45s8c, or 7s 2c."
        result = normalize_text(raw)
        self.assertEqual(
            result.spoken_text,
            "Pack 20kg crates in 100sec; reward is 1,200 gold and 50 silver, "
            "or 12 gold, 45 silver, and 8 copper, or 7 silver and 2 copper.",
        )

    def test_stage5_currencies_item_counts_roman_numerals_and_abbreviations(self) -> None:
        raw = (
            "Capt. Thalor and Lt. Vorgak paid 12g 45s 8c for x5 iron bars, "
            "plus 3g 20s and 9c change. Sgt. Aldric joined Tier III of Order IV "
            "while Arch. Lyra cataloged Tome I. I told the Order I will return "
            "under the stone arch. Deliver 3-5 vials at 50% purity for #4."
        )
        result = normalize_text(raw)
        expected = (
            "Captain Thalor and Lieutenant Vorgak paid 12 gold, 45 silver, and 8 copper "
            "for 5 iron bars, plus 3 gold and 20 silver and 9 copper change. "
            "Sergeant Aldric joined Tier 3 of Order 4 while Archivist Lyra cataloged Tome 1. "
            "I told the Order I will return under the stone arch. "
            "Deliver 3 to 5 vials at 50 percent purity for number 4."
        )
        self.assertEqual(result.spoken_text, expected)
        self.assertEqual(result.spoken_text_sha256, sha256_text(expected))
        self.assertEqual(result.ruleset_version, RULESET_VERSION)

    def test_full_six_stage_end_to_end_pipeline_order(self) -> None:
        pron_dict = PronunciationDictionary.from_json_file(
            recipe_path("sample_pronunciations.json")
        )
        raw = (
            "|cffffd100$N, hear me!|r Carry |cff0070dd|Hitem:404|h[Relic of Valdris]|h|r x5 "
            "to Capt. Thalor at Kaelthar Keep for 12g 45s 8c. "
            "Warn the Order IV patrol not to delay the Valdrisian envoys.$B$B"
            "Go swiftly, $Gbrother:sister;.|TInterface\\Icons\\Coin:16|t"
        )
        normalizer = TextNormalizer(
            pronunciation_dict=pron_dict,
            policy=DynamicVarPolicy.STRICT_NEUTRAL,
            max_chunk_chars=120,
        )
        result = normalizer.normalize(raw, locale="enUS")
        self.assertIsInstance(result, NormalizationResult)
        self.assertEqual(
            result.spoken_text,
            "Adventurer, hear me! Carry Relic of Vahl-driss 5 to Captain Thah-lor at "
            "Kayl-thar Keep for 12 gold, 45 silver, and 8 copper. "
            "Warn the Order 4 patrol not to delay the Valdrisian envoys. "
            "Go swiftly, comrade.",
        )
        self.assertEqual(result.dynamic_var_status, "resolved_neutral")
        self.assertEqual(result.unsupported_tokens, ())
        self.assertGreater(len(result.chunks), 1)
        for chunk in result.chunks:
            self.assertLessEqual(len(chunk), 120)
        self.assertEqual(" ".join(result.chunks), result.spoken_text)

        # Verify stage ordering in transformation_log is monotonically non-decreasing (1 -> 6)
        stages = [entry["stage"] for entry in result.transformation_log]
        self.assertEqual(stages, sorted(stages))
        self.assertEqual(set(stages), {1, 2, 3, 4, 5, 6})

    def test_unsupported_token_sets_unsupported_dynamic_status(self) -> None:
        result = normalize_text(
            "Greetings $N from $Z with %s.",
            policy=DynamicVarPolicy.STRICT_NEUTRAL,
        )
        self.assertEqual(result.dynamic_var_status, "unsupported_dynamic")
        self.assertEqual(result.unsupported_tokens, ("$Z", "%s"))
        self.assertIn("adventurer", result.spoken_text)

    def test_split_sentences_handles_empty_decimals_abbrevs_and_single_long_token(self) -> None:
        self.assertEqual(split_sentences("   "), ())
        text = "Mr. Aldric measured 3.5 leagues before dusk. Wait... hold the gate!"
        chunks = split_sentences(text, max_chars=50)
        self.assertEqual(
            chunks,
            ("Mr. Aldric measured 3.5 leagues before dusk.", "Wait... hold the gate!"),
        )
        # Single unbroken token exceeding max_chars is kept whole (never split mid-word)
        long_token = "AethelgardRunestoneWatchtowerCitadel"
        self.assertEqual(split_sentences(long_token, max_chars=10), (long_token,))

    def test_split_sentences_deterministic_and_never_splits_mid_word(self) -> None:
        passage = (
            "The bells of Osthaven tolled three times before dawn. "
            'Marshal Aldric shouted, "Hold the bridge! Do not yield!" across the square. '
            "Meanwhile, Archivist Lyra sealed the ancient codex inside Runehaven vault, "
            "ensuring every wardstone glowed steadily along the northern battlements until sunrise."
        )
        chunks_a = split_sentences(passage, max_chars=110)
        chunks_b = split_sentences(passage, max_chars=110)
        self.assertEqual(chunks_a, chunks_b)
        self.assertGreaterEqual(len(chunks_a), 3)
        for chunk in chunks_a:
            self.assertLessEqual(len(chunk), 110)
        self.assertEqual(" ".join(chunks_a), passage)

        # Verify no word was broken mid-word
        original_words = passage.split()
        chunk_words = [word for chunk in chunks_a for word in chunk.split()]
        self.assertEqual(chunk_words, original_words)

    def test_split_sentences_long_unpunctuated_clause_splits_on_word_boundaries(self) -> None:
        long_line = " ".join(f"watchtower{i}" for i in range(40))
        chunks = split_sentences(long_line, max_chars=60)
        self.assertGreater(len(chunks), 4)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 60)
        self.assertEqual(" ".join(chunks), long_line)


class TestTextPreparationServiceDB(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.db.migrate()
        self.db.ensure_project(ProjectConfig(project_id="proj-1", name="Classic Slice"), self.root)

        now = utc_now_iso()
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO corpus_source (
                    id, project_id, adapter_id, source_name, upstream_revision,
                    game_flavor, locale, import_sha256, license_notes,
                    stats_json, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "src-1",
                    "proj-1",
                    "voiceover_csv",
                    "synthetic",
                    "v1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    sha256_text("fixture"),
                    "Original synthetic test fixture",
                    "{}",
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO npc (
                    id, project_id, game_flavor, entity_type, entity_id,
                    locale, name, source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "npc-1",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "creature",
                    1001,
                    "enUS",
                    "Marshal Aldric Stonehelm",
                    "src-1",
                ),
            )

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def _insert_utterance(self, utt_id: str, source_text: str, source_identifier: str) -> None:
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utt_id,
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "accept",
                    source_identifier,
                    "npc-1",
                    "classic_era:creature:1001",
                    source_text,
                    sha256_text(source_text),
                    json.dumps({"text": source_text}),
                    "src-1",
                    utc_now_iso(),
                ),
            )

    def test_prepare_utterance_persists_numbered_revisions_and_never_mutates_source(self) -> None:
        pron_dict = PronunciationDictionary.from_json_file(
            recipe_path("sample_pronunciations.json")
        )
        pron_dict.save_to_db(self.db, "proj-1")

        original_text = (
            "|cffffd100Greetings, $N!|r Deliver x5 crates to Capt. Thalor at Valdris for 2g 5s."
        )
        self._insert_utterance("utt-1", original_text, "quest:201")

        service = TextPreparationService(self.db)
        rev1 = service.prepare_utterance("utt-1", policy=DynamicVarPolicy.STRICT_NEUTRAL)
        rev2 = service.prepare_utterance("utt-1", policy=DynamicVarPolicy.OMIT_DYNAMIC)

        self.assertEqual(rev1.revision_number, 1)
        self.assertEqual(rev2.revision_number, 2)
        self.assertEqual(rev1.approval_status, ApprovalStatus.DRAFT.value)
        self.assertEqual(
            rev1.result.spoken_text,
            "Greetings, adventurer! Deliver 5 crates to Captain Thah-lor at Vahl-driss "
            "for 2 gold and 5 silver.",
        )
        self.assertEqual(rev2.result.dynamic_var_status, "excluded_dynamic")

        # Verify DB rows and immutability of utterance.source_text
        revisions = service.list_revisions("utt-1")
        self.assertEqual([r["revision_number"] for r in revisions], [1, 2])
        self.assertEqual(revisions[0]["ruleset_version"], RULESET_VERSION)
        self.assertIsNone(revisions[0]["llm_model_id"])
        self.assertEqual(
            revisions[0]["spoken_text_sha256"], sha256_text(revisions[0]["spoken_text"])
        )
        latest = service.get_latest_revision("utt-1")
        assert latest is not None
        self.assertEqual(latest["revision_number"], 2)

        utt_row = self.db.fetchone(
            "SELECT source_text, source_text_sha256 FROM utterance WHERE id = ?",
            ("utt-1",),
        )
        assert utt_row is not None
        self.assertEqual(utt_row["source_text"], original_text)
        self.assertEqual(utt_row["source_text_sha256"], sha256_text(original_text))

        # DB trigger also enforces immutability
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(
                "UPDATE utterance SET source_text = ? WHERE id = ?",
                ("mutated", "utt-1"),
            )

    def test_prepare_project_processes_all_project_utterances(self) -> None:
        self._insert_utterance("utt-a", "Bring 5g to Osthaven.", "quest:210")
        self._insert_utterance("utt-b", "Report to Sgt. Vorgak.", "quest:211")
        service = TextPreparationService(self.db)
        prepared = service.prepare_project("proj-1", locale="enUS")
        self.assertEqual(len(prepared), 2)
        by_id = {p.utterance_id: p.result.spoken_text for p in prepared}
        self.assertEqual(by_id["utt-a"], "Bring 5 gold to Osthaven.")
        self.assertEqual(by_id["utt-b"], "Report to Sergeant Vorgak.")

    def test_batch_reads_one_dictionary_and_next_batch_picks_up_changes(self) -> None:
        self._insert_utterance("utt-a", "Ember.", "quest:210")
        self._insert_utterance("utt-b", "Ember.", "quest:211")
        service = TextPreparationService(self.db)
        with patch.object(
            PronunciationDictionary, "load_from_db", wraps=PronunciationDictionary.load_from_db
        ) as reads:
            for idx, word in enumerate(("Fire", "Glow"), 1):
                PronunciationDictionary([PronunciationEntry("Ember", word)]).save_to_db(
                    self.db, "proj-1"
                )
                prepared = service.prepare_project("proj-1", locale="enUS")
                self.assertEqual([p.result.spoken_text for p in prepared], [word + "."] * 2)
                self.assertEqual(reads.call_count, idx)
            injected = PronunciationDictionary()
            normalizer = TextNormalizer(pronunciation_dict=injected)
            injected.add(PronunciationEntry("Ember", "Coal"))
            custom = TextPreparationService(self.db, normalizer=normalizer)
            prepared = custom.prepare_project("proj-1")
            self.assertEqual([p.result.spoken_text for p in prepared], ["Coal."] * 2)
            self.assertEqual(reads.call_count, 2)

    def test_unsupported_token_utterance_flagged_needs_review_in_db(self) -> None:
        self._insert_utterance("utt-bad", "Report to $Z about <name>.", "quest:202")
        service = TextPreparationService(self.db)
        rev = service.prepare_utterance("utt-bad")
        self.assertEqual(rev.result.dynamic_var_status, "unsupported_dynamic")
        self.assertEqual(rev.approval_status, ApprovalStatus.NEEDS_REVIEW.value)


if __name__ == "__main__":
    unittest.main()
