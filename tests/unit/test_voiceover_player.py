"""Model-free VoiceOver player event, legacy lookup and registration checks."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from wow_voice_remaker.domain import ExportValidationError
from wow_voice_remaker.export import list_export_adapters
from wow_voice_remaker.export.base import ExportRecord
from wow_voice_remaker.export.lua_writer import (
    render_lookup_table_lua,
    render_sound_length_table_lua,
)
from wow_voice_remaker.export.player import (
    build_player_tables,
    render_player_module,
    select_reachable,
)
from wow_voice_remaker.export.voiceover_classic import _quest_fields

try:
    from lupa.lua51 import LuaRuntime
except ImportError:
    LuaRuntime = None


def _event(
    event: str, actor: str, actor_id: int, name: str, text: str, key: str, quest_id: int | None,
) -> ExportRecord:
    category = "quests" if quest_id else "gossip"
    return ExportRecord(
        utterance_id=key, utterance_revision_id="revision", voice_profile_id="actor",
        artifact_id="audio", game_flavor="classic_era", locale="enUS", content_type=event,
        source_identifier="source", speaker_key=f"classic_era:{actor}:{actor_id}",
        entity_type=actor, entity_id=actor_id, npc_name=name, quest_id=quest_id,
        quest_title="A message" if quest_id else None, source_text=text, spoken_text="Spoken.",
        sound_id=key, lookup_category=category, lookup_key=key,
        staged_rel_path=f"generated/sounds/{category}/{key}.mp3",
        artifact_rel_path="voice.mp3", artifact_abs_path=Path("voice.mp3"),
        artifact_sha256="a" * 64, format="mp3", duration_ms=2350,
        provider_id="test", model_revision="1", mastering_preset_id="test", source_id="src",
    )


ACCEPT = _event("accept", "creature", 7, "Guide", "Come now.", "q1", 135)
PROGRESS = _event("progress", "creature", 7, "Guide", "On your way?", "q2", 135)
COMPLETE = _event("complete", "creature", 8, "Keeper", "Welcome.", "q3", 135)
GOSSIP = _event("gossip", "creature", 7, "Guide", "Good day, $N!", "g1", None)
OBJECT = _event("gossip", "gameobject", 9, 'Box "A"', "A note.", "g2", None)


class TestVoiceOverPlayer(unittest.TestCase):
    def test_extract_title_and_identifier_from_each_import_format(self) -> None:
        for payload in (
            {"quest": "135", "title": " A message "},
            {"quest": {"id": 135, "title": "A message"}},
            {"entry": {"questId": 135, "questTitle": "A message"}},
            {"entry": {"quest_id": 135, "quest_title": "A message"}},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(_quest_fields("custom", json.dumps(payload)), (135, "A message"))
        self.assertEqual(_quest_fields("quest:135", None), (135, None))
        for bad in ("quest:0", "quest:-1", "quest:invalid", "quest:999999999999999"):
            self.assertIsNone(_quest_fields(bad, None)[0])

    def test_legacy_titles_fall_back_to_name_then_first_and_last_words(self) -> None:
        records = [
            ACCEPT, replace(ACCEPT, quest_id=136, source_text="Stay here."),
            replace(ACCEPT, quest_id=137, npc_name="Letter", entity_type="item", entity_id=9),
        ]
        data = build_player_tables(records)
        matches = data["QuestIDLookup"]["accept"]["A message"]
        self.assertEqual(matches["Letter"], 137)
        self.assertEqual(matches["Guide"]["Stay here. Stay here."], 136)
        self.assertEqual(data["ItemIDLookupByQuestID"][137], 9)
        self.assertEqual(data["ItemNameLookupByItemID"][9], "Letter")

    def test_unaddressable_events_and_ambiguous_audio_do_not_overwrite(self) -> None:
        for records in (
            [ACCEPT, replace(ACCEPT, sound_id="other", npc_name="Other", entity_id=16)],
            [ACCEPT, replace(ACCEPT, quest_id=136)],
            [GOSSIP, replace(GOSSIP, sound_id="other")],
            [replace(GOSSIP, entity_type="item")],
            [replace(ACCEPT, quest_id=None)],
        ):
            with self.subTest(keys=[r.sound_id for r in records]), self.assertRaises(
                ExportValidationError
            ):
                build_player_tables(records)

    def test_gossip_matches_source_instead_of_revised_or_neutral_speech(self) -> None:
        data = build_player_tables([GOSSIP, OBJECT])
        self.assertEqual(data["GossipLookupByNPCID"][7], {"Good day, $N!": "g1"})
        self.assertEqual(data["GossipLookupByObjectName"]["Box 'A'"]["A note."], "g2")

    def test_only_one_recording_per_quest_event_can_be_reached(self) -> None:
        other = replace(COMPLETE, sound_id="q4", entity_id=9, npc_name="Second keeper")
        kept, hidden = select_reachable([ACCEPT, COMPLETE, other])
        self.assertEqual((kept, hidden), ([ACCEPT, COMPLETE], [other]))
        build_player_tables(kept)

    def test_gossip_the_player_cannot_tell_apart_is_left_out(self) -> None:
        def line(key: str, text: str, **changes):
            return replace(GOSSIP, sound_id=key, source_text=text, **changes)

        for first, second, reachable in (
            ("Stay close to me.", "Beware of the wolves.", True),
            ("Go north now.", "now. north Go", False),
            ("Go north.$BNow.", "Go north. Now.", False),
            # A character reads their own name, so the shorter text is the better match.
            ("Hello $N", "Hello", False),
            ("Well met, $gbrother:sister;.", "Well met, brother.", False),
        ):
            with self.subTest(first=first, second=second):
                kept, hidden = select_reachable([line("a", first), line("b", second)])
                self.assertEqual([r.sound_id for r in kept], ["a", "b"] if reachable else ["a"])
                self.assertEqual(len(hidden), 0 if reachable else 1)

    def test_speakers_sharing_a_name_and_text_need_ids(self) -> None:
        guards = [replace(GOSSIP, sound_id=f"g{i}", entity_id=i) for i in (1, 2)]
        self.assertEqual(select_reachable(guards), (guards, []))
        data = build_player_tables(guards)
        self.assertEqual(data["GossipLookupByNPCID"][2], {"Good day, $N!": "g2"})
        legacy = [replace(r, game_flavor="legacy_1_12_1") for r in guards]
        self.assertEqual(select_reachable(legacy), (legacy[:1], legacy[1:]))
        with self.assertRaises(ExportValidationError):
            build_player_tables(legacy)

    def test_line_breaks_separate_words_in_every_key(self) -> None:
        text = "One$B$Btwo|nthree\nfour."
        data = build_player_tables([
            replace(GOSSIP, source_text=text), replace(ACCEPT, source_text=text),
            replace(ACCEPT, quest_id=136, source_text="Other."),
        ])
        self.assertEqual(data["GossipLookupByNPCID"][7], {"One two three four.": "g1"})
        self.assertIn(
            "One two three four. One two three four.",
            data["QuestIDLookup"]["accept"]["A message"]["Guide"],
        )

    @unittest.skipUnless(LuaRuntime, "Install the dev extra for Lua 5.1 integration")
    def test_lua_registration_resolves_every_event_to_its_path_and_duration(self) -> None:
        for spec in list_export_adapters():
            with self.subTest(adapter=spec.adapter_id):
                lua = LuaRuntime(register_eval=False, register_builtins=False)
                lua.execute("""
                    VoiceOver = {DataModules = {Register = function(self, name, data)
                      assert(not self.module)
                      self.registered = name
                      self.module = data
                    end}}
                """)
                records = [ACCEPT, PROGRESS, COMPLETE, GOSSIP, OBJECT]
                options = dict(module_name=spec.module_name, game_flavor=spec.game_flavor.value,
                               locale="enUS", adapter_id=spec.adapter_id)
                lua.execute(render_lookup_table_lua(
                    records, table_name=spec.lookup_table_global, **options,
                ))
                lua.execute(render_sound_length_table_lua(
                    records, table_name=spec.sound_length_table_global, **options,
                ))
                lua.execute(render_player_module(spec))
                api = lua.globals().VoiceOver.DataModules
                self.assertEqual(api.registered, spec.module_name)
                module = api.module
                self.assertEqual(module.QuestIDLookup.accept["A message"], 135)
                self.assertEqual(module.NPCIDLookupByQuestID[135], 7)
                self.assertEqual(module.NPCNameLookupByNPCID[8], "Keeper")
                keys = [
                    "135-accept", "135-progress", "135-complete",
                    module.GossipLookupByNPCID[7]["Good day, $N!"],
                    module.GossipLookupByObjectID[9]["A note."],
                ]
                for event, key in zip(records, keys, strict=True):
                    self.assertEqual(module.SoundLengthLookupByFileName[key], 2.35)
                    self.assertEqual(
                        module.GetSoundPath(module, key, 1),
                        event.staged_rel_path.replace("/", "\\"),
                    )
