"""The capture addon in a simulated client, and its file read back by the importer."""

from __future__ import annotations

import unittest
from pathlib import Path

from tests.helpers import temp_dir
from wow_voice_remaker.corpus import get_importer
from wow_voice_remaker.corpus.base import ImportSourceMeta
from wow_voice_remaker.domain import GameFlavor
from wow_voice_remaker.export.lua_writer import serialize_lua_value

try:
    from lupa.lua51 import LuaRuntime, lua_type
except ImportError:
    LuaRuntime = None

ADDON = Path(__file__).resolve().parents[2] / "addons/WVR_Capture"

CLIENT = """
world = {
    player = {name = "Orla", class = "Mage", race = "Windshaper Skyborne", raceFile = "Skyborne"},
    build = "71619", zone = "Cloudmere", subzone = "Lantern Quay",
}
messages = {}
SECRET = setmetatable({}, {
    __eq = function() error("compared a secret value") end,
    __concat = function() error("joined a secret value") end,
    __index = function() error("read a secret value") end,
})
function issecretvalue(value) return rawequal(value, SECRET) end
function GetBuildInfo() return "1.60.1", world.build, "Nov 4 2026", 16001 end
function GetLocale() return world.locale or "enUS" end
function date() return "2026-12-28T12:00:00Z" end
local function unit(id) if id == "player" then return world.player end return world[id] end
function UnitGUID(id) local u = unit(id) return u and u.guid end
function UnitName(id) local u = unit(id) return u and u.name end
function UnitSex(id) local u = unit(id) return u and (u.sex or 1) end
function UnitClass(id) local u = unit(id) return u and u.class end
function UnitRace(id) local u = unit(id) if u then return u.race, u.raceFile end end
function UnitCreatureType(id) local u = unit(id) if u then return u.kind, u.kindId end end
function UnitFactionGroup(id) local u = unit(id) return u and u.faction end
function GetRealZoneText() return world.zone end
function GetSubZoneText() return world.subzone end
C_Map = {GetBestMapForUnit = function() return 2501 end}
C_GossipInfo = {GetText = function() return world.text end}
C_Item = {
    GetItemNameByID = function(id) return id == 7001 and "Torn Letter" or nil end,
    GetItemInfoInstant = function(name) if name == "Field Notes" then return 7002 end end,
}
function GetQuestID() return world.quest end
function GetTitleText() return world.title end
function GetQuestText() return world.text end
GetProgressText, GetRewardText, GetGreetingText = GetQuestText, GetQuestText, GetQuestText
function ItemTextGetCreator() return world.creator end
function ItemTextGetText() return world.text end
function ItemTextGetItem() return world.title end
function ItemTextGetPage() return world.page end
function ItemTextHasNextPage() return world.more end
DEFAULT_CHAT_FRAME = {AddMessage = function(_, text) messages[#messages + 1] = text end}

local events, handler = {}, nil
function CreateFrame(kind)
    if kind == "PlayerModel" then
        return {
            SetScript = function() end, SetUnit = function(self, id) self.unit = id end,
            GetDisplayInfo = function(self) return unit(self.unit).display or 0 end,
        }
    end
    return {
        RegisterEvent = function(_, event)
            if event == world.unknown_event then error("Unknown event") end
            events[event] = true
        end,
        SetScript = function(_, _, f) handler = f end,
    }
end
function fire(event, argument)
    if events[event] then handler(nil, event, argument) end
end
"""

GUIDE = (
    '{guid = "Creature-0-1-2-3-9001-00000A", name = "Sera Vael", sex = 3, race = "High Order '
    'Skyborne", raceFile = "Skyborne", kind = "Humanoid", kindId = 7, faction = "Neutral", '
    "display = 41001}"
)


def to_python(value):
    if lua_type(value) != "table":
        return value
    return {key: to_python(item) for key, item in value.items()}


@unittest.skipUnless(LuaRuntime, "Install the dev extra for Lua 5.1 integration")
class CaptureAddonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lua = LuaRuntime(register_eval=False, register_builtins=False)
        self.lua.execute(CLIENT)

    def load(self) -> None:
        self.lua.execute((ADDON / "WVR_Capture.lua").read_text("utf-8"))
        self.lua.execute('fire("ADDON_LOADED", "WVR_Capture")')

    def show(self, event: str, text: str, setup: str = "", argument: str = "nil") -> None:
        self.lua.globals().shown = text
        self.lua.execute(f"world.text = shown {setup} fire('{event}', {argument})")

    @property
    def db(self) -> dict:
        return to_python(self.lua.globals().VoiceOverDiscoveryDB)

    def lines(self) -> list[dict]:
        return list(self.db["utterances"].values())

    def parse(self):
        """Write the saved variables as the game does and import them."""
        with temp_dir("wvr_capture_") as tmp:
            path = tmp / "WVR_Capture.lua"
            path.write_text(f"VoiceOverDiscoveryDB = {serialize_lua_value(self.db)}\n", "utf-8")
            return get_importer("savedvariables_lua").parse(path, ImportSourceMeta(
                adapter_id="savedvariables_lua", source_name="capture",
                game_flavor=GameFlavor.WOW_FOREVER, locale="enUS",
                upstream_revision="test", license_notes="Original test texts",
            ))

    def test_every_dialogue_reaches_the_importer_with_its_speaker(self) -> None:
        self.load()
        npc = f"world.npc = {GUIDE} world.quest = 95001 world.title = 'Quiet Bells'"
        self.show("QUEST_DETAIL", "The bells are silent, Orla.\r\n\r\nFind out why, mage.", npc)
        self.show("QUEST_PROGRESS", "Any news?")
        self.show("QUEST_COMPLETE", "So it was the wind.", "world.subzone = 'High Terrace'")
        self.show("QUEST_GREETING", "Welcome back, skyborne.")
        self.show("GOSSIP_SHOW", "The Mages fly high. Orlando does not.")
        self.show("GOSSIP_SHOW", "The Mages fly high. Orlando does not.")
        self.show(
            "GOSSIP_SHOW", "A brass plate.",
            "world.npc = {guid = 'GameObject-0-1-2-3-3101-00000B', name = 'Bell'}",
        )
        self.show("QUEST_DETAIL", "Whoever finds this, run.",
                  "world.npc = nil world.quest = 95002", "7001")
        batch = self.parse()
        self.assertEqual(batch.warnings, ())
        self.assertEqual(sorted(
            (
                u.content_type.value,
                f"{u.speaker_key.entity_type}:{u.speaker_key.entity_id}",
                u.source_text,
            )
            for u in batch.utterances
        ), [
            ("accept", "creature:9001", "The bells are silent, $N.\n\nFind out why, $c."),
            ("accept", "item:7001", "Whoever finds this, run."),
            ("complete", "creature:9001", "So it was the wind."),
            ("gossip", "creature:9001", "The Mages fly high. Orlando does not."),
            ("gossip", "creature:9001", "Welcome back, $r."),
            ("gossip", "gameobject:3101", "A brass plate."),
            ("progress", "creature:9001", "Any news?"),
        ])
        speakers = {(n.entity_type, n.entity_id): n for n in batch.npcs}
        self.assertEqual(speakers["item", 7001].name, "Torn Letter")
        guide = speakers["creature", 9001]
        self.assertEqual(
            (guide.name, guide.sex, guide.race, guide.faction, guide.zones, guide.display_ids),
            ("Sera Vael", "female", "skyborne", "Neutral", ("Cloudmere",), (41001,)),
        )
        facts = {k: v for k, v in guide.factual_meta.items() if k != "discovery_provenance"}
        self.assertEqual(facts, {
            "creature_type": "Humanoid", "creature_type_id": 7, "map_ids": [2501],
            "race_variant": "High Order Skyborne", "subzones": ["High Terrace", "Lantern Quay"],
        })
        provenance = guide.factual_meta["discovery_provenance"]
        self.assertEqual(provenance["clientBuild"], "71619")
        self.assertNotIn("Orla", serialize_lua_value(self.db).replace("Orlando", ""))

    def test_hidden_or_missing_values_never_break_the_game(self) -> None:
        self.lua.execute("world.unknown_event = 'QUEST_GREETING' C_Map = nil GetSubZoneText = nil")
        self.load()
        self.show("GOSSIP_SHOW", "Who am I?", "world.npc = {guid = SECRET, name = SECRET}")
        self.show("GOSSIP_SHOW", "Half hidden.", (
            "world.npc = {guid = 'Creature-0-1-2-3-9002-0C', name = 'Watcher', sex = SECRET, "
            "race = SECRET, kind = SECRET, faction = SECRET}"
        ))
        self.show("GOSSIP_SHOW", "", "world.text = SECRET")
        self.lua.execute("C_GossipInfo.GetText = function() error('gone') end fire('GOSSIP_SHOW')")
        self.assertEqual([line["text"] for line in self.lines()], ["Half hidden."])
        self.assertEqual(self.db["unidentified"][1]["text"], "Who am I?")
        self.assertNotIn("sex", self.db["npcs"]["creature:9002"])
        self.assertRegex(self.parse().warnings[0], "1 captured text")

    def test_texts_of_other_players_are_not_saved(self) -> None:
        self.load()
        self.show("QUEST_DETAIL", "Shared words.", (
            "world.quest = 95003 world.npc = {guid = 'Player-1-0000ABCD', name = 'Someone'}"
        ))
        self.show("ITEM_TEXT_READY", "Dear friend",
                  "world.creator = 'Someone' world.title = 'Letter'")
        self.show("ITEM_TEXT_READY", "Dear friend", "world.creator = SECRET")
        self.assertEqual(self.db["utterances"], {})
        self.assertNotIn("Someone", serialize_lua_value(self.db))
        self.assertNotIn("Dear friend", serialize_lua_value(self.db))

    def test_books_are_saved_once_all_pages_were_seen(self) -> None:
        self.load()
        self.show("ITEM_TEXT_READY", "First page.",
                  "world.title = 'Field Notes' world.page = 1 world.more = true")
        self.assertEqual(self.lines(), [])
        self.show("ITEM_TEXT_READY", "<HTML><BODY><P>Last page.</P></BODY></HTML>",
                  "world.page = 2 world.more = false")
        # A plaque without an ID, next to an NPC that was visited before.
        self.show("ITEM_TEXT_READY", "Here stood a mill.",
                  f"world.title = 'Plaque' world.page = 1 world.npc = {GUIDE}")
        (line,) = self.parse().utterances
        self.assertEqual(
            (line.content_type.value, line.source_identifier, line.source_text),
            ("item", "item:7002", "First page.\n\nLast page."),
        )
        self.assertEqual(self.db["unidentified"][1]["title"], "Plaque")

    def test_known_lines_keep_variants_until_the_next_client_build(self) -> None:
        self.load()
        ask = f"world.npc = {GUIDE} world.quest = 95001 world.title = 'Quiet Bells'"
        self.show("QUEST_DETAIL", "Go, brother.", ask)
        self.show("QUEST_DETAIL", "Go, sister.")
        self.show("QUEST_DETAIL", "Go, sister.")
        (line,) = self.lines()
        self.assertEqual((line["text"], line["otherTexts"]), ("Go, brother.", {1: "Go, sister."}))
        self.lua.execute("world.build = '72000'")
        self.load()
        self.show("QUEST_DETAIL", "Go now.")
        (line,) = self.lines()
        self.assertEqual((line["text"], line["clientBuild"]), ("Go now.", "72000"))
        self.assertEqual(self.db["meta"]["lineCount"], 1)

    def test_a_second_language_is_not_mixed_into_the_file(self) -> None:
        self.load()
        self.lua.execute("world.locale = 'deDE'")
        self.load()
        self.show("GOSSIP_SHOW", "Hallo.", f"world.npc = {GUIDE}")
        self.assertEqual(self.lines(), [])
        self.assertIn("enUS", self.lua.globals().messages[1])


if __name__ == "__main__":
    unittest.main()
