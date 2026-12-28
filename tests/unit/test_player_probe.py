"""Ask a player for every line of a build, with a stand-in and optionally the real addon."""

from __future__ import annotations

import json
import os
import shutil
import unittest
from dataclasses import replace
from pathlib import Path

from tests.helpers import temp_dir
from tests.unit.test_voiceover_player import (
    ACCEPT,
    COMPLETE,
    GOSSIP,
    OBJECT,
    PROGRESS,
    LuaRuntime,
)
from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.export import get_export_adapter, list_export_adapters
from wow_voice_remaker.export.lua_writer import (
    render_lookup_table_lua,
    render_sound_length_table_lua,
)
from wow_voice_remaker.export.player import render_player_module
from wow_voice_remaker.export.player_probe import probe_player

PLAYER_ENV = "WOWVOICE_PLAYER_DIR"
ADDONS = Path(__file__).resolve().parents[2] / "addons"
RECORDS = [
    ACCEPT, PROGRESS, COMPLETE, GOSSIP, OBJECT,
    replace(GOSSIP, sound_id="g3", lookup_key="g3", source_text="The road$B$Bis closed.",
            staged_rel_path="generated/sounds/gossip/g3.mp3"),
    replace(ACCEPT, sound_id="q9", lookup_key="q9", quest_id=136, source_text="Stay here.",
            staged_rel_path="generated/sounds/quests/q9.mp3"),
]

# An original stand-in with the names the check relies on. It matches gossip exactly.
STAND_IN = """
VoiceOver = {SoundQueue = {sounds = {}}, DataModules = {modules = {}}}
local Addon = LibStub("AceAddon-3.0"):NewAddon("VoiceOver")
VoiceOver.Addon = Addon
function VoiceOver.DataModules:Register(name, data) self.modules[name] = data end

function Addon:OnInitialize()
    assert(io == nil and os == nil and python == nil and require == nil)
    for i = 1, C_AddOns.GetNumAddOns() do
        if C_AddOns.GetAddOnMetadata(i, "X-VoiceOver-DataModule-Version") == "1" then
            C_AddOns.LoadAddOn((C_AddOns.GetAddOnInfo(i)))
        end
    end
    for _, event in ipairs({"QUEST_DETAIL", "QUEST_COMPLETE", "GOSSIP_SHOW"}) do
        self:RegisterEvent(event)
    end
end
local function play(key)
    for name, data in pairs(VoiceOver.DataModules.modules) do
        if data.SoundLengthLookupByFileName[key] then
            PlaySoundFile("Interface\\\\AddOns\\\\" .. name .. "\\\\" .. data:GetSoundPath(key))
        end
    end
end
function Addon:QUEST_DETAIL() play(GetQuestID() .. "-accept") end
function Addon:QUEST_COMPLETE() play(GetQuestID() .. "-complete") end
function Addon:GOSSIP_SHOW()
    local kind, id = string.match(UnitGUID("npc"), "^(%a+)%-%d+%-%d+%-%d+%-%d+%-(%d+)")
    for _, data in pairs(VoiceOver.DataModules.modules) do
        local index = kind == "GameObject" and "GossipLookupByObjectID" or "GossipLookupByNPCID"
        for text, key in pairs(data[index][tonumber(id)] or {}) do
            local first = string.match(text, "^%S+")
            if string.sub(C_GossipInfo.GetText(), 1, #first) == first then play(key) end
        end
    end
end
"""


def write_player(addons: Path, lua: str = STAND_IN, interface: str = "11509, 20506, 16001"):
    player = addons / "AI_VoiceOver"
    player.mkdir(parents=True)
    (player / "AI_VoiceOver.toc").write_text(
        f"## Interface: {interface}\n## Version: 9.9\n\nLibs\\missing.lua\nPlayer.lua\n", "utf-8"
    )
    (player / "Player.lua").write_text(lua, "utf-8")
    return player


def write_module(root: Path, spec, records=RECORDS) -> Path:
    """Write what the player reads of a staged module. The audio is a placeholder."""
    module = root / spec.module_name
    records = [replace(r, game_flavor=spec.game_flavor.value) for r in records]
    options = dict(
        module_name=spec.module_name, game_flavor=spec.game_flavor.value, locale="enUS",
        adapter_id=spec.adapter_id,
    )
    for record in records:
        path = module / record.staged_rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    adapter = get_export_adapter(spec.adapter_id)
    for name, text in {
        spec.toc_filename: adapter._render_toc(spec, "enUS"),
        "Module.lua": render_player_module(spec),
        "generated/lookup-data.lua": render_lookup_table_lua(
            records, table_name=spec.lookup_table_global, **options),
        "generated/sound-length-data.lua": render_sound_length_table_lua(
            records, table_name=spec.sound_length_table_global, **options),
        "generated/manifest.json": json.dumps({"game_flavor": spec.game_flavor.value}),
    }.items():
        (module / name).write_text(text, "utf-8")
    return module


@unittest.skipUnless(LuaRuntime, "Install the dev extra for Lua 5.1 integration")
class PlayerProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_probe_"))
        self.spec = get_export_adapter("forever_voiceover").spec

    def test_every_line_is_requested_and_unheard_events_are_counted(self) -> None:
        player = write_player(self.tmp / "AddOns")
        report = probe_player(write_module(self.tmp, self.spec), player)
        self.assertEqual(report.problems, [])
        self.assertTrue(report.passed)
        self.assertEqual((report.player_version, report.checked, report.played), ("9.9", 7, 6))
        self.assertEqual(report.unplayed_events, {"progress": 1})

    def test_missing_audio_wrong_client_and_player_errors_are_reported(self) -> None:
        module = write_module(self.tmp, self.spec)
        (module / GOSSIP.staged_rel_path).unlink()
        report = probe_player(module, write_player(self.tmp / "a", interface="100007"))
        self.assertFalse(report.interface_matches)
        self.assertEqual(len(report.problems), 2)
        self.assertIn("16001", report.problems[0])
        self.assertIn("g1.mp3", report.problems[1])

        broken = STAND_IN.replace(
            "function Addon:GOSSIP_SHOW()", "function Addon:GOSSIP_SHOW() OldGossipFunction()"
        )
        report = probe_player(module, write_player(self.tmp / "b", broken))
        self.assertEqual(len(report.problems), 3)
        self.assertTrue(all("OldGossipFunction" in p for p in report.problems))
        report = probe_player(module, write_player(self.tmp / "c", "error('no')"))
        self.assertRegex(report.problems[0], "stops while starting")

    def test_an_addon_that_extends_the_player_is_loaded(self) -> None:
        addons = self.tmp / "AddOns"
        player = write_player(addons, STAND_IN.replace(
            "function Addon:GOSSIP_SHOW()",
            "function Addon:GOSSIP_SHOW() assert(VoiceOver.GetGossipText())",
        ))
        module = write_module(self.tmp, get_export_adapter("tbc_anniversary_voiceover").spec)
        self.assertEqual(len(probe_player(module, player).problems), 3)
        shutil.copytree(ADDONS / "WVR_PlayerFix", addons / "WVR_PlayerFix")
        self.assertEqual(probe_player(module, addons).problems, [])

    def test_a_folder_without_the_player_is_refused(self) -> None:
        with self.assertRaisesRegex(RemakerError, "AI_VoiceOver"):
            probe_player(write_module(self.tmp, self.spec), self.tmp)

    @unittest.skipUnless(os.environ.get(PLAYER_ENV), f"Set {PLAYER_ENV} to a local AI_VoiceOver")
    def test_the_real_player_finds_every_line_on_every_client(self) -> None:
        fix = (ADDONS / "WVR_PlayerFix",)
        for spec in list_export_adapters():
            with self.subTest(adapter=spec.adapter_id):
                module = write_module(self.tmp, spec)
                report = probe_player(module, os.environ[PLAYER_ENV], companions=fix)
                if spec.game_flavor is GameFlavor.WOW_FOREVER and not report.interface_matches:
                    continue  # The official release cannot load on this client.
                self.assertEqual(report.problems, [])
                self.assertEqual((report.checked, report.played), (7, 6))


if __name__ == "__main__":
    unittest.main()
