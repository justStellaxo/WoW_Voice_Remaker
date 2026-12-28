"""Ask a locally supplied copy of the VoiceOver player for every line of a staged build.

The player's own Lua runs offline against a small simulated game. It is third-party code and
is neither included nor downloaded. This needs the optional `lupa` package.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import GameFlavor, RemakerError
from wow_voice_remaker.export.player import displayed_text
from wow_voice_remaker.export.split import load_manifest, module_dirs

PLAYER_FOLDER = "AI_VoiceOver"
_MEMORY_LIMIT = 1024 * 1024 * 1024
# These files draw windows. Every other file of the player runs unmodified.
_WINDOW_FILES = {"options.lua", "soundqueueui.lua", "questoverlayui.lua"}


@dataclass(frozen=True, slots=True)
class _Client:
    tocs: tuple[str, ...]  # The first existing file wins, as in the game.
    interface: int
    project: int | None  # Clients before Classic do not report a project.
    guid: str | None  # How the client writes speaker IDs.


_MODERN_GUID = "%s-0-1-2-3-%d-0000000001"
_CLIENTS = {
    GameFlavor.CLASSIC_ERA: _Client(("_Vanilla", "_Classic", ""), 11509, 2, _MODERN_GUID),
    GameFlavor.TBC_ANNIVERSARY: _Client(("_TBC", "_BCC", ""), 20506, 5, _MODERN_GUID),
    GameFlavor.WOW_FOREVER: _Client(("_Forever", "_Camelot", ""), 16001, 18, _MODERN_GUID),
    # Players of these clients rename the matching TOC when they install the addon.
    GameFlavor.LEGACY_1_12_1: _Client(("_1.12", ""), 11200, None, None),
    GameFlavor.LEGACY_2_4_3: _Client(("_2.4.3", ""), 20400, None, "0x%s%06X000001"),
}
_GUID_TYPES = {
    "creature": ("Creature", "F130"), "gameobject": ("GameObject", "F110"),
    "item": ("Item", "4000"),
}

_GAME = r"""
local loadstring = loadstring
for _, name in ipairs({"io", "os", "package", "require", "module", "dofile", "loadfile",
                       "debug", "python", "newproxy", "load"}) do
    _G[name] = nil
end

-- Any frame or texture. It accepts every call and shows nothing.
local function nothing() end
local new_widget
local function accept() return new_widget() end
local widget_type = {__index = function() return accept end}
function new_widget() return setmetatable({}, widget_type) end

local state, addons, order, registered, played = {}, {}, {}, {}, nil
local function addon(key) return addons[order[key] or key] end
local C = {}
function C.GetNumAddOns() return #order end
function C.GetAddOnMetadata(key, tag) local a = addon(key) return a and a.metadata[tag] end
function C.GetAddOnInfo(key)
    local a = addon(key)
    if not a then return key, nil, nil, false, "MISSING" end
    return a.name, a.metadata.Title, a.metadata.Notes, true
end
function C.IsAddOnLoadOnDemand(key) return addon(key).metadata.LoadOnDemand == "1" end
function C.IsAddOnLoaded(key) return addon(key).loaded or false end
function C.GetAddOnEnableState() return 2 end
function C.EnableAddOn() end
C.DisableAddOn = C.EnableAddOn
function C.LoadAddOn(key)
    local a = addon(key)
    for _, chunk in ipairs(a.chunks) do chunk() end
    a.loaded = true
    return true
end

function test_addon(name, metadata, sources)
    local a = {name = name, metadata = {}, chunks = {}}
    for i = 1, #metadata, 2 do a.metadata[metadata[i]] = metadata[i + 1] end
    for i = 1, #sources, 2 do
        local file = "@" .. name .. "/" .. sources[i]
        a.chunks[#a.chunks + 1] = assert(loadstring(sources[i + 1], file))
    end
    addons[name] = a
    order[#order + 1] = name
end

function test_start(interface, project, sources)
    WOW_PROJECT_ID = project
    if project then
        WOW_PROJECT_MAINLINE, WOW_PROJECT_CLASSIC, WOW_PROJECT_BURNING_CRUSADE_CLASSIC = 1, 2, 5
        WOW_PROJECT_WRATH_CLASSIC, WOW_PROJECT_CAMELOT = 11, 18
        C_AddOns = C
        C_GossipInfo = {
            GetText = function() return state.text end, GetOptions = function() return {} end,
            GetNumActiveQuests = function() return 0 end,
            GetNumAvailableQuests = function() return 0 end, SelectOption = nothing,
        }
        C_Timer = {After = nothing}
        GetQuestID = function() return state.quest end
        SOUNDKIT = {}
    else
        for name, f in pairs(C) do _G[name] = f end
        GetAddOnEnableState = nil
        GetGossipText = function() return state.text end
        if interface == 11200 then
            GetGossipActiveQuests, GetGossipAvailableQuests = nothing, nothing
        else
            GetNumGossipActiveQuests = function() return 0 end
            GetNumGossipAvailableQuests = GetNumGossipActiveQuests
        end
        GetGossipOptions, StopMusic = nothing, nothing
        SelectGossipOption, QuestLog_Update, AbandonQuest = nothing, nothing, nothing
        GetQuestLogTitle = nothing
        hooksecurefunc = nil
    end
    GetBuildInfo = function() return "test", "1", "today", interface end
    if interface == 11200 then
        GetBuildInfo = function() return "1.12.1", "5875", "today" end
    end
    if interface ~= 11200 then
        UnitGUID = function(unit) if unit == "npc" then return state.guid end end
        if project then strsplit = function(separator, text, limit)
            local parts, from = {}, 1
            while not limit or #parts < limit - 1 do
                local a, b = string.find(text, separator, from, true)
                if not a then break end
                parts[#parts + 1] = string.sub(text, from, a - 1)
                from = b + 1
            end
            parts[#parts + 1] = string.sub(text, from)
            return unpack(parts)
        end end
    end
    if project then hooksecurefunc = nothing end
    _G.format, getn, print = string.format, table.getn, nothing
    UnitName = function(unit)
        if unit == "player" then return "Playername" end
        if unit == "npc" then return state.name end
    end
    UnitExists = function(unit) return unit == "npc" and state.unit end
    UnitIsPlayer, UnitSex = nothing, function() return 2 end
    GetTitleText = function() return state.title end
    GetQuestText = function() return state.text end
    GetProgressText, GetRewardText, GetGreetingText = GetQuestText, GetQuestText, GetQuestText
    -- With the music muted, the 2.4.3 backport starts a recording without fading first.
    GetCVar = function(name) return name == "Sound_MusicVolume" and "0" or "1" end
    SetCVar, StopSound = nothing, nothing
    PlaySoundFile = function(path)
        -- The 2.4.3 backport stops a recording by playing silence from the player's folder.
        if not string.find(path, "\\AI_VoiceOver\\", 1, true) then played = path end
        return true, 1
    end
    PlayMusic = PlaySoundFile
    CreateFrame = new_widget
    for _, name in ipairs({"UIParent", "GameTooltip", "DEFAULT_CHAT_FRAME", "QuestFrame",
                           "GossipFrame", "QuestLogFrame"}) do _G[name] = new_widget() end
    StaticPopupDialogs, StaticPopup_Show, OKAY = {}, nothing, "OK"
    RED_FONT_COLOR_CODE = ""

    local libraries = {
        ["AceAddon-3.0"] = {NewAddon = function()
            return {
                RegisterEvent = function(_, event) registered[event] = true end,
                ScheduleTimer = function() return 1 end, CancelTimer = nothing,
            }
        end},
        ["AceDB-3.0"] = {New = function(_, _, defaults)
            defaults.RegisterCallback = nothing
            return defaults
        end},
    }
    LibStub = setmetatable({}, {__call = function(_, name)
        return libraries[name] or new_widget()
    end})

    for i = 1, #sources, 2 do
        local chunk = assert(loadstring(sources[i + 1], "@" .. sources[i]))
        chunk()
        if sources[i] == "Environment.lua" then
            for _, name in ipairs({"Options", "SoundQueueUI", "QuestOverlayUI"}) do
                VoiceOver[name] = setmetatable({}, {__index = function() return nothing end})
            end
            VoiceOver.SoundQueueUI.frame = new_widget()
            VoiceOver.SoundQueueUI.frame.portrait = new_widget()
        end
    end
    VoiceOver.Addon:OnInitialize()
    for _, name in ipairs(order) do
        if not addons[name].metadata["X-VoiceOver-DataModule-Version"] then C.LoadAddOn(name) end
    end
end

function test_event(event, quest, title, text, name, guid, is_unit)
    if not registered[event] then return "unplayed" end
    state = {quest = quest, title = title, text = text, name = name, guid = guid, unit = is_unit}
    played = nil
    VoiceOver.SoundQueue.sounds = {}
    VoiceOver.Addon[event](VoiceOver.Addon)
    return played and "played" or "silent", played
end
"""

_EVENTS = {
    "accept": "QUEST_DETAIL", "progress": "QUEST_PROGRESS", "complete": "QUEST_COMPLETE",
    "gossip": "GOSSIP_SHOW",
}


@dataclass(slots=True)
class PlayerProbeReport:
    """What the player did when it was asked for every line."""

    player_version: str
    interface_matches: bool
    checked: int = 0
    played: int = 0
    unplayed_events: dict[str, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.interface_matches and not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_version": self.player_version,
            "interface_matches": self.interface_matches,
            "checked": self.checked,
            "played": self.played,
            "unplayed_events": dict(self.unplayed_events),
            "problems": list(self.problems),
            "passed": self.passed,
        }


def _find(root: Path, relative: str) -> Path | None:
    """Resolve a path of the addon as Windows does, without leaving its folder."""
    current = root
    for part in re.split(r"[\\/]+", relative.strip()):
        if part in ("", "."):
            continue
        if part == ".." or not current.is_dir():
            return None
        current = next(
            (p for p in current.iterdir() if p.name.lower() == part.lower()), current / part
        )
    return current if current.is_file() and not current.is_symlink() else None


def _read_toc(path: Path) -> tuple[dict[str, str], list[str]]:
    metadata: dict[str, str] = {}
    files = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        tag = re.match(r"##\s*([^:]+?)\s*:\s*(.*?)\s*$", line)
        if tag:
            metadata[tag[1]] = tag[2]
        elif line.strip() and not line.startswith("#"):
            files.append(line.strip().replace("\\", "/"))
    return metadata, files


def _lua_files(root: Path, listed: list[str], depth: int = 0) -> list[Path]:
    """List the Lua files that a TOC or XML file loads, in order."""
    result: list[Path] = []
    for name in listed:
        parts = [part.lower() for part in name.replace("\\", "/").split("/")]
        if "libs" in parts or parts[-1] == "embeds.xml":
            continue
        path = _find(root, name)
        if path is None or depth > 8:
            raise RemakerError(f"The player's file list names a missing file: {name}")
        inside = path.relative_to(root).parts
        if path.suffix.lower() == ".lua":
            result.append(path)
        elif path.suffix.lower() == ".xml":
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
            folder = "/".join(inside[:-1])
            children = [
                f"{folder}/{child}"
                for child in re.findall(r"<(?:Include|Script)\s+file=\"([^\"]+)\"", text)
            ]
            result += _lua_files(root, children, depth + 1)
    return result


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _legacy_quests(table: Any) -> dict[int, tuple[str, str | None, str]]:
    """Return a title, speaker and text for which the player should find each quest."""
    found: dict[int, tuple[str, str | None, str]] = {}
    for title, by_name in table.items():
        if isinstance(by_name, int):
            found[by_name] = (title, None, "")
            continue
        for name, by_text in by_name.items():
            if isinstance(by_text, int):
                found[by_text] = (title, name, "")
            else:
                found.update({quest: (title, name, text) for text, quest in by_text.items()})
    return found


def find_player(path: Path | str) -> Path:
    """Accept the `AI_VoiceOver` folder itself or the AddOns folder around it."""
    root = Path(path)
    if (root / PLAYER_FOLDER).is_dir():
        root = root / PLAYER_FOLDER
    if root.name != PLAYER_FOLDER or not any(root.glob(f"{PLAYER_FOLDER}*.toc")):
        raise RemakerError(f"No {PLAYER_FOLDER} addon folder found: {path}")
    return root.resolve()


def probe_player(
    staging_dir: Path | str,
    player_dir: Path | str,
    *,
    companions: Sequence[Path] | None = None,
) -> PlayerProbeReport:
    """Load the build's modules into the player and raise one game event per line.

    Pass the `AI_VoiceOver` folder of the release, or the AddOns folder around it. Addons in
    that folder that extend the player load as well, unless `companions` lists them. The build
    must have passed validation, because its Lua runs here too.
    """
    try:
        from lupa.lua51 import LuaRuntime
    except ImportError as exc:
        raise RemakerError(
            "This check needs the optional lupa package: pip install lupa"
        ) from exc

    player = find_player(player_dir)
    if companions is None:
        companions = _companions(player)
    modules = module_dirs(Path(staging_dir))
    flavor = GameFlavor(load_manifest(modules[0])["game_flavor"])
    client = _CLIENTS[flavor]
    toc = next(
        (p for suffix in client.tocs if (p := _find(player, f"{PLAYER_FOLDER}{suffix}.toc"))),
        None,
    )
    if toc is None:
        raise RemakerError(f"{PLAYER_FOLDER} has no TOC file for {flavor.value}")
    metadata, listed = _read_toc(toc)
    numbers = re.findall(r"\d+", metadata.get("Interface", ""))
    report = PlayerProbeReport(
        player_version=metadata.get("Version", "unknown"),
        interface_matches=str(client.interface) in numbers,
    )
    if not report.interface_matches:
        report.problems.append(
            f"{toc.name} is made for interface {', '.join(numbers) or 'unknown'}, "
            f"but this client has {client.interface} and would not load it"
        )

    lua = LuaRuntime(
        register_eval=False, register_builtins=False, max_memory=_MEMORY_LIMIT,
        attribute_filter=_no_attributes,
    )
    lua.execute(_GAME)
    game = lua.globals()
    start, add_addon, fire = game.test_start, game.test_addon, game.test_event
    game.test_start = game.test_addon = game.test_event = None

    def flat(pairs: Any) -> Any:
        return lua.table_from([value for pair in pairs for value in pair])

    lookups = []
    for module in modules:
        tags, files = _read_toc(module / f"{module.name}.toc")
        add_addon(
            module.name, flat(tags.items()), flat((f, _source(module / f)) for f in files)
        )
        lookups.append(next(iter(
            parse_lua_assignments(_source(module / "generated/lookup-data.lua")).values()
        )))
    for folder in companions:
        tags, files = _read_toc(folder / f"{folder.name}.toc")
        if str(client.interface) not in re.findall(r"\d+", tags.get("Interface", "")):
            continue
        add_addon(
            folder.name, flat(tags.items()), flat((f, _source(folder / f)) for f in files)
        )
    try:
        start(client.interface, client.project, flat(
            (path.relative_to(player).as_posix(), _source(path))
            for path in _lua_files(player, listed) if path.name.lower() not in _WINDOW_FILES
        ))
    except Exception as exc:
        report.problems.append(f"The player stops while starting: {_first_line(exc)}")
        return report

    unplayed: Counter[str] = Counter()
    for module, lookup in zip(modules, lookups, strict=True):
        for request, expected in _requests(lookup, client):
            report.checked += 1
            event = request[0]
            label = expected.rsplit("/", 1)[-1]
            try:
                outcome, path = _pair(fire(_EVENTS[event], *request[1:]))
            except Exception as exc:
                report.problems.append(f"{label}: the player fails: {_first_line(exc)}")
                continue
            wanted = f"Interface\\AddOns\\{module.name}\\{expected}".replace("/", "\\")
            if outcome == "unplayed":
                unplayed[event] += 1
            elif path == wanted and (module / expected).is_file():
                report.played += 1
            elif path is None:
                report.problems.append(f"{label}: the player finds no recording")
            else:
                report.problems.append(f"{label}: the player plays {path} instead")
    report.unplayed_events = dict(sorted(unplayed.items()))
    return report


def _companions(player: Path) -> list[Path]:
    """Find installed addons that extend the player without being data modules."""
    found = []
    for toc in sorted(player.parent.glob("*/*.toc")):
        if toc.stem != toc.parent.name or toc.parent == player:
            continue
        tags, _files = _read_toc(toc)
        needs = (tags.get("RequiredDeps") or tags.get("Dependencies") or "").split(",")
        if PLAYER_FOLDER in (n.strip() for n in needs) and not any("DataModule" in t for t in tags):
            found.append(toc.parent)
    return found


def _pair(result: Any) -> tuple[str, str | None]:
    return result if isinstance(result, tuple) else (result, None)


def _no_attributes(_obj: Any, _name: Any, _is_setting: bool) -> Any:
    raise AttributeError("Lua code has no access to Python objects")


def _first_line(exc: Exception) -> str:
    return str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__


def _requests(lookup: dict[str, Any], client: _Client) -> list[tuple[tuple, str]]:
    """Return the event arguments and the expected file for every line of a module."""
    player = lookup["player"]
    names = {
        "creature": player["NPCNameLookupByNPCID"],
        "gameobject": player["ObjectNameLookupByObjectID"],
        "item": player["ItemNameLookupByItemID"],
    }
    legacy = {
        event: _legacy_quests(player["QuestIDLookup"][event]) if client.project is None else {}
        for event in ("accept", "progress", "complete")
    }
    texts = {
        (entity_type, speaker, sound): text
        for entity_type, index in (("creature", "NPC"), ("gameobject", "Object"))
        for speaker, lines in player[f"GossipLookupBy{index}ID"].items()
        for text, sound in lines.items()
    }
    requests = []
    for row in (*lookup["quests"].values(), *lookup["gossip"].values()):
        kind, speaker, event = row["entity_type"], row["entity_id"], row["content_type"]
        name = names[kind].get(speaker, "Unnamed")
        guid = None
        if client.guid:
            guid_type = _GUID_TYPES[kind][client.project is None]
            guid = client.guid % (guid_type, speaker)
        if event == "gossip":
            title, text = None, texts[kind, speaker, row["sound_id"]]
        else:
            title, quest_name, text = legacy[event].get(row["quest_id"], ("Quest", None, ""))
            name = quest_name or name
        requests.append((
            (
                event, row.get("quest_id"), title, displayed_text(text, 0), name, guid,
                kind == "creature",
            ),
            row["path"],
        ))
    return requests


__all__ = ["PLAYER_FOLDER", "PlayerProbeReport", "find_player", "probe_player"]
