-- Writes the texts a player opens to VoiceOverDiscoveryDB for a later local import.
-- It only reads what the game already shows. It never acts in the game or sends anything.

local MAX_ALTERNATES = 5
local IMPORT_HINT = 20000

local _, build, _, interface = GetBuildInfo()
local db, active
local books = {}

-- Return one result of a game function, or nil if it is missing, fails or is secret.
-- This client can hide unit names and IDs. Such values must not be compared or stored.
local function read(func, position, ...)
    if type(func) ~= "function" then return nil end
    local results = {pcall(func, ...)}
    if not results[1] then return nil end
    local value = results[position + 1]
    if type(issecretvalue) == "function" and issecretvalue(value) then return nil end
    return value
end

local function read_text(func, position, ...)
    local value = read(func, position, ...)
    if type(value) == "string" and string.find(value, "%S") then return value end
end

-- Any byte of an accented letter counts as part of a word.
local function is_letter(byte)
    return byte and (byte >= 128 or string.find(string.char(byte), "%w") ~= nil)
end

local function replace_word(text, word, token)
    if not word or word == "" then return text end
    local parts, from, search = {}, 1, 1
    while true do
        local first, last = string.find(text, word, search, true)
        if not first then break end
        if is_letter(string.byte(text, first - 1)) or is_letter(string.byte(text, last + 1)) then
            search = first + 1
        else
            parts[#parts + 1] = string.sub(text, from, first - 1) .. token
            from, search = last + 1, last + 1
        end
    end
    return table.concat(parts) .. string.sub(text, from)
end

-- The game fills in the name, class and race of the character before an addon sees a text.
local function neutral_text(text)
    text = string.gsub(text, "\r\n?", "\n")
    text = replace_word(text, read_text(UnitName, 1, "player"), "$N")
    local class = read_text(UnitClass, 1, "player")
    local race = read_text(UnitRace, 1, "player")
    local race_file = read_text(UnitRace, 2, "player")
    local words = {{class, "$C", "$c"}, {race, "$R", "$r"}}
    if race and race_file and string.find(race_file, "Skyborne", 1, true) then
        -- Texts use only the last word of "Windshaper Skyborne".
        words[3] = {string.match(race, "(%S+)$"), "$R", "$r"}
    end
    for _, entry in ipairs(words) do
        local word = entry[1]
        if word then
            text = replace_word(text, word, entry[2])
            text = replace_word(text, string.lower(word), entry[3])
        end
    end
    return text
end

local GUID_TYPES = {
    Creature = "creature", Vehicle = "creature", Pet = "creature", GameObject = "gameobject",
    Item = "item",
}

local function current_unit()
    for _, unit in ipairs({"questnpc", "npc"}) do
        if read(UnitGUID, 1, unit) then return unit end
    end
end

local function add_once(list, value)
    if not value then return end
    for _, known in ipairs(list) do
        if known == value then return end
    end
    list[#list + 1] = value
end

local model
local function read_display_id(unit, npc)
    if npc.displayId or type(CreateFrame) ~= "function" then return end
    if not model then
        model = read(CreateFrame, 1, "PlayerModel")
        if not model then return end
    end
    local function store()
        local id = read(model.GetDisplayInfo, 1, model)
        if type(id) == "number" and id > 0 then npc.displayId = id end
    end
    read(model.SetScript, 1, model, "OnModelLoaded", store)
    read(model.SetUnit, 1, model, unit)
    store()
end

-- Return the type and ID of the speaker, or nil and the reason.
local function speaker(item_id)
    if type(item_id) == "number" and item_id > 0 then
        local name = C_Item and read_text(C_Item.GetItemNameByID, 1, item_id)
        return "item", item_id, name
    end
    local unit = current_unit()
    if not unit then return nil, "no readable speaker ID" end
    local guid = read_text(UnitGUID, 1, unit)
    local kind, rest = string.match(guid or "", "^(%a+)%-(.+)$")
    local entity_type = GUID_TYPES[kind or ""]
    if not entity_type then return nil, "speaker is not an NPC, object or item" end
    local id = tonumber(string.match(rest, "^%d+%-%d+%-%d+%-%d+%-(%d+)"))
    if not id then return nil, "no readable speaker ID" end
    return entity_type, id, read_text(UnitName, 1, unit), unit
end

local function save_speaker(entity_type, id, name, unit)
    local key = entity_type .. ":" .. id
    local npc = db.npcs[key]
    if not npc then
        if not name then return end
        npc = {entityType = entity_type, entityId = id, zones = {}, subzones = {}, mapIds = {}}
        db.npcs[key] = npc
    end
    npc.name = name or npc.name
    npc.clientBuild = build
    add_once(npc.zones, read_text(GetRealZoneText, 1) or read_text(GetZoneText, 1))
    add_once(npc.subzones, read_text(GetSubZoneText, 1))
    add_once(npc.mapIds, C_Map and read(C_Map.GetBestMapForUnit, 1, "player"))
    if entity_type ~= "creature" or not unit then return end
    local sex = read(UnitSex, 1, unit)
    npc.sex = sex == 2 and "male" or sex == 3 and "female" or npc.sex
    npc.race = read_text(UnitRace, 1, unit) or npc.race
    npc.raceFile = read_text(UnitRace, 2, unit) or npc.raceFile
    npc.creatureType = read_text(UnitCreatureType, 1, unit) or npc.creatureType
    npc.creatureTypeId = read(UnitCreatureType, 2, unit) or npc.creatureTypeId
    npc.faction = read_text(UnitFactionGroup, 1, unit) or npc.faction
    read_display_id(unit, npc)
end

local function save_line(key, line)
    local known = db.utterances[key]
    if known and known.clientBuild == build then
        if known.text ~= line.text then
            -- The same quest can read differently for another character.
            known.otherTexts = known.otherTexts or {}
            if #known.otherTexts < MAX_ALTERNATES then add_once(known.otherTexts, line.text) end
        end
        return
    end
    line.clientBuild = build
    line.zone = read_text(GetRealZoneText, 1) or read_text(GetZoneText, 1)
    line.subzone = read_text(GetSubZoneText, 1)
    db.utterances[key] = line
    if not known then db.meta.lineCount = (db.meta.lineCount or 0) + 1 end
end

local function save_unidentified(line, reason)
    for _, known in ipairs(db.unidentified) do
        if known.text == line.text then return end
    end
    line.reason, line.clientBuild = reason, build
    db.unidentified[#db.unidentified + 1] = line
end

local function capture(content_type, text, quest_id, item_id)
    if not text then return end
    text = neutral_text(text)
    local line = {contentType = content_type, text = text}
    if content_type ~= "gossip" then
        if type(quest_id) ~= "number" or quest_id <= 0 then return end
        line.questId = quest_id
        line.questTitle = read_text(GetTitleText, 1)
    end
    local entity_type, id, name, unit = speaker(item_id)
    if not entity_type then return save_unidentified(line, id) end
    save_speaker(entity_type, id, name, unit)
    line.entityType, line.entityId = entity_type, id
    local who = entity_type .. ":" .. id
    save_line(content_type .. ":" .. (line.questId or text) .. ":" .. who, line)
end

local function quest_id() return read(GetQuestID, 1) end

local handlers = {}
function handlers.QUEST_DETAIL(item_id)
    capture("accept", read_text(GetQuestText, 1), quest_id(), item_id)
end
function handlers.QUEST_PROGRESS()
    capture("progress", read_text(GetProgressText, 1), quest_id())
end
function handlers.QUEST_COMPLETE()
    capture("complete", read_text(GetRewardText, 1), quest_id())
end
function handlers.QUEST_GREETING() capture("gossip", read_text(GetGreetingText, 1)) end
function handlers.GOSSIP_SHOW()
    capture("gossip", read_text(C_GossipInfo and C_GossipInfo.GetText or GetGossipText, 1))
end

-- Books, letters and inscriptions arrive one page at a time.
function handlers.ITEM_TEXT_READY()
    -- Texts written by players are private.
    if type(ItemTextGetCreator) ~= "function" then return end
    local ok, creator = pcall(ItemTextGetCreator)
    if not ok or type(creator) ~= "nil" then return end
    local text, title = read_text(ItemTextGetText, 1), read_text(ItemTextGetItem, 1)
    if not text or not title then return end
    if string.find(text, "^%s*<[Hh][Tt][Mm][Ll]") then
        text = string.gsub(string.gsub(text, "<[^>]*>", "\n"), "%s*\n%s*", "\n")
        text = string.match(text, "^%s*(.-)%s*$")
    end
    local item = C_Item and read(C_Item.GetItemInfoInstant, 1, title)
    local entity_type, id, name, unit
    if type(item) == "number" then
        entity_type, id, name = "item", item, title
    else
        entity_type, id, name, unit = speaker()
        -- A window opened earlier can leave its NPC behind. It did not write this book.
        if entity_type ~= "gameobject" or name ~= title then
            entity_type, id = nil, "no ID for this book or object"
        end
    end
    local key = (entity_type or "unknown") .. ":" .. (entity_type and id or title)
    local pages = books[key] or {}
    books[key] = pages
    pages[read(ItemTextGetPage, 1) or 1] = neutral_text(text)
    local whole = {}
    for page = 1, 500 do
        if not pages[page] then break end
        whole[page] = pages[page]
    end
    -- Wait for the last page, so that a partly read book does not look complete.
    if #whole == 0 or read(ItemTextHasNextPage, 1) then return end
    local content_type = entity_type == "gameobject" and "object" or "item"
    local line = {
        contentType = content_type, text = table.concat(whole, "\n\n"), title = title,
        pageCount = #whole,
    }
    if not entity_type then return save_unidentified(line, id) end
    save_speaker(entity_type, id, name, unit)
    line.entityType, line.entityId = entity_type, id
    line.sourceIdentifier = content_type .. ":" .. id
    save_line(key, line)
end

local function say(message)
    if DEFAULT_CHAT_FRAME then DEFAULT_CHAT_FRAME:AddMessage("WVR Capture: " .. message) end
end

local function start()
    local locale = GetLocale()
    if type(VoiceOverDiscoveryDB) ~= "table" then VoiceOverDiscoveryDB = {} end
    db = VoiceOverDiscoveryDB
    db.meta = db.meta or {}
    for _, name in ipairs({"npcs", "utterances", "unidentified"}) do db[name] = db[name] or {} end
    if db.meta.locale and db.meta.locale ~= locale then
        say("The saved texts are in " .. db.meta.locale .. ". Import and remove them first.")
        return
    end
    local meta = db.meta
    meta.schemaVersion, meta.locale, meta.addonVersion = 1, locale, "1.0"
    meta.gameFlavor = interface >= 16000 and interface < 17000 and "wow_forever" or nil
    meta.clientVersion, meta.clientBuild = GetBuildInfo()
    meta.capturedAt = date and date("!%Y-%m-%dT%H:%M:%SZ") or nil
    active = true
    if (meta.lineCount or 0) >= IMPORT_HINT then
        say("There are many saved texts. Import them and remove the saved file.")
    end
end

local frame = CreateFrame("Frame")
frame:RegisterEvent("ADDON_LOADED")
for event in pairs(handlers) do pcall(frame.RegisterEvent, frame, event) end
frame:SetScript("OnEvent", function(_, event, argument)
    if event == "ADDON_LOADED" then
        if argument == "WVR_Capture" then start() end
    elseif active then
        handlers[event](argument)
    end
end)

SLASH_WVRCAPTURE1 = "/wvrcapture"
SlashCmdList = SlashCmdList or {}
SlashCmdList.WVRCAPTURE = function()
    if not active then return say("Not recording.") end
    say(string.format("%d texts saved, %d without a readable speaker. Log out or type /reload "
        .. "to write the file.", db.meta.lineCount or 0, #db.unidentified))
end
