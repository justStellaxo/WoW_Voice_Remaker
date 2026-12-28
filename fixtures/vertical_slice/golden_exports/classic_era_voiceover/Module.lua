-- VoiceOver data module v1. The preceding files contain all dialogue data.
local lookup = AI_VoiceOverData_Classic_Lookup
local durations = AI_VoiceOverData_Classic_SoundLengths
local addon = lookup.player
local paths = {}
local seconds = {}

local function bind(key, row)
    paths[key] = string.gsub(row.path, "/", "\\")
    seconds[key] = durations[row.sound_id]
end

for _, row in pairs(lookup.quests) do
    bind(string.format("%d-%s", row.quest_id, row.content_type), row)
end
for _, row in pairs(lookup.gossip) do
    bind(row.sound_id, row)
end

addon.SoundLengthLookupByFileName = seconds
function addon:GetSoundPath(key)
    return paths[key]
end

VoiceOver.DataModules:Register("AI_VoiceOverData_Classic", addon)
