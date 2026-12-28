-- VoiceOver 1.4.5 maps the old gossip functions to C_GossipInfo on every modern client except
-- TBC Anniversary, where opening a gossip window therefore ends in an error. The names are set
-- in the player's own environment and only where they are missing.
local names = {
    GetGossipText = "GetText",
    GetNumGossipActiveQuests = "GetNumActiveQuests",
    GetNumGossipAvailableQuests = "GetNumAvailableQuests",
}
if VoiceOver and C_GossipInfo then
    for old, new in pairs(names) do
        if not VoiceOver[old] then
            VoiceOver[old] = C_GossipInfo[new]
        end
    end
end
