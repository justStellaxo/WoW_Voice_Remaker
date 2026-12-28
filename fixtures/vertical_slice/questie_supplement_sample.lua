--[[
  100% Original Synthetic QuestieDB-Shaped Supplement Fixture
  Zero Blizzard IP. Used to test bounded pure-Python Lua literal parsing,
  entity metadata reconciliation, conflict preservation, and display_id overrides.
]]

QuestieSupplementDB = {
    meta = {
        schemaVersion = 1,
        revision = "questie-synthetic-2026.12",
        gameFlavor = "classic_era",
        locale = "enUS",
        licenseNotes = "100% original synthetic Questie-shaped supplement fixture.",
    },

    -- Entity corrections reconciled against the dialogue corpus
    npcCorrections = {
        [1004] = {
            name = "Archivist Lyra Dawnweaver",
            subname = "Chief Keeper of Chronicles",
            entity_type = "creature",
            display_id = 30104,
            race = "elf",
            sex = "female",
            faction = "Ashen Conclave",
            zones = { "Kaelthar", "Veylshade" },
            notes = [[Community correction noting senior rank and alternate archive attire display model.]],
        },
        [1019] = {
            name = "Hearthkeeper Helga Flintbraid",
            subname = "Kiln Overseer",
            entity_type = "creature",
            display_id = 30019,
            faction = "Deepforge Compact",
            zones = { "Frostspire" },
        },
        [1023] = {
            name = "Warden Merrick Oakshield",
            subname = "Bridge Watch",
            entity_type = "creature",
            display_id = 30023,
            race = "human",
            sex = "male",
            faction = "Sunreach Watch",
            zones = { "Osthaven" },
            questChains = { 9101, 9102 },
        },
    },

    -- Standalone display_id overrides (supplement-only; does not require full narrative biography)
    displayOverrides = {
        [1013] = 30113, -- Tinker Fizwick Gearspark updated goggles model
        [1019] = 30019, -- Confirms Helga Flintbraid display model
    },

    -- Quest-to-entity relational metadata
    questLinks = {
        [9101] = {
            startedBy = { 1001 },
            finishedBy = { 1001 },
            zone = "Osthaven",
            repeatable = false,
        },
        [9110] = {
            startedBy = { 1004 },
            finishedBy = { 1004 },
            zone = "Kaelthar",
            repeatable = false,
        },
        [9137] = {
            startedBy = { 1013 },
            finishedBy = { 1013 },
            zone = "Osthaven",
            repeatable = true,
        },
    },
}
