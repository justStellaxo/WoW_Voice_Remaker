# Original Synthetic Vertical-Slice Corpus Fixtures

## Provenance and Content Policy Attestation

All files in `fixtures/vertical_slice/` are **100% original synthetic fantasy test data** authored specifically for model-free development and CI testing of **WOW Voice Remaker**.

- **Zero Blizzard IP:** No World of Warcraft quest text, NPC names, place names, faction names, item names, or extracted game databases are included.
- **Redistributable Test Data:** Every NPC, settlement, artifact, dialogue line, and Lua/JSON capture in this directory is freshly invented under the fictional setting of the *Sunreach Marches* (*Osthaven*, *Kaelthar*, *Veylshade*, *Drakmoor*, *Zulveth*, *Frostspire*, *Saltwind Cove*, *Cinderhollow*).
- **Rights Separation Demonstration:** The CMaNGOS-shaped JSON fixture explicitly demonstrates the license/copyright separation note documented in `docs/DATA_SOURCES.md` and `docs/CONTENT_POLICY.md`.

## Fixture Inventory

| File | Format / Adapter | Purpose |
| --- | --- | --- |
| `voiceover_sample.csv` | `voiceover_csv` | 20 original NPCs across 8 fantasy archetypes and 200 original utterances (`accept`, `progress`, `complete`, `gossip`). Exercises dynamic tokens (`$N`, `$C`, `$R`, `$G...:...;`, `$B`, plus unsupported test tokens), formatting/link/texture markup (`|c...|r`, `|Hitem:...|h`, `|T...|t`), currencies, quantities, Roman numerals, abbreviations, short 2–5 word greetings, 40+ word narrations, identical text spoken by two distinct NPCs, and narrator/display-model edge cases. |
| `cmangos_extract_sample.json` | `cmangos_extract` | Overlapping subset with 2 intentional cross-source conflicts (NPC `1001` `subname` and Quest `9101` `accept` text), 1 exact duplicate quest line (`9102` `accept`), non-conflicting field enrichment (`rank`), new creatures (`1021`, `1022`), new quests, gossip, and scripted speech. |
| `questie_supplement_sample.lua` | `questie_lua` | Pure Lua table literal supplement containing entity corrections (`1004` subname & `display_id` conflict, `1019` matching metadata, `1023` new NPC), standalone `displayOverrides` (`1013` override conflict), and quest-chain links. |
| `savedvariables_sample.lua` | `savedvariables_lua` | Simulated WoW `VoiceOverDiscoveryDB` SavedVariables Lua capture recording local in-game dialogue discoveries (`gossip`, `accept`, `complete`, `item`, `object`) with explicit server, client version, build number, and timestamp provenance. |
| `display_model_map.json` | Versioned display-model map | Synthetic `display_id -> {race, sex}` mapping (`classic_era_synthetic_v1`) used to test versioned race/sex resolution for NPCs lacking direct race/sex columns (e.g., NPC `1019` and NPC `1024`). |
