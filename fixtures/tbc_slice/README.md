# Original synthetic TBC corpus fixtures

All names, places, factions and dialogue in this folder were invented for these
tests. They contain no Blizzard text, no database extracts and no third-party
assets. Only the race labels Blood Elf and Draenei, which the assignment rules
have to recognize, refer to the game.

| File | Adapter | Purpose |
| --- | --- | --- |
| `voiceover_tbc_sample.csv` | `voiceover_csv` | 10 lines from 6 speakers. NPC `1001`, quest `9101` and display model `30001` reuse IDs from `../vertical_slice` with other names, text and races. Race and sex appear in several spellings. Quests `9201` and `9202` share a title. |
| `cmangos_tbc_extract_sample.json` | `cmangos_extract` | Same speakers with 2 real conflicts (subname of NPC `2101`, completion text of quest `9101`), an extra zone and role, a quest started by an item, a further gossip line and a quest giver without a creature record. |
| `display_model_map_tbc.json` | display-model map | Race and sex for TBC models, including IDs with another meaning in the Vanilla map. |
| `pronunciations_tbc.json` | pronunciation import | Invented zone, faction and speaker names, including names with apostrophes. |

`tests/e2e/test_tbc_slice.py` runs these files from import to a validated export
for the TBC Anniversary and 2.4.3 clients.
