# Original synthetic Forever corpus fixtures

All names, places and dialogue in this folder were invented for these tests. They
contain no Blizzard text, no database extracts and no third-party assets. Only the
race labels, which the import and the assignment rules have to recognize, refer to
the game.

| File | Adapter | Purpose |
| --- | --- | --- |
| `classic_lines.csv` | `voiceover_csv` | 5 lines for the Classic Era client. Three of them also exist in the capture. |
| `capture_forever.lua` | `savedvariables_lua` | What `addons/WVR_Capture` writes: 13 lines of 9 speakers and one text without a speaker ID. It has Skyborne and creature speakers, a quest that two speakers end, two guards with one name and text, and an item text. |
| `golden_exports/forever_voiceover/` | | The expected module files, without audio and manifest. |

`tests/e2e/test_forever_slice.py` runs these files from import and carry-over to a
validated export and bundle.
