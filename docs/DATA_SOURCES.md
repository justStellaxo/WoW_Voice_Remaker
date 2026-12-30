# Corpus and data sources

## Source policy

The application imports explicit, pinned snapshots. A source update is a new revision, not an invisible overwrite. Every import stores the upstream location, commit/release, file hashes, locale, game build family, license notes, and import report.

The repository does not bundle third-party game databases. Users obtain and import them according to their terms.

## Initial sources

### Original VoiceOver project

`mrthinger/wow-voiceover` is the primary compatibility reference. Its dialogue records include source role, quest ID, text, display race/sex, speaker name/type/ID, derived voice name, cleaned text, and stable hashes. It also generates quest/gossip audio paths, lookup tables, and sound-length tables.

The importer should accept its CSV/SQL-derived exports without requiring ElevenLabs or its Docker database.

### TBC/WotLK VoiceOver expansion

`carevass/wow-voiceover-tbc-wotlk` provides TBC/WotLK corpus and addon-generation experience. Its XTTS and RVC dependencies are not inherited by the canonical corpus layer.

### CMaNGOS databases

Classic DB and TBC DB provide versioned world data suitable for extraction into a canonical snapshot. Relevant data includes quests, request/reward text, creature templates, gossip, locale tables, quest relations, factions, zones, models, scripted text, and game objects.

The JSON extract holds `creatures`, `gameobjects`, `items`, `quests`, `gossip` and `scripted_texts`. List items that start a quest under `items` so the player can show their names. A speaker that no source names stays unnamed in the exported pack.

CMaNGOS notes that Blizzard-copyrighted material within its database is not granted under the database project's GPL. Import capability therefore does not imply permission to redistribute the resulting corpus or audio.

### QuestieDB

QuestieDB is a useful source of entity mappings and community corrections across Classic flavors. It must be reconciled with the dialogue source rather than assumed to contain every narrative field required for voice generation.

### SavedVariables discovery

`addons/WVR_Capture` is a small addon for World of Warcraft: Forever. The game
receives quest and gossip texts from the server, so they are not in its files. The
addon saves the texts that you open yourself.

1. Copy the folder `WVR_Capture` to `World of Warcraft/_forever_/Interface/AddOns`
   and restart the game.
2. Play as usual. The addon saves quest texts, gossip, greetings, books and
   inscriptions. `/wvrcapture` shows how many texts it has.
3. Log out or type `/reload`. The game then writes
   `_forever_/WTF/Account/<account>/SavedVariables/WVR_Capture.lua`.
4. Import a copy of that file into a project for Forever with the source type
   `savedvariables_lua`.

For each speaker it saves the ID, name, sex, race, creature type, faction, display
ID, zones and subzones, where the client reveals them. It does not act in the game
and sends nothing. It leaves out letters written by players, shared quests from
players and the realm name.

Know these limits before you use a capture:

- **Not tested in the real game.** The tests use a simulated client.
- The game fills in the name, class and race of your character. The addon turns them
  back into `$N`, `$C` and `$R`, but cannot know if a text always contains that word.
  A character with an unusual name avoids most mistakes. Review texts with
  placeholders.
- Wording that depends on the sex of your character is saved as you saw it. If you
  see other wordings later, they are kept as `otherTexts` with the first one.
- The client can hide the ID or name of a unit. Such texts are saved under
  `unidentified` and skipped by the import, with a warning.
- Few NPCs report a race. The display ID can supply it through a
  display model map.
- A book counts once you have seen its last page.
- One file holds one language. After about 20,000 texts, import and remove it.

Captured texts belong to the game's publisher. Keep them out of this repository, and
do not share them without permission.

The desktop importer:

1. Reads a copied or user-selected SavedVariables file.
2. Shows new and conflicting records.
3. Requires explicit import.
4. Marks server/client/build provenance.
5. Never uploads it automatically.

### Public text collections for Forever

The Forever client does not contain quest texts, but two public projects collect them:

- [`rusty-key/spoken-wow`](https://github.com/rusty-key/spoken-wow): quest and gossip
  lines with the race and sex of each speaker. Its code is under the MIT license.
- [`JIVESCORP/eg-link-output-wowf`](https://github.com/JIVESCORP/eg-link-output-wowf):
  texts and positions reported by players, under CC BY 4.0. Credit: Data from
  Efficient Games.

On 2026-12-29 they gave 21,965 lines by 3,446 speakers. We merged them into the format
that the `cmangos_extract` source type reads. That conversion is not part of this
repository. The licenses cover the collections. The texts still belong to the game's
publisher, so the rules for captured texts apply here as well.

## Reuse lines of another game version

Many lines are the same in two game versions. If both are in one project, work that is
already approved can be reused. For example, import Classic Era into a Forever project:

```bash
wow-voice-remaker corpus apply --project <folder> --adapter voiceover_csv --path <file> --flavor classic_era
wow-voice-remaker corpus carry-over --project <folder> --from classic_era
wow-voice-remaker corpus carry-over --project <folder> --from classic_era --apply
```

The first `carry-over` only shows what would happen. `--json` lists the old and new
text of every changed line.

- A quest line matches by event, quest ID and speaker ID, a gossip line by speaker ID.
  The words must be the same too. Line breaks do not count, and a captured text may
  show either wording of `$g`.
- Approved scripts are copied with their reviewer. Lines that someone has already
  reviewed in the target version stay as they are.
- Empty race, sex, faction, rank and title fields are filled from the speaker with the
  same ID and name.
- Audio is reused if the speaker has the same approved voice in both versions. Assign
  the voices, then run the command again.

Afterwards, use `text prepare --skip-approved` so that the copied scripts stay, and
`queue build --flavor wow_forever` to render only the lines of one version.

## Canonical entities

### NPC

Required fields:

- game flavor
- entity type and entity ID
- localized name
- locale

Optional factual fields:

- title/subname
- display/model IDs
- race and sex
- faction and rank
- zones and settlements
- profession/class/role facts and age (`role`, `age_band`); they choose among the voices of a culture
- quest-chain associations

Inferred casting fields remain separate from factual fields.

### Utterance

Required fields:

- game flavor and locale
- source type: accept, progress, complete, gossip, scripted speech, item, object, or narrator
- source identifier
- speaker key
- original template text
- source revision

The original template is immutable. A revision contains speech-safe text and the transformation record.

## Reconciliation rules

- IDs are scoped by game flavor; the same numeric ID in different clients is not automatically the same entity.
- Race and sex are stored in one spelling. `Blood Elf`, `BloodElf` and `blood_elf` do not create a conflict.
- Prefer exact locale data to translation.
- Preserve all conflicting values and require a source-priority decision.
- Deduplicate exact source records but not identical words spoken in different contexts.
- Treat display-model-to-race/sex resolution as versioned data.
- Do not infer a unique voice from race/sex alone; use it only as a fallback.

### Resolving conflicts

Studio lists each conflict with the speaker, the event and both values. Choose
a value under Corpus in the app, or use the command line:

```text
wow-voice-remaker corpus conflicts --project <folder>
wow-voice-remaker corpus resolve <conflict-id> --source <source-id> --reviewer <name>
wow-voice-remaker corpus resolve --priority <best-source-id>,<next-source-id>
```

The last form settles every open conflict between the listed sources and is not
available in the app. If the choice changes the text of a line, prepare the text
again. Existing audio for the old text no longer counts.

## Character descriptions

There is no reliable structured canonical biography for every questgiver. The application builds a concise casting brief from factual database fields and, optionally, a constrained LLM inference.

Example structure:

```json
{
  "age_band": "adult",
  "pitch": "low",
  "texture": "rough",
  "pace": "measured",
  "energy": "restrained",
  "accent_family": "fantasy_highland",
  "role": "military_commander",
  "confidence": 0.72,
  "evidence": ["npc.subname", "faction", "quest_topics"]
}
```

Named lore characters may have manually authored overrides. Copying third-party wiki prose into the repository is not the default workflow.

## Dynamic text

WoW templates may contain player name, race, class, sex choices, line breaks, formatting codes, links, quantities, or server substitutions. Each export target defines a policy:

- neutral substitution for strict one-file compatibility
- finite pre-generated variants where the player addon can select them
- omission from pre-generated coverage when rendering would be misleading

The coverage report counts excluded dynamic lines explicitly.

The built-in neutral terms and expansions for amounts, ranks and abbreviations
are English. Other locales retain their own wording and pronunciation rules.
Without localized neutral substitutions, the editor flags unresolved variables
for review. Supply a spoken replacement in Script Review or pass localized
`NeutralSubstitutions` to the Python normalizer. Gender alternatives from the
source remain available under `variant_expand`.

## Coverage reporting

For each source/game flavor/locale, report:

- total records by content type
- records with resolved speakers
- records with factual race/sex
- records with a voice assignment
- speech revisions approved
- renders succeeded, failed, and approved
- conflicts and exclusions
- known unsupported dynamic variables

`corpus coverage` prints these totals. `corpus gaps` shows where work is missing,
grouped by zone, NPC, line type or source (`--by zone|npc|type|source`):

- `speaker` no imported source describes the NPC, so the narrator or an exact
  rule speaks the line
- `voice` no assigned voice, or the assigned voice is not approved
- `script` no approved spoken text for the selected source
- `audio` no approved recording of that text with that voice in the format of
  the default client for the game version

`--missing <kind>`, `--zone`, `--speaker`, `--type` and `--source` narrow the
list. `--lines` prints the incomplete lines. An NPC recorded in several zones
counts in each of them, while the total counts every line once. A line without
a player event, such as a scripted announcement, can have approved audio and
still be missing from an export. The list also shows quest progress lines
without audio, although an export does not need them.

The app offers the same view under Corpus. Lists hold up to 500 entries per
page. The API routes are `/api/corpus/conflicts`, `/api/corpus/conflicts/resolve`,
`/api/corpus/gaps` and `/api/corpus/gaps/lines`.

Claims such as "complete Vanilla" must name the exact snapshot, locale, included content types, and exclusions.
