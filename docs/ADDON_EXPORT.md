# VoiceOver addon export

## Initial strategy

Target the established VoiceOver player and generate data modules. Do not fork the player until a required capability cannot be expressed by its current data-module contract.

The [VoiceOver v1 player](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver/DataModules.lua)
discovers modules by their TOC metadata. Each adapter declares `AI_VoiceOver`
as a required dependency, enables on-demand loading and advertises data format
1. Priority 101 lets the selected pack take precedence over the
[Vanilla pack](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOverData_Vanilla/AI_VoiceOverData_Vanilla.toc)
at priority 100. Install one locale per module.

[PLAYER_CONTRACT.md](PLAYER_CONTRACT.md) lists every field the player reads, the player
each client needs, and how to check a build with a local copy of the player.

The TOC loads the two generated data tables first. A fixed `Module.lua`
then registers them and maps the player's filenames to the existing MP3
paths and measured durations. Regenerate exports built before this loader
was added. Existing approved delivery audio can be reused.

### Supported events

- Quest acceptance, progress and completion use a positive quest ID. Only
  one recording can answer a given quest ID and event. An acceptance line
  supplies the quest giver for quest-log playback.
- On the [legacy clients](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver/Compatibility.lua),
  include the original quest title in `title` or `quest_title` in CSV or
  the corresponding field of a nested quest or discovery entry. The player
  uses the title, speaker and text when the client has no quest ID API.
- Creature and game-object gossip and greetings match by ID or by name
  and original text. The generated tables include the original gossip
  strings and names, which must be covered by the pack's rights review.
  Supply a speaker name for legacy clients.
- A line without an addressable event, such as a scripted announcement,
  counts as missing. Only explicitly partial builds may omit it. The same
  applies to a recording that another one would hide, such as the second
  speaker who ends a quest.
- The player never plays quest progress lines. Those without a recording do not
  count as missing and need no partial build. The manifest states their number
  as `unplayed_progress_count` and in the known limitations. Use
  `queue build --skip-progress` to avoid rendering them.

## Export inputs

An export consumes only:

- one target client/player adapter
- one game flavor and locale
- approved utterance revisions
- resolved, approved voice-profile versions
- approved delivery artifacts
- a mastering/encoding preset
- a corpus snapshot selection

It never triggers TTS implicitly. Missing audio makes validation fail or produces an explicitly partial build. Partial builds require at least one eligible line. A delivery mastered for a different preset counts as missing.

## Staging layout

The exact player-compatible names remain adapter-owned. The conceptual layout is:

```text
AI_VoiceOverData_<Flavor>/
  AI_VoiceOverData_<Flavor>.toc
  Module.lua
  generated/
    sounds/
      quests/
      gossip/
    lookup-data.lua
    sound-length-data.lua
    manifest.json
```

`manifest.json` is for desktop/release tooling and is not required to be loaded by WoW.

### Dividing a large pack

A build is one module up to 5000 recordings. Set a lower limit if you need one:

```text
wow-voice-remaker export build --project <folder> --split-clips 5000
wow-voice-remaker export build --project <folder> --split-audio-bytes 500000000
```

The app offers the clip limit under Export. Both limits can be combined. A
pack within the limits stays a single module with its usual name. Otherwise
the build folder holds `AI_VoiceOverData_<Flavor>_P01`, `_P02` and so on, each
with its own TOC, Lua globals, audio and manifest. Up to 99 modules are possible.

The v1 player supports this. `EnumerateAddons` loads every on-demand data
module and `Register` stores each one by its addon name. The lookups then ask
all modules in order of priority and name. Two rules follow from
`GetQuestID`, which legacy clients need to identify a quest:

- A title that leads to a single quest ID ends the search, even if a later
  module has another quest of that title. Quests that share a title therefore
  stay in one module, as do all events of a quest.
- Gossip is merged across modules. All gossip of a speaker stays together. On
  legacy clients, speakers of one name are the same speaker.

Modules fill up in order of quest ID, followed by gossip in order of speaker.
The same recordings and limits always give the same division. New lines can
move later ones to another module, so replace all modules of a pack together.
If one inseparable group exceeds a limit, the build fails and names it.

Dividing a pack keeps individual files and downloads small. It does not reduce
memory use in the game, because the player loads every module at login.

Each manifest records its position and the clip count of the whole build in
`module_set`. Coverage totals and omitted lines describe the whole build, while
`exported_count`, files, voices and models describe the module.

Each audio entry in `files` links to its corpus snapshot, voice profile
and rendering model through `source_id`, `profile_id`, `provider_id`
and `model_revision`. Rebuild older staging folders to add these links.
The existing approved recordings can be reused. Reviewer names and
free-form consent notes stay in the local database. Only plain HTTP(S)
source links without embedded credentials, query strings or fragments
are copied into the pack.

Before sharing, review the public names and identifiers, attribution
and copyright fields, license notes, source links and known limitations.
These fields, game text needed for lookup and audio are part of the ZIP.

## Audio pipeline

1. Provider output is decoded and stored as a lossless master.
2. Leading/trailing silence is trimmed within conservative limits.
3. Short fades prevent clicks.
4. Loudness/peak policy is applied consistently across the pack.
5. Delivery audio is encoded to the exact format tested with the target client.
6. Duration is measured from the encoded artifact.
7. The encoded file is decoded again as a validation step.

Do not assume that a modern client and legacy 1.12/2.4.3 clients share identical format or playback-control behavior.

## Validation

The exporter fails validation when:

- the metadata, load order, fixed loader, table names or player event mappings are inconsistent
- a Lua lookup points to a missing file
- the measured duration or encoded stream differs from the lookup or client preset
- multiple records claim the same incompatible lookup key
- an artifact cannot be decoded
- duration is absent or implausible
- a path differs only by case
- a path escapes the staging directory
- a required TOC/Lua/XML file is missing
- an entry, byte count or digest differs from the manifest
- the manifest disagrees with the chosen adapter or the recorded build
- source, model or approved voice records are missing or unrelated to the audio
- the manifest has ambiguous JSON fields or invalid disclosure and license metadata
- completion counts or the claimed content breakdown differ from the lookup tables
- the module exceeds a configured packaging limit
- a divided build lacks a module, mixes builds, or repeats a quest, title or speaker in two modules

Golden tests compare a small generated module to known-working structures from each supported player version.

## Installation

The GUI detects candidate WoW installations but requires the user to confirm the target. Installation is performed by:

1. Building and validating a staging directory.
2. Preparing a copy on the target volume and a temporary receipt outside AddOns.
3. Backing up the previous module outside AddOns and keeping it locally for rollback.
4. Swapping the new module into place and committing the receipt. A failure during the swap or receipt commit restores the previous module.

The modules of a divided build are swapped together, or not at all. Modules left
from an earlier build of the same pack, divided or not, move to the backup as
well. Otherwise the player would keep using their lines. The receipt lists
all installed and backed up folders.

Development mode may use symlinks only when the user selects it explicitly.

## Packaging

Build separate modules by expansion and locale. Divide a pack further only if a practical limit requires it. A divided build is packaged as a folder with one ZIP per module. Offer all of them together, since each contains different lines.

Every ZIP release includes:

- player compatibility and tested client versions
- locale and corpus snapshot
- coverage report
- generated-audio disclosure
- model/profile provenance summary
- file hashes
- known issues

The code repository and distributable sound packs are separate release artifacts with separate rights reviews.

## Later player enhancements

Potential reasons to add an enhanced player adapter:

- player race/class/name variants
- richer delivery selection
- additional content such as books, items, and scripted NPC speech
- capturing missing lines in the player itself, as `WVR_Capture` does for Forever
- modular on-demand data loading

Backward-compatible data export remains available even if an enhanced player is introduced.
