# VoiceOver addon export

## Initial strategy

Target the established VoiceOver player and generate data modules. Do not fork the player until a required capability cannot be expressed by its current data-module contract.

The original project produces separate quest and gossip sound paths, lookup tables, and sound-length data. Exact filenames, hash inputs, table names, and TOC loading order will be captured as golden fixtures during Phase 1 rather than reimplemented from memory.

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
  generated/
    sounds/
      quests/
      gossip/
    lookup-data.lua
    sound-length-data.lua
    manifest.json
```

`manifest.json` is for desktop/release tooling and is not required to be loaded by WoW.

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

- a Lua lookup points to a missing file
- multiple records claim the same incompatible lookup key
- an artifact cannot be decoded
- duration is absent or implausible
- a path differs only by case
- a path escapes the staging directory
- a required TOC/Lua/XML file is missing
- an entry, byte count or digest differs from the manifest
- the manifest disagrees with the chosen adapter or the recorded build
- the module exceeds a configured packaging limit

Golden tests compare a small generated module to known-working structures from each supported player version.

## Installation

The GUI detects candidate WoW installations but requires the user to confirm the target. Installation is performed by:

1. Building and validating a staging directory.
2. Preparing a copy on the target volume and a temporary receipt outside AddOns.
3. Backing up the previous module outside AddOns and keeping it locally for rollback.
4. Swapping the new module into place and committing the receipt. A failure during the swap or receipt commit restores the previous module.

Development mode may use symlinks only when the user selects it explicitly.

## Packaging

Build separate modules by expansion and locale. If practical limits require more splitting, prefer stable content partitions such as base/expansion or zone groups rather than arbitrary file counts.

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
- SavedVariables discovery export
- modular on-demand data loading

Backward-compatible data export remains available even if an enhanced player is introduced.
