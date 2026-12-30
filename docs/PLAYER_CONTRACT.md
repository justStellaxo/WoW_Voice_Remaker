# What the VoiceOver player expects

Every export has to work with the [AI VoiceOver](https://github.com/mrthinger/wow-voiceover)
player. This page was written from the code of **version 1.4.5**
([commit 5cf7627](https://github.com/mrthinger/wow-voiceover/tree/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver)).
Check it again when a new version appears. The player is not part of this repository.

## Data module

| Part | What the player reads | What we write |
| --- | --- | --- |
| Folder | The addon name, which must equal the registered name | `AI_VoiceOverData_<client>`, with `_P01` and so on for a divided pack |
| `Interface` | The game refuses a number made for another client | One adapter per client |
| `LoadOnDemand` | `1` lets the player load the module itself | `1` |
| `RequiredDeps` | Needed so that `VoiceOver` exists | `AI_VoiceOver` |
| `X-VoiceOver-DataModule-Version` | Must be exactly `1` | `1` |
| `X-VoiceOver-DataModule-Priority` | Higher numbers are asked first, then names in order | `101`, above the Vanilla pack with `100` |
| `X-VoiceOver-DataModule-Maps` | Read but not used | Left out |
| Registration | `VoiceOver.DataModules:Register(name, table)` | At the end of `Module.lua`, after the tables |

The player loads every on-demand module at login, even modules the user disabled.

## Lookup tables

| Table | Content |
| --- | --- |
| `SoundLengthLookupByFileName` | File key to seconds. A line exists only if its key is here |
| `GetSoundPath(self, key, event)` | Path below the module folder, with backslashes |
| `GossipLookupByNPCID`, `GossipLookupByObjectID` | Speaker ID to text to file key |
| `GossipLookupByNPCName`, `GossipLookupByObjectName` | The same by name, for clients without speaker IDs |
| `QuestIDLookup[event][title]` | Quest ID, or a table by speaker name, or below it by text |
| `NPCIDLookupByQuestID`, `ObjectIDLookupByQuestID`, `ItemIDLookupByQuestID` | Quest giver |
| `NPCNameLookupByNPCID`, `ObjectNameLookupByObjectID`, `ItemNameLookupByItemID` | Speaker name |

- Quest lines use the key `<quest ID>-accept`, `-progress` or `-complete`. Only
  one recording fits each key, even if several speakers offer or end the quest.
- For gossip and quest greetings the player compares sets of words. It takes the
  recorded text that shares the largest part of its words with the displayed one.
  There is no minimum, so a speaker with some unrecorded lines can say a wrong one.
- Before each key the player tries `m-` or `f-` for the sex of the character. We do
  not use these prefixes yet.
- Names, titles and quest texts are compared with `"` replaced by `'`. Gossip
  texts are not changed. We write `$B` and line breaks as spaces in every key,
  because the game displays them as breaks between words.
- Quest texts are used only on 1.12.1 and 2.4.3, which have no quest ID function.
  The key is the first and the last 15 words.

Files are MP3 with 44.1 kHz, mono and a constant 64 kbit/s, except where a legacy
preset says otherwise. The player passes the path to the game and reads no format
information.

## Lines the player never asks for

- **Quest progress.** The event is commented out in `VoiceOver.lua`, line 75. We
  export these lines if they have a recording. `queue build --skip-progress` leaves
  them out. The manifest states both numbers.
- **Books, item texts, inscriptions and scripted speech.** No event exists. These
  lines count as missing in an export.

## Which player each client needs

| Client | Player |
| --- | --- |
| Classic Era 1.15.9 | 1.4.5 |
| TBC Anniversary 2.5.6 | 1.4.5 with `addons/WVR_PlayerFix`. Without it, every gossip window causes an error, because `Compatibility.lua` maps the old gossip functions on all modern clients but this one |
| 1.12.1 and 2.4.3 | 1.4.5 with the TOC for that client |
| World of Warcraft: Forever | The fork by Johan-p. 1.4.5 does not work. See below |

### World of Warcraft: Forever

Use the [fork by Johan-p](https://github.com/Johan-p/wow-voiceover/tree/923c379bd008d4e11fd6379b2b3da85aa5be8607/AI_VoiceOver)
(checked at commit 923c379). It keeps the public domain licence of the original. We ran
its Lua offline against our Forever test build. It played 10 of 11 lines, and the last one is
quest progress, which no player asks for. Its windows and the real game are still untested.

The game can hide the ID and the name of an NPC from addons. We simulated that too:

| Hidden | Lines played |
| --- | --- |
| Name only | 10 of 11 |
| ID only | 9 of 11. Two NPCs share a name, so the player picks one for both |
| ID and name | None. The fork stays silent without an error |

We do not know yet when the real game hides both.

The original 1.4.5 fails for these reasons:

- No TOC file has interface 16001. The game treats the player as incompatible.
- `Version.lua`, lines 14 to 17, does not know the project ID of this client. The
  block for modern clients in `Compatibility.lua`, line 1083, is skipped and the
  gossip functions stay undefined (`VoiceOver.lua`, lines 290, 291 and 341).
- `SoundQueueUI.lua` calls `MouseIsOver`, and the included Ace3 libraries call
  `SetDesaturation`. This client has neither.
- Names, IDs and sex of a unit can be secret values here. `Utils.lua` and
  `DataModules.lua` compare them, which is an error.
- `QuestOverlayUI.lua` expects the classic quest log window.

These changes have to be made inside the `AI_VoiceOver` folder. A separate addon
cannot make them, since the game does not load the player at all. The data modules
are not affected and work with any player that keeps this contract.

## Checks

Every build, package and installation checks the metadata, load order, tables, keys,
paths, durations and audio format. It fails if two lines would answer the same
event. Recordings that another one would hide are left out and count as missing.
The manifest lists the limits that a listener will notice.

If you have a copy of the player, it can be asked for every line of a build. Its Lua
runs offline against a simulated game, without its windows. This needs `lupa`, which
is part of the `dev` extra:

```text
wow-voice-remaker export check-player --project <folder> --build-id <id> --player <AI_VoiceOver folder>
```

A passed check means that the lookup works. It says nothing about the windows of the
player or about sound in the real game.

## One ZIP with everything

```text
wow-voice-remaker export bundle --project <folder> --build-id <id> --player <AI_VoiceOver folder> --addon addons/WVR_PlayerFix --out bundle.zip
```

The ZIP holds the player, further addons, all modules and a notice with their
hashes. Unpack it into `Interface/AddOns`. A player that does not find every line is
refused.

The player's code is
[public domain](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/LICENSE).
The libraries in its `Libs` folder have their own terms and come without license
files. Clarify those, and the rights to the texts and voices, before you share a
bundle.

## Size

A module holds at most 5000 recordings. Larger packs are divided on their own. In a
measurement with generated tables, 5000 lines took 2.6 MB of Lua files, 6 MB of
memory and less than 0.1 seconds to load. 40,000 lines took 49 MB of memory. Audio
needs 8 kB per second, or about 100 kB for a line of 12 seconds. 30,000 such lines
are about 3 GB. The game reads audio from the disk only when it plays.
