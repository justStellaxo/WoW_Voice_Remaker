# Speech cultures: a guide for listeners

In Azeroth you can often tell who is speaking with your eyes closed. A speech culture
describes how one race, faction or region talks, so that our new voices keep that feeling.
This page is for people who judge voices by ear. You need no technical knowledge.

All voices are original designs. We describe accent, rhythm and manner in words. We never
copy a performer, a character or a recording from the game.

## An accent in the description is not an accent in the voice

**No accent in this project is confirmed yet.** Many speech engines read "a strong Scottish
accent" and speak plain American English anyway.

We tested Qwen3-TTS VoiceDesign with 30 voice designs. Two public accent classifiers rated
all 11 designs with a Scottish, Irish, Received Pronunciation or West Country accent as North
American. The same classifiers recognised 12 of 13 control voices from the British Isles. They
are not reliable for Caribbean, Slavic, Indian or African accents. For those we expect the same
failure but have no measurement.

Each culture therefore names where its accent should come from:

| Source | Meaning |
| --- | --- |
| `prompt` | The engine follows the written description. |
| `tag` | The engine takes a short label such as "British accent". |
| `reference` | The engine copies the accent of a recording. The speaker must have agreed, or the licence must allow it. |

VoxCPM2 did better with a British accent: both classifiers rated its elf and its Gilnean as
British. Its Scottish and West Country designs stayed mostly American.

The studio compares this with what is known about the selected engine. If the accent cannot
work, you see "accent not achievable with this engine" next to the culture. "Untested" means
exactly that. It is not a promise.

Every voice also has an accent status:

| Status | Meaning |
| --- | --- |
| Unverified | Nobody has checked it. Every new or changed voice starts here. |
| Measured | A tool rated the accent. The result can be right or wrong. |
| Confirmed by ear | A person listened and found it right. The studio never sets this by itself. |

Approving a voice and confirming its accent are separate decisions.

## How a voice is described

An engine that invents a voice reads the accent first, then age and sex, then the character:

> A strong Scottish English accent with tapped and rolled r sounds and short, solid vowels.
> Adult male. An adult man with a deep, gravelly voice and a broad chest, jovial and stubborn.

Voices without a sex have no "Adult male." or "Adult woman.". The rhythm of a culture is a note for
listeners. The engine does not receive it.

Earlier descriptions began with the character and ended with accent and rhythm. With VoxCPM2 on a T4
card, 31 of 60 male voices then had a median pitch above 190 Hz, the range of female voices. One was
an ogre with a "booming bass voice" at 226 Hz. So we compared four forms with 12 male voices, the
same spoken text and two random seeds:

| Form of the description | Voices above 190 Hz, seed 101 / 202 | Median pitch, seed 101 / 202 |
| --- | --- | --- |
| Character, accent, rhythm (earlier form) | 10 / 5 of 12 | 214 / 185 Hz |
| "Adult male speaker, clearly masculine voice." before the earlier form | 5 / 2 of 12 | 175 / 168 Hz |
| "Adult male.", character, accent | 5 / 3 of 12 | 172 / 170 Hz |
| Accent, "Adult male.", character (form used now) | 4 / 1 of 12 | 167 / 138 Hz |

Speech recognition read every clip without a word error in all four forms. The rhythm sentence did
not slow the speech in any form. The studio now does that itself, see
[Fast engines and slow voices](#fast-engines-and-slow-voices).

What this does not show:

- We tested only VoxCPM2, only male voices and only 12 characters. Other engines and female voices
  may react differently.
- Some male voices are still too high, and the seed matters a lot.
- A lower pitch is not a better voice. **Nobody has listened to these clips yet.**

## Adding an accent to a designed voice

[ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (code MIT, weights Apache-2.0) can move an accent
onto an existing voice. It runs on a processor and needs 10 to 45 seconds per clip of 10 seconds. It is a
separate program and not part of the studio.

1. Design the character with Qwen3-TTS VoiceDesign or VoxCPM2.
2. Send that clip to ZONOS3-Mini as speaker embedding, with an accent control.
3. Give the new clip to the voice. Every line then copies it:

```text
wow-voice-remaker voices attach-recording --project ./projects/demo --voice culture.dwarf.male_1 --audio dwarf.wav --transcript "The exact words of the clip." --generated-with "VoxCPM2 and ZONOS3-Mini"
```

We made 44 clips of 22 combinations and rated them with the same two classifiers:

| Voices | Accent control | Not rated as North American |
| --- | --- | --- |
| Elves, undead, Gilnean, sailors, Wildhammer dwarf | British 2 to 3, Welsh 3, or British 2 with Irish 2 | 16 of 16 by both |
| Dwarves | Scottish 4 with British -1.2 | 5 of 8 by both, 8 of 8 by at least one |
| Dwarves | Scottish 3 with British -1.2 | 2 of 8 by both, 6 of 8 by at least one |
| Dwarf man, designed with VoxCPM2 | Scottish 2 with British -1.2 | 1 of 2 by both, 2 of 2 by at least one |
| Miner, designed with VoxCPM2 | Irish 3 | 2 of 2 by both |
| Miner, designed with Qwen3-TTS | Irish 3 to 4 | 1 of 4 by both |
| Draenei | Polish 2 | 0 of 4 by both |

The classifiers often confuse Scottish, Irish and English, so this shows that an accent is
there, not that it is the right one. Listen before you confirm it. Speech recognition got
every word right in 39 clips and missed one word in each of the other five. ZONOS3-Mini has no
control for Caribbean, New York or West African accents, see [Accents without a control](#accents-without-a-control).

VoxCPM2 kept these accents when it cloned nine of our voices on a rented T4 card. The 20 new
lines ranged from one sentence to a paragraph of 20 seconds:

| Cloned voice | New lines not rated as North American |
| --- | --- |
| Dwarf man, elf, Gilnean, undead man, night elf | 10 of 10 by both |
| Miner | 2 of 3 by both, 3 of 3 by at least one |
| Dwarf woman | 0 of 3 by both, 3 of 3 by at least one |
| Draenei | 0 of 2 by both |

The remaining two lines belong to a troll woman without an added accent. Speech recognition
understood all 17 lines in plain spelling without an error. It misheard some dialect words, for
example "Och" as "Box".

### A whole cast

We then designed 80 voices with VoxCPM2 that should sound British, Scottish, Welsh, West Country, Cuban
or Eastern European, and measured them with two newer classifiers, Voxlect and Vox-Profile. In a test
with 105 real speakers, 20 of 20 Americans were never rated as foreign by both. The name of the
accent was often wrong.

- **Measure before you add an accent.** Both classifiers already rated 61 of the 80 clips as not
  North American. Most British voices needed no second step.
- We made 108 clips for 41 voices. All of them were rated as not North American, but only 63 also kept
  the pitch of the character and enough correct words. Deep voices often became higher.
- 23 voices got a new clip and 6 stayed open. The best of several takes was chosen, so expect worse
  results from a single take.
- For 17 of the 74 usable clips, no classifier named the accent we wanted. They have no
  label for West Country, which explains 5 of them. Every clip with the Welsh control was rated as English.

All of this rests on one sentence per voice. **Nobody has listened to these clips yet.**

### Accents without a control

ZONOS3-Mini accepts phonetic spelling (IPA) for single words when it runs with its edit model
`backbone-ptq-edit.gguf`. We combined a weak accent control with about four words in IPA and "the"
written as "de" or "ze". One voice per people, two for the trolls, new sentences for the final check:

| Voices | Accent control | Not North American by both | At most 15% wrong words |
| --- | --- | --- | --- |
| Forest troll (Cuban) | Spanish 1.5 | 4 of 4 | 4 of 4 |
| Draenei (Eastern European) | Polish 2.5 | 4 of 4 | 1 of 4 |
| Zandalari (West African) | French 1 | 4 of 4 | 2 of 4 |
| Trolls (Jamaican) | British 0.6 | 1 of 8 | 1 of 8 |
| Goblin (New York) | British 1 | 3 of 4 | 2 of 4 |

With more forest troll and draenei voices the result was weaker: one of three forest trolls and
neither of two draenei got a clip that passed. A higher dose or whole sentences in IPA made the
speech hard to understand.

MOSS-TTS-Local v1.5 accepts whole sentences in IPA. It read American IPA well (6 of 8 clips with at most
15% wrong words) and normal spelling almost without errors (16 of 16), but none of 16 clips with
Jamaican or New York sounds was clear enough. **Jamaican trolls and New York goblins are still open.**

### Recordings of people

A clip of a real person needs `--consent` instead of `--generated-with`. Such a clip never
leaves your computer in a GPU batch.

## Fast engines and slow voices

Each culture has a pace: slow, measured or brisk. Engines often ignore it. In a test with
VoxCPM2, tauren and Forsaken spoke as fast as dwarves. The studio therefore slows a clip down
when it makes the file for the game. The pitch stays the same, and no line is rendered again.

| Pace | Highest speed, in letters per second | About, in words per minute |
| --- | --- | --- |
| Slow | 11.5 | 155 |
| Measured | 14.5 | 200 |
| Brisk | no limit | |

- A clip is never sped up, and never slowed to less than 80 percent of its speed.
- Very short lines and tiny differences are left alone.
- Voices from the archetypes follow the pace of their archetype. Your own voices without a
  culture or an archetype have no limit.

**These limits come from measurements. Nobody has judged them by ear yet.** Please tell us if a
slowed voice sounds dragging, blurred or metallic. The quality review shows how much a clip was
slowed down.

The original recording is kept. You can make the files again at any time, with or without this step.
Changed files need a new review:

```bash
wow-voice-remaker audio master --project ./projects/demo --force
wow-voice-remaker audio master --project ./projects/demo --force --keep-pace
```

## How to judge a voice

Listen to at least three lines: a short greeting, a long quest text and an emotional line.

1. **Can you follow every word** on the first listen? If not, reject it, however good the accent is.
2. **Would you guess the race** without seeing the name?
3. **Is the accent even?** It should not appear in one word and vanish in the next.
4. **Is it respectful?** An accent is a way of speaking, not a joke. Check the "avoid" note.
5. **Would you still enjoy it** after an hour of questing?
6. **Is it a new voice?** Reject it if it reminds you of a particular actor or character.

Confirm the accent only for the version you heard. Any change to the voice resets the status.

If you know an accent from your own life, your opinion counts more than any description here.

## The words stay as they are

The voice must match the quest text on screen, so the studio does not rewrite it. If the text
says "ye" or "mon", the voice says it. If a dwarf's text is plain English, the accent carries
the character alone. Quality checks accept both spellings when a recognizer writes "you" for "ye".

A project can allow light dialect wording as an experiment. It needs a text model, and each
changed line waits for a script review.

## How a speaker gets a culture

The first rule that fits decides:

1. The catalog names this NPC.
2. Membership in a group, such as the Defias Brotherhood.
3. The town or camp.
4. The zone.
5. The home city or nation, such as Stormwind.
6. The race.

- A place never changes the race. A dwarf in Westfall sounds like a dwarf.
- If an NPC appears in several zones with different cultures, the studio uses what they share.
  A human in both Westfall and Elwynn Forest gets the general human voice.
- If the race is missing, there is no culture. The studio lists these speakers and does not guess.
  The exception is a group that belongs to a single race, such as the Bloodscalp trolls.
- Two more facts from a Forever capture help. The variant of a Skyborne names the order, also in
  neutral places. Dragons, demons, elementals, giants, undead monsters and machines are known by
  their creature type.

Speakers of one culture spread over its voices by sex, age and role. The choice stays the same
when you build again. A new voice only takes over some speakers and leaves the others alone.

## The cultures

The last column says how sure we are about the *intention*. It says nothing about whether an
engine can produce it. There is no official guide to accents in Warcraft.

- **Wiki**: the community wiki describes it. Accent, rhythm or manner may still contain our own additions.
- **Player opinion**: players hear it this way, and some disagree.
- **Our design**: we found no source and chose something that fits the setting.

| Culture | ID | Intended accent | Evidence |
| --- | --- | --- | --- |
| Human | `human` | American accent | Player opinion |
| Human, Stormwind and Elwynn | `human.stormwind` | American accent | Player opinion |
| Human, Westfall and Redridge countryside | `human.westfall` | Rural american accent | Our design |
| Human, Duskwood | `human.duskwood` | American accent | Our design |
| Human, Lordaeron and the northern refugees | `human.lordaeron` | American accent | Our design |
| Human, Alterac and the Syndicate | `human.alterac` | American accent | Our design |
| Human, Dalaran and the Kirin Tor | `human.dalaran` | American accent | Our design |
| Human, Stromgarde and Arathi | `human.stromgarde` | American accent | Our design |
| Human, Theramore and Kul Tiras | `human.kul_tiras` | West country accent | Player opinion |
| Human, Defias Brotherhood | `human.defias` | Rural american accent | Our design |
| Human, pirates and buccaneers | `human.pirate` | West country accent | Our design |
| Human, Gilneas | `human.gilneas` | British accent | Wiki |
| Dwarf, Ironforge and Khaz Modan | `dwarf` | Scottish accent | Wiki |
| Dwarf, Wildhammer | `dwarf.wildhammer` | Scottish accent | Our design |
| Dwarf, Dark Iron | `dwarf.dark_iron` | Scottish accent | Our design |
| Gnome | `gnome` | Inland northern american accent | Wiki |
| Gnome, leper gnomes | `gnome.leper` | Inland northern american accent | Our design |
| Night elf | `night_elf` | Mid-atlantic accent | Player opinion |
| Night elf, Shen'dralar Highborne | `night_elf.shendralar` | British accent | Our design |
| Orc, Orgrimmar and Durotar | `orc` | American accent | Player opinion |
| Orc, Blackrock clan | `orc.blackrock` | American accent | Our design |
| Orc, Frostwolf clan | `orc.frostwolf` | American accent | Our design |
| Tauren | `tauren` | American accent | Wiki |
| Tauren, Grimtotem | `tauren.grimtotem` | American accent | Our design |
| Troll, Darkspear and other jungle trolls | `troll` | Jamaican accent | Wiki |
| Troll, Gurubashi, Bloodscalp and Skullsplitter | `troll.gurubashi` | Jamaican accent | Wiki |
| Troll, Sandfury and other sand trolls | `troll.sandfury` | Jamaican accent | Wiki |
| Troll, forest trolls | `troll.forest` | Cuban accent | Wiki |
| Troll, Frostmane and other ice trolls | `troll.frostmane` | Jamaican accent | Wiki |
| Troll, Zandalar tribe | `troll.zandalar` | West african accent | Wiki |
| Forsaken, Undercity | `forsaken` | Mid-atlantic accent | Wiki |
| Undead, Scourge, spirits and liches | `forsaken.scourge` | None | Our design |
| Skyborne (Shen'dorei) | `skyborne` | British accent | Our design |
| Skyborne, High Order (Alliance) | `skyborne.high_order` | British accent | Our design |
| Skyborne, Windshapers (Horde) | `skyborne.windshaper` | Welsh accent | Our design |
| High elf | `high_elf` | British accent | Our design |
| Blood elf (TBC) | `blood_elf` | British accent | Player opinion |
| Draenei (TBC) | `draenei` | Eastern european accent | Wiki |
| Goblin | `goblin` | New jersey accent | Wiki |
| Goblin, Steamwheedle Cartel | `goblin.steamwheedle` | New jersey accent | Wiki |
| Goblin, Venture Company | `goblin.venture` | New jersey accent | Wiki |
| Ogre | `ogre` | American accent | Wiki |
| Dragons and dragonkin | `dragonkin` | British accent | Our design |
| Murloc | `murloc` | None | Wiki |
| Gnoll | `gnoll` | None | Wiki |
| Kobold | `kobold` | None | Wiki |
| Quilboar | `quilboar` | None | Wiki |
| Centaur | `centaur` | None | Our design |
| Furbolg | `furbolg` | None | Our design |
| Naga | `naga` | British accent | Our design |
| Demons | `demon` | British accent | Our design |
| Satyr | `demon.satyr` | British accent | Our design |
| Elementals | `elemental` | None | Our design |
| Dryads and keepers of the grove | `dryad` | None | Our design |
| Ancients and treants | `ancient` | None | Our design |
| Giants and ettins | `giant` | None | Our design |
| Harpy | `harpy` | None | Our design |
| Trogg | `trogg` | None | Our design |
| Worgen | `worgen` | British accent | Player opinion |
| Qiraji and silithid | `qiraji` | None | Our design |
| Titan constructs, earthen and machines | `construct` | None | Our design |

The full descriptions, sources and notes are in
[`recipes/speech_cultures.json`](../recipes/speech_cultures.json).

Some entries deserve attention:

- **Skyborne**: nobody describes how they speak. Replace our design once their voices are known.
- **Draenei and blood elves**: sources and players disagree about the accent.
- **Zandalar**: the wiki notes a Jamaican-style accent before Battle for Azeroth and an African one
  since. We follow the newer one, although Classic used the older.
- **Forest trolls**: the wiki hears a Cuban accent, unlike the other trolls.
- **Kul Tiras and Theramore**: players name the West Country for retail. This is not a claim about Classic.
- **Tauren**: we avoid any imitation of Native American speech.
- **Murlocs**: pure gurgling cannot be checked by speech recognition. A person must listen.

## Working with cultures

Preview first. Adding cultures to an existing project gives most speakers another voice, and
their lines wait until you approve it.

```bash
wow-voice-remaker voices seed-archetypes --project ./projects/demo
wow-voice-remaker voices seed-cultures --project ./projects/demo --used-only --preview
wow-voice-remaker voices seed-cultures --project ./projects/demo --used-only
wow-voice-remaker voices cultures --project ./projects/demo
wow-voice-remaker voices cultures --project ./projects/demo --speaker classic_era:creature:1234
```

The archetypes provide the narrator and the voices for speakers without a culture.
The narrator also reads lines that only describe a scene, such as `<The page is blank.>`.

Change the accent sentence to update all voices of a culture. Cultures that inherit it change as
well, and only the affected lines need a new recording:

```bash
wow-voice-remaker voices set-accent --project ./projects/demo --culture dwarf --accent "Your new sentence." --preview
```

Record what you heard, then approve the voice:

```bash
wow-voice-remaker voices check-accent --project ./projects/demo --voice culture.dwarf.male_1 --status confirmed_by_ear --reviewer "Your name"
wow-voice-remaker voices approve --project ./projects/demo --voice-id vp-0123456789abcdef --reviewer "Your name"
```

The project keeps its own copy of the catalog, so an update of the studio does not change your
cast. `seed-cultures --update` takes over the new catalog. This replaces your own accent sentences,
but voices whose description you edited yourself stay as they are.

Voices from an earlier version still have the earlier form of description. `seed-cultures`, with or
without `--update`, gives them the new form. The preview says how many. Each becomes a new draft, and
its lines wait until you approve it. Voices with a recording keep their description, recording and
approval, because the engine copies the recording. `set-accent` changes only the voices it concerns.
