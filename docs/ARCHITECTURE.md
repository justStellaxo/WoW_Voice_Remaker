# Architecture

## Design principles

1. **Local-first:** network access is only needed for explicit downloads or configured API providers.
2. **Pre-generated delivery:** WoW receives static audio and Lua lookup data, never a model connection.
3. **Provider independence:** model-specific behavior stays behind capability-aware interfaces.
4. **Immutable sources:** imported text is never silently rewritten; speech revisions are versioned derivatives.
5. **Incremental work:** every transformation is content-addressed so changed inputs invalidate only affected outputs.
6. **Provenance:** every corpus record, voice, render, and export can be traced to its inputs and versions.
7. **Recoverability:** long jobs survive application restarts.
8. **Rights-conscious defaults:** designed fantasy voices are preferred to unauthorized imitation.

## Runtime components

### Desktop application

The PySide6 process owns navigation, project selection, editing, review, and job control. It does not import PyTorch or load a model. This keeps startup fast and prevents CUDA failures from crashing the user interface.

### Application service

The service layer is shared by the GUI and CLI. It performs validation, database transactions, assignment resolution, invalidation, and exporter orchestration. GUI widgets must not contain business rules.

### SQLite project database

One SQLite database belongs to one production workspace. SQLite stores metadata and state; large binary assets remain on disk and are referenced by SHA-256.

Core tables:

- `project`: game flavor, build family, expansion, locale, paths, and settings.
- `corpus_source`: source identity, revision, license/provenance notes, import hash, and timestamp.
- `npc`: stable source IDs and structured character metadata.
- `utterance`: speaker, context, immutable template text, and content type.
- `utterance_revision`: normalized spoken text, ruleset/LLM version, structured delivery plan, and approval.
- `voice_profile`: designed/cloned identity, provider, model revision, reference hashes, and status.
- `voice_assignment`: NPC-to-profile rules with precedence and history.
- `render_job`: persistent state, attempt count, error details, and input cache key.
- `artifact`: master/delivery paths, content hash, duration, format, and QC state.
- `export_build`: target adapter, manifest, validation state, and output path.

Opening a matching workspace applies pending migrations together in a SQLite
write transaction. Schema 2 tracks the selected source conflict on the
utterance and each speech revision. The `effective_utterance` view returns the
winning source and the original import. The `current_utterance_revision` view
selects revisions made for that choice. Previous decisions remain in the
history. Changing the selection cancels obsolete jobs and requires preparing
speech for the chosen text again.

Schema 1 workspaces with a recorded choice migrate using the resolved conflict
and its canonical key. Earlier revisions still belong to the initial text.
Keep a backup before upgrading a workspace that needs to open in v0.1.0,
which only understands schema 1.

### Artifact store

Assets use content-addressed names and atomic writes. A render cache key includes at least:

```text
game flavor + locale + utterance revision hash
+ voice profile revision hash
+ TTS provider/model revision
+ generation parameters
+ audio mastering preset
```

The raw provider output is kept as a lossless master until the associated delivery artifact passes review. A cleanup tool may remove regenerable intermediates after export.

### Worker supervisor

GPU work runs in managed child processes. A worker announces its capability set, model revision, device, and health. Communication is local-only, authenticated, and versioned. Initial implementations may use JSON messages over stdio; authenticated loopback HTTP can be added for remote workers.

The supervisor has an exclusive-GPU policy on 24 GB cards:

1. Drain and unload the text model.
2. Start the selected TTS worker.
3. Generate a bounded batch.
4. Optionally unload TTS before GPU ASR QC.

CPU-only audio processing can run concurrently.

## Provider contracts

Text providers receive constrained tasks and must return validated structured objects. They never write directly to the corpus.

TTS providers advertise capabilities such as:

- voice cloning
- voice design
- reusable prompt extraction
- instruction/style control
- multilingual synthesis
- batch generation
- streaming
- pronunciation controls
- deterministic seed support

The GUI derives its controls from these flags. Unsupported controls must not be simulated or silently ignored.

## Corpus pipeline

### Import

Every importer has inspect and apply phases. Inspect produces counts, source metadata, schema findings, and conflicts without modifying the project. Apply is transactional and retains the original record payload or a verifiable reference to it.

### Reconciliation

The canonical speaker key is scoped by game flavor and source type:

```text
(game_flavor, entity_type, entity_id)
```

The canonical utterance identity includes content role and source identifier rather than only its text. Identical words spoken by two NPCs must remain distinct utterances.

### Text preparation

Rules execute before any LLM:

1. Parse WoW variables and formatting tokens.
2. Resolve supported conditional forms.
3. Remove presentation-only markup.
4. Apply the project pronunciation dictionary.
5. Normalize numbers and abbreviations.
6. Split overlong text at safe sentence boundaries.

The optional LLM returns a schema containing `spoken_text`, delivery labels, changes, confidence, and evidence. Low-confidence changes require review. The source field remains immutable.

### Dynamic variables

Player name, race, class, sex-dependent wording, and realm-specific values cannot always be represented by one static recording. Export adapters declare what they support. The strict VoiceOver compatibility mode creates a documented neutral rendering. A future enhanced player may select pre-generated race/class variants.

## Voice registry

A profile represents identity, not merely a model name. It includes:

- human-readable description
- creation method and rights status
- provider/model revision
- reference transcript and asset hash
- reusable provider prompt, where portable and permitted
- supported languages
- delivery anchors
- approved comparison script and preview
- retirement/replacement history

Assignments resolve through explicit precedence. Changes to a voice profile invalidate only utterances that resolve to that profile.

A line selects a delivery anchor by style. The anchor supplies pace and
energy when the line uses their default values. Anchor instructions precede
line instructions and tags are combined. A recording attached to the chosen
anchor requires an approved profile and a matching local reference hash.
It replaces the base prompt. The base transcript is only valid for the same
recording. Portable batches can include the recording of a generated voice, once
per voice. They omit lines that need a recording of a person or of one delivery.

### Speech cultures

`recipes/speech_cultures.json` describes how groups speak, which speakers belong to them and how well each entry is supported by a source. `voices/cultures.py` validates it and derives a speaker's culture from race, faction, zone and subzone without database access. The importers do not provide subzones yet. The resolver reads them from `subzone` or `subzones` in the NPC's factual metadata.

Culture rules use the assignment scope `culture` with the key `{culture}:{sex}:{age band}:{role}`. They rank below exact NPCs and named overrides and above archetypes. A culture without a fitting voice uses its parent culture. Among equal rules, a hash of speaker and rule decides, so an added voice takes over only some speakers. Projects without culture rules never read the catalog.

`voices/culture_casting.py` creates the voices as drafts and joins the accent sentence of the culture, age and sex, and the character of each voice into its description. The project stores its own copy of the catalog in `speech_cultures.json`. The previous copy shows whether a voice still equals its catalog entry or was edited by the user. It is compared in the current and in the earlier form of a description. Seeding moves untouched voices to the current form, except those with a recording. Changing an accent creates a new version of the untouched voices, whose profile revision hash changes the cache key of their lines only.

`voices/accents.py` keeps three facts apart: the declared source of an accent, what is known about the engine, and the check of one voice version. The checks are in `voice_accents.json` beside the database and expire when the profile revision hash changes. Copy both files together with the database when you back up a project.

## Generation and review

Job states are `pending`, `running`, `succeeded`, `failed`, `cancelled`, and `approved`. A succeeded render is not automatically approved.

Automated checks include:

- decodable audio and nonzero duration
- peak/clipping and silence ratios
- plausible duration from normalized text
- ASR comparison
- repeated or hallucinated phrases
- pronunciation watch-list matches
- optional speaker-similarity drift

Prominent NPCs and randomly sampled bulk work receive human review.

## Several game versions in one project

IDs belong to a game version, so each version has its own speakers and lines, even in
one project. `services/carry_over.py` compares two versions and copies approved work
to lines with the same event, speaker and words. The copy is a new script revision that
names its origin, and a finished render job that points to the same master. It needs no
extra tables.

## Export adapters

Export is a pure build from approved database records and artifacts into a staging directory. The adapter creates lookup data, duration data, audio paths, TOC/XML/Lua files, and a provenance manifest. It validates the complete staging tree before atomically publishing a ZIP or installation directory.

Initial adapters:

- modern Blizzard Classic/Classic Era VoiceOver player
- TBC Anniversary data module
- World of Warcraft: Forever data module
- legacy 1.12.1
- legacy 2.4.3

The [player contract](PLAYER_CONTRACT.md) lists what the VoiceOver player reads and which
version it was taken from. Every build is checked against it.

Legacy clients have audio-control differences, so adapters must not share untested playback assumptions.

## Security

- API credentials use the OS keyring.
- Local workers bind only to loopback or use stdio.
- Remote workers require explicit configuration and authentication.
- Imported archives are treated as untrusted input and extracted with path traversal protection.
- Model recipes pin repository and revision; arbitrary remote code is not enabled implicitly.
- No telemetry is enabled by default.
