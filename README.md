# WOW Voice Remaker

WOW Voice Remaker is a local-first Python production studio for creating consistent AI voice packs for World of Warcraft Classic and The Burning Crusade. It imports versioned quest and NPC data, prepares text for speech, assigns stable voices to characters, generates and reviews audio, and exports data modules for the existing VoiceOver addon player.

The application is intended to do the expensive AI work before the game starts. The WoW addon only plays packaged audio; it does not connect to a model server while the game is running.

> Project status: foundation. The architecture, schemas, provider contracts, model recipes, CLI, and initial PySide6 shell are present. Corpus import, inference, audio QC, and addon export are the next implementation milestones.

## Goals

- Work completely locally after the selected models and source snapshots are downloaded.
- Run well on a single RTX 4090 with 24 GB VRAM.
- Support local models and optional API providers through the same interfaces.
- Preserve original game text and provenance while maintaining a separate speech-safe revision.
- Give every NPC a stable voice through explicit profiles and deterministic fallbacks.
- Resume large generation runs after interruption without regenerating approved work.
- Export versioned Classic and TBC sound modules compatible with the VoiceOver player.
- Keep model weights, Blizzard assets, API keys, and generated packs outside Git.

## Non-goals

- Running TTS from inside WoW.
- Replacing or rewriting quest lore.
- Shipping copied game databases, extracted game audio, or cloned actor voices in this repository.
- Treating an LLM's inferred character description as canonical lore.

## Proposed production flow

```text
Versioned corpus sources
        |
        v
Canonical SQLite project database
        |
        +--> deterministic text rules --> optional text LLM
        |
        +--> NPC metadata --> voice assignment and audition
        |
        v
Persistent render queue
        |
        v
Local/API TTS provider
        |
        v
WAV master --> automatic QC --> human review --> delivery audio
        |
        v
VoiceOver lookup tables + sound lengths + manifest + addon ZIP
```

## Recommended model stack

The application must not hard-code one model. The first bake-off will compare the same Warcraft-oriented evaluation set on these engines:

| Engine | Intended role | Important characteristics |
| --- | --- | --- |
| [Qwen3-TTS 1.7B](https://github.com/QwenLM/Qwen3-TTS) | Initial default candidate | Voice cloning, voice design, reusable clone prompts, ten languages, Apache-2.0 |
| [OmniVoice](https://github.com/k2-fsa/OmniVoice) | Strong alternative | 0.6B, cloning, voice design, speed and pronunciation controls, Apache-2.0 |
| [Chatterbox Multilingual V3](https://github.com/resemble-ai/chatterbox) | Expressive alternative | 0.5B, multilingual cloning, accent retention and expressiveness controls, MIT |
| [CosyVoice 3](https://github.com/FunAudioLLM/CosyVoice) | Stable cloning alternative | 0.5B, multilingual zero-shot cloning, Apache-2.0 |
| [MOSS-TTS v1.5](https://github.com/OpenMOSS/MOSS-TTS) | Optional high-quality/heavy tier | 8B, cloning, IPA and duration controls, Apache-2.0 |

Qwen3.8-27B is a text/image model, not a TTS model. It is an optional text-analysis provider for NPC classification, pronunciation planning, and structured delivery metadata. The current Ollama Q4 package is about 18 GB, so the 24 GB target uses sequential GPU scheduling: unload the text model before loading TTS.

See [docs/MODELS.md](docs/MODELS.md) for selection criteria, deployment rules, and the bake-off design.

## Data availability

Quest text, gossip, IDs, NPC names, display models, race, sex, faction, zone, and quest associations are mostly available from community databases and existing VoiceOver projects. Complete canonical personality descriptions and authorized unique reference voices for every NPC are not available as a clean dataset.

Initial import adapters are planned for:

- [mrthinger/wow-voiceover](https://github.com/mrthinger/wow-voiceover), including its established dialogue and addon lookup contract.
- [carevass/wow-voiceover-tbc-wotlk](https://github.com/carevass/wow-voiceover-tbc-wotlk) for TBC/WotLK mappings and generation experience.
- [QuestieDB](https://github.com/Questie/QuestieDB) for quest, NPC, item, object, and correction data.
- [CMaNGOS Classic DB](https://github.com/cmangos/classic-db) and [CMaNGOS TBC DB](https://github.com/cmangos/tbc-db) as versioned world-data sources.
- SavedVariables captured by an addon, for dialogue missing from static sources.

The normal workflow will use pinned repository/database snapshots rather than scraping Wowhead. See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).

## Voice strategy

Voice identity and line delivery are separate concepts.

1. Build 30-60 reviewed fantasy archetype voices covering race, sex, age band, role, pitch, texture, pace, and accent family.
2. Assign minor NPCs through a deterministic fallback hierarchy.
3. Give important named NPCs manually reviewed unique profiles.
4. Store an approved reference asset or reusable speaker prompt for every released profile.
5. Store neutral, warm, angry, sad, urgent, and mysterious delivery anchors where the provider supports them.

```text
exact NPC profile
  -> named-character override
  -> race + sex + age + role archetype
  -> race + sex baseline
  -> narrator
```

For Qwen3-TTS, the preferred rights-conscious workflow is to design an original voice, approve a short reference, then use the Base model's reusable clone prompt for all of that character's lines. User-supplied cloning references must be accompanied by appropriate permission.

## Desktop experience

The Python GUI uses PySide6 and is organized around the actual production workflow:

1. **First Run** checks GPU, VRAM, Python, FFmpeg, disk space, WoW installations, and model runtimes.
2. **Corpus** imports and reconciles snapshots, showing coverage and conflicts.
3. **Voice Studio** builds, auditions, assigns, versions, and locks voices.
4. **Script Review** shows immutable source text beside its speech-safe revision.
5. **Generation Queue** provides estimates, pause/resume, retries, logs, and crash-safe checkpoints.
6. **Quality Review** combines ASR, signal checks, pronunciation flags, and human approval.
7. **Export** validates and builds versioned VoiceOver data modules and optionally installs them.

## Technology choices

- Python 3.11+
- PySide6 for the desktop GUI
- SQLite for projects, provenance, state, and the persistent job queue
- Managed subprocesses for CUDA model isolation
- `llama-server`, Ollama, or an OpenAI-compatible endpoint for optional text analysis
- Official Python inference packages for TTS engines
- FFmpeg and SoundFile for audio conversion and inspection
- faster-whisper or an equivalent local ASR engine for optional QC
- OS keyring storage for API secrets

The core package remains dependency-light. GUI and model backends are optional dependency groups so database and export tooling can run without installing PyTorch.

## Quick start for contributors

Create an environment and install the foundation package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the system doctor and initialize a project database:

```bash
wow-voice-remaker doctor
wow-voice-remaker init-db
wow-voice-remaker list-models
```

Install the GUI extra and start the desktop shell:

```bash
python -m pip install -e '.[gui]'
wow-voice-remaker-gui
```

Run the dependency-free tests:

```bash
python -m unittest discover -s tests -v
```

## Repository map

```text
docs/                         Detailed architecture and project policies
recipes/                      Reviewed model download/runtime metadata
src/wow_voice_remaker/
  cli.py                      Dependency-light command line entry point
  config.py                   Project paths and environment discovery
  database.py                 SQLite schema and initialization
  domain.py                   Stable domain types
  providers/                  Text and TTS provider contracts
  gui/                        PySide6 desktop application
tests/                        Foundation tests
```

Runtime content is placed under a user-selected project directory and ignored by Git:

```text
data/raw/                     Imported source snapshots
data/references/              User-authorized voice references
data/cache/                   Model and derived caches
data/masters/                 Lossless generated masters
data/delivery/                Encoded addon audio
data/exports/                 Built addon modules and ZIPs
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Model cookbook and evaluation](docs/MODELS.md)
- [Corpus and data sources](docs/DATA_SOURCES.md)
- [Addon export contract](docs/ADDON_EXPORT.md)
- [Content, licensing, and provenance policy](docs/CONTENT_POLICY.md)

## Current ecosystem

The existing VoiceOver player is still an appropriate target: its Classic package was updated in July 2026, and the community TBC/WotLK modules were updated in June 2026. This project will initially generate compatible data modules instead of building another player.

## License

A project license has not been selected yet. Do not redistribute this repository or derived releases until a license is added. Third-party model, code, database, game-content, voice, and output rights remain separate and must be tracked by provenance.
