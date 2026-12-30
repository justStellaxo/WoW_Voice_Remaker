# WOW Voice Remaker

WOW Voice Remaker is a local-first Python production studio for creating consistent AI voice packs for World of Warcraft Classic and The Burning Crusade. It imports versioned quest and NPC data, prepares text for speech, assigns stable voices to characters, generates and reviews audio, and exports data modules for the existing VoiceOver addon player.

The studio generates the audio before the game starts. The VoiceOver addon
plays the packaged files locally.

> **Verified on CPU.** The installed studio processed 200 synthetic clips
> through rendering, FFmpeg, review, packaging and a test installation. The
> VoiceOver player resolved all 200 events in Lua with simulated game APIs.
> A separate [Tesla T4 speech test](docs/REVIEW.md#qwen-speech-on-tesla-t4)
> produced three real Qwen3-TTS lines and verified the text with local
> Faster-Whisper. Listening tests and in-game playback remain open.
> Read the [upgrade notes](docs/REVIEW.md#upgrading-an-existing-project)
> before opening a v0.1.0 workspace.

## Goals

- Work completely locally after the selected models and source snapshots are downloaded.
- Run well on a single RTX 4090 with 24 GB VRAM.
- Support local models and optional API providers through the same interfaces.
- Preserve original game text and provenance while maintaining a separate speech-safe revision.
- Give every NPC a stable voice through explicit profiles and deterministic fallbacks.
- Resume large generation runs after interruption without regenerating approved work.
- Export versioned Classic, TBC and Forever sound modules compatible with the VoiceOver player.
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

The application must not hard-code one model. The local bake-off targets single-GPU generation on an RTX 4090 (24 GB VRAM) with permissive licensing preferred for default engines, comparing the same Warcraft-oriented evaluation set across these open-weight candidates (reviewed December 2026):

| Engine | Intended role | Important characteristics |
| --- | --- | --- |
| [Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts) | Primary default candidate (pronunciation & cloning) | `0.5B` dense (~3.5 GB VRAM) and `tiny` 7.9B MoE (1.3B active, ~18 GB BF16); voice design, zero-shot cloning, 44.1 kHz, 7 languages (incl. EN/DE/FR/ES), emotion/speed/pitch/volume controls + 14 paralinguistic tags, top open-weights pronunciation robustness & controlled-voice Elo, MIT |
| [VoxCPM2](https://github.com/OpenBMB/VoxCPM) | Co-default candidate (fast 48 kHz studio quality) | 2B tokenizer-free diffusion-AR (~8 GB VRAM; RTF ~0.30, ~0.13 with Nano-vLLM on RTX 4090); 48 kHz output, 30 languages, Voice Design, style-guided Controllable Cloning, and Ultimate Cloning, Apache-2.0 |
| [Qwen3-TTS 1.7B](https://github.com/QwenLM/Qwen3-TTS) | Proven baseline (reusable prompt workflow) | 0.6B/1.7B; voice cloning, VoiceDesign, reusable Base clone prompts, low WER, 10 languages, mature serving ecosystem, Apache-2.0 |
| [MOSS-TTS v1.5](https://github.com/OpenMOSS/MOSS-TTS) | Precision pronunciation & pacing alternative | `8B` delay-pattern (24 kHz) and `Local-Transformer` (48 kHz stereo) plus `MOSS-VoiceGenerator`; 31 languages, cloning, IPA/Pinyin pronunciation and explicit `[pause]` controls, needs a separate codec checkpoint, Apache-2.0 |
| [OmniVoice](https://github.com/k2-fsa/OmniVoice) | Ultra-multilingual compact alternative | 0.6B; 600+ languages, zero-shot cloning, voice design, speed and inline pronunciation/non-verbal controls, Apache-2.0 code but non-commercial CC-BY-NC weights |
| [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) ([fish-speech](https://github.com/fishaudio/fish-speech)) | Optional heavy acting / dramatic tier | 35.9B MoE (3B active), 80+ languages, natural-language acting direction (`[whispering, exasperated]`), multi-speaker scripts, top open-weights Arena Elo & pronunciation accuracy; needs at least 48 GB VRAM, so not an RTX 4090; Fish Audio Community License (free commercial use <$500k/yr, attribution, no third-party API hosting) |

**Changes & exclusions from the local default stack:**

- **Chatterbox Multilingual V3** was officially retired and archived by Resemble AI in August 2026 (unmaintained; weights remain MIT-archived with mandatory PerTh watermarking), so it is no longer a primary bake-off target.
- **CosyVoice 3** ([FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice), 0.5B, Apache-2.0) remains a compact cloning fallback, but lacks native voice design and the fidelity/expressiveness of the newer contenders above.
- **Non-commercial open-weight models** such as [Higgs Audio v3 (`bosonai/higgs-audio-v3-tts-4b`)](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b) and [Mistral Voxtral TTS (`mistralai/Voxtral-4B-TTS-2603`)](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) (CC-BY-NC 4.0) are excluded from the permissive default stack.
- **Optional hosted API providers** (for users opting into cloud backends via the same provider interface): late-2026 Speech Arena leaders such as **Qwen-Audio-3.1-TTS (Plus/Flash)**, **Fish Audio S3 Pro**, **StepAudio 3 TTS**, and **MOSS-TTS 2.0 Pro (Preview)** are API-only without downloadable open weights.

The studio can request [local Glimmer drafts](#optional-local-text-drafts).
The text service runs separately. The production plan schedules large
text and speech models sequentially on a single GPU.

See [docs/MODELS.md](docs/MODELS.md) for selection criteria, deployment rules, and the bake-off design.

## Data availability

Quest text, gossip, IDs, NPC names, display models, race, sex, faction, zone, and quest associations are mostly available from community databases and existing VoiceOver projects. Complete canonical personality descriptions and authorized unique reference voices for every NPC are not available as a clean dataset.

Studio can import VoiceOver CSV files, CMaNGOS extracts, Questie Lua tables
and SavedVariables. Check the [input formats](docs/DATA_SOURCES.md) before
selecting a file. The following projects inform the adapters and mappings.

- [mrthinger/wow-voiceover](https://github.com/mrthinger/wow-voiceover), including its established dialogue and addon lookup contract.
- [carevass/wow-voiceover-tbc-wotlk](https://github.com/carevass/wow-voiceover-tbc-wotlk) for TBC/WotLK mappings and generation experience.
- [QuestieDB](https://github.com/Questie/QuestieDB) for quest, NPC, item, object, and correction data.
- [CMaNGOS Classic DB](https://github.com/cmangos/classic-db) and [CMaNGOS TBC DB](https://github.com/cmangos/tbc-db) as versioned world-data sources.
- SavedVariables captured by an addon, for dialogue missing from static sources. For World of Warcraft: Forever, use [WVR_Capture](docs/DATA_SOURCES.md#savedvariables-discovery).

Use a pinned snapshot and record the source and revision when importing it.

## World of Warcraft: Forever

Forever is a separate game version in the studio, `wow_forever`. Its quest and
gossip texts come from the server and no source with licensed texts is known, so
[capture them while you play](docs/DATA_SOURCES.md#savedvariables-discovery).
Lines that Classic Era already has can
[keep their script, approval and audio](docs/DATA_SOURCES.md#reuse-lines-of-another-game-version).

Export with the adapter `forever_voiceover`. VoiceOver 1.4.5 does not run on
Forever, so read [which player to use](docs/PLAYER_CONTRACT.md) first. Neither the
capture addon nor an exported module has been tested in the real Forever client.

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
  -> speech culture (race, faction, zone and subzone)
  -> race + sex + age + role archetype
  -> race + sex baseline
  -> narrator
```

The [speech cultures](docs/SPEECH_CULTURES.md) describe how each race, faction and region
speaks. They are optional, and projects without them keep their voices. An accent in a
description does not mean that an engine produces it: Qwen3-TTS VoiceDesign ignored the accents in
our test. The studio shows which accents the selected engine cannot reach, and only a person
can confirm one by ear.

For engines that support both voice design and cloning (such as Ming-3.0-tts, VoxCPM2, and Qwen3-TTS), the preferred rights-conscious workflow is to design an original voice from text, approve a short reference clip, and then reuse that locked reference (or reusable clone prompt, as in Qwen3-TTS Base) for all of that character's lines. User-supplied cloning references must be accompanied by appropriate permission.

## Desktop experience

The [Electron app](desktop/README.md) connects to a Python service on
the same computer. The **Model Cookbook** checks the GPU, disk and FFmpeg,
recommends [presets](recipes/cookbook_presets.json) and shows model terms
before downloading weights. It checks sizes and SHA-256 digests, including
upstream hashes where available. A recipe without a pinned revision follows
`main`. [Worker runtimes](#installed-local-speech-engines) need a separate
installation. The app can store a Hugging Face token in the system keyring
or keep it for the current session when no keyring is available.

1. **First Run** creates or opens a workspace and runs system diagnostics.
2. **Corpus** previews an import, applies it and reports coverage.
3. **Voice Studio** adds and approves original catalog voices and assigns them to NPCs.
4. **Script Review** displays the source, saves spoken edits as drafts and lets you approve the drafts on the current page.
5. **Generation Queue** builds and runs a batch with a configurable CPU job limit.
6. **Quality Review** masters audio with FFmpeg, checks the signal and optionally transcribes it with local Faster-Whisper. You choose whether to include warnings in bulk approval.
7. **Export** builds and validates a VoiceOver module, packages it as a ZIP and can install a selected build.

The optional **PySide6** shell uses the same `StudioService`. It also provides
individual profile creation and approval and queue pause and resume.

## Technology choices

- Python 3.11+ and SQLite for project state, provenance and the job queue
- Electron for the main desktop and PySide6 for the optional Qt shell
- Isolated subprocesses for local GPU models
- A loopback OpenAI-compatible endpoint for optional text drafts
- FFmpeg and FFprobe for audio conversion and inspection
- Faster-Whisper for optional local transcription

The core package uses the Python standard library. The GUI, test tools and
model runtimes can be installed independently.

## Quick start for contributors

From the repository root, create a Python environment and install the CLI.
Install FFmpeg and FFprobe on your system for the audio steps.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the system doctor, inspect hardware-matched cookbook presets, and initialize a project database:

```bash
wow-voice-remaker doctor
wow-voice-remaker cookbook list
wow-voice-remaker init-db --project ./projects/demo
wow-voice-remaker list-models
```

To start the [Electron app](desktop/README.md) from source, use Node.js
22.12 or newer and install its locked dependencies.

```bash
(cd desktop && npm ci && npm start)
```

Or install the optional PySide6 shell:

```bash
python -m pip install -e '.[gui]'
wow-voice-remaker-gui
```

Run the Python tests without model weights or a GPU. The suite skips
optional integrations when their dependencies are missing.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

GitHub runs the full suites on Linux and Windows for every push and pull
request to `master`. Leave the long runs to it and test locally what you
changed. Every job needs a `timeout-minutes` limit. Look for the cause of a
failed run before starting it again. Use standard runners only, larger ones
cost money even in public repositories. On a shared machine, start a full
local run or build with `nice -n 19` on at most three cores.

### Optional local text drafts

Text preparation uses deterministic rules by default. To request speech
drafts from an already running local Glimmer service, use

```bash
wow-voice-remaker text prepare --project ./projects/demo --use-llm --json
```

The client uses the `glimmer-local` alias at `http://127.0.0.1:8000/v1`
with the `wowvoice` project header and a 32K context budget. Set
`WOW_VR_GLIMMER_BASE_URL` or pass `--llm-base-url` to select another loopback
endpoint. This option starts no model and sends no credentials. It supplies
the selected source line, deterministic speech text and relevant factual
hints. When the service is offline, the remaining lines use the rules.
Check `llm_applied`, `fallback_count` and `llm_error_code` in the output.
Review the results explicitly. In this mode `--auto-approve` leaves every
draft pending.

In Electron, **Local Glimmer drafts** applies to the project's current locale.
The Qt script review option applies to the selected line.

### Parallel CPU jobs

Use the empty demo workspace from the quick start to try the bundled
200-line CSV. These commands approve the built-in voice designs and the
deterministic lines that pass the rules. Two sample lines contain unresolved
variables and need edits and separate review before a full export.

```bash
wow-voice-remaker corpus apply --project ./projects/demo --adapter voiceover_csv --path fixtures/vertical_slice/voiceover_sample.csv
wow-voice-remaker voices seed-archetypes --project ./projects/demo --auto-approve
wow-voice-remaker voices assign --project ./projects/demo
wow-voice-remaker text prepare --project ./projects/demo --auto-approve
wow-voice-remaker queue build --project ./projects/demo
```

The VoiceOver player never plays quest progress lines. Add `--skip-progress` to
`queue build`, or tick the box in **Generation Queue**, to leave them out. An export
without them still counts as complete. Jobs that are already in the queue stay there.

Choose the number of CPU workers for each step. The Electron app uses
one setting in **Generation Queue** for all three steps.

```bash
wow-voice-remaker queue run --project ./projects/demo --workers 8
wow-voice-remaker audio master --project ./projects/demo --workers 8
wow-voice-remaker qc run --project ./projects/demo --workers 8
```

Omit `--workers` for automatic sizing (up to eight jobs, leaving one CPU free when
possible). An explicit limit is capped at the process's available CPU count. Use
`--workers 1` for serial operation. `--batch-size` limits the jobs fetched together
and `--max-jobs` limits the entire queue run. Each synthetic subprocess has one
active job. Custom model workers, in-process synthesis and shared ASR calls stay
serial. Pausing drains running jobs and leaves unstarted jobs pending.

The standalone listening test can also use spare cores. The following command
renders the bundled synthetic corpus with two sample rates and three seeds.

```bash
wow-voice-remaker eval run --workers 8 --out ./outputs/listening
```

Open the reported `blind_review.html` to compare samples. The separate key
contains engine names and seeds. A repeated run keeps the prior packet intact.
Parallel evaluation is available for the built-in synthetic providers with
simulated or disabled ASR. Other providers run one sample at a time.

### Installed local speech engines

`queue run` uses the project's selected provider. For the built-in synthetic
provider it runs parallel CPU workers. For Ming, VoxCPM2, Qwen3, MOSS-TTS and
OmniVoice it checks the installed files, starts one isolated local worker and
checks the GPU memory budget. The desktop uses its CPU job selector for synthetic speech, mastering
and signal checks. Model inference stays serial.

Install the studio package and the corresponding [runtime](docs/MODELS.md)
in the worker's [isolated environment](docs/IMPLEMENTATION_PLAN.md#52-isolated-per-engine-worker-environments).
Use `WOW_VR_WORKER_VENVS_DIR` to change the parent of the worker environments
and `WOW_VR_MODELS_DIR` to change the local model directory. Download the
selected weights after license review. Qwen voice design also needs the
VoiceDesign companion, and each MOSS engine needs its
[codec recipe](docs/MODELS.md#moss-tts-v15-openmoss). The MOSS-TTS and OmniVoice
workers have not run with real weights yet. A missing installation leaves jobs
pending.
Projects with old real-model jobs labeled `synthetic-v1` need a queue rebuild.
Explicit `--provider synthetic-worker` and `--provider synthetic-inproc` runs
only process matching synthetic jobs.

### Local transcription

The default quality check runs FFmpeg on the CPU. To add independent ASR on
a CUDA workstation, install the studio wheel and `faster-whisper` in the
`asr-whisper` worker environment. Install the
[complete checkpoint](docs/MODELS.md#offline-transcription-files) in the model
catalog after reviewing its license. Select **Local Faster-Whisper** for one
quality review or run

```bash
wow-voice-remaker qc run --project ./projects/demo --asr-provider faster-whisper --workers 8
```

The CPU workers check audio in parallel. One local recognizer processes valid
recordings in order. This includes clips previously checked only for signal
quality or with `--asr-provider mock`. Add `--recheck` to replace previous
transcripts. A signal-only run preserves prior pronunciation and transcription
failures. Simulated transcripts are labeled in the review screen.

## Repository map

```text
.github/workflows/ci.yml      Linux + Windows model-free CI matrix
.github/workflows/release.yml Cross-platform Electron installer + Python wheel GitHub Releases
desktop/                      Electron desktop app with Model Cookbook and seven studio views
docs/                         Architecture, model cookbook, roadmap, implementation & test plan
addons/                       In-game capture addon for Forever and a player fix for TBC Anniversary
fixtures/                     100% original synthetic vertical-slice & bake-off fixtures (no Blizzard IP)
recipes/                      Reviewed model catalog, one-click cookbook presets, 40 archetypes, speech cultures, pronunciations
src/wow_voice_remaker/
  cli.py                      Dependency-light command line entry point
  config.py                   Project paths, system doctor, and WoW discovery
  cookbook/                   Hardware-aware recipe matcher & one-click Hugging Face provisioner
  server/                     Loopback-only authenticated JSON API for the Electron desktop app
  database.py                 SQLite WAL connection manager and forward migrations
  domain.py                   Stable domain types, canonical keys, and errors
  migrations/                 Versioned SQLite migrations
  storage/                    Content-addressed SHA-256 artifact store
  security/                   Keyring/env secret stores, log redaction, safe archive extraction
  recipes/                    Model/archetype recipe validation registry
  providers/                  Capability-aware contracts + synthetic TTS, loopback text, mock ASR
  workers/                    JSON-Lines stdio v1.0 supervisor, VRAM scheduler, synthetic worker
  corpus/                     VoiceOver CSV, CMaNGOS, Questie Lua, SavedVariables importers & coverage
  text/                       WoW token parser, 6-stage normalizer, pronunciation dict, LLM hook
  voices/                     Voice registry, speech cultures, fallback assignment, selective invalidation
  queue/                      Persistent render queue, canonical cache keys, crash recovery
  audio/                      Mastering presets, pure-Python PCM stats, real FFmpeg/ffprobe pipeline
  qc/                         Signal QC, WER/CER/watch-list/repetition QC, approval gating
  export/                     VoiceOver adapters for each client, player checks, validator, installer, bundle
  eval/                       Multi-seed bake-off runner and blind A/B review bundler
  services/                   Shared GUI-free StudioService facade
  gui/                        Optional PySide6 7-view desktop shell
tests/                        Python suites, Electron integration tests and installed-wheel checks
```

Runtime content is placed under a user-selected project directory and ignored by Git:

```text
data/raw/                     Imported source snapshots
data/references/              User-authorized voice references
data/cache/                   Model and derived caches
data/masters/                 Lossless generated masters
data/delivery/                Encoded addon audio
data/staging/                 Built addon modules
data/exports/                 Packaged ZIPs
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Speech cultures: a guide for listeners](docs/SPEECH_CULTURES.md)
- [Implementation plan and model-free test concept](docs/IMPLEMENTATION_PLAN.md)
- [Roadmap](docs/ROADMAP.md)
- [Model cookbook and evaluation](docs/MODELS.md)
- [Acoustic review of rendered speech](docs/AUDIO_REVIEW.md)
- [Corpus and data sources](docs/DATA_SOURCES.md)
- [Addon export contract](docs/ADDON_EXPORT.md)
- [Content, licensing, and provenance policy](docs/CONTENT_POLICY.md)

## Current ecosystem

The existing VoiceOver player is still an appropriate target: its Classic package was updated in July 2026, and the community TBC/WotLK modules were updated in June 2026. This project will initially generate compatible data modules instead of building another player.

## License

This repository's original source code, documentation, schemas, and synthetic test fixtures are licensed under the [MIT License](LICENSE). Third-party model weights, code, community databases, game content, voice references, and generated pack outputs remain subject to their own separate rights and licenses and must be tracked by provenance.
