# Implementation plan and model-free test concept

This document defines the concrete engineering plan and multi-layer verification strategy for **WOW Voice Remaker**. It bridges the current documentation baseline to a fully implemented, test-verified desktop and CLI application that can be built and tested end-to-end on CPU-only development hardware without installing any AI models, PyTorch, CUDA packages, or model weights, and then handed off cleanly to an RTX 4090 (24 GB VRAM) machine for real inference and model bake-off.

All technical decisions align with [Architecture](ARCHITECTURE.md), [Model cookbook and evaluation](MODELS.md), [Roadmap](ROADMAP.md), [Corpus and data sources](DATA_SOURCES.md), [VoiceOver addon export](ADDON_EXPORT.md), and [Content, licensing, and provenance policy](CONTENT_POLICY.md).

---

## 1. Current state audit and hardware split

### 1.1 Repository inventory (factual baseline)

As of commit `89d9018` (with local documentation updates for the December 2026 model stack), the repository contains **9 tracked files** and **zero implemented Python source, recipe, fixture, or test files**:

| Path | Current state | Notes |
| --- | --- | --- |
| `README.md` | Present (208 lines) | **Status drift on line 7:** claims schemas, provider contracts, model recipes, CLI, and PySide6 shell are already present. Must be corrected in WP-0 (or fulfilled as WP-0 through WP-9 land). |
| `pyproject.toml` | Present (36 lines) | Declares `requires-python = ">=3.11"`, zero core runtime `dependencies`, optional `gui` (`PySide6>=6.7,<7`) and `dev` (`pytest>=8,<9`, `ruff>=0.6`), and entry points `wow-voice-remaker = "wow_voice_remaker.cli:main"` and `wow-voice-remaker-gui = "wow_voice_remaker.gui.app:main"` pointing to not-yet-created modules under `src/`. |
| `.gitignore` | Present (32 lines) | Correctly excludes `.venv/`, `data/`, `projects/`, `models/`, `outputs/`, `exports/`, `*.sqlite3*`, `.env*`, `*.key`, `*.pem`. |
| `docs/ARCHITECTURE.md` | Present (173 lines) | Complete architectural design, 10 core SQLite tables, provider contracts, security policy. |
| `docs/MODELS.md` | Present (158 lines) | Updated December 2026 stack (`Ming-3.0-tts`, `VoxCPM2`, `Qwen3-TTS`, `MOSS-TTS v1.5`, `OmniVoice`, optional `Fish Audio Drama 3`, `Qwen3.8-27B` text model) and model-free testing rule. |
| `docs/ROADMAP.md` | Present (100 lines) | Accurately records Phase 0 as `in progress (documentation complete; code scaffolding and tests pending)`. |
| `docs/DATA_SOURCES.md` | Present (131 lines) | Source policy, importers, canonical entities, reconciliation rules, dynamic text, coverage reporting. |
| `docs/ADDON_EXPORT.md` | Present (105 lines) | VoiceOver data module strategy, audio mastering pipeline, strict validation, backup-safe installation, packaging. |
| `docs/CONTENT_POLICY.md` | Present (91 lines) | Separate rights layers, provenance rules, zero Blizzard assets in Git, AI/watermark disclosure requirements. |
| `src/wow_voice_remaker/` | **Missing** | Entire application package, CLI, DB, providers, workers, mastering, QC, exporter, services, GUI. |
| `recipes/` | **Missing** | `recipes/models.json`, archetype catalog (`recipes/archetypes.json`), recipe schema metadata. |
| `fixtures/` | **Missing** | 100% original/synthetic redistributable test corpora, Warcraft-style bake-off texts, golden export snapshots. |
| `tests/` | **Missing** | Entire model-free and GPU-conformance test suite. |
| `.github/workflows/` | **Missing** | Linux + Windows model-free CI workflow. |
| `LICENSE` | **Missing** | Project license is intentionally unselected (`README.md` blocks redistribution until added). |

### 1.2 Development environment baseline and hard constraints

Observed CPU-only development host characteristics:

- **OS / CPU:** Linux `x86_64`, 6 cores, no GPU (`nvidia-smi` absent).
- **Python:** `3.14.4` installed (`sqlite3` `3.46.1` bundled); project targets `>=3.11`.
  - **Python 3.11–3.14 compatibility rules:** Never import stdlib modules removed in Python 3.13 (specifically `audioop` — use `wave`, `struct`, `array`, and `math` for all PCM handling). Store all SQLite timestamps as explicit ISO-8601 UTC strings (`YYYY-MM-DDTHH:MM:SSZ`) rather than deprecated implicit `sqlite3` datetime adapters.
- **Audio binaries:** `/usr/bin/ffmpeg` (`8.0.1`) and `/usr/bin/ffprobe` installed with verified support for encoders `pcm_s16le`, `flac`, `libmp3lame`, `libvorbis` and filters `silenceremove`, `afade`, `loudnorm`, `ebur128`, `astats`.
- **Hard environment constraint:** **Do NOT install PyTorch, CUDA/cuDNN, `transformers`, `vllm`, `ollama`, `llama-server`, `faster-whisper`, or download any AI model weights on this CPU-only development machine or on standard GitHub Actions CI runners.** Every non-inference subsystem must build, run, and pass automated tests strictly without AI runtimes or weights.

### 1.3 Hardware responsibility matrix

| Subsystem | Built & verified on CPU-only dev machine + CI | Deferred to RTX 4090 (24 GB VRAM) machine | Shared contract / handoff bridge |
| --- | --- | --- | --- |
| CLI, config, doctor, project directories | Full implementation & tests (CPU/no-GPU diagnostics) | GPU/VRAM live probe verification via `nvidia-smi` | `GpuProbe` protocol (`NvidiaSmiGpuProbe` vs `MockGpuProbe`) |
| SQLite schema, migrations, artifact store, provenance | 100% implementation & tests | Runs unchanged on same SQLite file | Versioned SQL migrations + SHA-256 artifact layout |
| Model recipes (`recipes/models.json`) | Full schema, Dec 2026 metadata, license/disclosure gates | Populate measured download sizes & verified commit SHAs | `RecipeRegistry` validator |
| Worker supervisor, stdio JSON-RPC IPC, VRAM scheduler | 100% implementation, fault injection, mocked VRAM transitions | Live exclusive-GPU lifecycle with real model servers | Versioned stdio JSON-Lines protocol v1.0 |
| TTS providers & synthesis | `SyntheticTTSWorker` + `SyntheticTTSProvider` (deterministic WAV + fault injection) | Real isolated worker venvs (`Ming-3.0-tts`, `VoxCPM2`, `Qwen3-TTS`, `MOSS-TTS v1.5`, `OmniVoice`, optional `Fish Audio Drama 3`) | `TTSProvider` & worker RPC conformance suite (Layer 7) |
| Text LLM provider | `OpenAICompatibleTextProvider` tested against loopback `MockTextProvider` HTTP server | Live `Qwen3.8-27B` via Ollama Q4 / `llama-server` (8K–16K ctx) | Strict JSON-schema request/response contract |
| ASR verification | `MockASRProvider` testing WER/CER, entity watch-list, repetition detection | Real `faster-whisper` local worker | `ASRProvider` protocol & QC rule engine |
| Corpus import, reconciliation, coverage reports | 100% implementation against original synthetic fixtures | Importing user-supplied real Classic/TBC community snapshots | Two-phase `inspect`/`apply` importer protocol |
| Text normalization & pronunciation dictionary | 100% implementation & exhaustive unit tests | Optional LLM-assisted revision proposals | Immutable `utterance` + versioned `utterance_revision` |
| Voice registry, archetypes, fallback assignment | 100% implementation (30–60 original fantasy archetypes) | Designing/locking real neural voice references & clone prompts | `voice_profile` + `voice_assignment` precedence |
| Persistent render queue & content-addressed cache | 100% implementation, crash-resume & selective invalidation | Full corpus bulk rendering + throughput/disk telemetry | Deterministic cache key hash specification |
| Audio mastering & signal QC | 100% real `ffmpeg`/`ffprobe` mastering, encoding, decode-back, signal QC | Identical pipeline run on neural WAV masters | Mastering presets + QC thresholds |
| VoiceOver addon export, validator, installer, ZIP | 100% implementation, negative tests, golden fixtures, fake-WoW install | In-game playback verification in Classic / TBC VoiceOver player | Adapter-owned golden fixtures + manifest schema |
| PySide6 7-view desktop GUI | 100% implementation & headless `QT_QPA_PLATFORM=offscreen` tests | Interactive human auditioning, blind A/B bake-off, live install | `ApplicationService` facade (zero business logic in GUI) |

---

## 2. Target repository and module architecture

### 2.1 Concrete repository file tree

The package preserves the top-level modules referenced in `README.md` (`cli.py`, `config.py`, `database.py`, `domain.py`, `providers/`, `gui/`) and `pyproject.toml` entry points (`wow_voice_remaker.cli:main`, `wow_voice_remaker.gui.app:main`), expanding cleanly into focused subpackages:

```text
WoW_Voice_Remaker/
├── .github/
│   └── workflows/
│       └── ci.yml                          # Linux + Windows model-free CI matrix
├── docs/
│   ├── ADDON_EXPORT.md
│   ├── ARCHITECTURE.md
│   ├── CONTENT_POLICY.md
│   ├── DATA_SOURCES.md
│   ├── IMPLEMENTATION_PLAN.md              # This document
│   ├── MODELS.md
│   └── ROADMAP.md
├── recipes/
│   ├── models.json                         # Dec 2026 reviewed model catalog (metadata-only)
│   ├── archetypes.json                     # 36-60 original fantasy voice archetypes (redistributable)
│   └── sample_pronunciations.json          # Original fantasy pronunciation entries (redistributable)
├── fixtures/                               # 100% ORIGINAL/SYNTHETIC — ZERO Blizzard IP
│   ├── vertical_slice/
│   │   ├── README.md                       # Provenance attestation (original synthetic corpus)
│   │   ├── voiceover_sample.csv            # 20 original NPCs, 200 original lines, 8 archetypes
│   │   ├── cmangos_extract_sample.json     # Synthetic CMaNGOS-shaped creature/quest/gossip extract
│   │   ├── questie_supplement_sample.lua   # Synthetic Questie-shaped Lua correction table
│   │   ├── savedvariables_sample.lua       # Synthetic WoW SavedVariables discovery capture
│   │   ├── display_model_map.json          # Versioned synthetic display_id -> race/sex map
│   │   └── golden_exports/
│   │       └── classic_era_voiceover/      # Expected .toc, lookup-data.lua, sound-length-data.lua, manifest schema
│   └── bakeoff_eval/
│       ├── eval_corpus.json                # Original Warcraft-style eval lines (all 10 docs/MODELS.md categories)
│       └── entity_watchlist.json           # Invented fantasy names/places for pronunciation scoring
├── src/
│   └── wow_voice_remaker/
│       ├── __init__.py                     # Package version and public metadata
│       ├── cli.py                          # Stdlib argparse CLI (`wow-voice-remaker`)
│       ├── config.py                       # ProjectPaths, AppConfig, system doctor, WoW path discovery
│       ├── domain.py                       # Immutable dataclasses, enums, canonical keys, error hierarchy
│       ├── database.py                     # SQLite connection manager, PRAGMAs, migration runner, repositories
│       ├── migrations/
│       │   ├── __init__.py
│       │   └── v0001_initial.py            # Forward SQL migration creating all canonical tables
│       ├── storage/
│       │   ├── __init__.py
│       │   └── artifact_store.py           # Content-addressed SHA-256 store + atomic write/verify/cleanup
│       ├── recipes/
│       │   ├── __init__.py
│       │   └── registry.py                 # Load/validate recipes/models.json & archetypes.json
│       ├── security/
│       │   ├── __init__.py
│       │   ├── secrets.py                  # SecretStore protocol (Keyring optional, Env, Memory) + log redactor
│       │   └── archives.py                 # Safe zip/tar extraction (path traversal, symlink, size limits)
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── contracts.py                # TTSProvider, TextProvider, ASRProvider, CapabilitySet dataclasses
│       │   ├── synthetic_tts.py            # Deterministic pure-Python PCM TTS provider + fault injection
│       │   ├── text_openai.py              # OpenAI-compatible HTTP client (stdlib urllib) + JSON-schema guard
│       │   ├── mock_text.py                # Deterministic MockTextProvider + loopback HTTP test server
│       │   └── mock_asr.py                 # Deterministic MockASRProvider (WER/CER/watchlist/repetition)
│       ├── workers/
│       │   ├── __init__.py
│       │   ├── protocol.py                 # JSON-Lines stdio RPC v1.0 framing, schemas, error codes
│       │   ├── supervisor.py               # Managed subprocess lifecycle, timeouts, cancel, crash recovery
│       │   ├── gpu_probe.py                # GpuProbe protocol, NvidiaSmiGpuProbe, MockGpuProbe
│       │   ├── vram_scheduler.py           # Exclusive-GPU scheduler for 24 GB cards (unload -> measure -> run)
│       │   ├── synthetic_tts_worker.py     # Runnable subprocess (`python -m ...synthetic_tts_worker`)
│       │   └── real_worker_templates/      # Lightweight stdio wrapper entrypoints invoked inside GPU venvs
│       │       ├── __init__.py
│       │       └── base_worker.py          # Reusable stdio RPC loop base class for real GPU workers
│       ├── corpus/
│       │   ├── __init__.py
│       │   ├── base.py                     # CorpusImporter protocol (`inspect`, `apply`), ImportReport
│       │   ├── voiceover_csv.py            # mrthinger/wow-voiceover & TBC CSV importer
│       │   ├── cmangos_adapter.py          # CMaNGOS Classic/TBC structured extract importer
│       │   ├── questie_adapter.py          # QuestieDB Lua table subset parser & reconciler
│       │   ├── savedvariables.py           # SavedVariables Lua capture parser
│       │   └── reconciliation.py           # Canonical key matching, conflicts, source priority, coverage report
│       ├── text/
│       │   ├── __init__.py
│       │   ├── wow_tokens.py               # Parse $N/$C/$R/$G/$B, |c...|r, |H...|h, |T...|t
│       │   ├── normalizer.py               # Deterministic 6-stage normalization & sentence chunking
│       │   ├── pronunciation.py            # Project pronunciation dictionary & longest-match applier
│       │   └── llm_reviser.py              # Optional structured LLM speech-revision & casting-brief hook
│       ├── voices/
│       │   ├── __init__.py
│       │   ├── registry.py                 # VoiceProfile CRUD, versioning, retirement, provenance checks
│       │   ├── assignment.py               # 5-tier deterministic fallback resolver
│       │   └── invalidation.py             # Selective cache/render invalidation on profile or rule changes
│       ├── queue/
│       │   ├── __init__.py
│       │   ├── cache_key.py                # Canonical SHA-256 render cache key builder
│       │   └── manager.py                  # Persistent SQLite job queue, leases, crash recovery, pause/resume
│       ├── audio/
│       │   ├── __init__.py
│       │   ├── presets.py                  # Mastering & encoding presets per target WoW client
│       │   ├── pcm.py                      # Pure-Python WAV/PCM reader & stats (zero audioop/numpy)
│       │   └── mastering.py                # Real FFmpeg/ffprobe pipeline (trim, fade, loudnorm, encode, verify)
│       ├── qc/
│       │   ├── __init__.py
│       │   ├── signal_qc.py                # Clipping, true peak, DC offset, silence ratio, duration plausibility
│       │   ├── text_qc.py                  # WER/CER calculation, entity watch-list, hallucination repetition check
│       │   └── pipeline.py                 # Combined automated QC runner & approval triage
│       ├── export/
│       │   ├── __init__.py
│       │   ├── base.py                     # ExportAdapter protocol, StagingPlan, ValidationReport
│       │   ├── lua_writer.py               # Deterministic Lua table serializer & syntax sanity checker
│       │   ├── manifest.py                 # Provenance, coverage, AI/license/watermark manifest builder
│       │   ├── voiceover_classic.py        # Classic / Classic Era VoiceOver adapter (+ TBC Anniversary)
│       │   ├── legacy_adapters.py          # Isolated 1.12.1 and 2.4.3 adapter shells (distinct audio policy)
│       │   ├── validator.py                # Strict staging tree validator (all negative checks)
│       │   └── installer.py                # Backup-safe atomic WoW AddOns installer + ZIP packager
│       ├── eval/
│       │   ├── __init__.py
│       │   └── bakeoff.py                  # Multi-take evaluation harness & blind A/B bundle generator
│       ├── services/
│       │   ├── __init__.py
│       │   └── studio_service.py           # Shared ApplicationService facade used by both CLI and GUI
│       └── gui/
│           ├── __init__.py
│           ├── app.py                      # PySide6 entrypoint (`wow-voice-remaker-gui`)
│           ├── main_window.py              # 7-view navigation shell + service binding
│           ├── capability_panel.py         # Dynamic control generator driven strictly by CapabilitySet
│           ├── license_dialog.py           # Mandatory upstream license/terms gate before download/use
│           └── views/
│               ├── __init__.py
│               ├── first_run_view.py       # System doctor, GPU/FFmpeg/disk/WoW discovery
│               ├── corpus_view.py          # Snapshot inspect/apply, coverage, conflict resolution
│               ├── voice_studio_view.py    # Archetypes, profile design/audition/lock, assignment
│               ├── script_review_view.py   # Immutable source text beside editable speech revision
│               ├── queue_view.py           # Batch estimates, pause/resume/retry, logs, checkpoints
│               ├── quality_review_view.py  # Signal/ASR QC flags, pronunciation alerts, approve/reject
│               └── export_view.py          # Target adapter, validation report, atomic install & ZIP
└── tests/
    ├── __init__.py
    ├── helpers.py                          # Shared temp workspace factories & assertion helpers
    ├── unit/                               # Layer 1: stdlib-only unit tests
    ├── ipc/                                # Layer 2: real subprocess worker & fault-injection tests
    ├── providers/                          # Layer 3: synthetic TTS, loopback HTTP text mock, mock ASR tests
    ├── audio/                              # Layer 4: real FFmpeg/ffprobe mastering & signal QC tests
    ├── e2e/                                # Layer 5: vertical slice, golden snapshots, crash-resume, negative export
    ├── gui/                                # Layer 6: PySide6 offscreen tests + architectural boundary AST checks
    └── gpu_conformance/                    # Layer 7: opted-in RTX 4090 worker & bake-off conformance suite
```

### 2.2 Strict dependency layering

Every module must obey one-way dependency rules verified automatically in CI:

```mermaid
flowchart TB
    L4["Layer D: External GPU Worker Venvs (RTX 4090 only)<br/>PyTorch, CUDA, Ming-3.0-tts, VoxCPM2, Qwen3-TTS, MOSS-TTS, OmniVoice, Fish Drama 3, faster-whisper"]
    L3["Layer C: Optional GUI Extra (.[gui])<br/>PySide6 >= 6.7,<7 — widgets only, delegates to ApplicationService"]
    L2["Layer B: Audio & Signal Inspection<br/>Python stdlib + system ffmpeg / ffprobe binaries (shell=False)"]
    L1["Layer A: Core Package (dependencies = [])<br/>Python 3.11+ stdlib ONLY — domain, SQLite, migrations, recipes, security, corpus, text, voices, queue, IPC supervisor, mocks, exporter, services, CLI"]

    L3 --> L1
    L2 --> L1
    L1 -. "stdio JSON-Lines RPC v1.0 (process boundary)" .-> L4
```

Hard boundary rules:

1. **Layer A (`core`)** has `dependencies = []` in `pyproject.toml`. No third-party imports are allowed at module import time. Optional OS keyring integration uses lazy `import keyring` inside `KeyringSecretStore` with graceful fallback to `EnvSecretStore` or `MemorySecretStore`.
2. **Layer B (`audio`, `qc.signal_qc`)** uses only Python stdlib (`subprocess`, `wave`, `struct`, `json`, `math`) plus system `ffmpeg` and `ffprobe` executables resolved via `shutil.which` (or explicit configured paths). Never invoke a shell (`shell=False` always).
3. **Layer C (`gui`)** imports only `PySide6`, `wow_voice_remaker.services`, `wow_voice_remaker.domain`, `wow_voice_remaker.config`, and `wow_voice_remaker.providers.contracts`. A static AST test in Layer 6 fails the build if any module under `wow_voice_remaker.gui` imports `torch`, `cuda`, `sqlite3`, `wow_voice_remaker.database`, or spawns `ffmpeg`/workers directly.
4. **Layer D (`gpu-workers`)** is never installed into the application's core virtual environment. Each TTS or ASR engine lives in its own isolated virtual environment on the GPU host and communicates exclusively across the stdio JSON-RPC boundary.

### 2.3 Runtime workspace layout

Consistent with `README.md` and `.gitignore`, all mutable project state lives under a user-selected workspace directory outside Git:

```text
<project_root>/
├── project.sqlite3               # Canonical SQLite database (WAL mode)
├── logs/                         # Redacted application and worker stderr logs
└── data/
    ├── raw/                      # Pinned imported source snapshots (read-only after ingest)
    ├── references/               # User-authorized voice reference WAVs + transcripts
    ├── cache/                    # Reusable speaker prompts and derived transient caches
    ├── masters/                  # Content-addressed lossless WAV masters (sha256[:2]/sha256.wav)
    ├── delivery/                 # Content-addressed mastered MP3/OGG delivery files
    ├── staging/                  # Ephemeral export build staging directories
    └── exports/                  # Validated output addon directories, ZIPs, install receipts
```

---

## 3. Model-free test concept and verification architecture

### 3.1 Multi-layer verification pyramid

The test architecture guarantees that **100% of non-inference logic, subprocess IPC, audio mastering, signal/ASR QC logic, export validation, crash recovery, and GUI wiring** is verified locally on CPU-only hardware and on every CI commit, while reusing the exact same contracts for RTX 4090 GPU handoff.

| Layer | Directory | Runner | External dependencies | Target environment | Budget |
| --- | --- | --- | --- | --- | --- |
| **Layer 1: Unit** | `tests/unit/` | `python3 -m unittest` (also `pytest`) | Python 3.11+ stdlib only | CPU dev + Linux/Windows CI | < 3 s |
| **Layer 2: IPC & Supervisor** | `tests/ipc/` | `python3 -m unittest` | Stdlib + spawned Python child | CPU dev + Linux/Windows CI | < 8 s |
| **Layer 3: Synthetic & Mock Providers** | `tests/providers/` | `python3 -m unittest` | Stdlib + loopback TCP (`127.0.0.1:0`) | CPU dev + Linux/Windows CI | < 5 s |
| **Layer 4: Real Audio & Signal QC** | `tests/audio/` | `python3 -m unittest` | Stdlib + system `ffmpeg`/`ffprobe` | CPU dev + Linux/Windows CI | < 15 s |
| **Layer 5: E2E Vertical Slice & Export** | `tests/e2e/` | `python3 -m unittest` | Stdlib + system `ffmpeg`/`ffprobe` | CPU dev + Linux/Windows CI | < 30 s |
| **Layer 6: Headless GUI** | `tests/gui/` | `pytest` / `unittest` (`QT_QPA_PLATFORM=offscreen`) | Optional `.[gui]` (`PySide6`) | CPU dev (optional venv) + CI GUI job | < 10 s |
| **Layer 7: GPU Conformance & Bake-off** | `tests/gpu_conformance/` | `WOW_VR_ENABLE_GPU_TESTS=1 pytest -m gpu` | RTX 4090 + isolated engine venvs + weights | RTX 4090 machine only | 2–20 min |

```mermaid
flowchart BT
    L1["Layer 1: Stdlib Unit Tests<br/>Domain, SQLite, Cache Keys, Text Rules, Voices, VRAM Mock, Security"]
    L2["Layer 2: Subprocess Worker & IPC Contract Tests<br/>JSON-Lines stdio v1.0 + Fault Injection"]
    L3["Layer 3: Synthetic TTS, Loopback Text HTTP & Mock ASR Tests"]
    L4["Layer 4: Real FFmpeg Mastering & Signal QC Integration Tests"]
    L5["Layer 5: E2E Vertical Slice, Crash-Resume & Golden Addon Export Tests"]
    L6["Layer 6: Headless PySide6 GUI & Architecture Boundary Tests"]
    L7["Layer 7: Opt-In RTX 4090 Worker Conformance & Warcraft Bake-Off"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
    L2 -. "Same RPC contract" .-> L7
    L4 -. "Same Mastering & QC" .-> L7
```

---

### 3.2 Layer 1: Dependency-free unit tests (`tests/unit/`)

Runnable without installing any third-party package:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests/unit -v
```

Required test modules and exact assertions:

1. **`test_domain_and_keys.py`**
   - Canonical speaker key uniqueness: `(game_flavor="classic_era", entity_type="creature", entity_id=1001)` is distinct from `(game_flavor="tbc", entity_type="creature", entity_id=1001)` and from `(game_flavor="classic_era", entity_type="gameobject", entity_id=1001)`.
   - Canonical utterance identity: two NPCs speaking identical text (`"Well met, traveler."`) produce distinct utterance keys and independent revisions/renders.
   - Enum validation for `GameFlavor`, `ContentType` (`accept`, `progress`, `complete`, `gossip`, `scripted`, `item`, `object`, `narrator`), `JobState` (`pending`, `running`, `succeeded`, `failed`, `cancelled`, `approved`), and `DynamicVarPolicy`.

2. **`test_database_and_migrations.py`**
   - Fresh DB initializes WAL mode, `PRAGMA foreign_keys = ON`, and creates all 10 core tables (`project`, `corpus_source`, `npc`, `utterance`, `utterance_revision`, `voice_profile`, `voice_assignment`, `render_job`, `artifact`, `export_build`) plus supporting tables (`schema_migrations`, `pronunciation_entry`, `reconciliation_conflict`, `display_model_map`, `qc_result`, `voice_delivery_anchor`).
   - Running migrations twice is strictly idempotent.
   - A synthetic failing migration rolls back cleanly without advancing `schema_migrations`.
   - Opening a DB created by a newer schema version raises a typed `IncompatibleSchemaError`.
   - Foreign-key violation (e.g., `utterance_revision` referencing nonexistent `utterance_id`) raises `sqlite3.IntegrityError`.

3. **`test_cache_keys_and_invalidation.py`**
   - Render cache key hashes canonical JSON of exact fields:
     `game_flavor`, `locale`, `utterance_revision_hash`, `voice_profile_revision_hash`, `tts_provider_id`, `tts_model_revision`, `generation_params`, `mastering_preset_hash`.
   - Changing any single component produces a new SHA-256 cache key.
   - Changing non-acoustic metadata (e.g., `voice_profile.notes` or `npc.ui_bookmark`) keeps the cache key identical.
   - Selective invalidation matrix: modifying Profile A invalidates only utterances whose effective resolved assignment is Profile A; utterances assigned to Profile B or locked to an exact override remain valid (`approved` artifacts untouched).

4. **`test_text_normalization.py`**
   - Enforces the exact 6-stage deterministic pipeline order from `docs/ARCHITECTURE.md`:
     1. WoW variable/format parsing: `$N`/`$n` (player name), `$C`/`$c` (class), `$R`/`$r` (race), `$Gmale:female;` (sex conditional), `$B`/`$b` (line break), `|cAARRGGBB...|r` (color code), `|Hitem:...|h[Item Name]|h` (hyperlink keeping display label), `|T...|t` (inline texture stripped).
     2. Conditional/dynamic-variable policy per target:
        - `strict_neutral`: `$N` -> `"adventurer"` (or configurable neutral noun), `$C` -> `"champion"`, `$R` -> `"traveler"`, `$Gbrother:sister;` -> `"comrade"` (or documented neutral choice), with every substitution recorded in `transformation_log`.
        - `omit_dynamic`: flags utterances containing unresolvable dynamic variables as `excluded_dynamic` for coverage reporting.
        - `variant_expand`: emits finite pre-generated variant keys (e.g., `sex=male`, `sex=female`) for future enhanced players.
     3. Presentation-only markup removal and whitespace normalization.
     4. Pronunciation dictionary substitution (longest-match first, case-insensitive lookup with word-boundary protection so replacing `"Valdris"` never mutates `"Valdrisian"` unless explicitly defined).
     5. Number, currency (`12g 45s 8c` -> `"12 gold, 45 silver, and 8 copper"`), item count (`x5` -> `"5"`), rank/Roman numeral (`Tier III` -> `"Tier 3"`), and abbreviation expansion (`Capt.` -> `"Captain"`, `Lt.` -> `"Lieutenant"`).
     6. Safe sentence-boundary splitting for overlong passages (never splits inside words or quoted dialogue unless forced by hard limit; preserves deterministic chunk order).
   - Verifies `utterance.source_text` is never mutated.

5. **`test_voice_assignment.py`**
   - Tests all 5 precedence levels from `README.md`:
     1. `exact_npc` profile -> wins over everything.
     2. `named_override` -> wins when no exact NPC profile exists.
     3. `archetype` (`race + sex + age_band + role`) -> wins when factual/inferred traits match an active archetype.
     4. `race_sex_baseline` (`race + sex`) -> fallback when age/role is unknown or unmatched.
     5. `narrator` -> final deterministic fallback when race/sex is missing (e.g., plaques/objects/unknown display model).
   - Deterministic tie-breaking when multiple active archetypes match at the same specificity (explicit priority + stable hash of canonical speaker key so an NPC never randomly drifts between runs).
   - Retired profile resolution follows `replaced_by_profile_id` lineage or flags re-assignment explicitly.

6. **`test_vram_scheduler.py`**
   - Uses `MockGpuProbe` simulating a 24,576 MB RTX 4090 with configurable `vram_free_mb` and `vram_used_mb`.
   - Verifies exclusive-GPU policy:
     - When text LLM (`qwen3.8-27b`, 18,432 MB) is loaded, requesting a TTS batch (`ming3-tts-tiny`, 18,432 MB) forces sequential drain + unload of the text server, re-probes free VRAM, and only launches TTS once `measured_free_mb >= required_mb + safety_margin_mb` (default 1,536 MB).
     - Refuses to start a worker if measured free VRAM remains insufficient (e.g., external process holding 12 GB VRAM) and raises `InsufficientVramError` with actionable diagnostics instead of assuming it will fit.
     - Allows concurrent CPU-only FFmpeg mastering tasks while a GPU worker holds the exclusive GPU lease.

7. **`test_recipes_validation.py`**
   - Validates `recipes/models.json` against strict structural rules: unique `id`, valid `task` (`tts`, `text`, `asr`), non-empty `upstream_repo`, `license_id`, `license_url`, `recommended_dtype`, `vram_estimate_gb`, `requires_remote_code` (boolean, default `false`), `requires_auth` (boolean), `capabilities`, `disclosure_requirements` (e.g., `fish-drama-3` requires attribution & revenue-tier notice; archived `chatterbox-v3` if listed as legacy reference requires `perth_watermark` disclosure), and `default_tier` (`primary_default`, `alternative`, `optional_heavy`, `text_analysis`, `archived_reference`).
   - Verifies no excluded non-commercial model (`higgs-audio-v3`, `voxtral-tts`, `f5-tts`) is tagged `primary_default`.

8. **`test_security_and_redaction.py`**
   - Archive extraction (`security/archives.py`): rejects `../evil.txt`, `/etc/passwd`, Windows drive paths (`C:\evil`), symlink escaping extraction root, and zip bombs exceeding `max_files` or `max_uncompressed_bytes`.
   - Secret redaction (`security/secrets.py`): strips registered API keys, `Bearer ...` headers, `sk-...` tokens, and configured private project root paths from log records and exported debug bundles.
   - `SecretStore`: verifies `MemorySecretStore` and `EnvSecretStore` never write secrets to SQLite or plaintext config JSON.

---

### 3.3 Layer 2: Subprocess worker and IPC contract tests (`tests/ipc/`)

#### Protocol specification: JSON-Lines over stdio (`protocol_version = "1.0"`)

All managed GPU and synthetic workers communicate with `WorkerSupervisor` using newline-delimited UTF-8 JSON frames over `stdin` (supervisor -> worker) and `stdout` (worker -> supervisor). Worker human-readable logs go strictly to `stderr` so `stdout` never mixes prose with frames. Maximum frame size is enforced (default 4 MiB).

**Request frame:**
```json
{
  "protocol_version": "1.0",
  "id": "req-0001",
  "method": "synthesize",
  "params": {}
}
```

**Success response frame:**
```json
{
  "protocol_version": "1.0",
  "id": "req-0001",
  "ok": true,
  "result": {}
}
```

**Error response frame:**
```json
{
  "protocol_version": "1.0",
  "id": "req-0001",
  "ok": false,
  "error": {
    "code": "E_CUDA_OOM",
    "message": "Simulated VRAM allocation failure",
    "retryable": true,
    "details": {"vram_free_mb": 256}
  }
}
```

**Progress notification frame (worker -> supervisor, `id: null`):**
```json
{
  "protocol_version": "1.0",
  "id": null,
  "event": "progress",
  "data": {"job_id": "job-42", "percent": 50, "stage": "vocoder"}
}
```

#### Required RPC methods

| Method | Request `params` | Response `result` |
| --- | --- | --- |
| `handshake` | `{"client_version": "0.1.0", "expected_protocol": "1.0", "session_token": "<hex>"}` | `{"protocol_version": "1.0", "worker_id": "...", "engine_id": "...", "model_revision": "...", "device": "cpu\|cuda:0", "dtype": "pcm16\|bf16\|fp16\|int4", "pid": 12345}` |
| `health` | `{}` | `{"status": "ok\|degraded\|unloading", "uptime_s": 12.4, "vram_used_mb": 0, "vram_free_mb": 0, "active_jobs": 0}` |
| `capabilities` | `{}` | `{"voice_cloning": true, "voice_design": true, "reusable_prompt_extraction": false, "instruction_style_control": true, "multilingual_synthesis": true, "batch_generation": true, "streaming": false, "pronunciation_controls": false, "deterministic_seed": true, "supported_languages": ["enUS", "deDE", "frFR", "esES"], "native_sample_rate_hz": 44100, "disclosures": []}` |
| `synthesize` | `{"job_id": "...", "text": "...", "locale": "enUS", "voice_profile_id": "...", "reference_audio_path": null, "reference_transcript": null, "reusable_prompt_path": null, "delivery": {"style": "neutral", "pace": 1.0, "energy": 0.5, "instruction": ""}, "seed": 1001, "output_wav_path": "/abs/path/out.wav", "fault_inject": null}` | `{"output_wav_path": "...", "sha256": "...", "sample_rate_hz": 44100, "channels": 1, "duration_ms": 2840, "rtf": 0.04, "peak_vram_mb": 0, "warnings": []}` |
| `design_voice` | `{"request_id": "...", "description": "Gravelly elderly highland smith...", "audition_text": "...", "locale": "enUS", "seed": 42, "output_wav_path": "/abs/path/ref.wav"}` | `{"output_wav_path": "...", "sha256": "...", "sample_rate_hz": 44100, "duration_ms": 3400, "reusable_prompt_path": null}` |
| `extract_prompt` | `{"reference_audio_path": "...", "reference_transcript": "...", "output_prompt_path": "..."}` | `{"reusable_prompt_path": "...", "sha256": "...", "format_version": "1"}` (or `E_UNSUPPORTED_CAPABILITY` if `reusable_prompt_extraction` is `false`) |
| `transcribe` | `{"job_id": "...", "audio_path": "...", "locale": "enUS"}` | `{"text": "Hello", "locale": "enUS", "model_id": "...", "confidence": 0.9, "segments": []}` |
| `cancel` | `{"job_id": "..."}` | `{"job_id": "...", "cancelled": true}` |
| `shutdown` | `{"timeout_s": 10}` | `{"status": "shutting_down"}` followed by clean exit code `0` |

**Standardized error codes:** `E_PROTOCOL_VERSION`, `E_INVALID_PARAMS`, `E_UNSUPPORTED_CAPABILITY`, `E_CUDA_OOM`, `E_MODEL_LOAD`, `E_SYNTHESIS_FAILED`, `E_TRANSCRIPTION_FAILED`, `E_CANCELLED`, `E_TIMEOUT`, `E_WORKER_CRASHED`, `E_MALFORMED_FRAME`.

#### Real subprocess tests (`tests/ipc/test_worker_supervisor.py`)

Spawns `sys.executable -m wow_voice_remaker.workers.synthetic_tts_worker` as a real OS child process and tests:

1. **Full happy path:** `spawn -> handshake -> capabilities -> health -> design_voice -> synthesize (3 jobs) -> shutdown` with clean exit code `0` and verified WAV output hashes on disk.
2. **Hard crash mid-synthesis:** `fault_inject="crash_sigkill"` causes the child to call `os._exit(137)` mid-request. Assert `WorkerSupervisor` detects EOF promptly, returns `E_WORKER_CRASHED` (`retryable=True`), reaps the child PID (no zombie), and successfully respawns a healthy replacement worker.
3. **Hang / timeout escalation:** `fault_inject="hang_forever"` blocks the worker past a 0.5 s test timeout. Assert supervisor sends `cancel`, escalates `SIGTERM` -> `SIGKILL`, returns `E_TIMEOUT`, and leaves zero lingering processes.
4. **Corrupted stdout / invalid JSON:** `fault_inject="corrupt_stdout"` prints `<<<NOT JSON>>>` to stdout. Assert supervisor fails the active request with `E_MALFORMED_FRAME`, terminates the corrupted worker, and records captured stderr diagnostics.
5. **Partial batch failure:** batch of 5 synthesis requests where item 3 triggers `fault_inject="synthesis_error"`. Assert items 1, 2, 4, and 5 succeed with valid WAVs while item 3 records `E_SYNTHESIS_FAILED` without aborting the session.
6. **Simulated VRAM OOM:** `fault_inject="cuda_oom"` returns `E_CUDA_OOM` (`retryable=True`). Assert supervisor records OOM telemetry, triggers configured batch-size backoff or worker recycle, and retries cleanly when the fault clears.
7. **In-flight cancellation:** `fault_inject="slow_2s"` followed by `cancel(job_id)` at 100 ms returns `E_CANCELLED` within < 500 ms and keeps the worker healthy for the next request.

---

### 3.4 Layer 3: Deterministic synthetic and mock providers (`tests/providers/`)

#### A. `SyntheticTTSProvider` and `SyntheticTTSWorker`

Implemented in **100% Python stdlib** (`wave`, `struct`, `math`, `hashlib`) with zero third-party libraries:

- **Deterministic speaker identity:** hashes `(voice_profile_id, archetype_id)` via SHA-256 to derive:
  - Fundamental pitch $f_0 \in [95\text{ Hz}, 310\text{ Hz}]$ (low voices ~100–135 Hz, mid ~150–210 Hz, high ~220–300 Hz, honoring archetype pitch hints when supplied).
  - Harmonic recipe (amplitudes of harmonics $2f_0, 3f_0, 4f_0$ and controlled pseudo-random breathiness noise seeded via `hashlib` so textures like `smooth`, `rough`, `breathy`, `resonant` are acoustically distinct and reproducible).
- **Deterministic cadence and duration:** computes spoken duration from normalized character/word count (default ~15 chars/sec, scaled by `delivery.pace`), adds realistic syllabic amplitude envelope modulation (4–6 Hz envelope with punctuation pauses at `,`, `.`, `!`, `?`, `\n`), and pads with configurable leading/trailing silence (e.g., 280 ms head, 350 ms tail) so Layer 4 FFmpeg silence trimming is exercised realistically.
- **Delivery styling:** modulates amplitude contour and vibrato/tremolo (`angry`/`urgent` = faster envelope, higher RMS; `sad`/`mysterious` = slower contour, gentle tremolo; `warm` = softer upper harmonics).
- **Multi-rate output:** supports 24 kHz, 44.1 kHz, and 48 kHz 16-bit PCM mono WAV (matching real engines: Qwen3-TTS/MOSS 8B at 24 kHz, Ming-3.0-tts at 44.1 kHz, VoxCPM2/MOSS Local-Transformer at 48 kHz).
- **Acoustic identity verification:** same `(voice_profile_id, text, delivery, seed)` generates **byte-identical WAV files** across runs and platforms; two different profiles speaking identical text have measurably distinct dominant zero-crossing/fundamental frequencies.
- **Injectable acoustic faults** (for Layer 4 QC negative tests):

| Fault key | Synthetic signal behavior | Expected QC failure code |
| --- | --- | --- |
| `clipping` | Scales amplitude 4x and hard-clamps samples to `[-32768, 32767]` (>5% clipped samples) | `QC_CLIPPING_EXCEEDED` / `QC_TRUE_PEAK_EXCEEDED` |
| `dc_offset` | Adds constant `+5800` (~+0.177 FS) DC bias to all samples | `QC_DC_OFFSET_EXCEEDED` |
| `dead_silence` | Emits all-zero PCM samples for the full clip | `QC_DEAD_SILENCE` |
| `excessive_silence` | Inserts 75% zero-amplitude gaps inside clip | `QC_EXCESSIVE_SILENCE_RATIO` |
| `truncated_clip` | Emits only 90 ms of speech for a 150-character utterance | `QC_DURATION_TOO_SHORT` |
| `runaway_duration` | Emits 38 s of audio for a 3-word greeting | `QC_DURATION_TOO_LONG` |
| `loudness_spike` | Generates extreme raw RMS (`-2 dBFS` square-like burst) before mastering or bypasses target checks | `QC_LOUDNESS_OUT_OF_RANGE` / `QC_CLIPPING_EXCEEDED` |
| `corrupt_container` | Writes truncated garbage bytes (`b"RIFF\x00\x00BAD"`) to output path | `QC_DECODE_FAILED` |

#### B. `MockTextProvider` and loopback HTTP test server

- `OpenAICompatibleTextProvider` (`providers/text_openai.py`) uses stdlib `urllib.request` to POST structured JSON-schema requests to `/v1/chat/completions` (compatible with `llama-server`, Ollama OpenAI endpoint, and hosted OpenAI-compatible APIs).
- `LoopbackMockLLMServer` (`providers/mock_text.py`) spins up an ephemeral `http.server.ThreadingHTTPServer` bound strictly to `127.0.0.1:0` (never `0.0.0.0`) inside tests and records every incoming request for inspection.
- Tested behaviors:
  1. **Structured NPC casting brief:** returns valid JSON matching `docs/DATA_SOURCES.md` (`age_band`, `pitch`, `texture`, `pace`, `energy`, `accent_family`, `role`, `confidence`, `evidence`) and keeps inferred fields strictly separate from factual NPC columns.
  2. **Structured speech revision:** returns `{spoken_text, delivery_labels, changes, confidence, evidence}`; verifies immutable `utterance.source_text` is never overwritten.
  3. **Low-confidence review gating:** when `confidence < 0.75`, revision status is forced to `needs_review` (cannot auto-approve).
  4. **Malformed / schema-invalid output:** non-JSON prose, missing `evidence`, or forbidden fields are rejected cleanly with `TextSchemaValidationError` without corrupting DB state.
  5. **Timeouts & transient 503s:** bounded retry with exponential backoff (fast ms scale in tests), falling back cleanly to deterministic normalization so pipeline completion never depends on an LLM.
  6. **Privacy & secret hygiene:** verifies `Authorization` header is redacted from all logs and request body contains only scoped factual fields for the single NPC/utterance.

#### C. `MockASRProvider`

- Implements `ASRProvider.transcribe(audio_path, locale, *, reference_text_hint=None) -> ASRTranscript` with deterministic scenario rules keyed by utterance ID, file metadata, or test configuration:
  - `exact`: returns normalized spoken text (`WER = 0.0`, `CER = 0.0`).
  - `minor_drift`: controlled word variation within threshold (passes with warning).
  - `mispronounced_entity`: corrupts a proper noun on the project pronunciation watch-list (e.g., `"Kaelthar"` -> `"Kal tar"`), verifying that entity watch-list QC flags the clip even when overall WER is `< 0.05`.
  - `hallucination_loop`: appends repeated 3-gram/4-gram tail (`"bring me the crystal bring me the crystal bring me the crystal"`), triggering `QC_REPETITION_DETECTED`.
  - `severe_mismatch`: high WER (`> 0.30`), triggering `QC_ASR_WER_EXCEEDED`.

---

### 3.5 Layer 4: Real FFmpeg audio mastering and signal QC integration tests (`tests/audio/`)

Runs real `/usr/bin/ffmpeg` and `/usr/bin/ffprobe` against WAV masters produced by `SyntheticTTSWorker` (skipping gracefully only if `ffmpeg` is genuinely absent from PATH, while CI guarantees it is installed).

**Real mastering chain verified (`audio/mastering.py`):**

1. **Ingest & master verification:** decode input WAV via `ffprobe`, compute SHA-256, archive into `data/masters/<sha[:2]>/<sha>.wav`.
2. **Conservative silence trim:** `silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB` plus reversed tail trim leaving configurable safety pad (e.g., 40 ms lead-in, 80 ms tail). Assert padded synthetic WAV becomes measurably shorter without truncating the tonal speech core.
3. **Click-free fades:** `afade=t=in:st=0:d=0.012` and tail `afade=t=out` (15 ms). Assert boundary samples taper smoothly toward zero.
4. **Two-pass EBU R128 loudness normalization:** pass 1 measures integrated loudness (`input_i`), true peak (`input_tp`), LRA (`input_lra`), threshold (`input_thresh`) via `loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json`; pass 2 applies linear normalization using measured stats. Assert output integrated loudness falls within `[-17.5, -14.5] LUFS` and true peak `<= -1.0 dBTP`.
5. **Target client encoding:**
   - Classic / TBC modern adapter preset: MP3 (`libmp3lame`, mono 44.1 kHz, 64 kbps CBR or VBR preset).
   - Legacy / alternate test preset: OGG (`libvorbis`, 44.1 kHz) and FLAC lossless verification.
6. **Duration measurement from encoded file:** `ffprobe -v error -show_entries format=duration -of json <delivery_path>` (never trusting the pre-trim WAV duration).
7. **Decode-back verification:** `ffmpeg -v error -i <delivery_path> -f null -` must exit `0` with empty stderr.

**Signal QC rejection matrix (`tests/audio/test_signal_qc.py`):**

Every one of the 8 injected acoustic faults from Layer 3 is fed through `SignalQCAnalyzer` and asserted to produce the exact machine-readable failure code, setting `artifact.qc_status = "failed"` and preventing `approve` / `export`. A clean mastered synthetic clip is asserted to pass all checks (`qc_status = "passed"`).

---

### 3.6 Layer 5: End-to-end vertical slice and golden-fixture addon export tests (`tests/e2e/`)

#### Original redistributable fixture corpus (`fixtures/vertical_slice/`)

To obey `docs/CONTENT_POLICY.md` strictly, every fixture committed to Git is **100% original fantasy text** (zero Blizzard quests, zero Blizzard NPC names, zero extracted client assets):

- **20 original NPCs** across **8 archetypes** (e.g., *Marshal Aldric Stonehelm*, *Archivist Lyra Dawnweaver*, *Quartermaster Vorgak Ironjaw*, *Apothecary Selene Ashveil*, *Tinker Fizwick Gearspark*, *Sentinel Thalor Mistblade*, *Runesmith Borin Deepforge*, *Chronicle Narrator*).
- **200 original utterances** (plus a 50-line fast CI slice marker for <10 s PR checks; full 200-line run in full suite) covering `accept`, `progress`, `complete`, and `gossip`.
- Deliberately exercises every tricky WoW edge case:
  - Dynamic tokens (`$N`, `$C`, `$R`, `$Gbrother:sister;`, `$B`).
  - Formatting codes (`|cffffd100...|r`, `|Hitem:9001|h[Sunstone Shard]|h`).
  - Invented fantasy proper nouns on the pronunciation watch-list (*Kaelthar*, *Veylshade*, *Drakmoor*, *Osthaven*).
  - Currencies (`4g 25s 10c`), quantities (`x12`), Roman numerals (`Order IV`), abbreviations (`Sgt.`, `Arch.`).
  - Short 2-word greetings and 40+ word quest narrations.
  - Identical greeting spoken by two distinct NPCs (proving separate utterance identity).
  - Cross-source overlap & intentional conflict between `voiceover_sample.csv`, `cmangos_extract_sample.json`, `questie_supplement_sample.lua`, and `savedvariables_sample.lua`.

#### End-to-end pipeline assertions (`tests/e2e/test_vertical_slice.py`)

Drives the real `StudioService` / CLI flow without any mocks in the DB, mastering, or export layers:

1. `init-db` creates workspace SQLite DB and directories.
2. `import inspect` reports exact counts, schema findings, and 2 intentional source conflicts without writing to DB.
3. `import apply` imports snapshots transactionally with file SHA-256 and provenance notes; conflict resolution picks authoritative source.
4. `prepare-text` generates immutable-preserving `utterance_revision` rows for all lines; dynamic-policy exclusions are tallied in coverage report.
5. `assign-voices` resolves all 20 NPCs across exact profiles, archetypes, race/sex baselines, and narrator fallback.
6. `queue build` & `render run --provider synthetic-worker` generates WAV masters via real spawned `SyntheticTTSWorker`.
7. `master` & `qc run` executes real FFmpeg mastering, MP3 encoding, decode-back validation, signal QC, and `MockASRProvider` QC.
8. `approve` promotes QC-passing artifacts (and refuses to approve QC-failed ones without explicit override reason).
9. `export build` stages `AI_VoiceOverData_Classic/` containing:
   - `AI_VoiceOverData_Classic.toc`
   - `generated/sounds/quests/*.mp3`
   - `generated/sounds/gossip/*.mp3`
   - `generated/lookup-data.lua`
   - `generated/sound-length-data.lua`
   - `generated/manifest.json`
10. **Golden snapshot checks:** compares normalized `.toc`, `lookup-data.lua`, `sound-length-data.lua` (tolerance ±0.05 s for encoder padding), and `manifest.json` structure against `fixtures/vertical_slice/golden_exports/classic_era_voiceover/`. Verifies `manifest.json` includes AI-generated disclosure, provider/model revision, license/watermark notes, corpus snapshot hashes, voice provenance, coverage counts, and per-file SHA-256 hashes.
11. **Crash-resume & idempotency test (`test_crash_resume.py`):** halts queue after 25 of 50 jobs (simulating sudden process kill leaving 2 stale `running` jobs); opens a brand-new `StudioService` instance on the same SQLite DB; runs recovery + resume; asserts the 25 completed jobs are cache hits (not re-synthesized), the 2 stale `running` jobs are safely reclaimed and completed, and final exported Lua tables and audio inventory match an uninterrupted run identically.
12. **Negative export validation tests (`test_export_validator_negative.py`):** explicitly mutates a staged build to test every failure rule in `docs/ADDON_EXPORT.md` and `docs/CONTENT_POLICY.md`:
    - Missing audio file referenced in `lookup-data.lua` -> `VAL_MISSING_AUDIO_FILE`
    - Duplicate incompatible lookup key collision -> `VAL_DUPLICATE_LOOKUP_KEY`
    - Corrupt / undecodable MP3 in staging -> `VAL_AUDIO_DECODE_FAILED`
    - Missing or implausible duration (`0.0` or `999.0`) -> `VAL_IMPLAUSIBLE_DURATION`
    - Case-only path collision (`quests/q101.mp3` vs `quests/Q101.mp3`) -> `VAL_CASE_PATH_COLLISION`
    - Path escaping staging root (`../escape.mp3` or symlink outside staging) -> `VAL_PATH_ESCAPE`
    - Missing required `.toc` or `lookup-data.lua` -> `VAL_MISSING_REQUIRED_FILE`
    - Staged size exceeding configured package limit (e.g., 1 MiB test cap) -> `VAL_SIZE_LIMIT_EXCEEDED`
    - Missing required AI disclosure / watermark / attribution field in manifest -> `VAL_MISSING_DISCLOSURE`
13. **Backup-safe atomic installation test (`test_installer.py`):** creates a temporary mock WoW `_classic_era_/Interface/AddOns/AI_VoiceOverData_Classic/` containing an older sentinel file; installs the validated build; asserts (a) timestamped backup of the old addon exists outside the live folder, (b) new addon is atomically moved into place with all files verified, (c) installation receipt JSON is written outside `Interface/AddOns/`.

---

### 3.7 Layer 6: Headless GUI tests (`tests/gui/`)

Executed with `QT_QPA_PLATFORM=offscreen` in environments with `.[gui]` installed (cleanly skipped via `unittest.skipUnless(HAS_PYSIDE6, ...)` when running dependency-free core tests):

1. **Zero-PyTorch startup (`test_gui_shell.py`):** instantiates `MainWindow` backed by a temp SQLite workspace and `StudioService`; navigates all 7 views (`First Run`, `Corpus`, `Voice Studio`, `Script Review`, `Generation Queue`, `Quality Review`, `Export`); asserts `"torch" not in sys.modules` and `"cuda" not in sys.modules`.
2. **Capability-driven control generation (`test_capability_panel.py`):** feeds two `CapabilitySet` fixtures into `CapabilityControlPanel`:
   - Minimal cloning-only provider (`voice_design=False`, `instruction_style_control=False`, `pronunciation_controls=False`, `deterministic_seed=False`) -> asserts those widgets are disabled/hidden (never simulated).
   - Full-featured provider (`Ming-3.0-tts` / `SyntheticTTSProvider` capabilities) -> asserts style/emotion, voice design, and seed widgets appear and serialize exact parameter dicts.
3. **License confirmation gate (`test_license_dialog.py`):** attempting to trigger download/enablement of any recipe in `recipes/models.json` invokes `LicenseConfirmationDialog` displaying upstream repo, license ID, license URL, and any special conditions (e.g., Fish Audio Community License revenue/attribution clause); action stays blocked until user acceptance is emitted.
4. **Architectural boundary AST test (`test_gui_boundaries.py`, runs even without PySide6!):** parses every `.py` file under `src/wow_voice_remaker/gui/` with stdlib `ast` and fails if any file imports `sqlite3`, `torch`, `wow_voice_remaker.database`, `wow_voice_remaker.audio.mastering`, or `subprocess`.

---

### 3.8 Layer 7: GPU handoff and bake-off conformance suite (`tests/gpu_conformance/`)

Gated by environment variable `WOW_VR_ENABLE_GPU_TESTS=1` (and `@pytest.mark.gpu`) so it is automatically skipped on CPU-only dev machines and standard CI.

When enabled on the RTX 4090 machine with configured worker venvs, the parameterized suite runs identically against each installed engine (`ming3-tts-0.5b`, `ming3-tts-tiny`, `voxcpm2`, `qwen3-tts-1.7b`, `moss-tts-local-v1.5`, `moss-tts-8b-v1.5`, `omnivoice`, optional `fish-drama-3`):

1. **IPC & lifecycle conformance:** executes Layer 2 protocol handshake, capabilities, health, cancel, and clean shutdown.
2. **Capability truthfulness:** verifies every `true` flag in `capabilities` succeeds on real inference (e.g., `design_voice` produces decodable reference audio; `reusable_prompt_extraction` produces a reusable prompt file for `Qwen3-TTS Base`; `deterministic_seed` yields consistent outputs).
3. **Mastering & Signal QC conformance:** routes real engine WAV outputs through Layer 4 FFmpeg mastering and `SignalQCAnalyzer`, asserting zero clipping, acceptable DC offset, valid sample rate matching advertised `native_sample_rate_hz`, and plausible speech duration.
4. **VRAM budget & cleanup conformance:** queries `NvidiaSmiGpuProbe` before load, during peak synthesis, and 5 seconds after `shutdown`; asserts peak VRAM fits within `recipes/models.json` envelope (`<= 24 GB` card limit) and memory returns within ±500 MB of idle baseline after unload.
5. **Sequential text-to-TTS VRAM handoff test:** loads `Qwen3.8-27B` (Ollama Q4 ~18 GB), executes 1 structured NPC brief, unloads it via `VramScheduler`, verifies free VRAM recovers, and immediately synthesizes with `Ming-3.0-tts-tiny` or `VoxCPM2` without OOM.
6. **Warcraft bake-off runner (`eval/bakeoff.py`):** renders `fixtures/bakeoff_eval/eval_corpus.json` across `>= 3` seeds per engine, computes automated WER/CER (`faster-whisper`), entity pronunciation watch-list hit rate, loudness/peak, RTF, time-to-first-audio, peak VRAM, and failure rate, and exports a blind A/B HTML/JSON review packet for human scoring.

---

## 4. Phased implementation work packages

### Dependency order

```mermaid
flowchart LR
    WP0["WP-0: Foundation, CLI, Recipes"] --> WP1["WP-1: SQLite, Migrations, Artifact Store"]
    WP1 --> WP2["WP-2: Contracts, IPC Supervisor, Mocks"]
    WP1 --> WP3["WP-3: Corpus Importers & Fixtures"]
    WP2 --> WP4["WP-4: Text Normalization & LLM Hook"]
    WP3 --> WP4
    WP1 --> WP5["WP-5: Voice Registry & Fallbacks"]
    WP2 --> WP6["WP-6: Render Queue & Cache Keys"]
    WP4 --> WP6
    WP5 --> WP6
    WP6 --> WP7["WP-7: Real FFmpeg Mastering & QC"]
    WP7 --> WP8["WP-8: VoiceOver Exporter & Validator"]
    WP8 --> WP9["WP-9: PySide6 7-View GUI & CI"]
```

---

### WP-0: Foundation package, config, CLI, and model recipes

**Goals**
- Create the installable stdlib-only Python package matching `pyproject.toml` and `README.md`.
- Deliver working `doctor`, `init-db`, and `list-models` CLI commands.
- Publish validated `recipes/models.json` reflecting the December 2026 model stack from `docs/MODELS.md`.
- Reconcile `README.md` status-note drift and document the open project license decision.

**Exact files to create / modify**
- `src/wow_voice_remaker/__init__.py`
- `src/wow_voice_remaker/domain.py`
- `src/wow_voice_remaker/config.py`
- `src/wow_voice_remaker/recipes/__init__.py`
- `src/wow_voice_remaker/recipes/registry.py`
- `src/wow_voice_remaker/cli.py`
- `recipes/models.json`
- `tests/helpers.py`
- `tests/unit/test_domain_and_keys.py`
- `tests/unit/test_recipes_validation.py`
- `tests/unit/test_cli_foundation.py`

**Key design details**
- `domain.py`: immutable `@dataclass(frozen=True, slots=True)` models (`SpeakerKey`, `UtteranceKey`, `CapabilitySet`, `ProjectConfig`, `ModelRecipe`, `DoctorReport`) and enums (`GameFlavor`, `ContentType`, `JobState`, `DynamicVarPolicy`, `ApprovalState`).
- `config.py`: `ProjectPaths.from_root(path)` creates `data/{raw,references,cache,masters,delivery,staging,exports}` and `logs/`; `run_doctor()` inspects Python version, SQLite version, `ffmpeg`/`ffprobe` paths and encoders (`libmp3lame`, `libvorbis`, `pcm_s16le`), free disk space, optional `PySide6`/`keyring` availability, GPU probe status (gracefully reporting `"no_gpu_detected (CPU/mock mode ready)"`), and candidate WoW install paths (Linux Wine/Lutris/Steam/Battle.net defaults + Windows `C:\Program Files (x86)\World of Warcraft`).
- `recipes/models.json`: metadata-only entries for:
  - `ming-3.0-tts-0.5b` (`inclusionAI/Ming-3.0-tts-0.5B`, MIT, ~3.5 GB BF16, 44.1 kHz, `primary_default`)
  - `ming-3.0-tts-tiny` (`inclusionAI/Ming-3.0-tts-tiny`, MIT, 7.9B MoE / 1.3B active, ~18 GB BF16, 44.1 kHz, `primary_default`)
  - `voxcpm2` (`openbmb/VoxCPM2`, Apache-2.0, 2B, ~8 GB BF16, 48 kHz, `primary_default`)
  - `qwen3-tts-1.7b-base` & `qwen3-tts-1.7b-voicedesign` (`Qwen/Qwen3-TTS-12Hz-1.7B-*`, Apache-2.0, ~4.5 GB BF16, 24 kHz, `primary_default`)
  - `moss-tts-local-v1.5` (`OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`, Apache-2.0, 48 kHz stereo, `alternative`), `moss-tts-8b-v1.5` (`OpenMOSS-Team/MOSS-TTS-v1.5`, Apache-2.0, 24 kHz, `alternative`), `moss-voice-generator` (`alternative`)
  - `omnivoice` (`k2-fsa/OmniVoice`, Apache-2.0 code / CC-BY-NC weights, 0.6B, 600+ langs, `alternative`)
  - `fish-audio-drama-3` (`fishaudio/drama-3`, Fish Audio Community License, 35.9B MoE FP8, at least 48 GB of VRAM, `optional_heavy`, `disclosure_requirements: ["fish_community_attribution", "revenue_cap_notice"]`)
  - `qwen3.8-27b-q4` (text analysis model, Ollama Q4 ~18 GB, `text_analysis`, sequential GPU policy)
  - `synthetic-tts-local` (`internal/synthetic`, `testing_mock`, 0 GB VRAM, CPU-only)
- CLI commands in WP-0:
  - `wow-voice-remaker doctor [--json]`
  - `wow-voice-remaker list-models [--task tts|text|asr] [--tier primary_default|all] [--json]`
  - `wow-voice-remaker init-project <dir> [--flavor classic_era] [--locale enUS]`
- **License selection note:** Track adding a root `LICENSE` file (e.g., MIT or Apache-2.0 for original application code) as an explicit owner decision before any public release; tests assert no redistribution claims exist while `LICENSE` is absent.

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m wow_voice_remaker.cli doctor --json
PYTHONPATH=src python3 -m wow_voice_remaker.cli list-models
PYTHONPATH=src python3 -m unittest tests/unit/test_domain_and_keys.py tests/unit/test_recipes_validation.py tests/unit/test_cli_foundation.py -v
```

**Exit criteria**
- `doctor` and `list-models` execute cleanly on CPU-only Linux with zero third-party packages.
- All Dec 2026 model recipes validate with complete license URLs, capabilities, and disclosure rules.

---

### WP-1: SQLite schema, versioned migrations, and content-addressed artifact store

**Goals**
- Implement the complete canonical SQLite database schema from `docs/ARCHITECTURE.md` with forward versioned migrations.
- Implement the content-addressed SHA-256 artifact store with atomic temp-file writes and integrity checks.
- Wire `wow-voice-remaker init-db` to create/upgrade project databases cleanly.

**Exact files to create / modify**
- `src/wow_voice_remaker/database.py`
- `src/wow_voice_remaker/migrations/__init__.py`
- `src/wow_voice_remaker/migrations/v0001_initial.py`
- `src/wow_voice_remaker/storage/__init__.py`
- `src/wow_voice_remaker/storage/artifact_store.py`
- `src/wow_voice_remaker/security/__init__.py`
- `src/wow_voice_remaker/security/secrets.py`
- `src/wow_voice_remaker/security/archives.py`
- `tests/unit/test_database_and_migrations.py`
- `tests/unit/test_artifact_store.py`
- `tests/unit/test_security_and_redaction.py`

**Key design details**
- Connection policy: `PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;`.
- `v0001_initial.py` creates:
  - `schema_migrations(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)`
  - `project(id TEXT PRIMARY KEY, name TEXT NOT NULL, game_flavor TEXT NOT NULL, build_family TEXT NOT NULL, expansion TEXT NOT NULL, locale TEXT NOT NULL, root_path TEXT NOT NULL, settings_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`
  - `corpus_source(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), adapter_id TEXT NOT NULL, source_name TEXT NOT NULL, source_url TEXT, upstream_revision TEXT NOT NULL, game_flavor TEXT NOT NULL, locale TEXT NOT NULL, import_sha256 TEXT NOT NULL, license_notes TEXT NOT NULL, copyright_notes TEXT, raw_snapshot_path TEXT, stats_json TEXT NOT NULL, imported_at TEXT NOT NULL)`
  - `npc(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), game_flavor TEXT NOT NULL, entity_type TEXT NOT NULL, entity_id INTEGER NOT NULL, locale TEXT NOT NULL, name TEXT NOT NULL, subname TEXT, display_ids_json TEXT, race TEXT, sex TEXT, faction TEXT, rank TEXT, zones_json TEXT, factual_meta_json TEXT, inferred_brief_json TEXT, source_id TEXT NOT NULL REFERENCES corpus_source(id), UNIQUE(project_id, game_flavor, entity_type, entity_id, locale))`
  - `utterance(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), game_flavor TEXT NOT NULL, locale TEXT NOT NULL, content_type TEXT NOT NULL, source_identifier TEXT NOT NULL, npc_id TEXT REFERENCES npc(id), speaker_key TEXT NOT NULL, source_text TEXT NOT NULL, source_text_sha256 TEXT NOT NULL, raw_payload_json TEXT NOT NULL, source_id TEXT NOT NULL REFERENCES corpus_source(id), created_at TEXT NOT NULL, UNIQUE(project_id, game_flavor, locale, content_type, source_identifier, speaker_key))`
  - `utterance_revision(id TEXT PRIMARY KEY, utterance_id TEXT NOT NULL REFERENCES utterance(id), revision_number INTEGER NOT NULL, spoken_text TEXT NOT NULL, spoken_text_sha256 TEXT NOT NULL, ruleset_version TEXT NOT NULL, llm_model_id TEXT, delivery_plan_json TEXT NOT NULL, transformation_log_json TEXT NOT NULL, dynamic_var_status TEXT NOT NULL, confidence REAL, evidence_json TEXT, approval_status TEXT NOT NULL, reviewed_by TEXT, reviewed_at TEXT, created_at TEXT NOT NULL, UNIQUE(utterance_id, revision_number))`
  - `voice_profile(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), slug TEXT NOT NULL, version INTEGER NOT NULL, display_name TEXT NOT NULL, description TEXT NOT NULL, archetype_id TEXT, creation_method TEXT NOT NULL, rights_status TEXT NOT NULL, consent_notes TEXT NOT NULL, provider_id TEXT NOT NULL, model_revision TEXT NOT NULL, reference_audio_sha256 TEXT, reference_transcript TEXT, design_instruction TEXT, reusable_prompt_sha256 TEXT, supported_languages_json TEXT NOT NULL, profile_revision_hash TEXT NOT NULL, status TEXT NOT NULL, replaced_by_profile_id TEXT REFERENCES voice_profile(id), reviewed_by TEXT, approved_at TEXT, created_at TEXT NOT NULL, UNIQUE(project_id, slug, version))`
  - `voice_delivery_anchor(id TEXT PRIMARY KEY, voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id), delivery_label TEXT NOT NULL, reference_audio_sha256 TEXT, style_params_json TEXT NOT NULL, UNIQUE(voice_profile_id, delivery_label))`
  - `voice_assignment(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), scope_type TEXT NOT NULL, scope_key TEXT NOT NULL, voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id), priority INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1, reason TEXT, assigned_by TEXT, assigned_at TEXT NOT NULL)`
  - `render_job(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), utterance_revision_id TEXT NOT NULL REFERENCES utterance_revision(id), voice_profile_id TEXT NOT NULL REFERENCES voice_profile(id), provider_id TEXT NOT NULL, model_revision TEXT NOT NULL, generation_params_json TEXT NOT NULL, mastering_preset_id TEXT NOT NULL, cache_key TEXT NOT NULL, state TEXT NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3, lease_owner TEXT, lease_expires_at TEXT, error_code TEXT, error_message TEXT, master_artifact_id TEXT, delivery_artifact_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`
  - `artifact(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), kind TEXT NOT NULL, rel_path TEXT NOT NULL, sha256 TEXT NOT NULL, byte_size INTEGER NOT NULL, format TEXT NOT NULL, sample_rate_hz INTEGER, channels INTEGER, duration_ms INTEGER, qc_status TEXT NOT NULL, qc_summary_json TEXT, approval_status TEXT NOT NULL, created_at TEXT NOT NULL)`
  - `qc_result(id TEXT PRIMARY KEY, artifact_id TEXT NOT NULL REFERENCES artifact(id), check_category TEXT NOT NULL, check_code TEXT NOT NULL, passed INTEGER NOT NULL, severity TEXT NOT NULL, measured_value TEXT, threshold_value TEXT, details_json TEXT, checked_at TEXT NOT NULL)`
  - `export_build(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), adapter_id TEXT NOT NULL, game_flavor TEXT NOT NULL, locale TEXT NOT NULL, corpus_snapshot_ids_json TEXT NOT NULL, validation_status TEXT NOT NULL, validation_report_json TEXT NOT NULL, manifest_sha256 TEXT, output_path TEXT, zip_path TEXT, created_at TEXT NOT NULL)`
  - `pronunciation_entry`, `reconciliation_conflict`, and `display_model_map` supporting tables.
- `ArtifactStore`: writes to `<dir>/.tmp-<uuid>`, `fsync`s, computes SHA-256, atomically `os.replace`s into `<kind>/<sha[:2]>/<sha>.<ext>`, supports integrity verification and orphaned-intermediate cleanup.

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m wow_voice_remaker.cli init-db --project /tmp/wvr_test
PYTHONPATH=src python3 -m unittest tests/unit/test_database_and_migrations.py tests/unit/test_artifact_store.py tests/unit/test_security_and_redaction.py -v
```

**Exit criteria**
- Migrations apply idempotently and enforce foreign keys; artifact store writes atomically and verifies hashes; archive and secret security tests pass.

---

### WP-2: Provider contracts, worker supervisor, VRAM scheduler, and mock/synthetic providers

**Goals**
- Define strict capability-aware `TTSProvider`, `TextProvider`, and `ASRProvider` protocols.
- Implement the JSON-Lines stdio v1.0 `WorkerSupervisor` and exclusive-GPU `VramScheduler`.
- Implement `SyntheticTTSWorker`, `SyntheticTTSProvider`, `OpenAICompatibleTextProvider`, `MockTextProvider` + loopback HTTP server, and `MockASRProvider`.

**Exact files to create**
- `src/wow_voice_remaker/providers/__init__.py`
- `src/wow_voice_remaker/providers/contracts.py`
- `src/wow_voice_remaker/providers/synthetic_tts.py`
- `src/wow_voice_remaker/providers/text_openai.py`
- `src/wow_voice_remaker/providers/mock_text.py`
- `src/wow_voice_remaker/providers/mock_asr.py`
- `src/wow_voice_remaker/workers/__init__.py`
- `src/wow_voice_remaker/workers/protocol.py`
- `src/wow_voice_remaker/workers/supervisor.py`
- `src/wow_voice_remaker/workers/gpu_probe.py`
- `src/wow_voice_remaker/workers/vram_scheduler.py`
- `src/wow_voice_remaker/workers/synthetic_tts_worker.py`
- `src/wow_voice_remaker/workers/real_worker_templates/__init__.py`
- `src/wow_voice_remaker/workers/real_worker_templates/base_worker.py`
- `tests/unit/test_vram_scheduler.py`
- `tests/ipc/test_worker_supervisor.py`
- `tests/providers/test_synthetic_tts.py`
- `tests/providers/test_text_provider_loopback.py`
- `tests/providers/test_mock_asr.py`

**Key design details**
- `base_worker.py`: reusable stdio JSON-RPC server loop inherited by `SyntheticTTSWorker` AND later by every real RTX 4090 engine worker (`Ming-3.0-tts`, `VoxCPM2`, `Qwen3-TTS`, `MOSS-TTS`, `OmniVoice`, `Fish Audio Drama 3`), guaranteeing protocol parity.
- `WorkerSupervisor`: launches subprocess with `stdin=PIPE, stdout=PIPE, stderr=PIPE`, background reader thread for `stderr` ring-buffer diagnostics, strict per-method deadlines, `cancel` escalation (`cancel` RPC -> `SIGTERM` -> `SIGKILL`), and clean context-manager teardown.
- `VramScheduler`: tracks active exclusive GPU owner (`none | text | tts | asr`), enforces drain -> unload -> `GpuProbe.sample()` free-VRAM verification -> launch, while permitting parallel CPU mastering workers.

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest discover -s tests/ipc -v
PYTHONPATH=src python3 -m unittest discover -s tests/providers -v
PYTHONPATH=src python3 -m unittest tests/unit/test_vram_scheduler.py -v
```

**Exit criteria**
- Real spawned `SyntheticTTSWorker` passes all happy-path and 6 fault-injection tests cleanly on Linux with zero zombie processes.
- Loopback HTTP text provider tests verify JSON-schema compliance, low-confidence gating, malformed response rejection, timeouts, and secret redaction.

---

### WP-3: Corpus import framework, reconciliation, and original synthetic fixtures

**Goals**
- Create the 100% original synthetic vertical-slice fixture corpus (`fixtures/vertical_slice/`) and Warcraft-like evaluation corpus (`fixtures/bakeoff_eval/`).
- Implement two-phase (`inspect` / `apply`) transactional importers for VoiceOver CSV, CMaNGOS structured extracts, QuestieDB Lua supplements, and SavedVariables Lua captures.
- Implement speaker/utterance reconciliation, conflict preservation, and coverage reporting.

**Exact files to create**
- `fixtures/vertical_slice/README.md`
- `fixtures/vertical_slice/voiceover_sample.csv`
- `fixtures/vertical_slice/cmangos_extract_sample.json`
- `fixtures/vertical_slice/questie_supplement_sample.lua`
- `fixtures/vertical_slice/savedvariables_sample.lua`
- `fixtures/vertical_slice/display_model_map.json`
- `fixtures/bakeoff_eval/eval_corpus.json`
- `fixtures/bakeoff_eval/entity_watchlist.json`
- `src/wow_voice_remaker/corpus/__init__.py`
- `src/wow_voice_remaker/corpus/base.py`
- `src/wow_voice_remaker/corpus/voiceover_csv.py`
- `src/wow_voice_remaker/corpus/cmangos_adapter.py`
- `src/wow_voice_remaker/corpus/questie_adapter.py`
- `src/wow_voice_remaker/corpus/savedvariables.py`
- `src/wow_voice_remaker/corpus/reconciliation.py`
- `tests/unit/test_corpus_importers.py`
- `tests/unit/test_reconciliation_and_coverage.py`

**Key design details**
- `inspect(source_path, meta) -> InspectReport` performs zero DB writes; outputs record counts by content type, duplicate counts, schema warnings, new vs. changed records, and detected cross-source conflicts.
- `apply(source_path, meta) -> ApplyReport` runs in a single SQLite transaction, hashes source files, stores `corpus_source` provenance (including explicit license/copyright notes per `docs/DATA_SOURCES.md`), preserves raw record payloads, and writes conflicts into `reconciliation_conflict` without silently overwriting prior source values.
- `questie_adapter.py` & `savedvariables.py`: safe, bounded, pure-Python recursive-descent Lua table literal parser (strictly data-only — never `exec`s code!).
- CLI additions:
  - `wow-voice-remaker corpus inspect --adapter <id> --path <file> --flavor <flavor> --locale <locale>`
  - `wow-voice-remaker corpus apply --adapter <id> --path <file> --revision <rev> --license <notes>`
  - `wow-voice-remaker corpus coverage [--json]`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest tests/unit/test_corpus_importers.py tests/unit/test_reconciliation_and_coverage.py -v
```

**Exit criteria**
- All 4 adapters inspect and apply original synthetic fixtures transactionally, preserve conflicts, distinguish identical text across different NPCs, and emit accurate JSON/text coverage reports.

---

### WP-4: Deterministic text normalization, pronunciation dictionary, and optional LLM hook

**Goals**
- Implement the 6-stage deterministic text preparation pipeline from `docs/ARCHITECTURE.md`.
- Implement WoW template-variable policies (`strict_neutral`, `variant_expand`, `omit_dynamic`), pronunciation dictionary management, and optional structured LLM revision / NPC casting-brief orchestration.

**Exact files to create**
- `recipes/sample_pronunciations.json`
- `src/wow_voice_remaker/text/__init__.py`
- `src/wow_voice_remaker/text/wow_tokens.py`
- `src/wow_voice_remaker/text/pronunciation.py`
- `src/wow_voice_remaker/text/normalizer.py`
- `src/wow_voice_remaker/text/llm_reviser.py`
- `tests/unit/test_text_normalization.py`
- `tests/unit/test_llm_reviser.py`

**Key design details**
- Every normalized output is stored as a new numbered `utterance_revision` row; `utterance.source_text` is enforced read-only by application policy and DB trigger/tests.
- `normalizer.py` produces a complete `transformation_log` (`[{stage, rule_id, before, after}]`) and deterministic `spoken_text_sha256`.
- `llm_reviser.py` runs only when explicitly enabled, passes strictly scoped factual fields to `TextProvider`, validates JSON output, enforces confidence threshold gating (`confidence < 0.75` -> `approval_status = "needs_review"`), and never blocks deterministic pack creation if no LLM is configured.
- CLI additions:
  - `wow-voice-remaker text prepare [--policy strict_neutral|omit_dynamic|variant_expand] [--use-llm]`
  - `wow-voice-remaker pronunciation import <json>` / `pronunciation list`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest tests/unit/test_text_normalization.py tests/unit/test_llm_reviser.py -v
```

**Exit criteria**
- All WoW token forms, pronunciation substitutions, currency/number rules, chunking, dynamic-variable exclusions, and mock LLM confidence gates pass deterministic tests.

---

### WP-5: Voice registry, fantasy archetype catalog, fallback assignment, and selective invalidation

**Goals**
- Author `recipes/archetypes.json` with 36–48 original, rights-free fantasy archetypes covering race, sex, age band, role, pitch, texture, pace, and accent family.
- Implement `VoiceRegistry`, 5-tier deterministic fallback resolution, delivery anchor storage, profile versioning/retirement, and selective render invalidation.

**Exact files to create**
- `recipes/archetypes.json`
- `src/wow_voice_remaker/voices/__init__.py`
- `src/wow_voice_remaker/voices/registry.py`
- `src/wow_voice_remaker/voices/assignment.py`
- `src/wow_voice_remaker/voices/invalidation.py`
- `tests/unit/test_voice_registry.py`
- `tests/unit/test_voice_assignment.py`
- `tests/unit/test_cache_keys_and_invalidation.py`

**Key design details**
- `VoiceRegistry.create_profile(...)` validates required provenance fields from `docs/CONTENT_POLICY.md` (`creation_method`: `voice_design | contributor_self | licensed_dataset | provider_voice`, `rights_status`, `consent_notes`, `provider_id`, `model_revision`, reference SHA-256 & transcript when cloned). Refuses approval if rights/consent metadata is missing.
- `VoiceRegistry.bump_profile(...)` creates `version + 1`, computes new `profile_revision_hash`, optionally marks prior version `retired` with `replaced_by_profile_id`, and returns the exact set of affected utterance IDs via `InvalidationPlanner`.
- `AssignmentResolver.resolve(npc)` strictly applies `exact_npc -> named_override -> archetype -> race_sex_baseline -> narrator` and records the winning tier and rule ID for full explainability in the GUI and coverage reports.
- CLI additions:
  - `wow-voice-remaker voices seed-archetypes`
  - `wow-voice-remaker voices assign`
  - `wow-voice-remaker voices explain --speaker <speaker_key>`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest tests/unit/test_voice_registry.py tests/unit/test_voice_assignment.py tests/unit/test_cache_keys_and_invalidation.py -v
```

**Exit criteria**
- All 36+ original fantasy archetypes load and validate; all 5 precedence tiers and selective invalidation pass unit tests.

---

### WP-6: Persistent render queue, content-addressed cache keys, and crash recovery

**Goals**
- Implement the SQLite-backed persistent render queue with canonical cache keys, bounded batches, pause/resume/cancel/retry, and crash-safe lease recovery.

**Exact files to create**
- `src/wow_voice_remaker/queue/__init__.py`
- `src/wow_voice_remaker/queue/cache_key.py`
- `src/wow_voice_remaker/queue/manager.py`
- `tests/unit/test_render_queue.py`

**Key design details**
- `compute_render_cache_key(...)` hashes canonical sorted JSON of `(game_flavor, locale, utterance_revision.spoken_text_sha256, voice_profile.profile_revision_hash, provider_id, model_revision, generation_params, mastering_preset_hash)`.
- Deduplication: before enqueuing or synthesizing, checks if an `approved` or `succeeded` job with the exact `cache_key` already has an intact master artifact matching its stored SHA-256; if so, skips synthesis (cache hit).
- Crash recovery: active jobs carry `(lease_owner, lease_expires_at)`. On queue startup, `reclaim_stale_jobs()` resets expired `running` jobs back to `pending` (incrementing `attempt_count`, or marking `failed` with `E_MAX_ATTEMPTS` if exhausted).
- A `succeeded` render never becomes `approved` automatically (enforcing `docs/ARCHITECTURE.md`).
- CLI additions:
  - `wow-voice-remaker queue build --provider <id> --preset <preset_id>`
  - `wow-voice-remaker queue run [--batch-size 16] [--max-jobs N]`
  - `wow-voice-remaker queue status` / `queue retry-failed` / `queue cancel <job_id>`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest tests/unit/test_render_queue.py -v
```

**Exit criteria**
- Queue survives abrupt interruption, skips verified cached outputs on restart, enforces max retry bounds, and cleanly transitions through all 6 job states.

---

### WP-7: Real FFmpeg audio mastering pipeline and automated signal/ASR QC

**Goals**
- Implement the real `ffmpeg`/`ffprobe` mastering chain (silence trim, click-free fades, two-pass EBU R128 `loudnorm`, target client encoding, encoded duration inspection, decode-back validation).
- Implement automated signal QC and ASR/text QC with structured triage results stored in `qc_result`.

**Exact files to create**
- `src/wow_voice_remaker/audio/__init__.py`
- `src/wow_voice_remaker/audio/presets.py`
- `src/wow_voice_remaker/audio/pcm.py`
- `src/wow_voice_remaker/audio/mastering.py`
- `src/wow_voice_remaker/qc/__init__.py`
- `src/wow_voice_remaker/qc/signal_qc.py`
- `src/wow_voice_remaker/qc/text_qc.py`
- `src/wow_voice_remaker/qc/pipeline.py`
- `tests/audio/test_mastering_ffmpeg.py`
- `tests/audio/test_signal_qc.py`
- `tests/audio/test_text_and_asr_qc.py`

**Key design details**
- `presets.py`: defines versioned presets (`classic_voiceover_mp3_64k`, `tbc_voiceover_mp3_64k`, `legacy_112_mp3_cbr`, `legacy_243_mp3_cbr`, `archive_ogg_q4`) with explicit `preset_hash` included in cache keys.
- `pcm.py`: pure-Python WAV header + 16-bit PCM sample inspection (peak, clipped-sample ratio, RMS, DC offset, active-speech ratio) using `wave` + `struct` + `math` (Python 3.11–3.14 safe, zero `audioop`).
- `signal_qc.py`: combines raw PCM checks + `ffprobe` metadata + `ffmpeg` `ebur128` true-peak/LUFS measurement + text-length-to-duration plausibility bounds (e.g., `chars_per_sec` within `[5.0, 32.0]` with generous floor/ceiling for 1–3 word greetings).
- `text_qc.py`: pure-Python Levenshtein WER & CER calculation, punctuation-normalized entity watch-list substring/token checker, and n-gram repetition/hallucination detector.
- CLI additions:
  - `wow-voice-remaker audio master --preset <id>`
  - `wow-voice-remaker qc run [--asr-provider faster-whisper|mock|none] [--recheck]`
  - `wow-voice-remaker qc approve-passing --reviewer <name>`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest discover -s tests/audio -v
```

**Exit criteria**
- Real FFmpeg mastering produces verified, decodable MP3/OGG delivery assets within loudness/true-peak targets, and Signal + ASR QC catches 100% of injected acoustic and transcript faults.

---

### WP-8: VoiceOver addon exporter, strict staging validator, backup-safe installer, and E2E slice

**Goals**
- Implement pure-build VoiceOver export adapters, deterministic Lua generators, provenance/disclosure manifest builder, strict staging validator, backup-safe atomic installer, and ZIP packager.
- Deliver the complete end-to-end vertical-slice, crash-resume, negative-validation, and golden-fixture test suite.

**Exact files to create**
- `src/wow_voice_remaker/export/__init__.py`
- `src/wow_voice_remaker/export/base.py`
- `src/wow_voice_remaker/export/lua_writer.py`
- `src/wow_voice_remaker/export/manifest.py`
- `src/wow_voice_remaker/export/voiceover_classic.py`
- `src/wow_voice_remaker/export/legacy_adapters.py`
- `src/wow_voice_remaker/export/validator.py`
- `src/wow_voice_remaker/export/installer.py`
- `src/wow_voice_remaker/eval/__init__.py`
- `src/wow_voice_remaker/eval/bakeoff.py`
- `src/wow_voice_remaker/services/__init__.py`
- `src/wow_voice_remaker/services/studio_service.py`
- `fixtures/vertical_slice/golden_exports/classic_era_voiceover/` (golden `.toc`, `lookup-data.lua`, `sound-length-data.lua`, `manifest.schema.json`)
- `tests/e2e/test_vertical_slice.py`
- `tests/e2e/test_crash_resume.py`
- `tests/e2e/test_export_validator_negative.py`
- `tests/e2e/test_installer.py`

**Key design details**
- Pure build invariant: exporter reads ONLY approved `utterance_revision`, resolved approved `voice_profile`, and approved `artifact` rows; never calls TTS. Missing audio fails validation unless `--allow-partial` is explicitly passed (in which case `manifest.json` marks `build_completeness = "partial"` and lists missing counts).
- Adapter isolation: `classic_era_voiceover` and `tbc_anniversary_voiceover` generate the VoiceOver data-module layout (`AI_VoiceOverData_<Flavor>.toc`, `generated/sounds/{quests,gossip}/`, `generated/lookup-data.lua`, `generated/sound-length-data.lua`, `generated/manifest.json`) with exact filenames/table names isolated in adapter config so Phase 1 in-game verification against the latest VoiceOver player updates only the adapter spec and golden fixture. `legacy_1_12_1` and `legacy_2_4_3` remain separate adapter classes with independent format/TOC/audio rules.
- `manifest.py`: enforces `docs/CONTENT_POLICY.md` — always sets `"ai_generated": true`, lists every model ID/revision/license, attaches required watermark/attribution notices from `recipes/models.json`, embeds source snapshot hashes, coverage summary, and SHA-256 inventory of every output file.
- `validator.py`: enforces all 9 negative checks (missing file, duplicate key collision, decode-back via `ffmpeg`, duration presence/plausibility, case-insensitive path collision, staging escape/symlink check, required TOC/Lua presence, configured max package size, mandatory disclosure completeness).
- `installer.py`: validates staging tree -> writes timestamped backup `<backup_dir>/<module>-<timestamp>/` if target exists -> atomically swaps staging directory into `<wow_addons_dir>/<module>` -> writes external receipt JSON outside `Interface/AddOns/`.
- CLI additions:
  - `wow-voice-remaker export build --adapter classic_era_voiceover [--allow-partial]`
  - `wow-voice-remaker export validate --staging <dir>`
  - `wow-voice-remaker export package --build-id <id> --out <zip>`
  - `wow-voice-remaker export install --build-id <id> --addons-dir <path>`

**Verification commands & tests**
```bash
PYTHONPATH=src python3 -m unittest discover -s tests/e2e -v
```

**Exit criteria**
- Full 200-line / 20-NPC synthetic vertical slice runs end-to-end with real FFmpeg mastering, passes golden snapshot comparison, passes crash-resume idempotency, catches all 9+ negative validation failures, and passes backup-safe installation tests.

---

### WP-9: PySide6 7-view desktop shell, GPU conformance suite scaffolding, and CI

**Goals**
- Implement the PySide6 desktop GUI covering all 7 workflow screens from `README.md`, bound strictly to `StudioService`.
- Add Layer 6 headless GUI tests + AST architecture-boundary tests.
- Add Layer 7 GPU handoff conformance tests (`tests/gpu_conformance/`) ready for the RTX 4090 machine.
- Add GitHub Actions CI workflow running model-free tests on both Linux and Windows.

**Exact files to create**
- `src/wow_voice_remaker/gui/__init__.py`
- `src/wow_voice_remaker/gui/app.py`
- `src/wow_voice_remaker/gui/main_window.py`
- `src/wow_voice_remaker/gui/capability_panel.py`
- `src/wow_voice_remaker/gui/license_dialog.py`
- `src/wow_voice_remaker/gui/views/__init__.py`
- `src/wow_voice_remaker/gui/views/first_run_view.py`
- `src/wow_voice_remaker/gui/views/corpus_view.py`
- `src/wow_voice_remaker/gui/views/voice_studio_view.py`
- `src/wow_voice_remaker/gui/views/script_review_view.py`
- `src/wow_voice_remaker/gui/views/queue_view.py`
- `src/wow_voice_remaker/gui/views/quality_review_view.py`
- `src/wow_voice_remaker/gui/views/export_view.py`
- `tests/gui/test_gui_boundaries.py`
- `tests/gui/test_gui_shell.py`
- `tests/gui/test_capability_panel.py`
- `tests/gui/test_license_dialog.py`
- `tests/gpu_conformance/__init__.py`
- `tests/gpu_conformance/test_gpu_worker_conformance.py`
- `tests/gpu_conformance/test_vram_handoff.py`
- `.github/workflows/ci.yml`

**Key design details**
- `MainWindow`: left navigation rail with the 7 views (`First Run`, `Corpus`, `Voice Studio`, `Script Review`, `Generation Queue`, `Quality Review`, `Export`), top workspace selector, status bar displaying active project & exclusive-GPU scheduler state.
- `CapabilityControlPanel`: reads `CapabilitySet` from `StudioService` and dynamically enables/shows only supported controls (e.g., emotion/style, speed/pitch, voice design, pronunciation controls, deterministic seed).
- `LicenseConfirmationDialog`: modal confirmation displaying model recipe `upstream_repo`, `license_id`, `license_url`, `requires_remote_code`, and `disclosure_requirements` before enabling/downloading any model recipe.
- `.github/workflows/ci.yml`:
  - **Job 1 (`core-model-free`, matrix: `ubuntu-latest`, `windows-latest`, Python `3.11` & `3.13`):** installs FFmpeg, runs `ruff check`, runs `python -m unittest discover -s tests/unit`, `tests/ipc`, `tests/providers`, `tests/audio`, `tests/e2e`, and `tests/gui/test_gui_boundaries.py` with **zero PyTorch/AI packages**.
  - **Job 2 (`gui-offscreen`, `ubuntu-latest`, Python `3.12`):** installs `.[gui,dev]`, runs `QT_QPA_PLATFORM=offscreen pytest tests/gui -v`.
  - Explicitly verifies `tests/gpu_conformance/` is deselected/skipped on CI (`-m "not gpu"`).

**Verification commands & tests**
```bash
# Core model-free suite (zero third-party packages):
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# With optional [gui,dev] in a venv (still zero AI packages / zero GPU):
ruff check src tests
QT_QPA_PLATFORM=offscreen pytest -m "not gpu" -v
```

**Exit criteria**
- All 7 GUI screens launch and navigate cleanly under `QT_QPA_PLATFORM=offscreen` without importing `torch`.
- Architecture boundary AST checks pass.
- CI workflow runs green on both Linux and Windows with zero AI models installed.

---

## 5. RTX 4090 handoff playbook

Once WP-0 through WP-9 pass 100% on CPU-only hardware and CI, execute the following reproducible handoff on the target RTX 4090 (24 GB VRAM) workstation.

### 5.1 Pre-flight transfer and baseline verification

1. Clone the repository and create the lightweight **core studio environment** (never install PyTorch into this environment):
   ```bash
   git clone <repo-url> WoW_Voice_Remaker
   cd WoW_Voice_Remaker
   python3 -m venv .venv-studio
   source .venv-studio/bin/activate
   python -m pip install -e ".[gui,dev]"
   ```
2. Verify hardware visibility and confirm the CPU/model-free test baseline passes before touching any weights:
   ```bash
   nvidia-smi
   wow-voice-remaker doctor
   pytest -m "not gpu" -v
   ```
   Confirm `doctor` reports RTX 4090 (~24,576 MB VRAM), `ffmpeg`/`ffprobe` with `libmp3lame`, and adequate disk space (>= 120 GB free recommended for weights + masters).

### 5.2 Isolated per-engine worker environments

Because 2026 TTS engines pin conflicting versions of PyTorch, CUDA wheels, `transformers`, `vllm-omni`, and audio tokenizers, create **one isolated virtual environment per worker** outside Git (e.g., `~/.local/share/wow-voice-remaker/worker-venvs/`):

| Worker ID | Isolated venv directory | Upstream package / checkpoint | Target precision & VRAM on RTX 4090 |
| --- | --- | --- | --- |
| `ming3-tts-0.5b` / `ming3-tts-tiny` | `worker-venvs/ming3-tts/` / `worker-venvs/ming3-tts-tiny/` | `inclusionAI/Ming-3.0-tts-0.5B` & `Ming-3.0-tts-tiny` | BF16 (~3.5 GB) / BF16 (~18 GB) |
| `voxcpm2` | `worker-venvs/voxcpm2/` | `openbmb/VoxCPM2` (standard or Nano-vLLM / vLLM-Omni) | BF16 (~8 GB), 48 kHz |
| `qwen3-tts-1.7b` | `worker-venvs/qwen3-tts/` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` + `VoiceDesign` | BF16 (~4.5 GB), reusable Base clone prompts |
| `moss-tts-v1.5` | `worker-venvs/moss-tts/` | `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` / `8B` + `MOSS-VoiceGenerator`, each with its codec | BF16 (~12–18 GB, calculated), 48 kHz / 24 kHz |
| `omnivoice` | `worker-venvs/omnivoice/` | `k2-fsa/OmniVoice` | FP16/BF16 (~2–3 GB) |
| `fish-drama-3` *(optional heavy)* | `worker-venvs/fish-drama3/` | `fishaudio/drama-3` (`fish-speech`) | FP8, at least 48 GB of VRAM. Does not fit an RTX 4090 |
| `faster-whisper-asr` | `worker-venvs/asr-whisper/` | `faster-whisper` (`large-v3-turbo` / `distil-large-v3`) | FP16 (~3–4 GB), run after TTS unload |
| `qwen3.8-27b` *(optional text)* | External Ollama / `llama-server` | `Qwen3.8-27B` Q4 (~18 GB, 8K–16K ctx) | Managed sequentially via `VramScheduler` |

The studio wheel includes Ming, VoxCPM2, Qwen3, MOSS-TTS, OmniVoice and Faster-Whisper worker entrypoints. Install it and the matching runtime in each isolated environment. The other engines require a separate implementation of the Layer 2 stdio JSON-Lines v1.0 protocol.

### 5.3 License review and pinned weight staging

1. Display and confirm each engine's upstream license (`wow-voice-remaker list-models` or GUI `LicenseConfirmationDialog`), paying explicit attention to:
   - Permissive default trio: MIT (`Ming-3.0-tts`), Apache-2.0 (`VoxCPM2`, `Qwen3-TTS`, `MOSS-TTS v1.5`).
   - `OmniVoice`: Apache-2.0 code with non-commercial CC-BY-NC weights and a separately licensed audio tokenizer.
   - `Fish Audio Drama 3`: Fish Audio Community License (attribution required, `<$500k/yr` commercial threshold, no third-party hosted API resale).
2. Download weights into local non-Git storage (`models/<engine-id>/<revision>/`), record exact commit/revision hashes and measured byte sizes back into `recipes/models.json`, and register worker venv Python paths in user config (outside Git).

### 5.4 Running the Layer 7 GPU worker conformance suite

Validate each installed worker automatically against the exact same RPC, mastering, signal QC, and VRAM rules before running any full voice pack:

```bash
WOW_VR_ENABLE_GPU_TESTS=1 \
WOW_VR_GPU_WORKERS="ming3-tts-0.5b,ming3-tts-tiny,voxcpm2,qwen3-tts-1.7b" \
pytest tests/gpu_conformance -m gpu -v
```

Confirm all assertions pass:
- Protocol v1.0 handshake, capabilities truthfulness, cancel, and clean shutdown.
- Real WAV outputs pass Layer 4 FFmpeg mastering and Signal QC without clipping or DC offset.
- Peak VRAM stays within budget and returns to idle baseline after worker shutdown.
- Sequential `Qwen3.8-27B` -> unload -> TTS handoff succeeds with zero OOM errors.

### 5.5 Executing the Warcraft bake-off and Phase 1 in-game verification

1. **Stage A — Primary permissive trio:** run `wow-voice-remaker eval run` on `fixtures/bakeoff_eval/eval_corpus.json` (`>= 3` seeds per line) across **Ming-3.0-tts (`0.5B` & `tiny`)**, **VoxCPM2**, and **Qwen3-TTS 1.7B (`VoiceDesign` -> `Base` clone prompt)**.
2. **Stage B — Specialized & heavy contenders:** expand the same evaluation set to **MOSS-TTS v1.5** (`Local-Transformer` / `8B`), **OmniVoice**, and optionally **Fish Audio Drama 3** (INT4 / MoE offload).
3. **Stage C — Automated + human scoring:** inspect generated metrics (faster-whisper WER/CER, Warcraft entity watch-list accuracy, speaker similarity, loudness/peak, RTF, TTFA, peak VRAM, failure rate) and perform blind A/B human listening on the exported audition bundle to pick the default engine while preserving provider independence.
4. **Stage D — Phase 1 in-game check:** build a real 200-line / 20-NPC Classic VoiceOver data module with the winning default engine, validate and atomically install it into a local Classic Era WoW installation running the VoiceOver player, confirm stable NPC voices and timing in game, and capture final verified golden fixtures for `fixtures/vertical_slice/golden_exports/`.

### 5.6 Open local AI handoff checklist, ownership, quality gates, and required evidence

The WoW Voice team added bounded CPU rendering on `master` on 2026-12-28.
`tests/unit/test_render_queue.py` exercises simultaneous workers, pause, retries,
cancellation and late completions after reassignment. The 50-line export test checks
the parallel output against the same reference files. Real model workers still need
the separate hardware checks below.

This handoff section tracks the exact open work for the next session on GPU hardware so development can continue seamlessly without re-discovering architectural rules.

#### Status and responsibilities

| Area | Current status | Owner in next / GPU session |
| --- | --- | --- |
| Model-free studio core (WP-0 through WP-9, Cookbook, Electron App, 287 tests) | **Complete & verified** on CPU-only dev host | Maintain green CPU/CI baseline (`python3 -W error -m unittest discover -s tests`) |
| Local GPU TTS worker adapters (`Qwen3TTSWorker`, `VoxCPM2Worker`, `Ming3TTSWorker`) & `FasterWhisperASRProvider` | **Adapters & CPU contract tests complete; live GPU execution open** | Engineering team + worker subagents run isolated venvs on target GPU hardware and verify audio quality end-to-end |
| Optional local OpenAI-compatible text-analysis LLM (strict `json_schema`, `32768` ctx + opt-in `512K` VRAM gate) | **Client, schema & VRAM gate complete + tested; live LLM run open** | Engineering team + text-provider subagents; strictly optional (deterministic pipeline works without LLM) |
| Opt-in single-file remote batch runner & lossless FLAC `result.zip` ingester (`workers/colab_batch.py`) | **Implemented & locally verified (`--dry-run-synthetic`, FFmpeg FLAC->WAV, partial resume); live GPU run open** | Engineering team + explicit user authorization per run (zero automatic cloud fallback) |
| Rights/consent, license acceptance, human bake-off winner selection | **Open (user-gated)** | Project owner / user reviews licenses, approves voice rights, and selects default engine from blind A/B listening |

#### Next concrete steps for the following session

1. **Provision isolated GPU worker venvs** on the target GPU host (never install PyTorch/CUDA into `.venv-studio`) and implement concrete `BaseStdioWorker` adapters starting with `Ming-3.0-tts` (`0.5B` & `tiny`), `VoxCPM2`, and `Qwen3-TTS 1.7B` (`Base` + `VoiceDesign`).
2. **Add real local ASR worker** (`faster-whisper`) implementing `ASRProvider` for automated WER/CER, entity watch-list, and repetition detection after TTS unload.
3. **Wire optional local OpenAI-compatible LLM integration** (e.g., `Qwen3.8-27B` or a local NVFP4 OpenAI-compatible model endpoint):
   - Default operating context stays at **`32768` tokens** (bounded `8K–16K` per-NPC requests).
   - Provide an **explicit opt-in `512K` (`524288` total tokens)** long-context mode only when needed (e.g., cross-zone casting consistency or whole-project pronunciation audits).
   - Gate `512K` mode on a **live measured VRAM check** accounting for base model weights, any active vision/assistant modules, KV-cache growth, prefill activations, and output token headroom. **Never silently truncate input** (fail explicitly or switch to controlled chunking) and **never assume 32 GB VRAM is sufficient** until empirically measured on target hardware.
4. **Update `recipes/models.json`** with verified upstream commit revisions and measured download sizes once staged outside Git.
5. **Run Layer 7 GPU conformance & Warcraft bake-off** (`eval_corpus.json`, `>= 3` seeds/line), execute bounded remediation where defects appear, and record all measured values.
6. **Verify Phase 1 200-line / 20-NPC module in game** and lock final golden fixtures.

#### Testable quality criteria & remediation ownership (assumptions vs. measured values)

| Quality dimension | Planning target / hard gate *(assumption until measured on GPU)* | Remediation owner & bounded loop when failing |
| --- | --- | --- |
| **Pronunciation** | `0` unresolved entity watch-list misses on approved lines; accurate numbers, currencies, Roman numerals, ranks | Fix in `PronunciationDictionary` / `text/normalizer.py` (or IPA/phoneme controls for MOSS-TTS/OmniVoice) — do not rely on infinite random retries |
| **Speaker & voice consistency** | Locked `VoiceDesign` -> reference/reusable clone prompt; stable `profile_revision_hash`; consistent timbre across all NPC lines *(speaker similarity threshold to be calibrated on GPU bake-off)* | Verify reference/prompt in `VoiceRegistry`, bump profile version, selectively re-render only affected utterances via `InvalidationPlanner` |
| **Text fidelity** | Immutable `utterance.source_text`; `0` repetition/hallucination loops (`QC_REPETITION_DETECTED`); ASR WER `<= 5%` target (`> 15%` hard fail); zero silent LLM context truncation | Retry up to bounded `max_attempts` with new seed or tighter `split_sentences` chunking; escalate persistent failures to `Script Review` |
| **Audio quality** | Two-pass EBU R128 loudness `[-17.5, -14.5] LUFS` (target `-16 LUFS`), true peak `<= -1.5 dBTP`, clipping `< 0.5%`, DC offset `< 0.05`, plausible duration, clean FFmpeg decode-back, low human listening fatigue over 30–90 s | Separate raw-master defect (`SignalQCAnalyzer`) from mastering preset issue (`AudioMasteringPipeline`); adjust engine delivery params or fall back to another verified engine |
| **VRAM safety & model fallback** | Live `NvidiaSmiGpuProbe` check with safety margin before every load; sequential unload between text LLM, TTS, and ASR; post-unload VRAM within ±500 MB of idle *(exact GB footprints to be measured on GPU)* | `VramScheduler` blocks unsafe launches (`InsufficientVramError`), reduces batch size, or falls back down the VRAM ladder (`fish-audio-drama-3` / `ming-3.0-tts-tiny` -> `voxcpm2` -> `qwen3-tts-1.7b` -> `ming-3.0-tts-0.5b`) |
| **Crash-safe resume & offline sufficiency** | Interrupted local or partial batch runs skip intact SHA-256 cached masters on restart; every core workflow succeeds with zero external AI services | `RenderQueueManager.reclaim_stale_jobs()` + `ArtifactStore.verify()` + deterministic normalization fallback when LLM is disabled/unavailable |

#### Required proof / evidence artifacts before closing open local AI tasks

- **Conformance evidence:** Complete passing output of `WOW_VR_ENABLE_GPU_TESTS=1 pytest tests/gpu_conformance -m gpu -v` for each enabled TTS worker and `test_vram_handoff.py`.
- **Measured hardware table:** Recorded `nvidia-smi` idle/peak/post-unload VRAM (MB), RTF, TTFA, failure rate, and disk usage per engine — explicitly superseding planning estimates.
- **Long-context VRAM proof (if 512K enabled):** Logged live VRAM measurement and rejection/chunking verification for `524288`-token requests proving zero silent truncation.
- **Bake-off & QC evidence:** Exported `BakeoffRunner` metrics JSON (faster-whisper WER/CER, entity watch-list score, speaker similarity, signal QC pass rate) plus signed blind A/B human listening decision.
- **In-game verification evidence:** Validated staging report (`StagingValidator`), manifest disclosure/provenance check (`manifest.json`), installation receipt, and live WoW Classic/TBC VoiceOver playback confirmation.
