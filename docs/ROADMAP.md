# Roadmap

## Phase 0: foundation

Status: in progress.

- [x] Repository documentation
- [x] Dependency-light CLI
- [x] Project-directory policy
- [x] Initial SQLite schema
- [x] Text and TTS provider protocols
- [x] Reviewed model recipe registry
- [x] PySide6 navigation shell
- [ ] Select project license
- [ ] Add CI for Linux and Windows
- [ ] Add schema migration tooling

Exit condition: a contributor can install the package, run the doctor, initialize a project, list recipes, launch the GUI shell, and run tests without downloading a model.

## Phase 1: vertical slice

Target: 200 English Vanilla lines covering at least 20 NPCs and eight voice archetypes.

- Import a small, licensed fixture in the established VoiceOver CSV schema.
- Preserve source text and create deterministic spoken revisions.
- Implement Qwen3-TTS Base inference in an isolated worker.
- Import or create authorized voice references.
- Generate WAV masters and MP3 delivery assets.
- Produce a compatible Vanilla lookup and sound-length table.
- Test the result in the current Classic player.
- Record throughput, VRAM, failure rate, and disk estimates on an RTX 4090.

Exit condition: install the generated module and hear the correct stable NPC voice for every fixture line in game.

## Phase 2: model bake-off and Voice Studio

- Add Qwen3-TTS VoiceDesign.
- Add OmniVoice.
- Add Chatterbox Multilingual V3.
- Add CosyVoice 3.
- Create the Warcraft evaluation set and scoring tool.
- Add blind A/B auditioning.
- Add profile versioning, delivery anchors, and assignment fallbacks.
- Select one default engine while retaining provider independence.

Exit condition: a documented, reproducible decision based on human preference, intelligibility, identity, accent, stability, speed, VRAM, and license.

## Phase 3: full Vanilla corpus

- Add importers for the original VoiceOver export and CMaNGOS Classic DB.
- Add Questie reconciliation/corrections.
- Build coverage and conflict dashboards.
- Add pronunciation dictionary tooling.
- Add optional Qwen3.8 structured NPC/text analysis.
- Add resumable bulk generation.
- Add automatic ASR and signal QC.
- Split exports into practical modules where necessary.

Exit condition: complete reviewed enUS quest accept/progress/completion and supported gossip coverage for the selected Vanilla snapshot.

## Phase 4: TBC

- Add CMaNGOS TBC and community TBC VoiceOver import adapters.
- Reconcile reused Vanilla IDs and changed records.
- Add TBC races, factions, zones, archetypes, and pronunciations.
- Implement and test TBC Anniversary and legacy 2.4.3 exporters.
- Publish coverage and known-gap reports.

Exit condition: a versioned TBC module passes automated validation and the in-game test matrix.

## Phase 5: broader content and localization

- Items, books, game objects, plaques, and narrator policy.
- Monster say/yell/whisper and scripted scene coverage.
- SavedVariables round-trip for missing dialogue.
- Locale-specific corpus and pronunciation revisions.
- Optional translation workflow kept separate from canonical localized sources.
- Optional remote GPU workers and API providers.

## Release quality gates

Every release must record:

- source revisions and import hashes
- model IDs, revisions, and licenses
- voice-profile and reference provenance
- total/approved/missing/failed utterance counts
- automated QC summary
- target client/player versions tested
- output inventory and hashes
- known limitations and dynamic-variable policy

## Effort estimate

- Technical vertical slice: approximately one week.
- Useful Classic MVP: approximately three to six full-time weeks.
- Polished Classic and TBC community tool: approximately two to four months.
- Voice casting and review remain ongoing content work after the software is functional.
