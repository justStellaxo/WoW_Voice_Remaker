# Roadmap

## Phase 0: foundation

The model-free foundation is complete. See the [implementation review](REVIEW.md)
for measured results, upgrade instructions and outstanding hardware checks.

- [x] Repository documentation (including [Implementation plan and model-free test concept](IMPLEMENTATION_PLAN.md))
- [x] Dependency-light CLI
- [x] Project-directory policy
- [x] Initial SQLite schema
- [x] Text and TTS provider protocols (including deterministic mock/synthetic test providers)
- [x] Reviewed model recipe registry (`recipes/models.json`, metadata-only)
- [x] PySide6 navigation shell
- [x] Select project license (MIT)
- [x] Add CI for Linux and Windows
- [x] Add schema migration tooling

Exit condition: a contributor can install the package, run the doctor, initialize a project, list recipes, launch the GUI shell, and run the full model-free test suite without downloading a model or requiring a GPU.

## Phase 1: vertical slice (model-free verification + first GPU engine)

Target: 200 English Vanilla lines covering at least 20 NPCs and eight voice archetypes.

- [x] Import a small, original synthetic fixture in the established VoiceOver CSV schema (`fixtures/vertical_slice/`).
- [x] Preserve source text and create deterministic spoken revisions.
- [x] Verify the full end-to-end pipeline locally without AI weights using a deterministic synthetic TTS worker (real WAV/MP3 mastering via FFmpeg, signal QC, lookup tables, golden snapshots, crash-resume, and addon export).
- [x] Implement isolated local workers for Ming-3.0-tts, VoxCPM2 and Qwen3-TTS and test the subprocess protocol with substitutes.
- [ ] Verify local inference with real weights and authorized test material on the target RTX 4090.
- [ ] Import or create authorized voice references.
- [x] Generate WAV masters and MP3 delivery assets. The [T4 speech test](REVIEW.md#qwen-speech-on-tesla-t4) verified three original lines through packaging, import, mastering and CPU transcription. A [second run](REVIEW.md#three-voices-and-memory-release-on-tesla-t4) added three voices and GPU transcription.
- [x] Verify registration and quest and gossip lookups with the VoiceOver v1 player code and synthetic audio in Lua 5.1.
- [ ] Confirm playback, timing and addon load order in live Classic and legacy clients.
- [ ] Test the result in the current Classic player.
- [ ] Record throughput, VRAM, failure rate, and disk estimates on an RTX 4090.

Exit condition: the full pipeline passes deterministic automated tests on CPU-only dev hardware, and installing the GPU-rendered module lets you hear the correct stable NPC voice for every fixture line in game.

## Phase 2: model bake-off and Voice Studio

- Evaluate Ming-3.0-tts (`0.5B` and `tiny` MoE) voice design and cloning.
- Evaluate VoxCPM2 voice design and cloning modes.
- Evaluate Qwen3-TTS Base and VoiceDesign with reusable prompts.
- Run the MOSS-TTS v1.5 (`Local-Transformer` / `8B`) and OmniVoice workers with real weights. The adapters exist and pass model-free tests. OmniVoice weights are non-commercial (CC-BY-NC).
- Optionally evaluate Fish Audio Drama 3 (at least 48 GB VRAM) for dramatic acting scenes.
- Run the existing evaluation corpus and blind listening tool with real speech.
- Find an engine or rights-cleared recordings that produce the accents of the [speech cultures](SPEECH_CULTURES.md). Qwen3-TTS VoiceDesign ignored all 11 accents from the British Isles in our test. No accent is confirmed by ear yet.
- Compare profile versions, delivery anchors and assignment fallbacks by ear.
- Select one default engine while retaining provider independence.

Exit condition: a documented, reproducible decision based on human preference, intelligibility, identity, accent, stability, speed, VRAM, and license.

## Phase 3: full Vanilla corpus

- Validate the VoiceOver CSV and CMaNGOS extract adapters on approved snapshots.
- Review Questie reconciliation decisions against the selected corpus.
- Use the conflict and coverage-gap lists on an approved snapshot. They exist in the CLI, API and both apps.
- Review pronunciations and optional local Glimmer drafts on representative lines.
- Measure resumable bulk generation, local ASR and signal checks at corpus scale.
- Choose module limits for a full pack and test several modules in a live client. `export build --split-clips` divides a pack.

Exit condition: complete reviewed enUS quest accept/progress/completion and supported gossip coverage for the selected Vanilla snapshot.

## Phase 4: TBC

- Validate the TBC importers on approved snapshots. An original synthetic fixture with reused Vanilla IDs, Blood Elf and Draenei speakers passes from import to both exports.
- [x] Use faction, zone and subzone for voice assignment through optional [speech cultures](SPEECH_CULTURES.md), including Blood Elves and Draenei. Subzones work only if the source provides them.
- Add baseline archetypes for further TBC races. Without speech cultures they use the narrator.
- Verify the TBC Anniversary and legacy 2.4.3 exports in both live clients.
- Publish coverage and known-gap reports.

Exit condition: a versioned TBC module passes automated validation and the in-game test matrix.

## Phase 4b: World of Warcraft: Forever

- Test `WVR_Capture`, the exported module and the chosen player in the real client.
- Capture the texts. No source with licensed texts is known.
- Choose the player. VoiceOver 1.4.5 does not run on Forever, see the [player contract](PLAYER_CONTRACT.md).
- [x] Decide what happens to quest progress lines, which the player never plays. `queue build --skip-progress` leaves them out, and the export still counts as complete.

An original synthetic fixture passes from capture and carry-over to a checked export and bundle.

Exit condition: a captured zone plays in the real Forever client.

## Phase 5: broader content and localization

- Items, books, game objects, plaques, and narrator policy.
- Monster say/yell/whisper and scripted scene coverage.
- Capture addon for the other clients. The one for Forever exists.
- Locale-specific corpus and pronunciation revisions.
- Optional translation workflow kept separate from canonical localized sources.
- Optional remote GPU workers and API providers.

## Local AI integration & quality ownership

The WoW Voice team verified the two Regiment VII lines in the 200-line fixture on
2026-12-28 on `master`. Normalizer `det-v1.1` prepares “Regiment 7” for speech and
preserves the source, possessives and first-person “I”. The two reference durations
come from the synthetic worker and FFmpeg. Pronunciation by neural models still
needs listening and ASR checks.

- **Status:** The model-free pipeline runs on CPU. Qwen3-TTS and Faster-Whisper small.en have run on a Tesla T4 in a remote batch, including memory release between models. The installed local workers, the other engines and the target RTX 4090 remain untested with real weights.
- **Ownership:** The project team (and delegated implementation/verification subagents) owns local AI inference end-to-end through a usable final voice pack — not just API/IPC wiring. This covers local TTS inference, pronunciation, speaker/voice consistency, text fidelity, audio quality, and crash-safe resume. Rights/consent approvals, final human listening selections, and any explicit external time-boxed batch GPU runs remain explicit user decisions.
- **Strict execution boundary:** Pure local GPU inference on target hardware and optional explicit time-boxed external batch GPU jobs are strictly separated. There is never an automatic cloud fallback, and every workflow step (deterministic normalization, voice assignment, mastering, signal QC, export) must remain usable without any external AI service.

### Open local AI task checklist

- [x] Implement concrete local GPU worker adapters inheriting `BaseStdioWorker` (`Qwen3TTSWorker`, `VoxCPM2Worker`, `Ming3TTSWorker`) and local `FasterWhisperASRProvider` plus single-file remote batch script builder & lossless FLAC `result.zip` ingester (verified locally on CPU with mocked ML backends and real FFmpeg decode; pending live GPU execution).
- [x] Align optional local OpenAI-compatible text-analysis LLM client (`OpenAICompatibleTextProvider` + `LLMReviser`) with strict `json_schema`, project isolation headers (`X-Project`, `X-Request-ID`), standardized error codes, standard `32768`-token context, and explicit opt-in **512K (`524288` tokens)** long-context mode gated by live VRAM measurement without silent truncation (verified locally via loopback HTTP mock server; pending live GPU run).
- [x] Build Odysseus-style Hardware-Aware Model Cookbook (`recipes/cookbook_presets.json`, `cookbook/matcher.py`, `cookbook/downloader.py`), authenticated loopback JSON API (`server/api.py`), cross-platform Electron Desktop App (`desktop/`), and automated GitHub Release installer workflow (`.github/workflows/release.yml`).
- [ ] Run isolated local GPU TTS workers (`Ming-3.0-tts` 0.5B/tiny, `VoxCPM2`, `Qwen3-TTS 1.7B`, `MOSS-TTS v1.5`, `OmniVoice`, optional `Fish Audio Drama 3`) and `faster-whisper` ASR worker on live GPU hardware and record real telemetry.
- [ ] Verify live `NvidiaSmiGpuProbe` + `VramScheduler` exclusive-GPU transitions (drain -> unload -> measure free VRAM -> launch) and ordered model fallback on insufficient VRAM.
- [ ] Execute Layer 7 GPU worker conformance (`tests/gpu_conformance/`), complete the Warcraft multi-seed bake-off (`fixtures/bakeoff_eval/`), evaluate pronunciation, speaker consistency, text fidelity, noise/reverb on real GPU audio, and verify a real 200-line / 20-NPC VoiceOver pack in game.

### Testable quality criteria (planning targets vs. values to measure on GPU)

- **Pronunciation *(target; measure on GPU)*:** Zero unresolved entity watch-list misses on approved lines; systematic errors fixed in `PronunciationDictionary` / `text/normalizer.py` (or IPA/phoneme controls where supported) rather than blind retries.
- **Speaker & voice consistency *(target; measure on GPU)*:** Locked `VoiceDesign` -> approved reference / reusable clone prompt per profile; stable `profile_revision_hash`; speaker embedding similarity measured across all lines per NPC during bake-off; drift fixed via `VoiceRegistry` + `InvalidationPlanner`.
- **Text fidelity *(target; measure on GPU)*:** `utterance.source_text` immutable; zero repetition/hallucination loops (`QC_REPETITION_DETECTED`); ASR WER/CER within configured threshold (`<= 5%` target, `> 15%` hard fail); zero silent LLM context truncation; bounded retries before escalating to `Script Review`.
- **Audio quality *(verified locally on synthetic masters; confirm on GPU renders)*:** Two-pass EBU R128 loudness in `[-17.5, -14.5] LUFS` (target `-16 LUFS`), true peak `<= -1.5 dBTP`, clipped ratio `< 0.5%`, DC offset `< 0.05`, plausible duration, clean FFmpeg decode-back, and acceptable human listening fatigue over 30–90 s passages.
- **Crash-safe resume & resource cleanup *(verified locally; confirm on GPU)*:** Resuming interrupted local or partial batch runs reuses intact SHA-256 cached masters without re-synthesis; worker VRAM returns to idle baseline after shutdown with zero orphaned processes.

### Required evidence artifacts for later sign-off

- Layer 7 GPU conformance test log (`WOW_VR_ENABLE_GPU_TESTS=1 pytest tests/gpu_conformance -m gpu -v`) per installed worker.
- Measured GPU hardware telemetry table (`nvidia-smi` idle/peak/post-unload VRAM, RTF, TTFA, failure rate, disk footprint) — replacing all planning estimates.
- Optional 512K long-context live VRAM measurement log confirming headroom check and non-truncating rejection/chunking behavior.
- Automated bake-off report (faster-whisper WER/CER, entity watch-list accuracy, speaker similarity, signal QC summary) plus blind A/B human listening decision record.
- Phase 1 validated addon staging report, manifest provenance check, and live Classic/TBC in-game playback confirmation.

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
