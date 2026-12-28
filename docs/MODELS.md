# Model cookbook and evaluation

## Separation of responsibilities

The application uses two model categories:

- A text model optionally classifies NPCs, produces constrained delivery metadata, and proposes speech-safe normalization.
- A dedicated TTS model generates audio from approved text and a stable voice profile.

Qwen3.8-27B belongs to the first category. Dedicated local TTS engines such as Ming-3.0-tts, VoxCPM2, Qwen3-TTS, MOSS-TTS v1.5, OmniVoice, and Fish Audio Drama 3 belong to the second.

## RTX 4090 deployment policy

Use BF16 or FP16 for primary local TTS models. Four-bit quantization is not required for the core default candidates (`Ming-3.0-tts-0.5B`, `Ming-3.0-tts-tiny`, `VoxCPM2`, `Qwen3-TTS 1.7B`, `OmniVoice`, and `MOSS-TTS-Local-Transformer-v1.5`) because they fit comfortably at standard precision on 24 GB VRAM and unofficial quantization may alter audio quality. Optional heavy MoE tiers such as `Fish Audio Drama 3` (35.9B MoE) are the exception and require INT4 (~20-21 GB) or CPU expert offloading on a single 24 GB card.

Qwen3.8-27B Q4 weights occupy roughly 18 GB in the current Ollama package before context and runtime overhead. Limit context to the amount required for one NPC or a bounded batch, normally 8K-16K, and unload the text server before loading TTS. The scheduler must measure actual free VRAM instead of assuming a model will fit.

On development or CI hardware without a GPU or installed model weights, the entire pipeline (CLI, database, corpus import, normalization, voice registry, worker IPC, FFmpeg mastering, QC, addon export, and GUI) must run and pass tests using deterministic mock/synthetic providers implementing the exact same provider contracts.

## Concurrent local jobs

Studio and the CLI share one slot per OS user for bundled local TTS and
Faster-Whisper. The lock lives in the user's application cache and covers
GPU preflight, worker startup, inference and shutdown. A second request
reports that the slot is busy and leaves the queue available for a later run.
The OS releases the lock on process exit. CPU-only rendering, mastering and
signal checks can still run in parallel. Independently managed inference
servers and custom commands must coordinate their own GPU usage.

## Initial recipes

Machine-readable metadata lives in `recipes/models.json`. A recipe records:

- stable application ID
- task and capabilities
- upstream project and model identifier
- license and license URL
- recommended dtype/runtime
- whether code execution or authentication is required
- download revision once validated
- expected file sizes once measured

Recipes are metadata, not permission to download or redistribute a model. The GUI displays the upstream license before download.

## Primary local bake-off candidates (reviewed December 2026)

### Ming-3.0-tts (inclusionAI / Ant Group)

Primary default candidate for English/multilingual pronunciation accuracy and voice cloning under the **MIT** license:

- `inclusionAI/Ming-3.0-tts-0.5B` (~3.5 GB VRAM at BF16) for compact single-speaker synthesis.
- `inclusionAI/Ming-3.0-tts-tiny` (7.9B MoE / 1.3B active, ~18 GB BF16) for higher capacity and multi-speaker generation on a 24 GB GPU.

Capabilities: native Voice Design from natural-language descriptions, zero-shot voice cloning, 44.1 kHz output, seven core languages (EN, ZH, DE, ES, FR, KO, JA) plus dialects, explicit emotion/speed/pitch/volume controls, and 14 inline paralinguistic tags (`[Laughter]`, `[Sigh]`, `[Cough]`, etc.). Ranks at the top of late-2026 open-weight benchmarks for English pronunciation robustness (~93.2%) and controlled-voice cloning Elo. Its slower autoregressive/DiT generation speed is well suited to WOW Voice Remaker's offline batch workflow.

### VoxCPM2 (OpenBMB)

Co-default candidate for fast, studio-quality 48 kHz voice packs under **Apache-2.0**:

- `openbmb/VoxCPM2` (2B tokenizer-free diffusion-autoregressive model on a MiniCPM-4 backbone, ~8 GB VRAM baseline).

Capabilities: native 48 kHz output via AudioVAE V2, 30 languages without manual language tags, text-prompt **Voice Design**, style-guided **Controllable Cloning**, and transcript-matched **Ultimate Cloning**. Runs rapidly on an RTX 4090 (RTF ~0.30 standard, down to ~0.13 via Nano-vLLM or vLLM-Omni), making it a strong bulk-rendering engine for full Vanilla/TBC corpora.

### Qwen3-TTS

Proven baseline candidate under **Apache-2.0** with official checkpoints:

- `Qwen/Qwen3-TTS-12Hz-1.7B-Base` for voice cloning.
- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` for creating original voice candidates.
- The official tokenizer required by the selected release.

Preferred design-then-clone profile creation (also applicable to Ming-3.0-tts and VoxCPM2):

1. Generate several fixed audition sentences with VoiceDesign.
2. Review naturalness, Warcraft-name pronunciation, accent, age, texture, and fatigue over long text.
3. Save the selected lossless reference plus its exact transcript and instruction.
4. Create a locked reference / reusable Base clone prompt.
5. Render multiple validation lines before approving the profile.

The official vLLM-Omni documentation describes offline Qwen3-TTS inference. The initial worker wraps the official Python package rather than depending on an online server.

## Alternative and specialized engines

### MOSS-TTS v1.5 (OpenMOSS)

Apache-2.0 family offering strong pronunciation and timing controls across 31 languages:

- `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` (48 kHz stereo via `MOSS-Audio-Tokenizer-v2`, compact GPU footprint) for local studio quality.
- `OpenMOSS-Team/MOSS-TTS-v1.5` (8B delay-pattern, 24 kHz) for heavy production narration.
- Companion `MOSS-VoiceGenerator` (text-prompt voice design) and `MOSS-TTS-Nano` (~100M CPU-only edge testing).

Supports zero-shot cloning, IPA/Pinyin pronunciation guidance, token-level duration control, and explicit inline pause markup (`[pause 3.2s]`). Note that `MOSS-TTS-2.0-Pro-Preview` is currently a hosted API preview without open weights.

### OmniVoice (k2-fsa)

Compact 0.6B engine (`k2-fsa/OmniVoice`) with massive multilingual breadth (600+ languages), voice design, zero-shot cloning, speed controls, and inline pronunciation/non-verbal controls. Source code is Apache-2.0; confirm exact weight/dataset terms before any redistribution. Remains a strong contender for broad locale coverage and low WER.

### Fish Audio Drama 3 (optional heavy acting tier)

Flagship open-weight dramatic acting engine (`fishaudio/drama-3` via `fishaudio/fish-speech`, 35.9B MoE / 3B active, 80+ languages). Leads late-2026 open-weight Speech Arena rankings (~1345 Elo) and pronunciation accuracy (>93%), offering plain-language acting direction (`[whispering, exasperated]`), word-level cues, and multi-speaker scenes (up to 16 speakers).

Operational and licensing constraints keep it in the optional heavy tier rather than the permissive default stack:

- Full BF16/FP8 weights require ~40-78 GB VRAM; running locally on a single RTX 4090 requires INT4 quantization (~20-21 GB VRAM) or CPU MoE expert offloading.
- Licensed under the **Fish Audio Community License** (free for research, non-commercial, and commercial use below USD 500,000 annual gross revenue; attribution required; no third-party hosted TTS API resale).

### Optional hosted API providers

For users opting into cloud synthesis through the same TTS provider contract, top late-2026 hosted API engines (no downloadable open weights) include **Qwen-Audio-3.1-TTS (Plus/Flash)**, **Fish Audio S3 Pro**, **StepAudio 3 TTS**, and **MOSS-TTS 2.0 Pro (Preview)**.

### Retired, fallback, and non-default baselines

- **Chatterbox Multilingual V3**: retired and archived by Resemble AI in August 2026 (unmaintained; MIT archive). If used as a legacy comparison, manifests must still disclose its embedded PerTh watermark.
- **CosyVoice 3** (`Fun-CosyVoice3-0.5B-2512`): compact 0.5B Apache-2.0 zero-shot cloning fallback without native voice design; useful lightweight baseline, though surpassed in expressiveness and fidelity by the newer defaults above.
- **Higgs Audio v3** (`bosonai/higgs-audio-v3-tts-4b`): 4B, 100+ languages, fits RTX 4090 in BF16, but excluded from the default stack due to its Research/Non-Commercial license.
- **Mistral Voxtral TTS** (`mistralai/Voxtral-4B-TTS-2603`): 4B, 9 languages, 3-second cloning, excluded from the default stack due to its CC-BY-NC 4.0 license.
- **F5-TTS**: useful comparison, but official pretrained weights are CC-BY-NC.
- **XTTS-v2**: legacy compatibility baseline (CPML), not a modern target.
- **IndexTTS 2.5**: useful emotion controls, but a custom model license and narrower relevant language set.
- **RVC**: optional identity conversion after the core pipeline is stable.

## Evaluation corpus

The repository will contain original or redistributable evaluation text, not copied game dialogue. Categories:

- 2-5 word greetings
- questions and exclamations
- 30-90 second narration
- nested punctuation and paragraph pauses
- invented Warcraft-like names and locations
- numbers, abbreviations, currencies, ranks, and item counts
- calm, warm, suspicious, sad, urgent, angry, and mysterious delivery
- clean and degraded authorized reference clips
- male/female and young/adult/elderly archetypes
- low, mid, high, smooth, rough, breathy, and resonant textures

At least three generations per model/configuration reduce the chance that a lucky sample decides the result.

## Metrics

Automated:

- ASR WER/CER against the approved spoken text
- named-entity pronunciation watch-list
- speaker embedding similarity
- duration and silence ratios
- peak, true peak, clipping, DC offset, and loudness
- real-time factor, time to first audio, peak VRAM, and failure rate

Human:

- naturalness
- intelligibility
- stable character identity
- accent/style match
- emotional appropriateness
- listening fatigue
- hallucinations or repeated phrases

Human ratings are decisive. Automated scores triage failures and regressions.

## Text-model rules

Text LLM access is optional and provider-neutral. Supported endpoints may include llama.cpp, Ollama, or an OpenAI-compatible API. All requests use a JSON schema and include only the source facts required for the task.

The model may infer an age band, vocal texture, pace, energy, role, and accent family. Every inferred field contains confidence and evidence source IDs. It may not claim that inferred material is canonical biography.

Deterministic normalization always runs first; the LLM is not required to generate a valid pack.

### Qwen reusable prompts

The Qwen worker writes version 2 prompt files in
[Safetensors format](https://huggingface.co/docs/safetensors/api/torch).
A file contains the voice embedding and, when available, speech codes and
reference text. Treat these files as private voice data. The worker checks
the base checkpoint identity and constructs a
[Qwen prompt item](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/inference/qwen3_tts_model.py)
from the tensors. Regenerate version 1 prompts using the authorized reference
WAV and transcript. The worker does not deserialize old Python object files.

### Ming reference environments

Use a separate worker environment for each variant and make the reviewed
[reference implementation](https://github.com/inclusionAI/Ming-3.0-tts) importable
there. The weight download alone does not install its Python modules.
The [dense runtime](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/ming_tts.py)
imports `ming_tts.MingTTS`. The [Tiny runtime](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/ming_tiny/api.py)
uses `ming_tiny.MingTinyTTS`. Both reference paths use BF16. Follow the
[0.5B requirements](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/requirements.txt)
or [Tiny requirements](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/requirements-tiny.txt)
for the corresponding runtime. The cookbook lists core dependencies only.

The local adapter and the portable batch script share the same calls.
The portable script also requires the chosen reference runtime to be available.
The studio supplies normalized text. A transcript and reference WAV select
speaker cloning. A reference take determines the delivery in this mode.
Free-form delivery instructions and voice design use separate upstream tasks.
The upstream Tiny environment and actual GPU inference still require validation
with the studio's supported Python versions.

### Offline transcription files

The [Large V3 Turbo checkpoint](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo/tree/main)
ships `model.bin`, `config.json`, `preprocessor_config.json`, `tokenizer.json`
and `vocabulary.json`. All five must appear in the receipt, be nonempty and
match their recorded sizes and hashes. The
[Faster-Whisper loader](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py)
can try a separate tokenizer lookup when a local checkpoint lacks its own
tokenizer. Install an incomplete checkpoint again from the catalog before
using it offline.
