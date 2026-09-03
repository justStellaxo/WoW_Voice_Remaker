# Model cookbook and evaluation

## Separation of responsibilities

The application uses two model categories:

- A text model optionally classifies NPCs, produces constrained delivery metadata, and proposes speech-safe normalization.
- A dedicated TTS model generates audio from approved text and a stable voice profile.

Qwen3.8-27B belongs to the first category. Qwen3-TTS belongs to the second.

## RTX 4090 deployment policy

Use BF16 or FP16 for small TTS models. Four-bit TTS support is not a requirement because the primary candidates fit comfortably at normal precision and unofficial quantization may change audio quality.

Qwen3.8-27B Q4 weights occupy roughly 18 GB in the current Ollama package before context and runtime overhead. Limit context to the amount required for one NPC or a bounded batch, normally 8K-16K, and unload the text server before loading TTS. The scheduler must measure actual free VRAM instead of assuming a model will fit.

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

## Qwen3-TTS

Use these official checkpoints:

- `Qwen/Qwen3-TTS-12Hz-1.7B-Base` for voice cloning.
- `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` for creating original voice candidates.
- The official tokenizer required by the selected release.

Preferred profile creation:

1. Generate several fixed audition sentences with VoiceDesign.
2. Review naturalness, Warcraft-name pronunciation, accent, age, texture, and fatigue over long text.
3. Save the selected lossless reference plus its exact transcript and instruction.
4. Create a reusable Base clone prompt.
5. Render multiple validation lines before approving the profile.

The official vLLM-Omni documentation currently describes offline Qwen3-TTS inference. The first worker therefore wraps the official Python package rather than depending on an online vLLM server.

## Alternative engines

### OmniVoice

Strong fit for multilingual expansion, explicit speed, voice design, inline non-verbal/pronunciation controls, and efficient batch inference. Its breadth does not prove that it wins on English fantasy narration, so it remains a bake-off contender.

### Chatterbox Multilingual V3

Strong fit for expressive dialogue and accent retention. Its provider exposes CFG, temperature, seed, and exaggeration. Chatterbox embeds an imperceptible watermark in generated audio; manifests must disclose this.

### CosyVoice 3

Strong fit for compact zero-shot multilingual cloning and content stability. The worker must pin the official checkpoint and test its text-normalization behavior on non-Chinese/English Warcraft names.

### MOSS-TTS v1.5

An optional 8B quality tier with pronunciation and duration controls. It may fit through optimized or low-memory runtimes, but throughput, operational complexity, and competition with the text model must be measured before inclusion in the default installer.

### Baselines not selected by default

- F5-TTS: useful comparison, but official pretrained weights are CC-BY-NC.
- XTTS-v2: useful compatibility baseline, but not the primary modern target.
- IndexTTS 2.5: useful emotion controls, but a custom model license and a narrower relevant language set.
- RVC: optional identity conversion after the core pipeline is stable.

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
