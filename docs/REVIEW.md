# Studio implementation review

We reviewed the six implementation commits from `cb334b6` through `4985e79`
against the original `89d9018` documentation. The changes touched 168 files,
including fixtures, build scripts and tests. The checks below distinguish
local results from work that still requires hardware or a game client.

## Upgrading an existing project

1. **Back up the workspace before opening it.** Close Studio first. Opening
   a matching workspace [migrates the database to schema 2](#conflict-resolution-and-upgrades).
   The build tagged `v0.1.0` only reads schema 1. Keep the backup if you
   need to use that build again.
2. **Review the selected source and spoken text.** The original import and
   prior revisions stay in the database. Prepare lines again after changing
   a source decision. To pick up [new locale rules](#locale-specific-wording)
   or placeholder fixes, prepare and review the affected scripts again.
3. **Check voice permissions.** Profiles with custom rights labels may need
   [review](CONTENT_POLICY.md#voice-review-in-studio). API clients that want
   to approve the original catalog voices when adding them must explicitly
   send `"auto_approve": true` to `POST /api/voices/seed`.
4. **Update local model inputs where needed.** Recreate [Qwen version 1
   prompts](MODELS.md#qwen-reusable-prompts) from the authorized WAV and
   transcript. Reinstall older Faster-Whisper checkpoints if the
   [repository or required files](MODELS.md#offline-transcription-files)
   differ from the current recipe. Keep voice files private.
5. **Rebuild affected jobs and exports.** For real model jobs incorrectly
   marked `synthetic-v1`, select the intended model and run
   `wow-voice-remaker queue build --project PATH`. Rebuild older VoiceOver
   modules with the [new loader](#voiceover-v1-integration). Reuse approved
   audio that still matches the project. Check [supported events and legacy
   titles](ADDON_EXPORT.md#supported-events) and review the original gossip
   strings and names included in the module before sharing it.

## What we verified

| Area | Result on 2026-12-28 |
| --- | --- |
| Tests at `01abedf` | Python 3.12 with Qt and Lua ran 547 of 551 tests and skipped four. The minimal Python 3.14 environment ran 538 and skipped 13. Both passed with warnings treated as errors. A separate CPU environment passed the two PyTorch prompt tests with artificial tensors. |
| [Command line](../README.md#parallel-cpu-jobs) | In a fresh workspace, all 12 setup and parallel CPU commands from the README completed using the installed wheel. The 200 synthetic clips passed signal checks without warnings. |
| [CPU jobs](#cpu-execution) | For 32 synthetic lines, eight jobs took 16.30 seconds and one job took 53.36 seconds. WAV and MP3 files were byte-identical. |
| [Installed studio](#editing-spoken-text-and-the-full-synthetic-pack) | A 200-line import required two script corrections. After review the packaged module and test installation matched, and the upstream Lua player resolved 200 of 200 events. |
| [Listening test](#parallel-listening-tests) | All 198 synthetic samples passed signal checks. Simulated transcripts exercise the workflow only. |
| [Desktop packages](#installer-contents-and-startup) | Tested the packaged Linux resources with the Python service and a simulated browser environment. Native Windows startup passed in CI. The Linux host blocked native Chromium sandbox startup. |

Listening quality, sustained GPU throughput, macOS distribution and in-game
playback remain unverified. These checks used original test material.

## Qwen speech on Tesla T4

On 2026-12-28 a single Colab run used an original fictional guide and three
English lines. A temporary launcher installed the libraries and ran the
generated batch in a fresh Python process to isolate notebook imports.
The [Qwen runtime](https://pypi.org/project/qwen-tts/0.1.1/) used FP32 on
the T4. VoiceDesign made the reference from text, then the 1.7B Base model
used that reference for all three lines. No recorded voice was uploaded.

To keep notebook imports out of a new batch, call
`build_single_file_batch_script(request, output_path, isolate_python=True)`.
The generated file starts one child interpreter and forwards its progress
to the kernel. The time budget includes dependency setup. This option
isolates Python imports only. Use a disposable environment for installation.
Running the generated file with `--dry-run-synthetic --output-zip preview.zip`
checks the transport format without loading weights. Generating the file
does not submit a job.

| Line | Duration | Render time / audio time |
| --- | ---: | ---: |
| Departure | 3.76 s | 2.35 |
| Lantern count | 3.28 s | 2.38 |
| Safe return | 3.92 s | 2.19 |

The runner took 280.3 seconds including model downloads, excluding
environment setup and transfer. It reported 8,761 MiB peak GPU memory
and 7,447 MiB still allocated after cleanup within the process. The service
confirmed session release. All three SHA-256 digests in the 367,290-byte ZIP
matched the recorded job outputs. Studio imported three 24 kHz mono WAVs
and mastered three MP3s. Signal checks passed and no WAV sample clipped.

The optional GPU transcription step returned `E_ASR_FAILED`. The remote
diagnostic did not identify the cause. Locally, Faster-Whisper 1.2.1 passed
`metadata_errors` to PyAV 19.1.0, which raised a TypeError on the first WAV.
The worker and the generated runner now supply resampled mono samples on
PyAV 19 and newer. The runner reports transcription failures separately
from synthesis and identifies the failing stage for each clip.

With the fix, [small.en](https://huggingface.co/Systran/faster-whisper-small.en)
ran offline on CPU with INT8 and no reference-text prompt. It transcribed
all six files. The only word discrepancy was “12” for “twelve” in both
versions of the same line. English QC now compares standalone integers
from 0 to 99 with their spoken forms while retaining the original transcript.
All six scored zero normalized word errors on recheck. This small sample
does not establish speaker consistency or naturalness. The next section
covers the corrected transcription on a GPU.

## Three voices and memory release on Tesla T4

A second Colab run on 2026-12-28 rendered 12 original English lines with three
invented voices: an older gruff man, a young woman and an elderly woman. Each
voice has one passage of about 20 seconds and one line with numbers. Setup,
VoiceDesign, Base and transcription ran in separate processes on PyTorch
2.14.1 with CUDA 13.0. All 12 clips were rendered, imported and mastered, and
passed the signal checks. The runner took 491 seconds.

| Stage | Time | Peak | In use after cleanup | After process exit |
| --- | ---: | ---: | ---: | ---: |
| VoiceDesign | 103 s | 8,773 MiB | 7,447 MiB | 0 MiB |
| Base, 12 lines | 304 s | 9,769 MiB | 7,493 MiB | 0 MiB |
| Transcription, small.en | 48 s | 599 MiB | 109 MiB | 0 MiB |

After cleanup PyTorch had 8 MiB in live tensors and still reserved about
7,300 MiB. The memory seen in the first run was therefore held by the
allocator, not by a referenced model. Ending the process returned all of it.
Rendering took 2.2 to 2.5 times the audio duration.

GPU transcription worked for all 12 clips. Nine matched the script once
numbers were spelled out. The other three:

- **“Thank you so much!” was missing** from one transcript although it is in the
  recording. The speech detector in Faster-Whisper had removed it. Without
  that filter, small.en on the CPU returned the full line and did no worse on
  the other 14 real clips. The worker and the runner no longer use the filter.
  Whisper can then guess a word in a silent file, which QC reports as a mismatch.
- **“ferry” was heard as “fairy”** with and without the filter. A person needs to
  listen to decide whether the pronunciation is wrong.
- **“thyme” was written as “time”**, which sounds the same.

The change to the filter was checked on the CPU, not in another GPU run. Nobody
has rated the voices by ear yet. Four clips per voice are also too few for the
[consistency check](AUDIO_REVIEW.md#voice-consistency).

## Installation and release builds

On 2026-12-28 a fresh install of the original wheel failed at `list-models`.
Neither the four JSON catalogs nor the two evaluation inputs shipped in the
distribution. The build now includes the source catalogs under the installed
package. The CLI ignores unrelated recipes in the current directory.
`python -I tests/packaging/check_wheel.py` exercises the installed commands with
a deliberately invalid working-directory catalog. An isolated install from the
rebuilt sdist also completed a one-item, three-seed synthetic evaluation.
The smoke test also isolates pip from checkout metadata on Python 3.11.

The Windows Python 3.13 job in [run 52237797036](https://github.com/justStellaxo/WoW_Voice_Remaker/actions/runs/52237797036)
stopped at the FFmpeg installer's latest-release lookup. Windows CI now
downloads the [9.1 build](https://github.com/GyanD/codexffmpeg/releases/tag/9.1)
used in the previous passing run. It checks the archive against the
[publisher's SHA-256](https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-full_build.7z.sha256)
before extracting FFmpeg and FFprobe. A local check matched the published
hash and extracted both executables into a directory containing a space.

A manual release previously built the selected branch even when given a
different tag. Manual builds now default to verification only. Supplying an
existing version tag selects its commit, checks the Python and desktop versions
and passes that commit to both build jobs. Only the publish job has write access.
The original macOS job did not acquire a hosted runner. Native installer and
publication checks remain outstanding. No release was triggered by this review.

## CPU execution

The 2026-12-28 queue update has separate synthesis processes, one SQLite owner,
and unique lease identifiers. A late response cannot replace a reassigned job.
The queue tests include a barrier across three workers, pausing, a job cap, a
retryable failure and cancellation. The golden export covers 50 lines and the
resume test checks that already rendered audio is reused. Real neural inference
and listening tests remain separate hardware work.

The original queue dropped one of two identical quest lines and reused a
neutral take after changing pace. Queue links now belong to individual
revisions. Identical audio can be shared inside a project for the same voice,
delivery, provider and model revision. Concurrent leases serialize only the
matching takes. A five-line regression test observes one synthesis and four
cache hits. A two-quest export contains both files. A worker with another
model identity leaves the pending jobs and their attempts untouched.

The CPU comparison on 2026-12-28 used copies of one prepared project with
32 distinct synthetic lines, one speaker and 12 available logical CPUs.
Each run re-read the WAV and MP3 files and checked their SHA-256 digests.
All 32 pairs were byte-identical across worker counts and passed QC without
warnings. Times in seconds are single runs on a shared host.

| Workers | Render | Master | QC | Total |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.27 | 36.80 | 11.30 | 53.36 |
| 4 | 1.36 | 9.63 | 7.38 | 18.37 |
| 8 | 1.99 | 10.59 | 3.72 | 16.30 |

## Export, packaging and installation

The original validator accepted a modified file inventory and trusted manifest
fields that could select another addon for installation. The studio now binds
each recorded build to its manifest digest, staging directory and adapter.
Validation checks the required TOC entries, declared files, actual sizes,
hashes and the package limit. An existing build directory stays untouched.
Partial builds require explicit consent and at least one approved delivery
with the target preset. The desktop displays the installed path from the receipt.

Six additional installer cases reproduced seven failures on the original tree.
They pass with the new checks, including rollback on a receipt write failure
and separation of ZIP, staging and live destinations. The vertical slice and
crash-resume tests passed for the four adapter targets using temporary game
folders, synthetic audio and FFmpeg. In-game playback still needs a client.

## Quality review and approval

All five cases in `tests/e2e/test_review_state.py` failed against the original
implementation. Bulk approval could reverse a human rejection and include
detached deliveries. Rechecking deleted manual override evidence. A remaster
could keep an approved job state, even with a new draft delivery. Mastering
and approval also accepted audio changed since its original import.

The studio checks stored audio digests, requires review after remastering,
and limits bulk approval to current draft deliveries. Rechecking replaces
automated results and preserves reviewer notes and manual overrides.
Failed rechecks and rejections withdraw approval from the linked jobs.
The GUI regression verifies a rejected clip needs an explicit new decision.

## Project lifecycle

The original studio and CLI could replace the project ID on repeated creation.
Opening an unrelated folder created an empty database. A rename via `init-db`
reset the voice provider, text policy and mastering settings.

Eight lifecycle tests cover creation, recovery, invalid files, database failures,
flavor-specific defaults and the CLI. Creation refuses to replace a project.
Open or `init-db` recovers missing JSON from a single database record and
stops for an ambiguous or conflicting ID. Failed opens close SQLite handles.
Runtime project settings, cookbook state, logs and desktop dependencies are
excluded from version control.

## Desktop project switching

The original API leaked the previous preset across workspaces. A background
installation could overwrite the selection in another project, and the text
`"false"` was sufficient to turn on a boolean consent flag. The API now
requires JSON booleans. A preset can only activate for its current selection,
after all required recipes are requested. Changing the workspace or selecting
a different preset skips the old job's activation. The desktop reports this
outcome. Concurrent installs cannot write to the same recipe directory.

The eight project API tests use the built-in synthetic recipe and temporary
folders. They cover switching mid-install, installation without activation,
receipt retention, failed saves, incompatible provider types, and preserving
the client's mastering preset. The HTTP tests run against local fixtures.

## Model files

The original installation indicator trusted any receipt with a verified
status. It accepted missing files, other revisions and external runtime
instructions without weights. Installation now checks recipe and model
identity, revision, consent, expected sizes and file hashes. Large file
hashes are cached in memory while identity, size and timestamps match.
Files without an upstream digest are fetched again on a requested refresh.

The downloader follows paged listings for the same repository, excludes
authentication headers from redirects and checks resumed transfers. It
rejects duplicate paths, empty model trees and incomplete downloads before
replacing a model. Partial presets and external runtime instructions do
not activate a stack. Eleven isolated tests use synthetic bytes, including
a resumed transfer and a changed file of the same size. The download
tests ran without fetching model weights.

## Local files and archives

The original ZIP and TAR extractors overwrote existing files. Artifact cleanup
also removed untracked reference files and notes. Extraction now checks the
complete destination list for conflicting names and existing files, and opens
each new file exclusively. Store writes and cleanup reject linked directories.
Cleanup is scoped to the store's digest layout and temporary files.
The archive, storage, model file, queue and batch tests pass together (53 tests).

## Credentials and worker diagnostics

The original fallback saved interactive credentials to the process environment,
and workers inherited them. The default store now uses a working OS keyring or
session memory. Environment defaults remain available to the studio. The
desktop explains which storage was used. The log filter covers interpolated
fields and exception text. The regression tests use invented placeholder
values. No native OS keyring was available for a live integration test.

## Remote batch handoff

The original ingester accepted synthetic test audio for a real Qwen job and
overwrote a job claimed locally during decoding. Both regressions were
reproduced with the original code. The queue exporter now selects approved
text and design profiles matching the requested model. Local recordings,
reusable prompts and transcripts are not transferred. Reference-based jobs
stay local. The importer checks job, model, voice, text, file and cache identity.
Callers can also supply the original request to check exact membership.

Tests use a separate synthetic model identity and run the standalone script
locally. Replays, concurrent claims, withdrawn approvals and malformed error
entries cannot replace current work. All clips are checked before storing
masters. Error entries must carry their job's cache key. The nine batch tests
cover WAV and FLAC using FFmpeg. No GPU or external transfer was involved.

The runner now accounts for the complete ZIP including metadata and directory
entries. The standalone tests check a 1,024-byte partial result and a 1,150-byte
archive that fits one of two files. Command-line limits can only narrow the
request. The runner stops before loading models if no work or time remains,
checks the deadline between items and preserves completed audio if optional
ASR fails. This is a soft stop between calls. It cannot interrupt a model
operation already in progress. Temporary output paths are unique to each run.

## Model worker audio

In all three original adapters, a PCM integer of 1 became 32,767 and a float
of 1.01 became 1. The adapters and generated runner now apply one unit
convention per buffer, clip normalized peaks and reject empty, non-finite
and ambiguous multichannel input. The queue checks the last frame, SHA-256,
duration, channel count and sample rate against the actual WAV before storage.
The worker, batch and queue test group passed 41 cases, including new checks
for truncated masters and incorrect provider metadata.

The original Qwen loader accepted serialized Python objects and returned stale
prompts after a file was replaced. Version 2 uses Safetensors. Older prompts
must be re-extracted from an authorized reference. The optional
`tests.unit.test_voice_prompt_files` round-trip passed with CPU PyTorch 2.11
and Safetensors 0.8, real BF16 and integer tensors, and a stand-in for the Qwen
model. It checks a new reader, both prompt modes, file replacement, mismatched
checkpoints and legacy rejection. No model weights were loaded.

The original Ming adapter and its test double used a generic Transformers
interface. The two official reference implementations have distinct classes,
tasks, argument names, precision requirements and waveform return types.
The local and portable adapters now share those interfaces. Model-free tests
exercise both with strict stand-ins, including German reference cloning and
two full script runs. See [the runtime requirements](MODELS.md#ming-reference-environments).
Hardware compatibility, latency and pronunciation remain unmeasured.

For speech recognition, the catalog and adapters now use the published
[Whisper Large V3 Turbo conversion](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo).
Previously, QC supplied the full expected answer as the decoder prompt.
Only the simulator now gets that input. A test records the actual decoder
arguments and verifies the difference in a deliberately mismatched sentence.

Managed local workers default to offline mode. VoxCPM2 receives the selected
device and skips a separate denoiser download. The checks use stand-ins for
[the VoxCPM loader](https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/core.py),
Qwen and [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py).
Download receipts for the old ASR model identifier need a fresh installation.

## Worker startup and hardware test harness

The four standard GPU test commands originally named modules missing from
the distribution. Both Ming commands also pointed to the same environment
without a variant argument. CPU tests now resolve and start all four bundled
entrypoints, verify model identity and check clean shutdown without inference.
A failed text request releases its lease. Failed unload requests and timeouts
are reported. The default conformance suite still skips the two actual GPU
tests unless explicitly enabled.

## Project provider selection

Three new tests reproduced the synthetic revision being assigned to real
models. The service, CLI, Qt and desktop API now resolve the recipe's model ID
unless an explicit revision is supplied. Voice design instructions reach
the model worker. If a referenced WAV or reusable prompt has disappeared,
the queue refuses to substitute a newly designed voice.

The desktop and CLI previously only launched the synthetic provider after
activating a real model. The studio now resolves the selected worker, checks
installation receipts and the GPU budget, verifies the handshake and limits
local model execution to a single worker. Missing model files, a missing
worker environment and an unavailable GPU leave the attempt counter unchanged.
An API-to-WAV test runs the packaged worker in a subprocess with an invented
Ming module and a simulated GPU probe. It stores a verified 44.1 kHz draft
master. This tests the integration path without loading any neural model.

## Worker process lifecycle

A worker that never read stdin blocked the caller before its timeout could
start. Failed handshakes left a child running, unsendable frames left pending
requests, and shutdown unloaded the model twice. A status message printed
by a model library also broke the next render. A bounded writer queue keeps
the deadline in effect while an OS pipe is full. Each process owns its
responses, startup failure triggers cleanup, and model diagnostics use
stderr. Only one inference can own a given worker at a time. Control requests
and cancellation remain available during that inference.

The IPC regressions include an unread 1 MB request, invalid JSON, duplicate
job IDs, three failed startup paths and 144 concurrent control calls across
restarts. The local model integration fixture now prints a startup message.

## Voice rights and approvals

An approved voice could lose its consent statement, retain approval and still
be exported. Even a withdrawn rights label passed the original checks. Eight
regression assertions failed before the fix. Approval now depends on current
documented rights. Metadata edits and approval use transactions, revoked or
retired profiles lose unfinished jobs, and a delayed worker or batch result
cannot restore them. Catalog seeding cannot approve an edited draft.
The Studio API used to approve original voices when a request omitted the
approval field. The default now matches the CLI and service. Calling
`POST /api/voices/seed` creates drafts unless the caller passes
`"auto_approve": true`. The two desktop buttons explicitly say that they add
and approve the catalog voices. Regression tests check both labels, draft
creation, the reviewer and reuse of the same profiles on explicit approval.
A second check before a lease also covers older workspaces and cached audio.

Staged packages previously survived later rejection of a take. The manifest
now includes a digest of approved text, voice, delivery and file identities.
The studio compares the staged records to current approvals at packaging and
installation. Older manifests are checked using their paths, file digests
and voice provenance. Existing project audio remains available for review.

## Project isolation and reassignment

In a shared test database the second project could approve another project's
text or voice, version its voice, resolve a conflict and cancel a render job.
Those mutations now check the selected project inside the transaction. An
assignment and cancellation of jobs it displaces commit or roll back together.
Creating an alternate voice version while keeping the previous version active
preserves the current assignment and jobs. Both text paths validate a whole
selection before preparing a line or contacting a text provider. All nine
project scope cases exercise a database with two project identities.

## Conflict resolution and upgrades

With two original CSV fixtures the database reported the chosen line, yet
the normalizer still prepared the initial one. Both preparation paths, the
script review views, coverage, rendering and addon lookup keys now follow
the selected source. Selecting the original again after a third import works.
Changing source while a text request is running cannot misattribute a late
reply. A ZIP test confirms the winning source in the manifest and rejects
the previous package.

Schema 2 keeps the original import and review history. A schema 1 fixture
with a resolved conflict passed migration, SQLite integrity and foreign-key
checks. Six simultaneous openers previously tried to add the same column.
One now performs the upgrade. A deliberately broken final migration rolls
back all pending changes. A different project ID or unrelated database
prevents an upgrade. Follow the [workspace upgrade notes](ARCHITECTURE.md)
when retaining compatibility with v0.1.0.

## Optional text provider

The HTTP client and in-process reviser used different validation code and
both accepted incomplete change records. They now share response checks,
including the exact fields of each edit. Nested facts and pronunciation
hints are filtered before use. Tests cover duplicate keys, invalid UTF-8,
truncated replies, ambiguous endpoint configuration and string-valued
booleans. Server messages, refusal text and unexpected request IDs are kept
out of diagnostics and persisted error strings. All provider tests use
fixtures or a local test server.

The CLI previously passed no text provider with `--use-llm`, so every line
used the fallback. The Studio API ignored that switch. Both now opt into
the configured local Glimmer client. The CLI, local API and real offscreen
Qt tests use an ephemeral loopback server and check the request, review
gate, fallback counts and handling of an unavailable model. An unavailable
service receives one request per run. No model or cloud job is started.

## Desktop startup and shutdown

All eight new main-process regression cases failed on the original code.
Rapid activation could launch two Python processes. Closing and reopening
on macOS left the app with stale connection state. A sent signal counted
as a finished shutdown, so even a hung child escaped forced termination.

The main process now tracks the child throughout startup, waits for exit
before reusing its slot and checks the ready address and port. Only the
Studio window's top frame may invoke the bridge. Truncated and malformed
API replies fail the operation. Loading the server package no longer imports
the CLI module twice. A ninth test starts a real Python process with
warnings treated as errors, checks authenticated catalog loading using the
packaged directory layout, and observes a clean shutdown. The window and OS
events are simulated. Native app tests still need platform runners.

## Desktop review and workspace changes

The Electron script table originally displayed the first 90 characters of
100 rows and approved drafts across the entire project. Review now shows
complete text on numbered ranges of 100 lines. A bulk action sends only the
visible draft revision IDs. A flagged row requires an individual action.
The server skips superseded revisions and treats an empty selection as empty.
The API tests cover stale and malformed selections and two independent lines.

Switching workspaces clears old paths, partial-export permission, QC warning
permission, script selection and pending view replies. Opening a workspace
during a write is disabled. The Electron and Qt bulk QC buttons now include
warnings only when requested. An offscreen Qt test checks the one-use choice.

The desktop test suite includes a full two-line workflow from import through
synthetic rendering, mastering, QC, ZIP and installation in a temporary AddOns
folder. It uses the actual HTML, scripts, IPC handlers, Python service and FFmpeg.
jsdom and the simulated Electron shell are isolated in the test directory.

Qt retained project-bound controls after changing from Classic Era to a
Legacy workspace. An offscreen test reproduced a still-enabled installation
to the old AddOns path. The shell now creates a fresh set of seven views and
presenters on a workspace change and preserves navigation. Refreshing the
same service retains the chosen adapter and connection ownership. The
service translates SQLite startup failures into workspace errors for the
CLI, API and GUI. Opening a damaged project leaves the active project intact.

## Corpus import integrity

A CSV with two languages for the same speaker dropped one NPC, leaving an
unlinked line. Language now participates in the in-file speaker key.
Duplicate column names, malformed quoting and surplus cells fail inspection.
An invalid numeric ID no longer aborts a complete CMaNGOS, Questie or
SavedVariables import or overflows SQLite. An invalid explicit quest ender
does not transfer dialogue to the quest starter.

The importer checks the parsed hash against the file being archived before
publishing a source record. A changed snapshot rolls back the import even
when raw copying is off. Tests also cover an invalid or duplicate source ID
and a failed reconciliation leaving no new raw file.

Three-source tests exposed order-dependent conflict handling. With B ranked
above C and A, importing C last could replace B's name and dialogue. Source
priority now compares each pair's winner with the current source, preserves
an unranked manual selection and commits all decisions together. An injected
failure during the second decision leaves both conflicts open. Newly enriched
NPC fields record the contributing source. Old enrichment records without
that attribution cannot be reconstructed from their current values alone.

## Voice coverage and performance

The coverage report used its own approximate assignment rules. It missed
race and sex aliases, wildcard archetypes and retired profiles without a
successor. The report now shares the render resolver, including support for
explicit legacy archetype IDs. The explanation uses the project language
unless another locale is requested. A mixed CSV is listed for each locale
that contributed records.

Batch readers load rules and NPCs once and follow each profile lineage once
per pass. Retirement is visible on the next call. In a local synthetic
benchmark of 2,000 speakers with three utterances each, SQLite tracing
counted 17 statements for coverage and 10 for speaker assignment. Using the
same resolver one speaker at a time took 14,007 and 14,001 statements,
respectively. The regression test also verifies that results refresh after
retiring a profile.

## Blind listening and evaluation

FFprobe found a test provider name in the artist and title fields of an
anonymized MP3. Delivery encoding now removes inherited tags and chapters.
The evaluation runner checks WAV content, path and worker metadata just
like the render queue. It rejects duplicate seeds, malformed or duplicate
items and unknown selections before synthesis. A requested watchlist must
exist. A repeated run uses a new directory so prior listening sheets still
point to their original audio.

The report and separate key identify simulated ASR. Watchlist accuracy is
undefined when no terms were tested. The CLI keeps the diagnostic report
and exits unsuccessfully if an engine produced no successful samples. Eight
audio regression tests cover these cases with FFmpeg and synthetic voices.

## Mastering output safety

Mastering formerly replaced the existing delivery before decoding and
measuring the new file. Tests reproduced the loss after failed verification,
an archival error, an interrupted WAV decode and an in-place request.
Encoding and decoding now publish from temporary files. Mastering checks
the requested channel count, sample rate and container and finishes any
requested archive operations before replacing the target. An input WAV
cannot also be its delivery path.

## Parallel listening tests

The built-in synthetic evaluation now runs independent samples concurrently
and assembles each packet in its original blind order. With eight CPU jobs,
33 texts, two synthetic providers and three seeds, the complete run finished
in 120.9 seconds. All 198 samples passed the signal checks. The JSON, HTML
and FFprobe tags of all clips were checked for provider and seed disclosures.
ASR was simulated. A separate serial versus parallel test checks identical
MP3 hashes and candidate order. Real and third-party providers stay serial.

## Lua corpus data

A Lua file ending in a hexadecimal literal stalled the reader at EOF. A
subprocess test now covers both a valid number and an incomplete prefix.
The importers hash the bounded byte buffer they parsed, including any BOM
and original line endings. Decimal and hex byte escapes combine into UTF-8.
Malformed Unicode and nonfinite numbers give a parse error. Later nil fields
remove earlier values. Mixed numeric and string fields remain available in
JSON metadata, with typed pairs where stringification would lose a key.
Round trips through both database importers verify the dialogue, metadata
and exact digest of the original file.

## VoiceOver v1 integration

The original golden TOC registered zero modules in the
[upstream player](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver/DataModules.lua).
The four adapters now declare the correct dependency, version and load
order. A fixed loader translates quest events and gossip IDs to the
existing MP3 paths and measured lengths. The Classic and TBC interface
numbers match the upstream
[Classic](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver/AI_VoiceOver_Vanilla.toc)
and [TBC](https://github.com/mrthinger/wow-voiceover/blob/5cf7627fc5ba99d7c2545cf0c9f323eaef31ef09/AI_VoiceOver/AI_VoiceOver_TBC.toc)
TOCs at that revision. See [the required inputs](ADDON_EXPORT.md#supported-events)
for legacy titles and speaker names.

In a local Lua 5.1 integration check, the unmodified upstream DataModules
and FuzzySearch files ran with simulated game APIs against four separately
built modules. Each registered exactly once. All 40 synthetic event checks
returned a distinct expected clip within the corresponding module. Further
checks covered title collisions, quest-log entries, item and object names,
and gossip with and without a GUID. The 50-line golden fixture retained
every existing sound path and lookup entry. The dev tests exercise the
registration API offline. Live playback and timing still need a game client.

## Staged player validation

Nine additional negative cases initially passed validation even with a
broken loader, changed TOC order, unusable Lua globals or event keys,
incorrect timing, or a WAV file carrying an MP3 extension. Each fixture
was rehashed to isolate content checks from inventory checks. Validation
now compares the fixed loader bytes without running staged code, checks
the player mappings and compares the encoded stream and measured duration
with the preset and sound table. FFprobe's audio stream bitrate takes
precedence over the container bitrate, which includes tags and padding.
All 40 clips in the four player integration builds passed these checks.

## Model changes and queue recovery

With 30 jobs for other engines ahead of a single requested job, the old
scheduler selected a batch 31 times with a one-job limit. It now applies
the provider and revision filter in SQLite once the workers identify
themselves. The same case takes two selections. The selected local model
is not started when the queue is paused or only other engines have work.

An isolated worker with a deliberately missing Ming runtime reproduced a
load failure after a successful handshake. A model-load error now stops
new work, drains outstanding calls, releases the affected leases and
returns their attempts. Other providers' jobs stay pending. Tests include
two simultaneous load failures and successful resumption of a one-attempt
queue after fixing the provider.

## Mastering preset changes

Changing a delivery from MP3 to FLAC left the MP3 render key on the
completed job. Rebuilding then skipped the absent MP3 and enqueued a
duplicate FLAC. The delivery link, preset and canonical cache key now
change in one transaction. A second check treats pre-existing mismatches
as missing links while still allowing reuse of the verified master.
Both cases were reproduced with FFmpeg and are covered by end-to-end tests.

## Changes to approved delivery anchors

Updating a delivery anchor used to leave the prior approval and completed
jobs in place until a separate invalidation call. A fresh export could
therefore include audio from an earlier acoustic revision. The registry
now validates anchor values, clears the profile approval and cancels its
old jobs in the same transaction. Existing audio remains on disk. Identical
edits preserve approvals and a subsequent invalidation pass is idempotent.
A version explicitly approved with inherited anchors retains its reviewer.

## Editing spoken text and the full synthetic pack

Saving a script could clear its style and keep an obsolete placeholder
warning. An open editor also accepted stale changes after another reviewer
selected a different source. Script edits now preserve the delivery plan,
recheck placeholders and compare the displayed source and revision within
the write transaction. An explicit omission policy stays in effect until
the next preparation pass. Qt saves a draft and requires a separate
approval. Unsaved changes can no longer approve the older stored text.
Electron previously offered only approval for a flagged script. Its
editor now saves a draft against the displayed revision. The renderer
test corrects a placeholder through the real loopback service and
approves the new words before rendering and installing the pack.

The 200-line fixture produced 200 synthetic clips with eight CPU workers,
real FFmpeg mastering, signal QC and simulated ASR. The export correctly
blocked two scripts with unresolved `$P` and `$Z`. Removing those two
placeholders in reviewed drafts required exactly two fresh renders.
The Classic Era ZIP and its test installation matched staging byte for
byte. The upstream player running in Lua 5.1 with simulated game APIs
resolved all 200 events to distinct files. Each file's SHA-256 matched
the approved recording for that event in SQLite. This exercise measures
packaging and playback lookup, with no inference about voice quality.

## Applying delivery anchors

The stored anchor values were absent from local synthesis requests. The
batch builder also included lines whose selected style depended on a local
recording. The two paths now share delivery defaults. Only named delivery
fields are forwarded. Tests cover a per-line tempo override, matching and
unrelated styles, damaged local reference bytes, a different transcript,
and Qwen's optional design model. A local fixture verifies the portable
request omits the private recording's line and unrelated anchor metadata.

## GPU selection and handoff

The original monitor used the first readable card, even when a worker
selected a different device. The monitor now looks up the requested
index or unique UUID prefix using the worker's
[`CUDA_VISIBLE_DEVICES` mask](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)
and [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html).
Without a mask it uses the SMI index. Use a UUID mask on hosts where the
CUDA and SMI orders differ. Missing or ambiguous entries, MIG selectors
and unusable readings report unavailable. The scheduler checks lease
ownership under its lock during context exit. Tests simulate two cards
with different capacities and a lease replacement. Live hardware checks
remain open.

## PCM integrity and stereo signals

A WAV cut short by an entire frame could pass the full raw-signal QC
check. The previous analyzer trusted a successful read of the surviving
prefix. It also measured constant, opposite stereo offsets as activity.
QC now checks every declared frame, rejects trailing half-frames and
preserves the error when FFmpeg could decode a shorter clip. It reads
one 20 ms window at a time, subtracts each channel's mean for activity
and reports the strongest signed channel bias. Tests cover 8-, 16-, 24-
and 32-bit integer samples, partial windows, stereo DC and missing bytes.

## Exported review records

The original ZIP included free-form consent notes, reviewer names and
the entire source URL. A synthetic project reproduced all three leaks.
The manifest now links each recording to its source, voice and model
revision. Reviewer identities and consent details stay in the local
profile. The ZIP test checks both the public fields and the intact
local record. Rebuild previous exports to include the per-file links.

The staging validator accepted 31 damaged manifest variants, including
duplicate fields, blank disclosure texts, revoked rights, unknown file
references and contradictory completion counts. It now compares the
metadata with the model catalog, per-file links and actual Lua events.
The rebuilt 200-event pack passed these checks, the golden JSON Schema
and a second ZIP, installation and Lua playback lookup test.

## Studio API selections

An explicit JSON `null` selection could run text preparation or
mastering across the entire project. Some reviewer IDs and limits were
silently converted from booleans or nulls. The API now distinguishes
omitted fields from malformed selections and checks limits before work
begins. The loopback tests also verify that duplicate fields and
non-finite numbers leave the project unchanged. Installation now
honors the caller's package size limit.

## Standalone inference in a notebook kernel

The runner attempted to install packages even on a CPU-only machine,
then silently selected CPU for a real GPU job. Real batches now require
CUDA-enabled PyTorch up front. Use `--dry-run-synthetic` for a local
verification. A successful script returns normally to the host kernel.
An isolated test runs the generated Qwen design, clone and transcription
branches with stand-ins, verifies the previous model has been released
at each handoff and checks the new pre-ASR memory reading.

## Pronunciation rules and batch preparation

A lowercase case-sensitive entry used to erase its fallback, and a whole-word
rule for “Ember” could win inside “Emberwood” even though only the substring
rule matched. A later import of “Öden” could also leave a stale spelling active.
Normalizer `det-v1.2` uses the actual matching branch and separates the exact
and fallback entries. Saving a new spelling replaces older case-insensitive
variants in the same project and locale. An identical spelling can change case
mode. An entry with a distinct exact spelling is preserved.

Text preparation reads one snapshot of the pronunciation dictionary per
batch. The next batch sees subsequent edits. Glimmer receives only the
pronunciations actually applied to the primary sentence. The three
normalization, revision and text-routing suites cover these cases, including
an unrelated partial name and duplicate fields in an imported JSON rule.

## Transcript and signal rechecks

The old project watchlist searched only for the written name after the script
had already been changed to the spoken spelling. “Kayl-thar” could disappear
without an alert, while a correct “Kaelthar” transcript scored 100% word error
on that name alone. QC now scores unambiguous spellings together for enabled
entries of the matching locale. It counts every mention and preserves the raw
transcript. Names that share a pronunciation stay distinct. Unicode accents are
normalized, and a repeated command triggers a loop alert only when the full
repetition is absent from the script.

A second issue let a signal-only check erase a failed transcript. Subsequent
signal checks retain the current text checks, transcription time, model, WER
and CER. A simulation cannot clear a measured or unclassified legacy failure.
An explicit recognition request now includes signal-only and simulated results.
A new warning reopens a prior approval. Rechecking the same accepted warning
keeps the review decision. The end-to-end suite exercises both individual and
batch approval on mastered recordings with controlled transcripts.

The original installer accepted a recognizer with weights alone. Model
planning, verification and the installed indicator now check the five
[offline transcription files](MODELS.md#offline-transcription-files).
Receipt parsing also rejects duplicate license decisions and Boolean byte
counts. The model, provisioning and project API suites exercise these
conditions using in-memory and loopback fixtures.

## Supervised local recognition

The existing Faster-Whisper adapter had no worker entrypoint. The
`asr-whisper` environment now accepts a `transcribe` request with only an
audio path, locale and job ID. It uses the checked local folder and reports
the public catalog model identifier. One process per batch shares the
per-user model lock with TTS until shutdown. The supervisor validates
the model, device and response before scoring. The worker keeps diagnostics
off the protocol stream.

Four subprocess tests use a substitute runtime and an invented checkpoint.
They check one lazy load for two languages, unprompted recognition, failure
before loading an incomplete installation, VRAM preflight, mismatched
handshake, malformed output, CUDA OOM handling and release of the process.
These checks do not measure real speech quality.

The CLI, Electron and Qt now expose explicit local recognition. The default
stays signal-only. An integration test sends two actual mastered clips through
the CLI and project API with the substitute recognizer. It returns one match
and one mismatch. Empty selections, unchanged transcribed clips and a
damaged file do not start a worker. Desktop tests check the single-use
selection, workspace switch and literal display of recognized text.

## Installer contents and startup

The original Linux bundle copied six extra local test files, including a
sample WAV, metadata and unrelated JSON. The wheel also copied extra JSON
files. The corrected builds include the Python package sources, four
catalogs and two evaluation files. The Electron archive holds only the
entry point, preload, three renderer files and its package metadata.

A local Linux build produced both an AppImage and a Debian package. Each
extracted backend had 109 files at `01abedf`, with byte-for-byte matches
against the source. Both copies of the packaged desktop code passed 17 tests
with simulated native windows and a real Python process, including the
temporary AddOns installation. The isolated wheel install and synthetic
bake-off also passed. The host refused a native unpacked Linux launch because
the Chromium sandbox helper lacked the permissions of an installed package.

Electron 35 was outside the [supported release lines](https://www.electronjs.org/docs/latest/tutorial/electron-timelines).
The locked Electron 45 build needs Node 22.12 or newer. Local build commands
[disable publication](https://www.electron.build/v26/docs/publish/).
The Debian installer includes Python and FFmpeg in its dependency list. The
AppImage desktop command no longer requests an unsandboxed process. Studio
[enables sandboxing before ready](https://www.electronjs.org/docs/latest/tutorial/sandbox)
and declines to start the API or renderer when the launcher disables it.

The Windows CI smoke test now launches the native Electron app and the Python
service together. It verified the sandboxed renderer, lack of direct Node access
and visible model and preset catalogs in [run 52230989416](https://github.com/justStellaxo/WoW_Voice_Remaker/actions/runs/52230989416).

## Consistent synthesis controls

Local synthesis could turn a malformed seed into zero or truncate a fraction,
while a portable job could fail on the same saved value. A string supplied as
delivery tags became individual letters. The queue, batch builder, IPC workers
and evaluation runner now validate their inputs before synthesis. Seeds must
be integers within the [PyTorch range](https://docs.pytorch.org/docs/2.16/generated/torch.manual_seed.html).
Invalid legacy settings require correction before rendering. Duplicate JSON
keys and non-finite numbers also invalidate worker messages and batch results.

A CPU-only check using Python, NumPy and PyTorch 2.11 reproduced the same
random samples for five seeds including both limits. PyTorch rejected the next
integer past each limit. A real synthetic worker rejected five invalid requests
without writing output, then rendered a valid job in the same process. The
portable Qwen test records the seeds received by its simulated model runtime.
The local Qwen adapter now seeds after each lazy checkpoint load, including
the first call and switches between voice design and cloning.

## Separate local model processes

The original in-process lock allowed CLI synthesis to start during a desktop
recognition job. A two-process test reproduced the overlap. Bundled local
speech workers now share a per-user SQLite lock, even with separate project,
environment and model directories. A competing request stops before the
GPU probe. Tests also cover a nested request, a process exiting without
cleanup, and successful startup immediately after release. Normal synthetic
and CPU audio jobs remain independent.

TTS previously accepted the right model on a different worker or device.
The supervisor checks the worker ID, engine, revision and probed device on
every handshake. The tests reject an unexpected identity, CPU fallback and
a different GPU index using model-free processes and a simulated GPU probe.

## Visible dialogue and placeholders

Normalizer `det-v1.3` applies replacements to the spans found by the initial
parser. A decorated gender expression used to leave a raw control sequence in
both spoken variants. Player references inside a branch now expand in the
selected variant. Unknown placeholders in either branch stay visible for
review. Positional fields such as `%1$c` remain intact, literal pipes are
preserved, and item IDs and texture paths stay outside the spoken text.
Coverage now counts unresolved fields from the same parser.

The four regression cases failed before the change. The text and coverage
suites passed all 42 tests. A separate local check combined twelve valid
token and formatting examples in all 1,728 ordered triples. The primary
spoken text and every generated variant were free of unresolved variables
and presentation controls. Existing project revisions retain their saved
script until the user prepares a new revision.

## Final spoken text review

A texture and two line breaks produced an empty approved script. Such rows
now require editing. They bypass optional model calls, single and bulk
approval, synthesis and export until a nonempty script is available. The
original source stays intact. A regression test follows this sequence through
a manual correction and requeue.

The deterministic and optional model paths also check the final spoken words
for new player or format fields introduced after initial parsing. A dictionary
entry containing `$N` and a model proposal with 99% confidence containing
`$N` and `%s` now require review. All four regressions reproduced on the
previous version.

## Locale-specific wording

The normalizer could approve a German line containing English player labels
and currency phrases. Version `det-v1.4` limits the built-in English terms
to English locales. Other languages retain the local dictionary, presentation
cleanup and explicitly configured substitutions. When no neutral wording is
available, the script requires review and the variant metadata no longer
claims a fallback. In a German test project, one static line was approved,
one player field was flagged, and the coverage report counted that field.

## Stage directions

Quest texts describe what a speaker does in angle brackets, for example
`<Borin sniffs the jar.>`. Such text was spoken by the character. Of 21,965
imported lines for Forever, 793 contain at least one. Normalizer `det-v1.5` leaves
them out, along with sound words such as `*hic*`. If a creature's line has
nothing else, the narrator reads it. The queue, coverage and export use
the same rule. `<name>` and similar placeholders still require review, and so do
counters that only the game server can fill, such as `$2085w`. `|5` becomes
"a" or "an".

Prepare the text and build the queue again to apply this to an existing project.

## Multi-file model updates

A refresh could replace the configuration before detecting bad weights.
Cancellation or a receipt write failure also left the previous receipt out
of sync. The installer now stages changed files on the destination volume,
checks the full download and publishes the receipt last. It restores previous
files on a publication failure. If restoration itself fails, it reports the
location of the recovery files. Unchanged weights need no second copy.

A revision lock prevents competing installers from appending to the same
partial file. Bundled speech workers hold read access until shutdown. Tests
with invented files cover a bad digest on file two, cancellation between
files, a failed receipt write, a successful replacement and overlapping
readers and writers. The checks include an active recognition subprocess.

An upstream switch from a single checkpoint to a new weight layout left the
old weights and index in place. The update now retires obsolete runtime files
only when their paths, sizes and hashes match the previous receipt for that
model and revision. Locally edited and unrelated files stay in place. A
failed publication restores the previous layout.
