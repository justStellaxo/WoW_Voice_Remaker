# Content, licensing, and provenance policy

This document is an engineering policy, not legal advice.

## Repository contents

The Git repository may contain:

- original application and addon code
- schemas, migrations, tests, and exporter templates
- model recipes and upstream links
- original evaluation sentences
- original fantasy voice descriptions
- original pronunciation entries where distributable
- hashes and provenance metadata that do not reproduce restricted content

It does not contain by default:

- model weights
- raw Blizzard databases or extracted client assets
- copied wiki articles or bulk scraped pages
- original game voice recordings
- voice references without documented permission
- generated sound packs containing game text
- API credentials

## Separate rights layers

These must be reviewed independently:

1. Application source-code license.
2. Third-party source-code licenses.
3. Model-weight licenses.
4. Imported database and game-text rights.
5. Reference-speaker consent and voice/personality rights.
6. Generated-output rights and provider terms.
7. Blizzard addon, trademark, fan-content, and distribution requirements.

An Apache/MIT model license does not grant rights to input text, reference voices, game assets, or outputs that infringe third-party rights.

## Voice creation

Preferred order:

1. Voice design that creates a new fantasy voice.
2. A contributor's own voice with explicit consent for the stated use.
3. Properly licensed voice datasets or references.
4. Provider voices whose terms allow the intended distribution.

Do not encourage users to imitate a recognizable actor or living person without authorization. Reference imports record source, speaker/rights statement, intended scope, and hash. API adapters enforce provider consent requirements where applicable.

## Game content

Corpus import is a local user action. The ability to import a community database does not mean its game-derived contents can be republished. For example, CMaNGOS explicitly distinguishes its GPL-covered work from Blizzard-copyrighted materials within the database.

Public sound-pack distribution requires a separate release review. A code-only tool that lets a user process locally available data is the safe default repository boundary.

## Provenance requirements

Every source snapshot records:

- source URL/name
- release, commit, or build identifier
- acquisition timestamp
- file hashes
- declared license and copyright notes
- locale and game flavor
- user notes and any required attribution

Every voice profile records:

- design or reference origin
- model/provider and revision
- instruction and transcript
- reference hashes
- permission/consent status
- reviewer and approval timestamp

Every exported pack includes a machine-readable manifest linking its artifacts to these records.

## Secrets and privacy

- Keys are stored in the OS keyring and redacted from logs.
- Reference audio and game captures are local-only unless the user explicitly selects a provider upload.
- Provider requests show the exact text/audio scope before first use.
- No corpus, reference, or usage telemetry is sent by default.
- Debug bundles require review and redact paths, tokens, and private source content.

## Generated-audio disclosure

Release notes and manifests identify the pack as AI-generated. If a selected provider/model requires watermarking, attribution, or specific disclosure, the exporter includes it and prevents release when required metadata is missing.

## Voice review in Studio

Studio recognizes the affirmative rights labels `original_design`,
`contributor_consented`, `licensed`, `provider_authorized`, `verified`,
`authorized`, `consented`, `cleared` and `public_domain`. The label describes
the rights established by the reviewer. It does not grant permission.
Existing profiles with other labels need a rights review. Only a designed
voice may declare `original_design`. Approval requires consent notes and a
named reviewer. Contributor and dataset references also require an audio
SHA-256 and transcript.

A change to the rights statement or consent notes clears the approval and
stops unfinished jobs. A local preview of a documented original design may
use a draft without reference audio or a prompt. Reference-based synthesis,
batch transfer and export require a valid approval. Only original, approved
designs are eligible for the standalone batch, and transfer requires a
separate authorization. Studio checks the recorded approvals again when
packaging or installing a staged build. Rebuild if a take or its authorization
has changed.
