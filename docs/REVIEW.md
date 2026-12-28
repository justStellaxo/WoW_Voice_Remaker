# Studio implementation review

The WoW Voice team is reviewing the six implementation commits from `cb334b6`
through `4985e79` on `master` against the original `89d9018` documentation.
The review covers the 168 changed files, including the fixtures and test suite.
This page tracks reproduced defects, their checks and remaining evidence.

## Installation and release builds

On 2026-12-28 a fresh install of the original wheel failed at `list-models`.
Neither the four JSON catalogs nor the two evaluation inputs shipped in the
distribution. The build now includes the source catalogs under the installed
package. The CLI ignores unrelated recipes in the current directory.
`python -I tests/packaging/check_wheel.py` exercises the installed commands with
a deliberately invalid working-directory catalog. An isolated install from the
rebuilt sdist also completed a one-item, three-seed synthetic evaluation.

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
