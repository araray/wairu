# Wairu Release Notes - June 2026 Autonomous Runtime Upgrade

Prepared for merging `av/improvements_june-2026` into `main`.

Baseline: changes since merge base `e9af01ae50f7` with `origin/main`.

## Release Story

This release makes Wairu's Darwin runtime more durable, more observable, and more deeply connected to the surrounding LLMCore ecosystem. It preserves richer execution state across daemon sessions, forwards context and retrieval diagnostics, and gives plugin/tool authors clearer contracts for permissions, schemas, and procedural selection hints.

## Highlights

- Adds plan-step trace triples and summary helpers so solver activity can be reconstructed from structured trace data.
- Propagates trace context over daemon IPC and session transcripts.
- Persists Darwin iteration summaries, checkpoint metadata, recovery metadata, and restored autonomous state.
- Honors resource-throttle backoff and restores checkpoint cost during resume.
- Surfaces LLMCore context diagnostics, semantic retrieval events, and token estimates in Wairu traces.
- Threads Semantiscan memory consolidation, citation provenance, and smoke-tested retrieval paths into the Darwin flow.
- Integrates Grimoire procedural selection hints for tool and prompt discovery.
- Exposes runtime tool permission metadata and inventory settings for safer plugin execution.
- Preserves JSON schema constraints and parses reactive control signals structurally.

## Developer Impact

Plugin authors get a better-defined tool surface: permission metadata, bounded tool inventory schemas, and schema-preserving dispatch behavior. Solver authors get reusable plan-step summaries and trace triples, making durable sessions easier to inspect and replay.

Integration work is now explicit rather than implicit. Wairu can forward Semantiscan memory and Grimoire procedural hints while keeping LLMCore diagnostics visible in the same transcript and checkpoint stream.

## Operator Impact

Long-running daemon and `fly` sessions can resume with more of their original execution context intact. The daemon now has warm-up options, stronger resume metadata, and clearer transcript-level federation events, which improves post-run inspection and automated recovery.

## Compatibility Notes

- The branch introduces new session checkpoint metadata and state-restore helpers.
- Tool dispatch now preserves schema constraints more strictly; plugins with loose or malformed schemas may need cleanup.
- Grimoire and Semantiscan integrations remain optional ecosystem paths, but the release includes tests proving the handoff contracts.

## Validation Focus

Reviewers should focus on:

- Daemon state restoration and IPC trace propagation.
- Durable resume behavior for autonomous sessions and `fly` checkpoints.
- Tool inventory, permission metadata, and JSON schema preservation.
- Semantiscan memory/citation integration and Grimoire procedural hint wiring.

## By the Numbers

- 31 commits since the merge base.
- 42 files changed.
- 5,117 insertions and 231 deletions before this release-note commit.

## Representative Commits

- `5aea83c` - add solver plan-step trace triples.
- `815bfe1` - propagate trace context over IPC.
- `0acb382`, `338220a`, `5b0c28b`, and `8eb487a` - improve durable checkpoints and resume metadata.
- `44d9a80`, `72cb1e4`, and `13bd09f` - surface diagnostics and federated events.
- `87fba10` - surface Grimoire procedural selection hints.
- `2298136` - thread tool permission metadata.
