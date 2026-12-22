# Changelog

All notable changes to wairu are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); wairu adheres to semantic
versioning.

## [0.5.1] · Recipe review shortcuts

- Ctrl+C closes an open Grimoire recipe review and returns to the
  composer without rendering the recipe.
- Tab and Shift+Tab work from the first visible frame of the review in
  Minuano, Farol, Revoada and Cais.

## [0.5.0] · Wairu NEXT, Swarm and repair history

- Install `wairu[next]` for the AVUI terminal. `wairu-next` opens in
  Minuano. Switch to Farol, Revoada or Cais without leaving the session.
  The regular `wairu` command keeps its existing interface.
- Review individual Swarm workers, their tool outcomes and recovery
  state. Follow Council polls and inspect the recorded votes.
- Follow a failed verifier to its saved repair. Review the outcome of
  manual and automatic repair attempts from either terminal.

## [0.4.0] · Recorded work, reviewers and verified changes

- Inspect approved edits and their verifier receipts at completion. Lite
  rechecks the admitted file revisions before summarizing a passing check
  and explains when a later edit superseded the result.
- Resume eligible Darwin and Swarm work from recorded source and tool
  evidence. Worktree reviews can preserve completed workers while another
  assignment needs recovery.
- Follow a question through personas, parallel Swarm reports and Council
  ballots in the operator manual, illustrated guides and offline voting lab.
- A base installation now requires llmcore 0.56.0, Confy 0.4.6 and
  Grimoire 0.4.4 or later within the declared ranges. The normal terminal
  entry point is `wairu`.

## [0.3.1] — Library floors and the PyPI install in the README

### Changed
- **The README installs the released version from PyPI** with
  `pip install wairu`, and no longer says that the repository is
  private.
- **The libraries are required by their PyPI names and at the releases
  that provide what Wairu uses:** `namandu-llmcore>=0.55.0`,
  `namandu-confy>=0.4.5` and `namandu-grimoire>=0.4.3,<0.5`. With older
  releases the readiness check of the four-library profile
  (`python -m wairu.preview_check --editable`) reports missing
  capabilities; with these three it reports all 15 and exits 0. The
  import names `llmcore`, `confy` and `grimoire` are unchanged.
- **Messages and guides that say which provider extra to install name
  `namandu-llmcore`,** for example `pip install "namandu-llmcore[openai]"`.
- The pinned preview builds Confy 0.4.5 and Grimoire 0.4.3 from their
  release commits. It builds llmcore from the qualified revision after
  0.55.0 with guarded input checks and named vLLM context recovery.

## [0.3.0] — 2026-12-14 (Grimoire unification)

The first release on PyPI, built from commit `9688b9bc` (tag `v0.3.0`).
It also contains work on `main` that this section does not list.

Grimoire becomes wairu's single control plane for prompts and tool
contracts (Phase 3 of the Darwin/Grimoire overhaul).

### Added
- `wairu.integrations.grimoire_runtime.GrimoireRuntime` (W0): ONE layered
  Grimoire per surface — `llmcore-builtin < wairu-core < user` — handed to
  `LLMCore.create(grimoire_instance=…)`; `render()/render_system()`
  strict-conjure helpers; `validate_startup()` renders every required
  wairu spell (fail-loud: a broken user overlay aborts startup naming the
  spell and layer); `reload()` with catalog replay.
- The bundled `wairu-core` spell pack is always on: every model-facing
  wairu prompt (headless/REPL/fly system prompts, fly iteration prompt,
  both tool-results continuations, retry augmentation, research goal,
  subagent worker prompts, solver correctives) renders from
  `src/wairu/prompts` spells; a user overlay (`[wairu.grimoire]
  user_repo_path`) can override any of them by id (W2).
- `wairu.plugins.rune_catalog.RuneCatalog` (W3): plugins and
  lazily-discovered MCP tools register ONCE as runtime runes
  (`wairu/plugins/<plugin>/<tool>`, `wairu/mcp/<server>/<tool>`) on the
  shared instance; NEW `[wairu.grimoire.tool_policy]` per-tool overrides
  (`requires_approval`/`risk_level`/`owasp`) are applied BEFORE rune
  creation so the rune carries the final policy both engines enforce;
  `ToolDefinition.rune_id` records the registration.
- `wairu.sessions.darwin_stream.build_darwin_tool_handler` (W4): THE tool
  handler pipeline for all three Darwin surfaces (fly, REPL, headless)
  with the fixed enforcement order `persona → pre_tool → moderation →
  approval → execute → record-result → post_tool` and pluggable
  `ApprovalStrategy` per surface.
- Headless (`wairu -p`) now enforces the configured `[wairu.persona]`
  default's tool allowlist on BOTH engines (W4 — it previously ignored
  personas entirely), and the F9 raw-result recorder seam is available on
  every Darwin surface.

### Changed
- **Darwin terminal modes (JSON enum change):** the ``grace`` terminal
  mode is RETIRED (W5) — llmcore's in-cycle forced finalize + synthesis
  fallback now guarantee an answer on every forced path, so wairu's
  grounded grace-synthesis crutch (`_grace_synthesize_darwin` /
  `_grace_synthesize`) is deleted. `wairu -p --engine darwin
  --output-format json` reports `terminal_mode` as one of `converged`
  (native convergence: finish tool / final-answer text / plan complete),
  `forced` (NEW: forced finalize / synthesis fallback / max-iterations
  synthesis), `fallback`, or `error`, mapped from llmcore's
  `termination_reason` by
  `wairu.sessions.darwin_stream.terminal_mode_from_termination_reason`.
  The REPL's falling-back-to-lite notice now fires only for the
  `fallback`/`error` modes with an empty answer; headless drops through
  to the lite engine on answerless `fallback`/`error` runs.
- **Fly approval order (behavior change):** on the fly Darwin path,
  HITL approval used to be the FIRST gate; it now runs AFTER the
  `pre_tool` hook and moderation, so a hook-vetoed or moderation-blocked
  tool call no longer queues a pending approval. Approval remains the
  final gate on the exact call about to execute.
- Headless Darwin gate order: moderation used to run before the
  `pre_tool` hook; the operator's deterministic veto now runs first
  (before paying for remote moderation), matching all other surfaces.
- The tool-results continuation is resolved ONCE per dispatcher and
  threaded to BOTH feedback paths — with `[wairu.protocol] tool_role =
  "off"` (or a legacy backend) the flattened text block now carries the
  caller's continuation instead of unconditionally appending the
  autonomous GOAL_COMPLETE instruction (W2, risk register #4).
- `[wairu.grimoire]` redesigned: grimoire is always-on infrastructure —
  `enabled` is deprecated/ignored (warned), `repo_path` is a deprecated
  alias of the new `user_repo_path` overlay; `[wairu.grimoire.skills]`
  `enabled` alone gates F8 skills, which now read the SHARED composed
  instance filtered to contract-only runes (`wairu/plugins/`,
  `wairu/mcp/`, `llmcore/` namespaces excluded).
- `AutonomousSession.initialize()` builds the Grimoire runtime BEFORE
  llmcore and registers plugin runes BEFORE the Darwin tool bridge, so
  both engines consume policy-stamped definitions.

### Removed
- Hardcoded prompt constants: `HEADLESS_SYSTEM_PROMPT`,
  `TOOL_RESULTS_CONTINUATION`, `SUBAGENT_SYSTEM_PROMPT`,
  `SUBAGENT_CONTINUATION`, `_RESEARCH_GOAL_TEMPLATE`, the REPL/fly system
  prompt literals, the fly retry-augmentation duplicates, and the solver
  corrective literals — all now spells in the `wairu-core` pack (a grep
  guard keeps them out of `src/wairu` Python sources).
