# Wairu Ecosystem — Master Improvement Plan (July 2026)

**Status:** Plan of record
**Created:** 2026-07-05
**Branch:** `av/26-july_improvements`
**Venv:** `/media/araray/emrys/venvs/wairu_ecosystem_3.13.13` (all five repos `pip install -e .`)
**Repos:** `/av/data/repos/{wairu,llmcore,semantiscan,grimoire,confy}`

> **Supersession notice.** This document consolidates and supersedes, as plan of
> record, both `docs/CONTINUATION_GUIDE.md` (kept as historical record of the
> June–July tier work) and the external
> `/av/data/repos/docs/wairu/worklogs/ECOSYSTEM_FOLLOWUP_ROADMAP_2026-07-01.md`
> (its A/B/C cards are absorbed into §5 below, refined and re-sequenced).
> All state claims were re-verified against code on 2026-07-04/05.

---

## 1. Executive summary & vision

Wairu is the agentic CLI face of a five-repo ecosystem. The June–July effort
closed most of the original diagnostic issues (P0/P2–P5), gave both fly and
REPL native tool calling with HITL approval, and shipped seven builtin
plugins. The foundation is real: llmcore has a working 8-phase Darwin
cognitive cycle, streaming, sandboxing, search providers, personas, and goal
classification; semantiscan has a four-tier cognitive memory system and
document ingestion; grimoire has typed tool contracts (runes) that already
convert to OpenAI tool schemas.

**The headline finding of this planning pass: wairu uses a fraction of what
its own ecosystem already provides.** The fastest path to a
Claude-Code-class agent — and past it — is not new infrastructure but wiring:
MCP interop, streaming REPL UX, project intelligence, and semantiscan-backed
long-term memory, on top of a short list of correctness and hardening fixes.

**Vision, in three moves:**

1. **Parity** — the felt experience of a modern coding agent: streaming
   responses, rich slash commands, session resume, diff previews with undo,
   project context files, hooks, headless mode.
2. **Interop** — MCP client *and* server. Wairu consumes any MCP server's
   tools (starting with the two already in-house: semantiscan and grimoire)
   and exposes its own plugins to other agents.
3. **Beyond parity** — what no mainstream agent ships: consolidating
   episodic/semantic long-term memory (semantiscan MemoryService), skills as
   versioned typed contracts (grimoire runes/rituals), a cognitive engine
   with live phase visibility (Darwin `run_streaming`), and correlated
   cross-service cost attribution.

The plan leads with **12 flagship capability workstreams (F1–F12, §4)**,
carried by **supporting fixes & hardening workstreams (§5)** and sequenced
together in §6. A **flagship trio** — F1 MCP, F2+F3 coding-agent UX, F6
long-term memory — anchors the first phases.

---

## 2. Current-state assessment (verified 2026-07-04/05)

### 2.1 wairu (0.2.0, ~17.8K LOC)

- **Commands:** `run` (REPL), `fly` (autonomous), `research`, `goal`,
  `status`, `config`, `plugin`, `daemon`, `init`.
- **Engines:** lite `chat()` loop is the **default**; Darwin 8-phase engine is
  opt-in and invoked as bounded `run(max_iterations=1)` inside wairu's own
  outer loop — *not* `run_streaming` (which exists at
  `llmcore/src/llmcore/agents/single_agent.py:701`). Wairu solvers
  (reactive/proactive/hybrid) only run under lite; they are dead weight under
  Darwin.
- **REPL:** tool calling + interactive HITL approval work (`ToolDispatcher`),
  but only 9 commands (`help/quit/goal/status/clear/history/session/save/model`),
  no streaming output, no Darwin (`repl/session.py:566` TODO), no session
  resume picker. The REPL persists only `{turn_count, tokens_used}` while
  llmcore has full session storage (`list_sessions`/`get_session`/`fork_session`).
  `tui/` is a spinner + print helpers, not a TUI.
- **Builtin plugins:** shell, files (list/glob/grep/read/patch/edit), web
  (search/fetch), semantiscan (index/search/get_context), todos, memory
  (session-scoped notes only), llmcore_sandbox (opt-in).
- **No MCP anywhere.** No retry/backoff — one transient 429/503 aborts an
  iteration. Tool results are fed back as **user-role** messages, not
  tool-role with `tool_call_id`.
- **Hygiene:** no CI (`.github/` absent); `__init__.py` says 0.1.0 vs
  pyproject 0.2.0; USAGE.md cites `llmcore>=0.30.0` vs actual `>=0.49.14`;
  `rich` listed twice in pyproject; `wairu_plugin_moltbook` demo plugin ships
  from `src/`; dead `self._cognitive_cycle = None` at
  `sessions/manager.py:366` and `repl/session.py:73`.

### 2.2 llmcore (0.51.0)

Ready to consume but unused/underused by wairu: `GoalClassifier`
(complexity/intent/ModelTier routing), `PersonaManager` (5 builtin personas),
`AgentCircuitBreaker`, `HeartbeatManager` + `AutonomousScheduler`,
`EscalationManager`, `ContextSynthesizer` with sliding-window
`context/sources/recent.py` + `budgeting.py` + `compression.py`, sandbox file
& state tools beyond shell/python, vision via the `Message.metadata`
`inline_images` convention (anthropic/gemini/openai/zai/ollama/…), media APIs
(`generate_image`/`generate_speech`/`transcribe_audio`/`ocr`),
search providers (BrightData/SerpApi/Serper/SemanticScholar),
`chat_with_usage` token accounting, streaming `chat_completion`, Darwin
`run_streaming`.

Gaps wairu must own or that need llmcore changes:

- **No MCP** client or server.
- **No multi-agent** — `agents/manager.py:893` raises `NotImplementedError`
  ("Darwin Layer 3").
- **`reasoning_effort` capped at `high`** in both `model_cards/schema.py:321`
  and `providers/openai_provider.py:308` — gpt-5.2-pro's real top tier is
  unreachable. Precedent to copy exists in-tree: `deepseek_provider.py` and
  `zai_provider.py` already model `xhigh`/`max`.
- **No provider-native search routing** (no Gemini grounding / xAI
  live_search wiring; xAI is OpenAI-compat only).
- **P1 root cause:** legacy `agents/context/context_manager.py:516,519`
  hard-maps `TOOL_RESULT`/`OBSERVATION` → `Priority.CRITICAL` with no
  pre-insertion size cap — a huge tool result bypasses compression entirely.
- `Message.content` is `str`-only (`models.py:80`) — the gate on tool-role
  feedback and structured multimodal content.
- No CI (`.github/` absent).

### 2.3 semantiscan (0.39.34)

The largest and most mature sibling; the **only repo with CI**
(`ci.yml`/`nightly.yml`/`phase-gate.yml`).

- **Four-tier cognitive memory system** (working/core/episodic/semantic):
  `MemoryService` with `add/search/link/forget/consolidate`
  (`semantiscan/memory/service.py:177/357/533/574/729`), LLM-distilled
  consolidation, CONTRADICTS edges. **Wairu does not use it at all** — its
  memory plugin is session-scoped notes.
- Document ingestion: PDF/EPUB/DJVU/HTML extractors + hierarchical chunking.
  Rich retrieval: hybrid/HyDE/multi-query/CRAG/graph-fusion/rerank. Own MCP
  server with 14+ tools (incl. `memory_recall`/`memory_store`).
- **Sharp edges:** `SemantiscanAPI.from_llmcore` (`api.py:1425`) does not
  auto-create a `MemoryService` — without an explicit `memory_service` kwarg,
  memory silently stays disabled (guard at `:1413`); its kwargs also drifted
  from the v0.40 spec. Default retrieval `strategy="vector"` (`api.py:341`),
  not hybrid. HyDE/MultiQuery/graph-fusion retrieval loops are sequential
  (`hyde.py:92`, `multi_query.py:108`, `graph_fusion.py:104`) though a
  working `asyncio.gather` pattern exists at `cross_collection.py:97`
  (~40–67% latency reduction available).

### 2.4 grimoire (0.3.0)

- Spells/promptlets/runes/rituals/bundles with versioning + `content_hash`
  drift detection; jinja `ConjureEngine`; procedural intent-based retrieval;
  own MCP server.
- **Runes are typed tool contracts** — `runes/schema.py` provides
  `command_to_openai_tool_schema()` today. Wairu *publishes* its tools as
  runes (`bind/wairu.py:238` `register_wairu_plugin_tools`) but never
  *consumes* runes as tools — the reverse direction is the F8 feature.
- Rough edges: the two surfaces wairu calls (`register_wairu_plugin_tools`,
  `_runes` mutation) are spec-silent; CHANGELOG stops at 0.2.0 while
  pyproject says 0.3.0; no CI.

### 2.5 confy (0.4.2) — change conservatively

Widely reused beyond this ecosystem. Layered config (defaults/files/.env/env
prefixes/overrides), dot-notation, provenance tracking, app-namespacing.
Cleanest codebase of the five. Known v1-contract shortfalls: dot-path
list-index traversal raises `TypeError` though specced; no `contains_dot()`
free function. `__init__.py` hardcodes 0.4.0 vs pyproject 0.4.2. No CI.
**V2 feature set stays unbuilt by policy.**

---

## 3. Architectural prerequisites (small, do first)

Two S-sized enablers that several flagships depend on.

### PR-1 — Unified Tool Bus 🟦 S — ✅ Done (2026-07-05, `9e75957`)

`ToolDispatcher` (`src/wairu/sessions/tool_dispatch.py`) only consumes
`ToolDefinition`s from `PluginRegistry.get_all_tools()`. Introduce a
`ToolSource` abstraction so MCP-backed tools (F1), grimoire rune-backed tools
(F8), and subagent tools (F10) all register through one path with uniform
`risk_level`/`requires_approval` semantics and one approval/hook interception
point (also used by F3 hooks and SF-1 moderation).

### PR-2 — Real REPL transcripts 🟦 S — ✅ Done (2026-07-05, `bf3a0f5`)

Make the REPL treat the llmcore session as the source of truth instead of its
own `{turn_count, tokens_used}` JSON (`repl/session.py:604-626`). llmcore
already has `list_sessions`/`get_session`/`fork_session`
(`llmcore/api.py:1985/1997/2081`). Unblocks the resume picker (F2), undo
(F3), cost views (F12), and session-end memory capture (F6).

---

## 4. Flagship capability workstreams (the lead)

Effort: **S** < 1 session · **M** 1–3 · **L** multi-session.
Blast radius: 🟦 wairu-only · 🟨 cross-repo · 🟥 shared-lib (conservative).

> **Flagship trio** (highest wow-to-effort, start first):
> **F1** MCP client · **F2+F3 MVP** streaming REPL + WAIRU.md/diff preview ·
> **F6** long-term memory (the beyond-parity differentiator).

### F1 — MCP everywhere (client + server) — M 🟦 — ✅ Full done (2026-07-06, client MVP `084a7b0`+`6b06c1a`+`b0229de`+`438b346`+`2e6a134`+`e3253cb`; full `1fd28d6`+`da5f5c5`+`dae0e55`+`fd75ce6`)

> **Status note (2026-07-05):** stdio client shipped — `MCPToolSource` on the
> PR-1 tool bus (dedicated worker thread per server; lazy connect off the
> event loop; server subprocess terminated on connect timeout),
> `[wairu.mcp.servers.*]` config wired into fly + REPL dispatchers,
> `wairu mcp list/add/remove/test` (comment-preserving config splicing), tools
> default `requires_approval`/high with per-server allowlist downgrade, e2e
> stdio smoke against an in-repo FastMCP echo server.
>
> **Status note (2026-07-06) — Full complete:** SSE/HTTP client transports
> (`transport = "stdio"|"sse"|"http"` + `url`/`headers`; only the transport
> context manager differs — same worker-thread/lazy-connect/timeout/teardown;
> `wairu mcp add --transport/--url/--header`). MCP resources/prompts consumed:
> `MCPToolSource.list_resources/read_resource/list_prompts`, surfaced via
> `wairu mcp resources [--read]` / `wairu mcp prompts` and, gated behind
> per-server `expose_resources`, a synthetic read-only `<name>__read_resource`
> agent tool. Server mode `wairu mcp serve` (new `plugins/mcp_server.py`)
> wraps the plugin registry's tools in FastMCP (stdio default; `--sse`/`--http
> HOST:PORT`); with no interactive HITL it exposes ONLY risk `"low"` tools by
> default, withholding mutating tools unless named via `--allow` /
> `[wairu.mcp.serve]` `allow`. All new behaviours default off/conservative.

**Delivers:** `wairu mcp add/list/remove`; any MCP server's tools appear in
REPL/fly with HITL approval. Day one, semantiscan's 14+ tools (memory,
retrieval, graph) and grimoire's control-plane tools become callable without
writing a single new tool. Inverse: `wairu mcp serve` exposes wairu's
builtin plugins to Claude Code and other agents.

**Build on:** new `plugins/builtin/mcp_bridge.py` using the `mcp` Python SDK
(both in-house servers are FastMCP — protocol compatibility is proven
in-ecosystem). Map MCP tool JSON schema → `ToolDefinition`
(`plugins/base.py:43`) via PR-1. Config `[mcp.servers.<name>]`
(command/args/env/transport), mirroring `.mcp.json`. Server mode wraps
`PluginRegistry.get_all_tools()` + `execute_tool()` in FastMCP; the existing
daemon (`daemon/server.py`) is a natural host.

**Phasing:** MVP = stdio client, tools only, everything `requires_approval`
unless allowlisted. Full = SSE/HTTP transports, MCP resources/prompts,
server mode, per-server allowlists.
**Deps:** PR-1; R-1 (retry) and R-2 (tool-role) should land before GA — MCP
is tool-call-dense. Deliberately **no llmcore changes**: MCP lives at the
agent layer.

### F2 — Coding-agent REPL UX — M/L 🟦 — ✅ Full done (2026-07-07; MVP `5692d23`+`ce1c5d7`+`dd7b819`+`b7fb372`, TUI `1c1bfe9`+`702bd14`+`1cbac49`+`7bdbb32`+`73c875b`)

> **Status note (2026-07-05):** MVP shipped — decorator-based slash-command
> registry (plugins contribute via `WairuPlugin.get_commands()`, consumed at
> REPL init), token streaming through `ToolDispatcher` `on_token` rendered by
> a `rich.Live` `StreamRenderer` with ⚒ tool-activity lines, `/resume` picker
> re-attaching in place over `LLMCore.list_sessions`, `/tools` with
> risk/approval markers, `/cost` (best-effort `get_session_token_stats` +
> `estimate_session_cost`), and a post-turn todo plan panel.  Investigation
> confirmed llmcore tools+streaming do **not** combine (`get_last_raw_response`
> is populated by non-streaming chats only; streamed chunks carry text deltas
> only), so exactly the `tools=None` chats stream — the tool-carrying chat of
> each turn keeps the spinner, and `run_turn` breaks after a streamed response
> to avoid re-reading the stale raw-response cache.  Remaining for Full:
> `/mcp`, `/persona`, `/compact`, `/undo`, tab completion, Textual split-pane
> TUI, syntax-highlighted diffs.

**Delivers:** token-streamed responses; live tool-call activity lines;
`/resume` session picker; `/tools`, `/mcp`, `/cost`, `/persona`, `/compact`,
`/undo`; persistent plan/todo panel; tab completion.

**Build on:** llmcore streaming already works — thread an `on_token` callback
through `ToolDispatcher._chat` (`tool_dispatch.py:598`) and render with
`rich.Live`. Replace the hardcoded command dict (`repl/commands.py:36-53`)
with a decorator-based registry that plugins can extend (`WairuPlugin` gains
`get_commands()`). Resume picker over `LLMCore.list_sessions()` (PR-2). Plan
panel renders the existing `todos` plugin state after each turn.
`tui/components.py` grows a `StreamRenderer`.

**Phasing:** MVP = streaming + slash registry + resume picker + todo panel.
Full = Textual split-pane TUI, syntax-highlighted diffs, background-task
status area.
**Deps:** PR-2. F4 and F10 reuse its rendering.

### F3 — Project intelligence: WAIRU.md, git, diff preview/undo, hooks — M 🟦 — ✅ Done (2026-07-05/06)

> **Status note:** full card shipped — WAIRU.md nearest-wins loading +
> `wairu init` generation + git repository-state block (`03e2ea2`+`a6099e7`+
> `628dc82`), diff preview in the approval flow via additive
> `ApprovalContext` (`9318c4f`), bounded undo snapshots + `/undo` (`a7aedf0`),
> `[wairu.hooks]` session_start/pre_tool/post_tool with pre_tool veto
> (`90e0757`). Review hardening: hooks now also run on the Darwin engine path
> (`8547b9f`) and in headless `-p` mode (`8b914f8`); undo keeps the snapshot
> when a failed tool left the target changed (`4d4f0af`).

**Delivers:** `wairu init` generates a `WAIRU.md` (project map, conventions,
commands) auto-injected each session; git branch/status/dirty-files in
context; every `patch_file`/`edit_file` shows a colored diff in the approval
prompt; `/undo` reverts the last file mutation; user-configurable
pre/post-tool shell hooks — the Claude Code hooks model.

**Build on:** inject at `_build_repl_system_prompt()` (`repl/session.py:359`)
and the fly equivalent; extend the existing `wairu init` to synthesize
WAIRU.md (optionally via semantiscan's index of the repo). Diff preview:
compute in `plugins/builtin/files.py` before write; pass the rendered diff
into the approval callback (`_repl_approve_tool`, `session.py:346`). Undo:
shadow snapshots under `.wairu/undo/` (or shadow git commits) recorded per
tool call in the dispatcher. Hooks: `[hooks.pre_tool]`/`[hooks.post_tool]`/
`[hooks.session_start]` executed inside `execute_tool()` with tool name+args
as env/JSON stdin.

**Phasing:** MVP = WAIRU.md load + git context + diff-in-approval. Full =
undo stack, hook matchers, project-level `.wairu/` settings layer (confy
layering — no confy code changes).
**Deps:** PR-1 (hook interception), F2 (rendering).

### F4 — Darwin-by-default with streaming cognitive loop — M 🟦 (llmcore minor) — 🟡 MVP done (2026-07-06)

> **Status note:** streaming MVP shipped behind the existing `--engine
> darwin` opt-in ONLY — the default engine and "auto" preference are
> unchanged (the C3 cutover remains an explicit maintainer decision; see
> readiness note below). `[wairu.darwin] streaming=true` (default for the
> opt-in darwin engine) drives fly via the cognitive-cycle streaming
> surface with live per-iteration phase/action/observation lines
> (`sessions/darwin_stream.py` + `AutonomousSession.run_darwin_streaming`
> + fly `_run_darwin_streaming_loop`); HITL approval (F3 diff previews)
> and pre/post-tool hooks run unchanged on the bridged-handler path, plus
> an `approval_callback` now reaches llmcore's activity-fallback HITL.
> REPL COMPLEX-turn routing behind `[wairu.darwin] repl_routing=false`
> (default OFF). Premise correction: `EnhancedSingleAgent.run_streaming()`
> cannot accept a caller-owned `agent_state` (always builds a fresh one),
> which would break resume and approve-and-retry — wairu drives
> `CognitiveCycle.run_streaming()` (the layer it wraps) directly instead.
> The bounded `run(max_iterations=1)` path is KEPT: it is the
> `streaming=false` escape hatch, the fallback for llmcore builds without
> the streaming surface, and still serves the daemon loop and generic
> `run_iteration` callers. **Cutover readiness:** streaming fly is
> feature-par with the bounded loop (limits, resume, escalation,
> checkpointing, correlation ids) and live-verified against Ollama;
> SF-1 moderation is still the recorded release gate for Darwin-by-default.

**Delivers:** the 8-phase cognitive engine becomes the engine users actually
see: live "perceive → plan → act" phase updates in fly and (for complex
turns) in the REPL — closing the `repl/session.py:566` TODO and retiring the
`run(max_iterations=1)`-inside-outer-loop anti-pattern.

**Build on:** switch fly's engine path to `EnhancedSingleAgent.run_streaming()`
(`llmcore/agents/single_agent.py:701`), which already yields
`IterationUpdate` (action/observation/progress/is_final) and accepts an
`approval_callback` — wire wairu's HITL prompt straight in. REPL routes
complex turns (per F5 classification) to the same path.

**Phasing:** MVP = fly-on-`run_streaming` behind `--engine darwin`. Full =
`auto` prefers Darwin (the C3 cutover decision), REPL routing, lite retired
or kept as explicit fallback.
**Deps:** C-1 (context), C-4 (dead-code pre-work), **SF-1 moderation as
release gate**, F2 renderer, F5 routing. Requires an explicit product
decision on retiring lite — record it when made.

### F5 — Smart router: goal classification fast-path + model tiering — S/M 🟦 — 🟡 MVP done (2026-07-05/06, `eefe5b3`+`d200366`+`2be7a1a`)

> **Status note:** heuristic-only GoalClassifier routing (no extra LLM
> calls), `[wairu.model_tiers]` fast/balanced/capable, `[wairu.router]`
> disabled by default, `/model auto` toggle; explicit `--model` **or**
> `--provider` pins the session. Full = LLM-backed classification,
> per-persona tiers (waits on F7).

**Delivers:** trivial requests answered instantly on a cheap/fast model;
complex goals escalated to Darwin on a capable model — an invisible
latency/cost win on every interaction.

**Build on:** `GoalClassifier`
(`llmcore/agents/cognitive/goal_classifier.py:242`; returns complexity +
`suggested_model_tier` FAST/BALANCED/CAPABLE) — ready and unused. Add
`[wairu.model_tiers]` mapping tier → (provider, model); call `classify()` at
the top of `REPLSession._run_cognitive_cycle` and fly's goal intake to pick
engine and model per turn/goal. `/model auto` toggles.

**Phasing:** MVP = heuristic classification + tier mapping in REPL. Full =
LLM-backed `classify_async`, per-persona tier overrides.
**Deps:** none hard; F4 for the Darwin leg.

### F6 — True long-term memory (semantiscan four-tier MemoryService) — M/L 🟨 — 🟡 MVP done (2026-07-05/06, `dbbe5fe`+`22ba231`+`970a710`+`b83c1d0`+`5dab0ac`)

> **Status note:** opt-in via `[wairu.memory] long_term=false` default —
> MemoryService-backed `memory_store`/`memory_recall` tools, session-end
> episodic capture (REPL cleanup + fly close), pre-turn recall injection
> (fly ContextSynthesizer source + REPL prompt section, every turn per
> `5d20460`), `/memory search|recent|forget`. Gate resolves from the
> session's config (`1534307`). Full = scheduled consolidation, importance
> feedback, per-project namespaces, TUI memory panel.

**Delivers:** wairu remembers across sessions and projects — "we decided X
last week", user preferences, distilled project knowledge; automatic
consolidation of episodes into semantic facts; `/memory` to
inspect/search/forget. **No mainstream coding agent ships this.**

**Build on:** `MemoryService`
(`semantiscan/memory/service.py`: `add:177`, `search:357`, `link:533`,
`forget:574`, `consolidate:729`) — currently unused by wairu. Two legs:
(a) rewrite the memory plugin's tools (`memory_store`/`memory_recall`) on
MemoryService directly (or via F1 MCP transport);
(b) automatic capture — at session end, summarize the transcript (PR-2) into
an episodic `MemoryItem`; pre-turn, `search()` and inject results as a
ContextSynthesizer source, following the existing
`sessions/working_memory_source.py` pattern. Schedule `consolidate()` via
the wairu daemon or llmcore `AutonomousScheduler`.

**Phasing:** MVP = explicit store/recall tools + session-end episode write +
pre-turn recall injection. Full = scheduled consolidation, importance
feedback (`update_importance`), per-project namespaces, memory panel in TUI.
**Deps:** **S-1 (hard prereq)**, PR-2; S-4 helps its latency budget.

### F7 — Personas & profiles — S/M 🟨 (grimoire minor) — 🟡 MVP done (2026-07-06)

> **Status note (2026-07-06):** shipped — `src/wairu/personas.py`
> `PersonaProfile` (name, description, system_prompt, grimoire_spell, tier,
> tool_allow, llmcore_persona) parsed from `[wairu.personas.<name>]`, resolved
> with precedence config profile > llmcore builtin (wrapping
> `apply_persona_to_prompt`) > `PersonaError` with the available list;
> `[wairu.persona] default=""` (off).  REPL `/persona list|show|use|off`
> applies immediately (prompt overlay ridden on the user message past the
> one-shot system prompt, dispatcher tool filtering, router tier override);
> `wairu run --persona` / `wairu fly --persona` + the config default.  The
> dispatcher tool allowlist is a **security boundary** — disallowed tools are
> hidden from the advertised list AND blocked at execution with a typed error
> (`ToolDispatcher.set_tool_allowlist`).  Darwin path: `persona=` threaded
> through `stream_cognitive_updates`/`prepare_streaming_state` (premise
> correction: `CognitiveCycle.run_streaming` has no `persona=` param, so the
> persona is applied to the caller-owned `agent_state` — same effect as
> `run(persona=)`, which the bounded escape hatch uses directly).  grimoire
> spells render via the live `[wairu.grimoire]` facade, degrading to
> `system_prompt`/none with a warning otherwise.  Full = per-project default
> in WAIRU.md, per-persona F5 tier hookup beyond the override, richer builtin
> catalog.

**Delivers:** `/persona reviewer`, `wairu fly --persona architect`; personas
bundle system prompt, model tier, and toolset; per-project default persona in
WAIRU.md.

**Build on:** llmcore `PersonaManager` (`agents/persona/manager.py:40`, 5
builtins; `run_streaming` already accepts `persona=`) for the Darwin path;
grimoire personas (promptlets + spell `attributes`, rendered by
`ConjureEngine`) for prompt content — the spell→augmentation mapping exists
(`grimoire/bind/wairu.py:326`). Wairu adds a `PersonaProfile` config object:
persona → (grimoire spell/promptlet, ModelTier, tool allowlist).
**Deps:** F5 (tier mapping); shares grimoire plumbing with F8.

### F8 — Skills & recipes: runes-as-tools + rituals — M 🟨 — 🟡 MVP done (2026-07-06, `fe60f03`+`d5f22b0`+`31af746`+`bc04430`)

> **Status note (premise correction):** grimoire runes are **contract-only**
> — a `CommandSpec` carries no executable binding — so wairu exposes them as
> **`skill_describe` descriptions** to the agent (schema via grimoire's own
> `command_to_openai_tool_schema`, risk floored at medium, approval-gated),
> not as directly-executable tools; inventing an execution semantic grimoire
> doesn't define was explicitly avoided. `/skills` lists runes+rituals and
> runs rituals step-by-step via `RitualEvaluator` with per-step approval;
> `GrimoireProceduralSelector` surfaces auto-suggestions in the REPL. Gated
> by `[wairu.grimoire.skills] enabled=false` (+ `[wairu.grimoire]`). Full =
> executable skills if/when grimoire defines a rune execution binding.

**Delivers:** reusable, shareable skills — `/skill release-notes`,
auto-suggested procedures matched to intent; project-defined tools without
writing Python plugins.

**Build on:** the missing reverse direction of the existing binder: consume
runes as tools via `command_to_openai_tool_schema()`
(`grimoire/runes/schema.py`) — a `GrimoireToolsPlugin` loads rune specs from
the project's grimoire store and registers them as `ToolDefinition`s (PR-1).
Recipes = grimoire rituals: `RitualEvaluator.evaluate()/dry_run()`
(`rituals/evaluator.py`) drives multi-step flows; wairu's existing
`integrations/grimoire_procedural.py` (intent retrieval, 417 lines) becomes
the auto-suggestion engine surfaced in the REPL.

**Phasing:** MVP = rune→tool consumption + `/skills` list + manual ritual
run. Full = ritual execution with per-step approval/checkpoints, skill
sharing via grimoire bundles.
**Deps:** PR-1; pairs with F3 hooks; grimoire spec work in S-2.

### F9 — Deep-research v2 — L 🟨 — 🟢 Full done (2026-07-06/07, `effe1c9`+`9a2e105`+`bf58d07`+`8afa34f`+`d736e59`+`416aa40`+`033ab3e`; Full `6ed5efa`+`4cc5c5b`+`aebe8e7`)

> **Status note:** the full MVP shipped — a typed research working-memory
> schema (sources/findings/open_questions/sub_queries/synthesis_draft) with
> URL normalization + dedup (`research_state.py`); `format_citations` /
> `get_sources` tools (opt-in `research` plugin); provider-native web-search
> routing (`[wairu.plugins.web] native_search=auto|on|off`, wiring llmcore's
> `native_search` — a no-op on unsupported models); and **per-run document
> ingestion** into a **run-scoped** semantiscan collection
> (`wairu-research-<run-id>`, never the user's default index — an isolation
> boundary asserted in code), with grounded hybrid retrieval and best-effort
> cleanup (`research_corpus.py`), all opt-in via `[wairu.research]`.
> Consumed existing semantiscan APIs with **zero semantiscan changes**.
> Review fix: the source ledger is now populated on the Darwin engine too
> (`033ab3e`). **Full shipped (2026-07-07):** an opt-in `research_verify` tool
> (checks explicit or auto-extracted claims against the deduped sources and,
> when the per-run corpus exists, grounded hybrid retrieval → per claim
> `{claim, status: supported|unsupported|uncertain, source_ids}`; the goal
> template now instructs a verification pass before synthesis); and an
> **exportable cited report** — `wairu research --output PATH` renders a
> structured markdown report (title/goal, executive summary, findings, a
> per-claim verification table linking source ids to the numbered bibliography,
> Sources) via a pure `render_research_report(state)`, while a non-research run
> writes the plain response unchanged.

**Delivers:** research runs with a citations ledger, source dedup, PDF/EPUB
ingestion, corpus-grounded synthesis, and provider-native web grounding — a
genuinely differentiated `wairu research`.

**Build on:** the C1 research data model from the prior roadmap as substrate.
Claims/citations graph via semantiscan metastore
(`upsert_entities`/`put_facts`/`put_edges` in `memory/service.py:71-121`).
Ingestion: semantiscan extractors + hierarchical chunking to index fetched
sources into a per-run collection; hybrid/HyDE/CRAG retrieval over the
gathered corpus for synthesis. Search: llmcore `SearchManager` +
`batch_web_search`/`scrape_url`. The llmcore slice: provider-native search
routing (Gemini grounding, xAI live_search) exposed as a
`native_search=True` chat option, keyed on the model-card
`capabilities.web_search` flag.

**Phasing:** MVP = citations ledger + URL dedup + PDF ingestion into a
per-run collection. Full = claim-verification passes, native grounding,
exportable cited reports.
**Deps:** builds on Tier-2 working memory (done); F6 shares MemoryService
plumbing; S-3 for per-query cost attribution.

### F10 — Subagents & parallel fan-out — L 🟦 — 🟡 MVP done (2026-07-06, `c00a525`+`cdd9f29`+`71e6930`+`57ca698`)

> **Status note (2026-07-06):** `wairu.subagents` ships a `SubagentRunner`
> (each worker = its own llmcore chat session + own `ToolDispatcher` scoped
> via `scope_tool_entries` — parent-tool intersection, no `task`/`batch_task`
> recursion, no approval-gated tools, persona-allowlist honored), guarded by
> `AgentCircuitBreaker` (iteration/cost/repeated-error), run under an S-3
> correlation child id (`<parent>-sub<N>`), usage folded into the parent
> `UsageTally` (`merge_session`), unrecoverable failure escalated via
> `EscalationManager` when wired (else `ok=false`). Returns a structured
> `SubagentResult {ok, summary, iterations, tools_used, error, usage}`. New
> builtin `subagents` plugin exposes `task` (one child) + `batch_task`
> (concurrent fan-out capped at `max_parallel` via `run_subagents_parallel`),
> both `requires_approval`/risk high. `[wairu.subagents]` `enabled=false`
> default (advertises nothing), `max_parallel=3`,
> `max_iterations_per_child=8`, `allow_tools=[]`, `max_cost_per_child=0`.
> REPL wires the live parent context after building its dispatcher and prints
> dim `↳ subagent N:` activity lines. Backend seam: `SubagentRunner.run` can
> later delegate to llmcore Layer 3 without changing the `task` contract.
> Still open: fly-mode `task` wiring (fly uses its own tool loop, not the
> dispatcher), child moderation inheritance, TUI progress panel.

**Delivers:** a `task` tool the main agent can call — "spawn 3 explorers over
this codebase", parallel test-run + fix loops — isolated scoped workers with
budgets, **before** llmcore Layer 3 exists.

**Build on:** wairu-level orchestration: each subagent = its own llmcore
session (`LLMCore.create_session`) + its own `ToolDispatcher` with a
restricted toolset (PR-1 makes scoping trivial), or a Darwin `run_streaming`
call; `asyncio.gather` fan-out; guard with `AgentCircuitBreaker`
(`agents/resilience/circuit_breaker.py:185`) and `EscalationManager`
(`autonomous/escalation.py:249`). Results return as tool results to the
parent turn. When llmcore P-15 (Layer 3, `agents/manager.py:893`) lands,
swap the backend without changing the wairu-facing `task` contract.

**Phasing:** MVP = sequential `task` tool with scoped tools + result
summarization. Full = parallel fan-out, live child progress in the TUI,
per-child budget accounting.
**Deps:** PR-1, F2 rendering, **S-3 event spine** (correlation), **SF-1**
(release gate).

### F11 — Headless/CI mode & scripting — S/M 🟦 — 🟡 MVP done (2026-07-05, `22d4469`+`9c368fa`+`d91c945`)

> **Status note (2026-07-05):** `wairu -p "…"` one-turn headless mode with
> stdin piping, `--output-format text|json`, `--allowed-tools` +
> `--permission-mode default|allow-low|deny-all|approve-all` policy approval
> (`sessions/approval_policy.py`), exit codes 0/1/3; documented in USAGE.md.
> Still open: `--stream-json`, daemon `/v1/turn`, GitHub Action recipe.

**Delivers:** `wairu -p "fix the failing test" --json`, `--stream-json`,
stdin piping, `--allowed-tools`/`--permission-mode` policy flags, meaningful
exit codes; a GitHub Action recipe. Also unlocks **self-benchmarking**
(SWE-bench-style harnesses) for every other workstream.

**Build on:** the whole loop exists — `ToolDispatcher.run_turn()` with a
policy-based approval callback (allow/deny lists instead of interactive
prompts); add a `-p/--print` path in `cli/main.py`. The daemon gains a
`/v1/turn` endpoint for long-lived programmatic use.
**Deps:** none. Cheapest credibility win on the list — schedule early.

### F12 — Cost/usage dashboards + multimodal I/O — S (cost) + M (multimodal) 🟦 (llmcore minor) — ✅ Done (cost 2026-07-05/06 `1ffd007`+`151f2d3`; multimodal 2026-07-06 `e2fe1d2`+`585e5d6`+`81a40c5`)

> **Status note (cost):** per-session `UsageTally` in the dispatcher, REPL
> per-turn footer, upgraded `/cost` (incl. per-correlation attribution via
> S-3), `[wairu.budget]` warn thresholds, fly summary usage.
>
> **Status note (multimodal, 2026-07-06):** new `media` builtin plugin
> (`plugins/builtin/media.py`) — read-only `read_image`/`describe_image`
> (vision via the `inline_images` convention, gated on the model card's
> `vision` capability with a typed "unsupported" result, never a crash),
> `ocr`/`transcribe` (wrap the active provider's `ocr`/`transcribe_audio`
> when overridden, else typed "not supported by <provider>"), and
> approval-gated `generate_image`/`generate_speech` (write files, risk
> medium). Advertise-all + typed-unsupported (capability is per-call: the
> active model/provider changes mid-session). `[wairu.plugins.media]`
> `enabled=true` default; generation stays approval-gated. Image attach:
> `ToolDispatcher.run_turn(attachments=…)` rides the first chat as an
> `inline_images` extra-message (composes with tools/retry/window/streaming;
> feature-detected `extra_messages`, dropped-with-warning otherwise), the
> REPL `/image <path> [message]` command (alias `/img`), and headless
> `wairu -p … --image PATH`.

**Delivers:** `/cost` and a per-turn token/cost footer; `wairu status
--usage` across sessions with budget warnings. Multimodal: attach an
image/screenshot in the REPL; `read_image`/`ocr`/`transcribe`/
`generate_image` tools.

**Build on:** all llmcore pieces exist — switch the dispatcher to
`chat_with_usage` (`api.py:1280`) and accumulate;
`get_session_token_stats`/`estimate_session_cost`;
`observability/cost_tracker.py`. Vision via the `Message.metadata`
`inline_images` convention (supported across anthropic/gemini/openai/zai/
ollama/…); a new `media` builtin plugin wraps provider
`generate_image`/`generate_speech`/`transcribe_audio`/`ocr`. Typed
multimodal `Message.content` parts in llmcore is optional hardening, not a
blocker.
**Deps:** F2 footer rendering; budget-stop hooks into the dispatcher loop.

---

## 5. Supporting workstreams: fixes & hardening

These carry the flagships. Grouped: correctness / integration seams /
resilience / quality infrastructure / safety. Cards absorbed from the
2026-07-01 follow-up roadmap keep their lineage (A1→C-1, A2→S-1, A3→C-3,
A4→C-2, B1→S-3, B2→SF-1, B3→S-2, B4→S-4, C2→R-1/R-2).

### 5.1 Correctness

#### C-1 — P1 context explosion, layered fix — M 🟨 *(absorbs A1)* — ✅ All 3 layers done (2026-07-05; L1–2 `c40f5e8`+`391f6ed`, L3 llmcore `b931e9a`+`399405d`)

> **Status note (2026-07-05):** the lite loop is now bounded (sliding window
> under `[wairu.context]` caps, windowed chats use a suffixed llmcore session
> id so resumed legacy history is not replayed). The originally proposed
> llmcore-side `autonomous.context.max_context_tokens` override turned out to
> be a **silent no-op** (llmcore never reads it at runtime) and was removed —
> the config cap bounds only wairu-assembled payloads. Layer 3 landed
> 2026-07-05 in llmcore: per-item component cap (`max_component_tokens`,
> generous default, `<=0` disables) truncates oversized TOOL_RESULT blocks
> (head-keep, demoted CRITICAL→HIGH) and OBSERVATION blocks (tail-keep —
> newest survive — staying CRITICAL since bounded).

The most important supporting fix; blocks F4 credibility and long F9 runs.
Verified mechanics: `sessions/tool_dispatch.py:598-618` replays full history
with `save_session=True`; llmcore `agents/context/context_manager.py:516,519`
hard-maps `TOOL_RESULT`/`OBSERVATION` → CRITICAL (re-asserted at `:611-612`,
`:647-648`) with no pre-insertion cap. Three independently shippable layers:

1. **Config cap (S 🟦):** thread `max_context_tokens` from wairu config into
   the llmcore chat path so llmcore truncates. Ship first.
2. **Dispatcher sliding window (M 🟦):** cap replayed turns/tokens per
   iteration reusing llmcore `context/sources/recent.py` + `budgeting.py`
   (don't reimplement); older turns summarized (hooks into C-2).
3. **llmcore legacy-manager hardening (S 🟥):** demote oversized
   TOOL_RESULT/OBSERVATION items from CRITICAL past a per-item token cap;
   pre-insertion truncate-with-marker. Additive, generous defaults.

**Acceptance:** a multi-iteration `wairu fly` run keeps prompt tokens bounded
(assert via `get_last_interaction_context_info`); unit test with mock llmcore
verifying the window cap; llmcore test that a 500K-char tool result no longer
lands CRITICAL-uncapped.

#### C-2 — Wire DDS-03 summarizer-as-plannable-step — M 🟨 *(absorbs A4)* — ✅ Done (2026-07-05, `16fbd45` + `2c71880`)

> **Status note (2026-07-05):** implemented wairu-only (no llmcore changes
> needed — its compression API already fit).  New
> `solvers/summarizer.py`: `DefaultObjectiveAwareSummarizer` delegates to
> llmcore `ContextCompressor.compress()` with a goal-derived
> `SummaryObjective`; degrades to llmcore's extractive strategy without an
> LLM provider and to a dependency-free truncation fallback (single
> warning) without llmcore.  `ProactiveSolver.after_iteration` inserts the
> step after tool-executing iterations when the observation crosses the
> `[wairu.solver.summarize]` budget; the step is dispatched **inline in
> `before_iteration`** (no LLM iteration consumed) — the summary replaces
> the raw observation in `state.extra`, lands on the step's trace fields,
> and rides the next iteration's prompt augmentation.  Hybrid delegates to
> its proactive leg; `fly.py` now passes the `[wairu.solver]` section into
> `create_solver`.  **Decision recorded** (module docstring): DDS-03 lives
> in the lite-solver path; Darwin's PERCEIVE budget covers the darwin
> engine — solvers survive as the lite fallback once F4 cuts over.

`maybe_insert_summarize_step` (`solvers/base.py:275`, with `SummarizePolicy`
and `make_summarize_step`) has **only test callers**; llmcore
`SummaryObjective` at `context/compression.py:96`. Call it from
`solvers/proactive.py`/`hybrid.py` after each observation append; implement a
`DefaultObjectiveAwareSummarizer` delegating to llmcore `compress()`;
dispatch `kind=="summarize"` steps in the solver executor and manager loop.
**Decision to record:** whether DDS-03 lives on (solvers survive as lite
fallback) or folds into Darwin's PERCEIVE budget once F4 cuts over — don't
strand the effort.
**Acceptance:** crossing the policy budget inserts + executes exactly one
summarize step; solver unit test with a fake summarizer.

#### C-3 — reasoning_effort top tier — S 🟥 *(absorbs A3)* — ✅ Done (2026-07-05, llmcore `fd4dfbd` + `4d0b2a4`)

> **Status note:** canonical value is `xhigh` and it is sent **unchanged** on
> the OpenAI wire — the openai SDK's `ReasoningEffort` Literal already
> includes `xhigh`; an intermediate `x-high` wire mapping was reviewed as
> wrong and removed. **Bonus done (2026-07-06, `ef13508`):** the canonical
> cross-provider vocabulary (`none|minimal|low|medium|high|xhigh|max`) with a
> per-provider wire-mapping table is documented in `docs/model_cards.md`.

Extend the Literal at `llmcore/model_cards/schema.py:321` and the enum at
`providers/openai_provider.py:308` to include `xhigh` (canonical internal
value), mapping to the provider wire value; copy the in-tree precedent
(`deepseek_provider.py` maps `"xhigh"→"max"`; `zai_provider.py` accepts
`none…xhigh|max`). Update `gpt-5.2-pro.json` (openai + poe mirrors);
round-trip validation test. **Bonus (S):** document one canonical
cross-provider effort vocabulary (`none|minimal|low|medium|high|xhigh|max`) —
three providers currently spell it three ways.

#### C-4 — Dead code / bad defaults sweep — S 🟦 (one 🟨 edge) — ✅ Done (2026-07-05, `79a6f76` + llmcore `1824bd0`; strategy vocabulary translation hardened in `391f6ed`)

- Delete dead `self._cognitive_cycle = None` (`sessions/manager.py:366`,
  `repl/session.py:73`) — pre-work for F4, zero-risk.
- Move `src/wairu_plugin_moltbook/` out of `src/` (to `examples/` or its own
  package) — it currently ships in the wheel.
- `GoalManager.auto_decompose` without an LLM provider: warn instead of
  silent no-op.
- Retrieval strategy: **don't** change semantiscan's `strategy="vector"`
  default (`api.py:341`, widely consumed); make wairu/llmcore call sites pass
  `strategy="hybrid"` explicitly where intended and log the effective
  strategy once per session.
- Collapse the duplicate `rich` requirement in wairu's pyproject (with Q-4).

### 5.2 Integration seams

#### S-1 — `SemantiscanAPI.from_llmcore` reconcile + auto-MemoryService — S/M 🟨 *(absorbs A2; hard prereq for F6)* — ✅ Done (2026-07-05, semantiscan `d477805` + `02f86f5`; spec synced in docs repo `5107ad0`)

Canonicalize on the **implemented** kwargs (`meta_store, graph_store,
memory_service, config` — the v0.40 spec's signature never existed in code);
add `auto_memory: bool = True` constructing a default `MemoryService` from
the llmcore instance's stores when `memory_service` is omitted; emit one
warning if memory ends up disabled. Update the v0.40 spec doc to match code.
Wairu side: `_init_semantiscan_memory_backend` asserts the backend non-None
or logs loudly.
**Acceptance:** fresh wairu init with semantiscan installed gets working
`retrieve` + `memory_consolidate` with zero extra kwargs; warn-path test.

#### S-2 — Optional-dependency degrade + grimoire contract — S 🟨 *(absorbs B3)* — ✅ Done (2026-07-05, llmcore `eda7d9d`+`efa8594`; grimoire surfaces documented in docs repo `fd6e2f2`)

Keep constructors strict; fix one level up — the factory/init call sites
(llmcore backend factory, wairu `_init_semantiscan_memory_backend`,
prompt-registry wiring) catch ImportError-rooted failures, return `None`, and
log a single structured warning. Grimoire: add `register_wairu_plugin_tools`,
`_runes` mutation semantics, and `ProceduralRetriever` to the v0.2-next spec
as supported surfaces (doc-only).
**Acceptance:** wairu init succeeds with semantiscan and/or grimoire
uninstalled (warning, degraded features); enforced forever by Q-1's
minimal-deps CI leg.

#### S-3 — P-01 federated event spine — M/L 🟨 *(absorbs B1; schedule before F10 and F9 cost views)* — ✅ Done (2026-07-06, llmcore `2865e13`+`3d2bf04`+`8ac28a8`, semantiscan `4474562`, wairu `fde23fd`+`d3062f1`)

> **Status note (2026-07-06):** landed as `llmcore.shared_events` (stdlib-only
> spine module, not a separate package — every repo already depends on
> llmcore, so no cycle). llmcore observability/agent events and semantiscan
> bus events forward into it; `CostTracker` captures the ambient correlation
> id and aggregates via `summary_by_correlation()`. Wairu scopes every fly
> iteration (`fly-<session>-i<n>`) and REPL turn (`repl-<session>-t<n>`)
> via `sessions/correlation.py` (soft-imported; older llmcore → no-op),
> attributes metered dispatcher calls into an in-memory CostTracker, and
> surfaces per-iteration cost in the fly completion summary plus a per-turn
> line in `/cost` — only when data exists.

Minimal dependency-free `shared_events` micro-package (`UnifiedEvent` +
correlation-context contextvar) so all repos can depend on it without
cycles; sink forwarding in semantiscan `events.py` and an
`LlmcoreObservabilitySink`; `CostTracker.correlation_id` +
`summary_by_correlation()`. Wairu generates a correlation id per iteration
and injects it into both clients.
**Acceptance:** one `wairu fly` run yields a correlated event stream across
llmcore + semantiscan with per-query cost totals.

#### S-4 — semantiscan async retrieval parallelism — S 🟨 *(absorbs B4; best ROI-per-line in the plan)* — ✅ Done (2026-07-05, semantiscan `745f5d2`)

Port the sequential loops (`retrieval/hyde.py:92`, `multi_query.py:108`,
`graph_fusion.py:104`) to `asyncio.gather` + `Semaphore(4)`, mirroring
`cross_collection.py:97`; preserve per-item try/except→empty-list semantics.
**Acceptance:** identical fused results on fixtures; wall-clock reduction
demonstrated in a non-gating benchmark test (~40–67% expected).

### 5.3 Resilience

#### R-1 — Retry/backoff/error classification in wairu — M 🟦 *(absorbs C2 first half; prereq for F1/F2)* — ✅ Done (2026-07-05, `d2770f4` + `391f6ed`)

> **Status note:** LLM chat retries are on by default; **tool-handler retries
> are opt-in** per tool via `ToolDefinition.idempotent` (default False) so a
> handler that raised after side-effecting is never silently re-executed.

New `sessions/resilience.py`: `classify(exc) →
TRANSIENT|RATE_LIMIT|FATAL|TOOL_ERROR` keyed on llmcore exception types, and
`retry_call(fn, policy)` with exponential jittered backoff (defaults: 3
attempts, base 1s, cap 30s; rate-limit honors Retry-After when surfaced).
Wrap exactly the network edges: `ToolDispatcher._chat`
(`tool_dispatch.py:598`), `execute_tool`, and the manager's direct chat.
Emit retry events (spine-compatible once S-3 lands).
**Acceptance:** flaky-mock test — two transient failures then success
completes the iteration; FATAL aborts immediately; budgets respected.

#### R-2 — Tool-role message protocol — M 🟥 llmcore + 🟦 wairu *(absorbs C2 second half; do before F1 GA)* — ✅ Done (2026-07-06, llmcore `617d59c`+`94e7738`+`c2d7ed8`+`0b4b078`, wairu `40baed2`+`7907a2f`)

> **Status note:** wairu detection requires the chat entries to *explicitly*
> declare `extra_messages` (a `**provider_kwargs` catch-all does not count)
> plus the `Message.tool_call_id`/`.tool_calls` fields — pydantic v2 removes
> field defaults from the class namespace, so the probe reads
> `Message.model_fields`, not `hasattr`. Guarded by `[wairu.protocol]
> tool_role = "auto"|"off"` (default auto); legacy backends keep the
> byte-identical user-role text path.

Gate: `llmcore/models.py:80` `Message.content: str`; wairu feeds results back
as a user message (`format_tool_results_as_message`,
`tool_dispatch.py:303`). Two conservative commits:
1. **llmcore:** add optional `tool_call_id: str | None` and
   `tool_calls: list[dict] | None` to `Message`, accept `role="tool"`; keep
   `content: str` (serialize structured results to JSON string) so no
   consumer breaks; providers map tool-role messages to native wire format.
2. **wairu:** feature-detect (`hasattr(Message, "tool_call_id")`) and switch
   the feedback path to tool-role messages keyed by extracted ids; fall back
   to today's user-role text otherwise.
**Acceptance:** multi-tool turn round-trips with correct id pairing on
OpenAI + Anthropic; old-wairu/new-llmcore and vice versa still work.

### 5.4 Quality infrastructure *(new — not in the prior roadmaps)*

#### Q-1 — CI bootstrap for wairu, llmcore, grimoire, confy — M total (S each) 🟨 *(position zero — land first)* — ✅ Done (2026-07-05, wairu `5c8adfb`+`6cc2262`, llmcore `a058917`+`76a4b60`, grimoire `0052f6c`+`5445471`, confy `7565408`)

> **Status note:** confy is **not on PyPI** (the PyPI `confy` is an unrelated
> package capped at 0.3.8) — llmcore's CI installs it from
> `git+https://github.com/araray/confy.git@v0.4.2`. llmcore's lint job blocks
> only on ruff E9/F63/F7 (advisory full run) until its ~990-finding backlog —
> including 11 real F821 undefined names — is cleaned up.

Only semantiscan has workflows (`ci.yml`/`nightly.yml`/`phase-gate.yml`) —
clone that pattern per repo: ruff + (mypy where configured) + pytest on
3.11/3.12. Ecosystem-specific legs: **wairu** gets a `deps: [full, minimal]`
matrix — the minimal leg installs without semantiscan/grimoire to enforce
S-2's degrade guarantees forever; **llmcore** unit-only in CI (keyed e2e
stays nightly-optional); **confy** adds a public-API-surface snapshot test
given its external reuse.

#### Q-2 — Coverage measurement + ratchet — S 🟨 — ✅ Done for wairu (2026-07-05, `34dfc7c`; baseline 76.3%, floor 76)

`pytest-cov` is already configured in wairu's pyproject — just never run.
Add `--cov --cov-fail-under=<current>` to CI with a ratchet policy (floor
only rises). Publish per-repo baselines in the CI summary. Visibility, not
target-chasing.

#### Q-3 — Skip visibility + hermetic fixtures — S/M 🟦-per-repo — ✅ Done for wairu (2026-07-05, `34dfc7c` + `5b915ac`)

CI prints `pytest -rs` skip summaries and **fails if unit tests skip on
missing first-party deps** (typer/llmcore skips mask broken envs). Shared
`MockLLMCore` fixture in wairu `tests/conftest.py` so integration-shaped
tests stop needing real llmcore. Keyed e2e stays skipif (legitimate).

#### Q-4 — Version/doc hygiene + drift guard — S 🟨 — ✅ Done (2026-07-05, wairu `ecd5f70`, confy `abcbe49`, grimoire `c1e8738`, llmcore `df0608b` — which also removed a nonexistent `pytes` dep that broke fresh installs)

Single-source versions via `importlib.metadata.version()` in each
`__init__.py` (kills the wairu 0.1.0/0.2.0, confy 0.4.0/0.4.2 class of drift
structurally); fix USAGE.md's `llmcore>=0.30` → actual; dedupe `rich`; add
grimoire CHANGELOG 0.3.0 entry; tiny CI check comparing `__version__` to
package metadata in each Q-1 workflow.

#### Q-5 — Sandbox docker e2e smoke — S/M 🟦 — ✅ Done (2026-07-06, `165e49b`; sandbox bridge bug fixed `d2fa840`)

The docker sandbox path (`plugins/builtin/sandbox.py`) is e2e-unverified.
One **nightly** job: build image, run a canned sandboxed tool call, assert
output. Gated on docker availability; never blocks merges.

#### Q-6 — Live REMOTE-provider smoke — S 🟦 — ✅ Done (2026-07-06, `c659c18` test+marker; nightly `live-smoke` job)

The whole corpus is mock-based, which once let a real REPL bug ship green
(the cognitive cycle swallowed a live 401 and returned a hardcoded dev echo
for every message — fixed `6af6f59`). Mocks cannot catch that class of bug;
only a real provider call can. `tests/e2e/test_live_provider_smoke.py`
(marked `live_llm`) drives wairu **for real** along both chat paths —
headless `wairu -p … --output-format json` (real subprocess) and
`REPLSession` (`_load_config` → `_init_plugins_and_dispatcher` → one real
`_run_cognitive_cycle`) — with regression-guard assertions that the answer
is a genuine reply, NOT the dev echo, the `_simple_response` stub, or the
`_format_llm_error` string. Provider/model come from `WAIRU_SMOKE_PROVIDER`
(default `deepseek`) + `WAIRU_SMOKE_MODEL` (default `deepseek-chat`);
**REMOTE providers only** via a closed allowlist
(`deepseek→DEEPSEEK_API_KEY`, `openrouter→OPENROUTER_API_KEY`) — it **never**
uses or starts Ollama. Module-level-skips unless the key is set, so the
normal suite is untouched. The `nightly.yml` `live-smoke` job provides
`DEEPSEEK_API_KEY` from repo secrets and self-skips when the secret is
absent; nightly only, never blocks a merge. **Verified here for real**
against `deepseek/deepseek-chat` — both paths returned a live `PONG`
(2 passed; 2 skipped with no key). No wiring bug surfaced — the `6af6f59`
error-surfacing fix holds end-to-end.

> **Status note:** `.github/workflows/nightly.yml` sandbox-smoke job +
> `tests/e2e/test_sandbox_smoke.py` (`sandbox_e2e` marker, skipped unless
> docker+image present). The test **ran for real against a live Docker
> backend** here and passed. Also fixed a latent bug: the sandbox bridge
> used the wrong llmcore `SandboxConfig` shape (`d2fa840`).

### 5.5 Safety

#### SF-1 — DDS-06 two-stage moderation gateway — M 🟨 *(absorbs B2; release gate for F4 and F10)* — ✅ Done (2026-07-06)

> **Status note:** llmcore `src/llmcore/moderation/` shipped (Gateway
> Protocol, `OpenAIModerationGateway`, `ModerationPolicy` with per-category
> thresholds, `NoopGateway`, fail-safe-block `moderate()` helper, typed
> `ModerationBlockedError`, shared_events emission) — `d422370`+`ccf1c06`+
> `70bda4d`, hardened `62ad3f5` (unrecognized OpenAI response shape now
> fail-safes instead of silently allowing). wairu `ModerationGuard` wired
> into the `ToolDispatcher` (input pre-flight + output pre-execution, covering
> fly-lite/REPL/headless across legacy + R-2 paths) and the Darwin bridged
> handler (per-tool-call output) — `08250a2`+`6e726ad`+`ab4bf23`; off by
> default (`[wairu.moderation] enabled=false`), fail-safe preserved,
> decisions inherit the S-3 correlation id. **Not yet covered:** Darwin
> goal-input pre-flight and llmcore-internal cognitive-cycle LLM calls that
> execute no wairu tool (would need an llmcore-side hook). This unblocks the
> F4 Darwin-by-default GA gate.

New `llmcore/moderation/`: `ModerationGateway` Protocol +
`OpenAIModerationGateway` + `ModerationPolicy` (category thresholds, not
just on/off). Hook placement in wairu is the `ToolDispatcher` — input before
`_chat`, output before tool execution — one seam covers lite and Darwin.
**Fail-safe = block on gateway exception when enabled**; disabled by
default; per-session opt-in. Emit decisions as spine events (soft-dep S-3).
**Acceptance:** flagged input blocked with a typed error; gateway-down +
enabled ⇒ block; disabled-by-default verified.

#### SF-2 — confy v1 contract completion — S 🟥 *(strictly additive)* — ✅ Done (2026-07-05, confy `52a99ab` + `fa170eb`)

> **Status note:** the review caught a real precedence regression (overrides/
> env vars silently dropped when `set_by_dot` refused a list write) — fixed
> in `fa170eb`; full confy suite now 846 passed.

Teach `get_by_dot`/`set_by_dot` to treat an all-digit segment as a list index
when the current node is a Sequence (dict lookup still wins on dicts — zero
behavior change for existing users); add `contains_dot(cfg, key) → bool`
mirroring `get_by_dot` without raising. Property tests: every
currently-passing access pattern behaves identically. **V2 features stay
unbuilt** per the standing conservative mandate.

---

## 6. Cross-repo sequencing

```
PHASE 0 — gates everything
  Q-1 CI bootstrap ──► Q-2 coverage ──► Q-3 skip hygiene
  Q-4 version/doc hygiene (parallel, trivial)

PHASE 1 — independent smalls + flagship-trio MVPs start
  C-3 effort enum ───────────────► F9 (top-tier reasoning for research)
  S-1 from_llmcore + auto-memory ► F6 (hard prereq)
  S-4 async retrieval ───────────► F6 latency budget
  C-4 dead-code sweep ───────────► F4 pre-work
  SF-2 confy contract (independent)
  PR-1 tool bus · PR-2 REPL transcripts
  F11 headless MVP · F1 client MVP (stdio) · F2 streaming MVP

PHASE 2 — the P1 pair + resilience core
  C-1 layers 1→2→3 ─┬────────────► F4 Darwin-default
  C-2 DDS-03 wiring ┘              F9 long runs
  R-1 retry/backoff ─────────────► F1 GA, F2 GA
  S-2 optional-dep degrade (enforced by Q-1 minimal leg)
  F3 project intelligence · F5 smart router · F6 MVP · F12 cost slice

PHASE 3 — protocol + spine + safety
  R-2 tool-role (llmcore first, wairu second) ──► F1 GA (before MCP ships broadly)
  S-3 event spine ───────────────► F10, F9 cost attribution
  SF-1 moderation ───────────────► release gate for F4 GA and F10
  Q-5 sandbox nightly (anytime after Q-1)
  F4 darwin streaming · F7 personas · F8 skills · F12 multimodal

PHASE 4 — feature-led; support work done
  F9 deep-research v2 · F10 subagents/fan-out
  Darwin-default GA (C3 cutover decision) · llmcore Layer 3 when ready
```

**Sequencing deltas vs the 2026-07-01 roadmap:** (1) **Q-1 CI jumps to
position zero** — every later item is a cross-repo change with no regression
net today. (2) **R-2 tool-role is promoted** from "waits on llmcore someday"
to a scheduled Phase-3 item, because F1 (MCP) makes user-role tool feedback
an active liability and the llmcore change is additive-safe. (3) **SF-1 is
pinned as a release gate** for Darwin-default and multi-agent, not a floating
Tier-B item.

### Recommended first slice (~two weeks)

**Week 1** (all S, parallelizable):
1. Q-1 CI for wairu + llmcore + grimoire + confy (clone semantiscan's
   `ci.yml`; wairu minimal-deps leg stubbed).
2. Q-4 version/doc hygiene across repos + drift-guard CI step.
3. C-3 reasoning_effort `xhigh` (schema + provider + two cards + test).
4. C-4 dead-code sweep.
5. S-1 `from_llmcore` auto-MemoryService + warn + spec sync.

**Week 2:**
6. C-1 layer 1 (config cap), then layer 2 (dispatcher sliding window).
7. R-1 retry/backoff module + flaky-mock tests.
8. S-4 semantiscan gather-port (3 files).
9. Q-2 coverage ratchet + Q-3 skip summary, now that CI exists.
10. PR-1 + PR-2, opening the flagship trio for Phase 1/2.

**Exit criteria:** all four newly-CI'd repos green with coverage baselines;
a long `wairu fly` run shows bounded prompt tokens; a transient 429 no longer
aborts an iteration; wairu memory works out of the box with semantiscan
installed and degrades with a warning without it.

---

## 7. Tracking conventions

- **Status markers:** ⬜ open · 🟡 partial · ✅ done — update *in this file*
  as items land; add a dated "Session log" entry at the bottom per working
  session (same discipline as the old continuation guide).
- **Effort:** S (< 1 session) · M (1–3) · L (multi-session / spec-gated).
- **Blast radius:** 🟦 wairu-only · 🟨 cross-repo (coordinated commits) ·
  🟥 shared-lib-conservative (llmcore core / confy — additive,
  back-compatible only; confy V2 stays unbuilt).
- **Branch & gates:** wairu work on `av/26-july_improvements`;
  `python -m pytest tests/ -q` green and `ruff check src/ tests/` clean
  before each commit; `feat(…)/fix(…)/docs(…)` prefixes; commit frequently.
- **Resuming work:** activate the shared venv, `git log --oneline -5`, run
  the test baseline, pick the next unblocked item from §6's current phase,
  read the files cited on its card, implement → test → ruff → commit → tick
  the status marker here.
- **Line-number caveat:** all `file:line` anchors were verified 2026-07-04/05
  and will drift; treat them as starting points, not gospel.

## Session log

- **2026-07-05** — Plan created. Inputs: three code explorations (wairu,
  llmcore, semantiscan/grimoire/confy), the 2026-07-01 ecosystem audit +
  follow-up roadmap, and two design passes (capabilities; fixes/hardening).
  No code changed.

- **2026-07-05 (cont.) — First slice implemented** via a 72-agent workflow
  (parallel per-repo chains → verification → adversarial review with 3-lens
  verdicts → fix agents). Shipped: **PR-1, PR-2, C-1 (layers 1–2), C-3, C-4,
  S-1 (+spec sync), S-4, R-1, Q-1 (all four repos), Q-2, Q-3, Q-4, SF-2** —
  27 commits across the five repos on `av/26-july_improvements` (none
  pushed). Test state after: wairu **951 passed, 5 skipped** + `ruff check
  src/ tests/` fully clean (was 862 passed + 52 lint errors at branch
  baseline); semantiscan unit 3514+; grimoire 647; confy 846; llmcore
  targeted subsets green (full suite ~9 min+, CI-mirror venv: 4573 passed
  after fixes). Review confirmed 15 findings, all fixed — highlights: the
  OpenAI `xhigh` wire mapping corrected (sent unchanged; `x-high` was
  invalid), llmcore CI could never install (confy not on PyPI) — now
  installs from GitHub, confy override/env precedence regression on refused
  list writes, semantiscan postgres pool bound to a throwaway event loop in
  the auto_memory build, wairu windowed chats now isolated from legacy
  saved history via suffixed session ids, tool retries made opt-in via
  `ToolDefinition.idempotent`, REPL restore tolerates corrupt session
  files, strategy vocabulary translated before config injection.
  Discovered for follow-up: llmcore has ~990 ruff findings incl. **11 real
  F821 undefined names** (e.g. `agents/cognitive_cycle.py:387`,
  `tracing.py:256`); the docs-repo part14 §187.5 shows a `tenant=` kwarg on
  `from_llmcore` that does not exist in code; llmcore full-suite runtime
  justifies pytest-xdist. Next unblocked work: Phase 1/2 flagship MVPs
  (F1 MCP client, F2 streaming, F11 headless), C-2 DDS-03 wiring, S-2
  optional-dep degrade, C-1 layer 3.

- **2026-07-05 (cont.) — F2 REPL UX MVP** (wairu `5692d23` + `ce1c5d7` +
  `dd7b819` + `b7fb372`): decorator-based slash-command registry with the
  `WairuPlugin.get_commands()` hook consumed at REPL init; dispatcher
  `on_token`/`on_tool_activity` callbacks with `rich.Live` StreamRenderer
  (spinner→stream, ⚒ activity lines, pause/resume around HITL approval);
  `/resume` picker re-attaching in place via the PR-2 path (new
  `ToolDispatcher.attach_session`); `/tools` over the PR-1 bus
  (`list_tool_entries`); post-turn todo plan panel; `/cost` best-effort on
  `get_session_token_stats`/`estimate_session_cost`.  Key finding recorded
  on the F2 card: llmcore tools+streaming don't combine, so only
  `tools=None` chats stream and `run_turn` breaks after a streamed response
  (stale raw-response cache would re-execute tools).  Suite after: wairu
  **1104 passed, 5 skipped**, ruff clean.

- **2026-07-05 (cont.) — C-2 DDS-03 wiring** (wairu `16fbd45` + `2c71880`):
  `solvers/summarizer.py` with `DefaultObjectiveAwareSummarizer`
  (llmcore-compression-backed, goal-derived `SummaryObjective`, graceful
  no-llmcore/no-provider degrade) + `SummarizePolicy.from_config`;
  proactive/hybrid solvers insert summarize steps past the
  `[wairu.solver.summarize]` budget and execute them inline in
  `before_iteration`, feeding the summary into state + prompt
  augmentation; `fly.py` passes `[wairu.solver]` config into
  `create_solver`.  Standing decision recorded: DDS-03 stays in the
  lite-solver path; Darwin's PERCEIVE budget covers the darwin engine.
  Suite after: wairu **1127 passed, 5 skipped**, ruff clean.

- **2026-07-05 (cont. 3) — Phase-2 slice completed** via a 25-agent workflow
  (wairu chain F11→F1→F2→C-2 parallel with llmcore chain C-1L3→S-2→F821;
  verify → adversarial review → fixes). 25 new commits (17 wairu, 10 llmcore,
  1 docs repo). Shipped: **F11 headless MVP**, **F1 MCP client MVP**,
  **F2 REPL UX MVP**, **C-2 DDS-03 wiring** (all four already noted above),
  **C-1 layer 3**, **S-2**, and 4 real F821 `NameError` fixes in llmcore
  (`tracing`, `cognitive_cycle` act path, `BaseProvider` metrics hook,
  sandbox config annotation). Review confirmed 5 findings, all fixed:
  MCP server subprocess leak on connect timeout, blocking MCP lazy-connect
  on the event loop (moved to `asyncio.to_thread`), llmcore observation
  capping kept oldest instead of newest (recency inversion), whole
  `[wairu.solver]` section leaking into proactive/hybrid failure thresholds
  (scoped to the summarize policy), and — root-caused from a hung verify —
  Ollama model discovery running one sequential `show()` per local model on
  every chat (91 models ≈ 18-minute stalls): now `asyncio.gather` + 60s TTL
  cache (`31ae696`). Suite after fixes: wairu **1134 passed, 5 skipped**,
  ruff clean, CI minimal-leg rehearsal green above the 76% coverage floor.
  Follow-ups discovered: llmcore live `tests/api` writes to the real
  `~/.config/llmcore` storage and a literal `:memory:/` directory during
  test runs (path-handling quirk — session/chroma files landed in the repo
  root; cleaned up, unfixed); llmcore full keyword suite depends on local
  Ollama responsiveness. Next unblocked: F3 project intelligence, F5 smart
  router, F6 long-term memory (S-1 prereq done), F12 cost slice, R-2
  tool-role protocol, S-3 event spine.

- **2026-07-06 — Phase-3 slice completed** via a 62-agent workflow (wairu
  chain F3a→F3b→F5→F6→F12 parallel with a core chain, then wairu R-2/S-3
  integration, verify, adversarial review, fixes). ~44 commits: 34 wairu,
  9 llmcore, 1 semantiscan. Shipped: **F3 (full)**, **F5 MVP**, **F6 MVP**,
  **F12 cost half**, **R-2 tool-role protocol end-to-end** (llmcore Message
  tool_calls/tool-role + OpenAI/Anthropic native mapping + `extra_messages`
  chat plumbing; wairu native tool-role feedback behind `[wairu.protocol]
  tool_role="auto"`), **S-3 federated event spine end-to-end** (stdlib-only
  `llmcore.shared_events`, CostTracker correlation + `summary_by_correlation`,
  semantiscan bus forwarding, wairu correlation ids per iteration/turn with
  per-correlation cost in fly summary and `/cost`), and the **`:memory:`
  path bug fixed at the root** in llmcore storage (`5185dd7`). Review
  confirmed 13 findings, all fixed — highlights: pre_tool hooks were
  bypassed on the Darwin engine path and in headless mode (security
  boundary, `8547b9f`/`8b914f8`); the REPL ignored `~/.config/wairu/
  config.toml` when no `--config` was given (`a0ddcef`); explicit
  `--provider` didn't pin against the router (`2be7a1a`); the F6 opt-in
  gate read the wrong config source (`1534307`); synthetic tool-call id
  collisions made llmcore silently drop later tool results on id-less
  providers like Ollama (`75e7eb3`); undo discarded the only pre-image
  when a failed write had already truncated the target (`4d4f0af`).
  Final state: wairu **1471 passed, 5 skipped**, ruff zero findings,
  coverage ~79% (floor 76); semantiscan 3780 passed; llmcore targeted
  suites green, `:memory:` regression-tested. Next unblocked: F4
  Darwin-by-default (needs SF-1 moderation as release gate), F7 personas,
  F8 skills/runes-as-tools, F1 full (SSE/HTTP + `wairu mcp serve`), F12
  multimodal half, SF-1 moderation gateway, F2 full (Textual TUI), C-3
  cross-provider effort vocabulary doc.

- **2026-07-06 (cont.) — F4 Darwin streaming MVP** (wairu, 5 commits):
  streaming cognitive loop behind the existing `--engine darwin` opt-in
  ONLY — defaults untouched, no auto-preference change. New
  `sessions/darwin_stream.py` drives `CognitiveCycle.run_streaming()`
  directly (premise fix: `EnhancedSingleAgent.run_streaming()` cannot
  continue a caller-owned agent_state, which resume + approve-and-retry
  require) and normalizes both llmcore update spellings;
  `AutonomousSession.run_darwin_streaming()` adds Wairu bookkeeping
  (iteration counter, S-3 correlation per iteration, `_post_iteration`
  ResourceMonitor/goal accounting, pending-approval → escalation,
  bounded-run fallback when the surface is missing); fly's
  `_run_darwin_streaming_loop` renders live per-iteration
  phase/action/observation lines (`tui.format_darwin_stream_line`)
  and enforces deadline/cost/max-iterations/Ctrl+C at update boundaries,
  with escalation → approve → fresh stream segment continuation; REPL
  routes COMPLEX-classified turns through the same streaming drive
  behind `[wairu.darwin] repl_routing=false` (default OFF, interactive
  approval incl. F3 diff previews + pre/post-tool hooks on the bridged
  handlers). Bounded `run(max_iterations=1)` path kept as the
  `streaming=false` escape hatch + daemon/fallback path. Live-verified
  end-to-end against local Ollama. Suite after: wairu **1518 passed,
  5 skipped**, ruff zero findings.

- **2026-07-06 (cont.) — Phase-4 slice completed** across two workflow runs
  (the first hit a model usage limit mid-F7; its partial, unwired persona
  work was discarded and F7 redone cleanly on Opus 4.8). Shipped: **SF-1
  moderation gateway end-to-end** (llmcore `src/llmcore/moderation/` +
  wairu `ModerationGuard` in the dispatcher and the Darwin bridged handler,
  off by default, fail-safe-block), **F4 Darwin streaming MVP** (behind
  `--engine darwin` via `CognitiveCycle.run_streaming` with session-owned
  state — a premise correction over the card's `EnhancedSingleAgent.run_streaming`,
  which resets state; live phase rendering, HITL, hooks, resource limits at
  update boundaries, resume), **F7 personas MVP** (`PersonaProfile`, `/persona`,
  `--persona`, dispatcher tool-allowlist as a security boundary, F5 tier
  override, grimoire-spell overlays), **F8 skills MVP** (grimoire runes are
  contract-only → exposed as `skill_describe` descriptions + `/skills` ritual
  runner + procedural auto-suggestion), **Q-5** nightly sandbox docker smoke
  (ran for real against live Docker here), and the **C-3 effort-vocab doc**.
  ~22 commits (wairu 15, llmcore 5, plus fixes). The adversarial review
  confirmed 3 safety findings, all fixed: persona `tool_allow` was not
  enforced on the fly Darwin path (`9ef2f9d`); the REPL COMPLEX→Darwin
  routing bypassed moderation and persona gating (`ab4bf23`); and llmcore's
  OpenAI moderation gateway silently ALLOWed on an unrecognized response
  shape, defeating fail-safe (`62ad3f5`). Final state: wairu **1644 passed,
  5 skipped**, ruff zero findings, coverage ~81% (floor 76); llmcore
  moderation 52 passed. **SF-1 (the release gate) is now met**, so F4
  Darwin-by-default GA is unblocked pending the maintainer's engine-default
  decision. Next unblocked: F4 GA cutover decision, F1 full (SSE/HTTP +
  `wairu mcp serve`), F2 full (Textual TUI), F9 deep-research v2, F10
  subagents/fan-out, F12 multimodal half.

- **2026-07-06/07 — Phase-5 slice + a critical runtime-bug fix.** Via a
  20-agent workflow: **F1 "Full"** (SSE/HTTP client transports, MCP
  resources/prompts, `wairu mcp serve` server mode over FastMCP —
  read-only tools only unless `--allow`), **F12 multimodal half** (a `media`
  plugin: vision describe/read + ocr/transcribe + approval-gated
  generate; `/image` attach in REPL and `--image` headless), **F10
  subagents MVP** (scoped `SubagentRunner` + `task`/`batch_task` tools —
  depth-1, parent-tool-intersected, circuit-breaker-guarded, own S-3
  correlation child), and **llmcore provider-native search routing**
  (`native_search` chat option → OpenAI web_search_options / Gemini
  google_search grounding / xAI live_search; default off = byte-identical).
  Review confirmed and fixed one real security bug — `wairu mcp serve`
  exposed low-risk-but-**mutating** builtins (`memory_store`, `note_save`,
  `todo_write`) over the HITL-less remote boundary; the exposure gate now
  requires `idempotent` (genuinely side-effect-free), not just low risk
  (`ff14fc1`). The llmcore native-search findings were reviewed and refuted
  (the "unsupported → attach anyway" behavior is within the documented
  no-op-on-*call* contract; a 400 from a non-search model is the provider's,
  not a wairu masking bug).

  **Critical fix (user-reported, `6af6f59`):** `wairu run` returned a
  hardcoded dev echo ("I received your message: '…'. How can I assist you
  further?") for every message — the REPL was swallowing *all* provider/chat
  errors (a real 401 auth failure, unknown model, network) into a
  `logger.warning` and falling through to `_simple_response`. Reproduced
  with `--provider openrouter --model qwen/qwen3-14b`; confirmed the
  provider/key were fine and the fault was wairu masking the error. Now the
  REPL surfaces the real cause + a `--debug` hint, the stub only appears
  (clearly labelled) when no LLM is configured at all, and the fly loop
  aborts loudly on a missing LLM instead of emitting silent empty
  iterations. Verified end-to-end by driving the real `_run_cognitive_cycle`
  against a dummy key (now shows the 401) + 2 regression tests. This is a
  reminder that the whole test corpus is mock-based — **an end-to-end smoke
  against a live provider belongs in the next slice.**

  Final state: wairu **1771 passed, 5 skipped**, ruff zero findings,
  coverage ~81%; llmcore native-search + moderation suites green.
  Flagship tally now: F3 complete; F1 **Full**; F2/F4/F5/F6/F7/F8/F10/F11
  at MVP; F12 cost + multimodal halves both done; **F9 the only F-card not
  started** (its llmcore native-search dependency is now in place). Next:
  a live-provider smoke test (guard against this class of bug), F9
  deep-research v2, and the F4 Darwin-by-default cutover decision (yours).

- **2026-07-06 (live-provider smoke, Q-6):** landed the end-to-end smoke the
  prior slice flagged as owed — the guard for the mock-blind class of bug
  that let the REPL's masked-401 stub echo ship green (`6af6f59`).
  `tests/e2e/test_live_provider_smoke.py` (new `live_llm` marker) drives
  wairu **for real, no mocks** along both chat paths: headless
  `wairu -p … --output-format json` as a real subprocess, and `REPLSession`
  wired as `wairu run` wires it (`_load_config` →
  `_init_plugins_and_dispatcher` → one real `_run_cognitive_cycle`). The
  core assertions are regression guards — the answer must be a genuine reply,
  NOT the `"I received your message"` dev echo, NOT the
  `"No language model is configured"` stub, NOT the
  `"The request to the model failed"` `_format_llm_error` string — with loose
  content checks (non-empty) since models are nondeterministic. **REMOTE
  providers only**, via a closed allowlist (`deepseek→DEEPSEEK_API_KEY`,
  `openrouter→OPENROUTER_API_KEY`) read from `WAIRU_SMOKE_PROVIDER`/
  `WAIRU_SMOKE_MODEL` (defaults `deepseek`/`deepseek-chat`); it **never** uses
  or starts Ollama, and module-level-skips with no key so the normal suite is
  untouched. Added a nightly-only `live-smoke` job to `.github/workflows/
  nightly.yml` (`DEEPSEEK_API_KEY` from repo secrets; self-skips when absent,
  so it never blocks a merge). **Ran here for real** with the ecosystem
  `.env` keys loaded: `deepseek/deepseek-chat`, both paths returned a live
  `PONG` (`2 passed`); with no key, `2 skipped`. **No wiring bug surfaced** —
  the `6af6f59` error-surfacing fix holds end-to-end. Full suite **1771
  passed, 7 skipped** (the 5 prior + 2 new live skips), ruff zero findings.

- **2026-07-07 — Phase-6 slice: live smoke (remote) + F9 deep-research v2 —
  every flagship now at least MVP.** After the stub-fallback fix, the user
  directed all live testing to **remote providers** (deepseek/openrouter/poe,
  keys in `/av/data/dbs/.env`) — **never Ollama** (it burdens their desktop).
  Confirmed the stub fix end-to-end against real models: `deepseek/deepseek-chat`
  and `openrouter/qwen/qwen3-14b` (the user's exact case) both return real
  answers via wairu's headless **and** REPL paths. Landed: **Q-6 live smoke**
  (`tests/e2e/test_live_provider_smoke.py`, `live_llm` marker, deepseek default,
  skips without a key, nightly CI job) — the guard for the mock-only-testing
  gap that let the stub bug ship; it **ran for real** here (2 passed against
  deepseek). And **F9 deep-research v2 MVP** — the last unstarted flagship (see
  the F9 card). Review confirmed 2 findings, both fixed: F9's source ledger
  wasn't populated on the Darwin engine (`033ab3e`), and the live/sandbox e2e
  markers needed tighter opt-in gating (`afa0666`). Final state: wairu **1883
  passed, 8 skipped**, ruff zero findings, coverage ~81%; live smoke green
  against deepseek. **Flagship scorecard: all 12 F-cards now shipped —
  F3 complete; F1 Full; F2/F4/F5/F6/F7/F8/F9/F10/F11 at MVP; F12 both halves.**
  Remaining is deepening MVPs to "full" (F2 Textual TUI, F1 daemon-hosted
  serve, F9 claim-verification) and the **F4 Darwin-by-default cutover
  decision (maintainer's call).**
- **2026-07-07 — F9 deep-research v2 promoted MVP → Full.** Two capabilities on
  top of the MVP citations/corpus substrate: (1) **claim-verification** — an
  opt-in `research_verify` tool in the research plugin verifies explicit or
  auto-extracted claims (`extract_claims` over `synthesis_draft`/`findings`)
  against the deduped sources and, when the per-run corpus exists, grounded
  hybrid retrieval; the decision logic (`verify_claim`) is pure/hermetic and
  returns `supported|unsupported|uncertain` + supporting `source_ids`; the
  research goal template now instructs a verify pass before final synthesis, and
  verdicts accumulate into `working_memory["verifications"]`. (2) **exportable
  cited reports** — `wairu research --output` now renders a structured markdown
  report (executive summary, findings, a per-claim verification table mapping
  source ids to the numbered bibliography, Sources) via a pure
  `render_research_report(state)`, routed through `fly._write_output`; a
  non-research run keeps writing the plain response verbatim. Wiring: new
  `set_research_memory` plugin injection + `inject_research_memory_into_plugins`
  + `session.get_research_state()` snapshot. All defaults OFF/opt-in under the
  research preset. wairu **1916 passed, 9 skipped** (33 new), ruff zero
  findings, coverage 81%. Commits `6ed5efa` (verify), `4cc5c5b` (report),
  `aebe8e7` (tests). **F9 now Full; F-card scorecard: F1 Full, F3 complete, F9
  Full, F12 both halves; F2/F4/F5/F6/F7/F8/F10/F11 at MVP.**

- **2026-07-07 (cont.) — Critical agentic-tooling bug fixed + F9 Full + docs.**
  A live *agentic* probe (a real tool-using task, not just PONG) exposed a
  **systemic R-2 bug**: `wairu -p "…use list_dir…" --provider deepseek`
  returned **HTTP 400 "Messages with role 'tool' must be a response to a
  preceding message with 'tool_calls'"** — i.e. **agentic tool use was broken
  on deepseek/mistral/kimi/zai**. Root cause: those providers' llmcore
  `_build_message_payload` read tool_calls only from `metadata["tool_calls"]`,
  not the first-class `Message.tool_calls` field the R-2 native tool-role
  protocol populates (only openai/anthropic got the R-2 mapping; openrouter is
  fine because it extends OpenAIProvider). Fixed all four inline
  (`658e610` deepseek, `7b7ac34` mistral/kimi/zai), **live-verified** on
  deepseek (now calls `list_dir` and answers correctly), and locked with 20
  llmcore regression tests (`80e5dbd`, 4 assertions × 5 providers). Then:
  a **live agentic e2e guard** (`598043c` — drives a real tool task against
  deepseek, asserts non-empty `tool_calls` + a real answer; the guard that
  would have caught this), **F9 → Full** (`6ed5efa`+`4cc5c5b`+`aebe8e7` —
  `research_verify` claim-verification tool + `render_research_report`
  exportable cited markdown report on `research --output`), and a **docs
  refresh** (`e74f8c3`+`78c4cd4` — README + USAGE rewritten to the full
  F1–F12 surface, verified against code; corrected a phantom `/mcp` slash
  command and the stale `llmcore>=0.30`). Review: **zero findings** on both
  repos. Final: wairu **1916 passed, 9 skipped**, ruff clean, coverage ~81%,
  **live agentic + PONG smokes green against deepseek**. Lesson reinforced:
  the two shipped-green end-to-end bugs (stub-masking, R-2 provider gap) both
  needed a *live* test to surface — the live_llm suite (Q-6) now covers both
  plain chat and agentic tool use. Follow-up (orthogonal, pre-existing):
  llmcore has a cross-module test-pollution failure
  (`tests/providers/test_zai_provider.py::TestTokenCounting` fails only when
  mistral+kimi+zai run in one batch; present at the parent commit too).

- **2026-07-07 (cont.) — Runtime engine toggle + F2 "Full" Textual TUI (user request).**
  **`/engine lite|darwin|auto`** REPL command + **`wairu run --engine`** flag —
  **lite stays the default**; `darwin` forces the full 8-phase cognitive
  architecture on every turn, `auto` is F5-router-gated, and requesting Darwin
  when it's unavailable degrades cleanly with a message (no crash). The full
  Darwin engine was **live-verified against deepseek** (runs THINK, completes)
  and a `live_llm` `/engine darwin` smoke passes. **F2 → Full:** a full-screen
  **Textual TUI** (`wairu run --tui`) reusing all REPLSession machinery
  (streaming, slash commands incl. `/engine`, tool-approval modal with F3 diff,
  plan/todo sidebar, engine/model/cost status) via a guarded `attach_ui` seam
  so the default prompt_toolkit REPL is byte-for-byte unchanged. Textual is an
  **optional `[tui]` extra**, imported lazily — verified `import wairu` and
  `wairu run --help` work with textual **absent** (minimal-deps CI leg safe),
  and `--tui` degrades to the standard REPL with a message when it's missing.
  Review confirmed + fixed 1 real bug: the Darwin activity-approval callback
  called blocking `input()` on the Textual event loop and would **freeze the
  TUI** — now UI-aware/fail-closed (`73c875b`). Final: wairu **1968 passed,
  10 skipped**, ruff clean, coverage ~81%; live engine + agentic + PONG smokes
  green against deepseek. NOTE: the full interactive TUI UX (rendering,
  key handling in a real terminal) is covered by Textual Pilot tests but
  wants a human eyeball — `wairu run --tui` on your terminal.

- **2026-07-07 (cont.) — Darwin-engine usability fixes (user-reported live).**
  Using `/engine darwin` on a tool-using task, the REPL showed garbage like
  `Wairu: Executed: web_search → …` and looked like it "did nothing." Root
  cause (diagnosed live vs deepseek): `_run_darwin_turn` returned the last
  streaming update's `message` — a per-iteration status line that for a
  tool-executing final iteration is a **tool-activity echo** — instead of the
  cycle's synthesized answer. The cycle *does* converge and set
  `EnhancedAgentState.final_answer` when tools execute; wairu just wasn't
  reading it. Fixed (`588998a`): return `state.final_answer` (the field
  llmcore's `run()` returns and the fly path uses); when the cycle ends without
  a final answer (exhausted its iteration budget mid-investigation),
  **synthesize** a direct answer from the run's own session context rather than
  echo a tool line, falling back to the standard chat path only if synthesis
  also fails. Live-verified: `/engine darwin` + a tool task now returns a real
  answer ("Python 3.14.3"). Also fixed the noisy embedding-model tqdm bars
  ("Loading weights"/"Batches") that leaked into the REPL/fly output
  (`806b113` — `HF_HUB_DISABLE_PROGRESS_BARS`/`TQDM_DISABLE`/… setdefault at CLI
  import; wairu's own progress is rich-based). +3 regression tests (echo never
  returned; synthesis fallback; failed-synthesis → chat fallback). Suite 1970
  passed, ruff clean. Follow-up noted: deeper live progress feedback for long
  multi-tool Darwin turns could be richer; the version banner still reads
  v0.2.0 (a release-bump decision, deliberately not taken).

- **2026-07-07 (cont.) — REPL output quality fixes (user-reported live).**
  Three issues on `wairu run` with openrouter/qwen3-14b: (1) `/engine darwin`
  gave a **confidently wrong** answer — the synthesis fallback hallucinated
  when tool observations didn't reach the model; **removed it** — Darwin
  non-convergence now falls back to the reliable lite engine with a plain
  notice, never a fabrication (`588998a` earlier + this). (2) Replies leaked
  the model's chain-of-thought and control tokens (`GOAL_COMPLETE`,
  `NEEDS_CLARIFICATION`) — the tool-results feedback turn injected fly-style
  `…say GOAL_COMPLETE… NEEDS_ESCALATION` scaffolding. Gave `ToolDispatcher` a
  `continuation_instruction`; the REPL now passes a plain "answer the user
  directly" one (fly keeps the completion-detection default), and added
  `clean_assistant_text()` to strip `<think>` blocks + control tokens from the
  displayed reply. Live-verified: output is **pristine on deepseek** (clean
  markdown table, zero leakage); residual untagged reasoning-preamble on
  qwen3-14b is a reasoning-model behavior (openrouter returns CoT untagged),
  not a wairu leak. (3) The `Batches` tqdm bar from sentence-transformers
  leaked into output — env vars didn't cover its explicit `disable=False`, so
  `tqdm.__init__` is now wrapped to force-disable (`Loading weights` was
  already handled by `HF_HUB_DISABLE_PROGRESS_BARS`). +10 tests. Suite 1974
  passed, ruff clean. **Follow-ups:** the Darwin cognitive cycle's
  tool-observation feedback is the real weakness (it often doesn't converge on
  tool tasks — lite is the reliable engine); and llmcore could route reasoning
  models' `reasoning_content` away from the visible answer.

- **2026-07-07 (cont.) — Darwin FULL tool support (user request; deep fix).**
  Investigated why `/engine darwin` couldn't use tools on real tasks
  (`du`/web-search) despite working on trivial ones. Root cause was a stack of
  four compounding issues in llmcore's 8-phase cognitive cycle + wairu's
  bridging: **(1)** llmcore's internal **VALIDATE** phase (an LLM safety-judge +
  tool-registry check) **non-deterministically REJECTED legitimate tool calls**
  ("rejected by validation"), starving the cycle of observations — but wairu
  ALREADY governs every tool at its bridged handler (HITL approval, SF-1
  moderation, F7 persona allowlist, F3 hooks), so that gate is redundant. wairu
  now drives the cycle with **`skip_validation=True`** (llmcore `run_streaming`
  already supported it; wairu just never passed it). **(2)** `_should_continue`
  treated an empty `plan_steps_status` as "all steps completed" (`all([])`
  vacuously True), halting after iteration 1 — fixed to require a non-empty
  list. **(3)** OBSERVE truncated tool results to **500 chars** (a `du`/listing
  overflows), so the model literally couldn't see the data — raised to 4000,
  and the THINK history bound 1000→3000. **(4)** wairu's **grounded grace
  synthesis**: when the cycle still exhausts its budget, the actual gathered
  observations (`recent_history_summaries`) are passed explicitly to a
  tool-less chat for a final answer — grounded in real data, not fabricated
  (the earlier synthesis hallucinated by relying on empty session memory).
  **Live-verified vs deepseek**: "disk usage per top dir of /av/data/repos" on
  `--engine darwin` now returns a real per-directory size table (was a tool
  echo / "directory does not exist"). llmcore `2 files` + wairu; +4 tests;
  wairu 1976 passed, llmcore cognitive 104 passed, ruff clean. **Follow-up:**
  expose `skip_validation` as a config knob for users who want llmcore's extra
  VALIDATE safety layer on top of wairu's; the cycle still often needs the
  grace pass rather than converging natively (model-dependent).

- **2026-07-07 (cont.) — skip_validation knob + poe-driven live evaluation.**
  Shipped the **`[wairu.darwin] skip_validation`** config knob (default true;
  set false to re-layer llmcore's internal VALIDATE on top of wairu's tool
  governance) — threaded into both REPL and fly darwin paths, documented,
  tested (`58f045d`). Then **drove real wairu with poe/GPT-4o-mini** to
  evaluate and improve it (poe bot id `GPT-4o-mini` works; `claude-*`/`gemini-*`
  ids 500 on poe — case/name sensitive). The eval immediately surfaced three
  real defects, each fixed and re-verified live:
    1. **Headless output leaked control tokens** — `wairu -p` didn't run
       `clean_assistant_text` like the REPL, so `GOAL_COMPLETE`/`NEEDS_ESCALATION`
       appeared in `-p` JSON. Now cleaned (`d9670ed`).
    2. **Over-tooling trivial requests** — the system prompt ("call tools …
       instead of guessing") made the model run `run_command` for "17×23" then
       leak `NEEDS_ESCALATION` when the high-risk tool was denied. Both REPL and
       headless prompts now say: tool ONLY when the task needs external info or
       a system/file/web action; answer from knowledge otherwise (`d9670ed`).
       Re-verified: "17×23" → **"391"** directly, no tool, ~8s.
    3. **Bare-token replies** — an agentic count returned ONLY `GOAL_COMPLETE`
       because the headless dispatcher still used the fly continuation; gave it
       the plain "answer directly" continuation, and `clean_assistant_text` now
       returns a clear notice instead of surfacing a lone token / `<think>`
       internals (`2e70ed0`). Re-verified: "count the .py files" → **"There are
       3 .py files …"** (glob ok, clean).
  Suite 1977 passed, ruff clean. Lesson: **live provider-driven eval catches
  what mocks can't** — three shipped-green defects in one poe session.

- **2026-07-08 — Darwin-vs-Lite evaluation + headless Darwin engine + 2 llmcore
  fixes (user request: "evaluate how much better/worse Darwin vs Lite … plan the
  evaluation … are tools/prompts/skills managed by Grimoire?").** Providers per
  directive: DeepSeek/Kimi/OpenAI direct, qwen via OpenRouter, GLM via zai, keys
  from `/av/data/dbs/.env`, never Ollama (Gemini/Sonnet unreachable — timeout /
  no OpenRouter credit). Deliverables:
    1. **Headless Darwin engine (F4×F11):** `wairu -p --engine darwin|auto` — the
       `-p` callback had NO `--engine` and `print_command` was lite-only. New
       `sessions/darwin_headless.py` runs one cognitive-cycle turn headlessly,
       gating tools through the same policy/moderation/hook boundary as lite and
       emitting darwin diagnostics (iterations, converged/grace/fallback) in the
       JSON; falls back to lite if darwin yields nothing (wairu `fb20246`, +6
       tests, suite 1983 green). `[wairu.darwin] engine` + `headless_max_iterations`
       config knobs added.
    2. **Benchmark harness** `benchmarks/darwin_vs_lite.py` (resumable, dedup
       summary) + `docs/DARWIN_VS_LITE_EVAL_PLAN.md` (methodology + §10 results)
       + committed raw results `benchmarks/results/results_2026-07-08.jsonl`
       (wairu `3f19b5e`, `<this commit>`).
    3. **Grimoire investigation (the user's question):** the cycle's control
       plane is **wired but inert by default** — prompts are llmcore f-strings
       (only THINK/PLAN/REFLECT are registry-overridable, the 4 spell ids ship
       nowhere, and `skip_validation=true` kills the validate arm), tools are
       registered **directly from wairu plugins, not as runes**, skills/rituals
       are unused by the cycle. So Grimoire does NOT manage the cycle's
       prompts/tools/skills today. (Eval plan §8.)
    4. **Two llmcore bugs the mock suite couldn't catch, found + fixed live:**
       **EpisodeType.TOOL_USE doesn't exist** → every Darwin UPDATE phase threw
       AttributeError (swallowed) so no episode was ever recorded; now `ACTION`
       (llmcore `9d8c540`). **kimi 400 "assistant must not be empty"** on every
       tool turn → pad empty assistant content (llmcore `ca0ce10`, +test);
       kimi lite tool tasks went 0/4 → 4/4. **Open:** deepseek-v4-pro leaks
       `<｜｜DSML｜｜tool_calls>` markup as its answer on multi-round turns
       (needs a provider text-format parser — eval plan §9).
    5. **Results (5 models × 7 tasks × 2 engines):** **Darwin 97.1% acc @ 87s vs
       Lite 91.4% @ 12s.** Darwin's entire edge is **error-recovery: 100% vs
       40%** (multi-round tool use — lite fails on deepseek DSML + gpt early-stop;
       darwin recovers on all 5). Every other category ties. Darwin over-tools
       trivial tasks (its only loss) and needs the grace pass 26% of the time
       (74% native convergence). gpt-5.4 is the best Darwin driver (100% @ 25s);
       kimi the worst fit (219s/turn). **Verdict:** keep Lite default; Darwin as
       opt-in for complex/multi-step via `--engine auto`; the next lever is a
       Grimoire cognitive-cycle spell pack (§8 arm) to cut over-tooling and raise
       convergence. Lesson reinforced: **live multi-model eval catches what mocks
       can't** — 2 more shipped-green bugs + a validated engine niche in one run.

- **2026-07-09 — Grimoire-control-plane + Darwin-convergence overhaul
  completed** (the full plan from the 2026-07-08 deep dive + eval): grimoire
  is now THE single control plane for prompts and tool contracts across
  llmcore and wairu, and the Darwin engine's convergence/over-tooling
  findings are fixed at the source. Released: **grimoire 0.4.0** (tag
  `v0.4.0`), **llmcore 0.52.0** (tag `v0.52.0`), **wairu 0.3.0** (tag
  `v0.3.0`).
    1. **grimoire 0.4.0** (`a538e1e` + CI `0052f6c`/`5445471`): layered
       control plane — composite read view over ALL artifact types with
       deterministic precedence, `Grimoire.layered()` facade,
       strict/deterministic loading, lazy `federation` import (kills the
       llmcore import-cycle hazard), conjure/catalog caching.
    2. **llmcore 0.52.0 — control plane** (`8997e19` milestone A, `fe6356a`
       milestone B, `5739a6e` consumer tail, `3e6be02` release): hard
       grimoire dep; bundled `llmcore-builtin` pack covering EVERY agent
       prompt (cognitive phases + the new `finalize`, activity protocol,
       classifier, fast-path + promptlet canned responses, personas via
       spell attributes, darwin arbiter/TDD, goal decomposition); f-string
       fallbacks DELETED, registry required, `[grimoire]` config +
       fail-loud startup validation naming spell/layer/cause;
       `GrimoireToolCatalog` builds the 5 builtin tools from rune contracts
       (real schemas at last); legacy cognitive_cycle/prompt_utils stack
       deprecated (warning at `run_agent_loop`).
    3. **llmcore 0.52.0 — Darwin fixes** (plan 2.1-2.7,
       `4e6c5af`..`0c334ec`): finish-tool convergence + `TerminationReason`
       telemetry; `remaining_steps` + in-cycle forced finalize ("cannot
       exit un-converged"); deterministic guards under `skip_validation`;
       redundant-call detector; conditional PLAN (`complex_only`) + replan
       budget; grounded structured-JSON REFLECT + reflect gating +
       `expected_outcome` into OBSERVE; end-to-end token/cost accounting
       (`PhaseUsage`, CB double-count fix, `api.record_agent_usage`).
       Deferred: 2.8 loop consolidation.
    4. **wairu 0.3.0 — unification** (W0-W5 `67e9734`/`77adc37`/`a617867`/
       `cabb53a`/`b86e946`/`565d11b`/`f0eb8df`, usage+harness `a29f07e`,
       release `<this commit>`): packaged `wairu-core` pack (all
       model-facing wairu prompts as spells; control tokens as conjure
       variables under a `goal_complete_v1` contract test); ONE shared
       layered `GrimoireRuntime` (`llmcore-builtin < wairu-core < user`)
       handed to `LLMCore.create(grimoire_instance=…)`; single-source
       control tokens (`sessions/signals.py`, all four parser sites);
       `RuneCatalog` as THE tool-registration path (plugins/MCP → runes →
       both engines, MCP lazy discovery preserved); ONE
       `build_darwin_tool_handler` pipeline (persona → pre_tool →
       moderation → approval → execute → record → post_tool; headless
       gains persona enforcement); **grace crutch deleted** — terminal
       modes map from `termination_reason`; Darwin usage flushed via
       `record_agent_usage` at run/segment end (headless `tokens_used` now
       real); benchmark harness upgraded (restraint-aware `restrained`
       scoring + restraint tables, `termination_reason` capture, trials).
    5. **Docs/versions** (llmcore `3e6be02`, wairu `<this commit>`):
       Darwin_Deep_Dive Parts IV/VII/VIII marked historical/SHIPPED with
       commit refs + a `[grimoire]` CONFIG_REFERENCE section; eval plan
       §8/§9 addenda (control plane now default, the `darwin+grimoire` arm
       is moot, grace retired); prompts README rewritten as the wairu-core
       override guide; version train pinned (wairu requires
       `llmcore>=0.52.0`, `grimoire>=0.4.0,<0.5`).
    6. **Suite state:** grimoire **672 passed**; llmcore agents+api
       **2095 passed, 29 skipped** (+ autonomous 338, config/tools 88,
       sessions/context 194 spot-green); wairu **2101 passed, 13
       skipped**; ruff clean on all touched files. Live smoke (deepseek
       deepseek-v4-pro, headless JSON): lite → `391`, 3297 tokens; darwin →
       `391`, `terminal_mode=forced`, `termination_reason=forced_finalize`,
       **16498 tokens (was always 0)**, **zero tool calls** on the trivial
       question (over-tooling gone on this probe). **Open:** the ≥2-trial
       benchmark re-run against `results_2026-07-08.jsonl` (harness ready);
       deepseek DSML leak; llmcore loop consolidation (plan 2.8).
