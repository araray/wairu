# Wairu Improvement Continuation Guide

> **⚠️ SUPERSEDED (2026-07-05):** this guide is no longer the plan of record.
> The current master plan — flagship capability workstreams, fixes/hardening,
> and cross-repo sequencing — is
> [`IMPROVEMENT_PLAN_2026-07.md`](./IMPROVEMENT_PLAN_2026-07.md).
> This file is kept as the historical record of the June–July 2026 tier work
> (Tiers 1–2, diagnostics P0–P5) and its conventions.

**Branch:** `av/26-july_improvements`
**Last updated:** 2026-07-01
**Tested with venv:** `/media/araray/emrys/venvs/wairu_ecosystem_3.13.13`
**Related repos:** `llmcore`, `semantiscan`, `grimoire`, `confy` (all `pip install -e .` in the shared venv)

> **Purpose:** This document is a self-contained brief. Any LLM or agent
> can read it, understand the design, see exactly what is done and what
> remains, and resume work without re-deriving the plan from scratch.

---

## 1. Goal

Bring Wairu — the agentic CLI face of the llmcore/semantiscan/grimoire/confy
ecosystem — up to parity with coding agents like Hermes, OpenCode, Claude
Code, Codex, Copilot CLI, and Kimi CLI. Wairu must remain built on
llmcore/semantiscan/grimoire/confy; we do not replace those foundations, we
wire and extend them.

---

## 2. Architecture (current state)

```
┌──────────────────────── Wairu CLI (typer) ────────────────────────┐
│  run   │  fly   │  research  │  goal  │  status  │  daemon  │ …   │
└────┬───┴───┬────┴─────┬──────┴───┬────┴────┬─────┴────────────────┘
     │       │          │          │         │
  REPL    Autonomous  Research   GoalMgmt  Daemon/IPC
  session  session     (fly+      CLI       (systemd/
           (fly loop)  preset)              socket)
     │       │          │
     │       └──────────┴──────────► AutonomousSession (sessions/manager.py)
     │                                  │
     │       ┌──────────────────────────┤
     │       │  LLMCore.create()         │  GoalManager  ContextSynthesizer
     │       │  Darwin manager (opt)     │  ResourceMonitor  EscalationManager
     │       │  Grimoire (opt)           │  PluginRegistry  Semantiscan (opt)
     │       └──────────────────────────┤
     │                                  │
     │       ┌──────────────────────────┤
     │       │  Plugin tools → llmcore Tool defs → chat(tools=…)
     │       │  Tool dispatch loop: extract → execute → feed back
     │       └──────────────────────────┘
     │
     └──► Solvers (reactive / proactive / hybrid) — advisory hooks
```

### Key files

| File | Role |
|------|------|
| `src/wairu/sessions/manager.py` | `SessionManager`, `AutonomousSession` — the core loop, tool dispatch, system prompt, llmcore injection |
| `src/wairu/sessions/tool_dispatch.py` | Tool-call extraction/execution bridge between wairu plugins and llmcore |
| `src/wairu/plugins/base.py` | `WairuPlugin` ABC, `@tool` decorator, `ToolDefinition` |
| `src/wairu/plugins/registry.py` | `PluginRegistry` — discovery (builtin / user / entry-points), enable/disable |
| `src/wairu/plugins/builtin/*.py` | Built-in plugins (shell, files, web, semantiscan, todos, memory) |
| `src/wairu/solvers/*.py` | Solver strategies (reactive, proactive, hybrid) |
| `src/wairu/cli/main.py` | Typer CLI app — command registration |
| `src/wairu/cli/commands/fly.py` | Autonomous fly loop, transcript export, final-output write |
| `src/wairu/cli/commands/research.py` | Research preset (delegates to fly) |
| `src/wairu/sessions/export.py` | Session transcript export (markdown/json/text) |

---

## 3. What has been done (commits on this branch)

### Commit `1af5094` — files + web plugins, llmcore injection wiring fix

1. **Fixed silent SemantiscanPlugin wiring bug.** `SemantiscanPlugin.get_context`
   always failed with "LLMCore instance not configured" because
   `set_llmcore()` was never called. Added
   `AutonomousSession._inject_llmcore_into_plugins()` which hands the shared
   LLMCore instance to every plugin exposing `set_llmcore()`. This unblocks
   RAG retrieval/generation end-to-end.

2. **New `files` plugin** (`plugins/builtin/files.py`):
   - `list_dir` — directory listing with type/size/mtime (low risk)
   - `glob` — find files by name pattern (low risk)
   - `grep` — regex content search with line numbers (low risk)
   - `read_file_lines` — paginated file read with offset/limit (low risk)
   - `patch_file` — single find-and-replace with uniqueness guard (medium, approval)

3. **New `web` plugin** (`plugins/builtin/web.py`):
   - `web_search` — ranked organic results via llmcore SearchProviderManager
     (BrightData/SerpAPI/Serper/SemanticScholar); falls back to DuckDuckGo
   - `web_fetch` — URL → clean text via provider scrape; falls back to curl + HTML strip

4. **Rewrote autonomous system prompt** — removed stale `analyze_code` ref,
   added explicit tool-selection guidance, risk annotations on tool list,
   "gather context before acting" rule. Also fixed the stale `get_plan` prompt.

### Commit `10af4f1` — `wairu research` command

5. **New `wairu research` CLI command** (`cli/commands/research.py`):
   - depth presets (shallow/medium/deep → iteration + cost ceilings)
   - research-oriented goal template instructing the agent to search/fetch/cite
   - delegates to the fly machinery (no duplicate execution path)

### Commit `8ba5c12` — todos + memory plugins, edit_file, research --output fix

6. **New `todos` plugin** (`plugins/builtin/todos.py`):
   - `todo_write` / `todo_read` — in-session task list
   - Enforces at most one `in_progress` item; preserves caller-provided ids
   - Directly addresses DIAGNOSTIC_REPORT P0 (premature completion)

7. **New `memory` plugin** (`plugins/builtin/memory.py`):
   - `note_save` / `note_load` / `note_delete` — session-scoped scratchpad
   - Case-insensitive keys, total size cap, complements semantiscan/grimoire

8. **`edit_file` tool** added to files plugin — multi-hunk find-and-replace
   in one call (apply_patch style). Each edit has uniqueness guard; if any
   edit fails validation, nothing is written.

9. **Fixed `wairu research --output`** — threaded `final_output_path` through
   `fly_command` / `_run_autonomous`; added `_write_final_output` helper that
   writes the final agent response to the specified file.

10. **System prompt updated** to mention todos, memory, edit_file in tool-selection guidance.

### Test / lint status after these commits

- **Tests:** 823 passed, 5 skipped (was 757 at branch start)
- **Ruff:** 0 new errors (25 pre-existing in moltbook plugin, unchanged)
- **51 source files**, **41 test files**

### Session 2026-07-01 — Tier 1 complete + docs reorg

**Tier 1 (§5 items 1–4) shipped** — tests now **841 passed, 5 skipped**; 0 new ruff errors:

- **Item 1+2 (`5f51a7c`)** — Extracted a reusable `ToolDispatcher`
  (`sessions/tool_dispatch.py`); `AutonomousSession._run_llmcore_iteration`
  delegates to it (behaviour preserved). **`wairu run` REPL now supports tool
  calling** with interactive HITL approval. Shared helpers
  `inject_llmcore_into_plugins()` / `format_tools_for_prompt()` in
  `plugins/registry.py`. **P5 fixed**: system message sent only on the first
  `chat()` per session.
- **Item 3 (`18e2297`)** — `SemanticContextSource` registered in the fly-mode
  `ContextSynthesizer` (priority 90) when semantiscan is enabled.
- **Item 4 (`e0d0061`)** — `auto_decompose` threaded from `wairu research`
  (True for medium/deep) → `_init_goal_manager`.

**Docs reorganization (§11)** — done in the *separate* `/av/data/repos/docs`
repo (branch `docs-reorg`, 11 commits): dissolved `organized/` and
`to_be_organized/` into a **lifecycle taxonomy** (`brainstorm/` · `specs/` ·
`worklogs/` · `refs/`) per project; consolidated cross-project design docs into
`_ecosystem/`; added `INDEX.md` + per-project READMEs; removed ~300
byte-identical duplicates. NOTE: the paths in §7 / §11 that reference
`docs/wairu/v0.10-current/…` and `organized/…` have moved — see
`/av/data/repos/docs/INDEX.md` and `docs/wairu/{worklogs,brainstorm}/`.

### Session 2026-07-01 (cont.) — Tier 2 complete

**Tier 2 (§5 items 5–8) shipped** — tests now **862 passed, 5 skipped**:

- **Items 5+8 (`1888d0f`)** — Use `EnhancedAgentState` (has `working_memory`);
  accumulate findings/tool activity per iteration in `_post_iteration`; add a
  wairu `WorkingMemoryContextSource` (llmcore has none) registered in the
  ContextSynthesizer (priority 85) to feed accumulation back each iteration.
- **Item 7 (`ef493cf`)** — `LLMCoreSandboxPlugin` bridges llmcore
  `execute_shell`/`execute_python` as opt-in `sandbox_shell`/`sandbox_python`
  tools; advertises no tools unless `[wairu.plugins.llmcore_sandbox] enabled` +
  a Docker/VM backend is up. (End-to-end docker exec unverified in CI.)
- **Item 6 (`b2b119a`)** — Research grimoire spell pack under `prompts/`
  (query decomposition, source evaluation, synthesis, report, citations),
  wireable via `[wairu.grimoire]`.

### Current builtin plugin inventory

| Plugin | Tools | Risk profile |
|--------|-------|--------------|
| `shell` | `run_command`, `read_file`, `write_file` | run_command=high/approval, read=low, write=medium/approval |
| `files` | `list_dir`, `glob`, `grep`, `read_file_lines`, `patch_file`, `edit_file` | read-only=low; patch_file/edit_file=medium/approval |
| `web` | `web_search`, `web_fetch` | low |
| `semantiscan` | `index_code`, `search_code`, `get_context` | index=medium/approval, rest=low |
| `todos` | `todo_write`, `todo_read` | low |
| `memory` | `note_save`, `note_load`, `note_delete` | low |
| `llmcore_sandbox` | `sandbox_shell`, `sandbox_python` (opt-in) | high/approval |

---

## 4. What still needs to be done

Items are grouped by area and roughly priority-ordered within each group.
"✅ done" marks finished work; "⬜ open" marks remaining work.

### 4.1 Diagnostic Report items (`docs/wairu/v0.10-current/DIAGNOSTIC_REPORT.md`)

| ID | Title | Status | Notes |
|----|-------|--------|-------|
| P0 | Plan exhaustion by think-only iterations → premature completion | ✅ Fixed (proactive solver now only advances plan on tool execution; think-only iterations accumulate stalls) | Verified in `solvers/proactive.py:422-459` |
| P1 | Context explosion: 2K → 78K tokens after one tool result | ⬜ Open | Architectural — needs context windowing in llmcore's ContextManager (sliding window + summaries of older turns). Short-term workaround: set `max_context_tokens` to match model window in provider config. |
| P2 | Resource throttling advisory-only | ✅ Fixed (fly loop now applies backoff sleep when "Throttling" in warning) | Verified in `cli/commands/fly.py:469-481` |
| P3 | Model card `gpt-5.2-pro.json` validation: "extra high" not in schema | ✅ Fixed (validation) — the card is now `"reasoning_effort": "high"` in llmcore; the validation error is gone. ⚠️ Deeper issue remains: the model's real top tier ("x-high") is **unreachable** — the enum caps at `high` in both `model_cards/schema.py:321` and `providers/openai_provider.py:308`. Full fix = extend the enum. | |
| P4 | Stale state resume: "Resuming from iteration N" but resets to 0 | ✅ Fixed (fly.py:275 now reads `resume_state.iteration`) | |
| P5 | System message warning spam on every `chat()` call | ✅ Fixed (2026-07-01) | `ToolDispatcher._system_message_sent` (`sessions/tool_dispatch.py`) sends `system_message=` only on the first `chat()` of the session; applies to fly + REPL. |

### 4.2 Tool surface (parity with competitors)

| Item | Status | Notes |
|------|--------|-------|
| File read/edit tools (list_dir, glob, grep, read_file_lines, patch_file, edit_file) | ✅ Done | In `files` plugin |
| Web tools (web_search, web_fetch) | ✅ Done | In `web` plugin, wraps llmcore search providers with fallback |
| Task tracking (todos) | ✅ Done | In `todos` plugin |
| Notes/scratchpad (memory) | ✅ Done | In `memory` plugin |
| Tool calling in REPL (`wairu run`) mode | ⬜ Open | Currently fly-only. The tool dispatch loop in `_run_llmcore_iteration` is not wired into `repl/session.py`. This is the biggest usability gap — competitors all support tools in interactive mode. |
| llmcore native sandbox tools bridge | ⬜ Open | llmcore has `execute_*` sandbox tools (docker/vm) not bridged to wairu. |
| Grimoire runes → wairu tools | ⬜ Open | Grimoire can describe rune contracts; wairu doesn't consume them as tools. |
| Image/vision tool (analyze images) | ⬜ Open | Competitors (Hermes, Claude Code) have vision. llmcore may support image input — needs investigation. |
| Code execution sandbox (docker) | ⬜ Open | llmcore has sandbox image support (`container_images/task/research/`, `container_images/task/websearch/`). Wairu's `run_command` runs locally. |

### 4.3 Cognitive architecture (from ecosystem assessment §3.2)

| Item | Status | Notes |
|------|--------|-------|
| 8-phase Darwin cycle wired to wairu | ⬜ Open | llmcore `agents.cognitive.CognitiveCycle` is implemented. Wairu uses simple `chat()` loop in lite engine. The `darwin` engine exists in AutonomousSession but is opt-in and often unavailable. This is the biggest architectural gap. |
| `EnhancedAgentState` (working_memory, plan_steps_status, etc.) | ⬜ Open | Wairu creates basic `AgentState(goal=…)` only. Enhanced state with `working_memory` would enable research accumulation. |
| Goal classification (trivial/moderate/complex) | ⬜ Open | `GoalClassifier` in llmcore not used. Would enable fast-path for trivial goals. |
| Circuit breaker (detecting failing loops) | ⬜ Open | llmcore has it; wairu relies on max_iterations only. |
| Persona system | ⬜ Open | `PersonaManager` in llmcore not used. |
| Prompt library / registry (grimoire) | ⬜ Open | All 12 prompt surfaces in wairu are f-strings. Grimoire integration is config-gated and optional; not wired by default. |

### 4.4 Deep research (`docs/wairu/WAIRU_DEEP_RESEARCH_PLAN.md`)

| Item | Status | Notes |
|------|--------|-------|
| `web_search` tool | ✅ Done | In `web` plugin |
| `web_fetch` tool | ✅ Done | In `web` plugin |
| `wairu research` CLI command | ✅ Done | Depth presets, research goal template, --output |
| Research orchestrator (decompose → search → read → accumulate → refine → synthesize) | ⬜ Partial | The fly loop + proactive solver handle iteration, but there's no research-specific grimoire spell or working-memory schema. The agent relies on the system prompt to self-organize. |
| Working memory schema for research (sources, findings, open_questions) | ⬜ Open | Needs `EnhancedAgentState.working_memory` integration or a structured plugin. |
| Source deduplication | ⬜ Open | No built-in URL dedup; agent must self-manage via memory plugin. |
| Citation formatter | ⬜ Open | Handled by prompt instruction only; no structured citation tool. |
| Provider native search (Google Grounding, xAI live_search) | ⬜ Open | llmcore model cards have `capabilities.web_search` flag; not routed by wairu. |
| Research grimoire spells (query decomposition, source evaluation, synthesis) | ⬜ Open | No grimoire spell pack for research. |
| `SemanticContextSource` registration | ⬜ Open | ContextSynthesizer only has goal + recent sources; semantic source (semantiscan) not registered. |
| `WorkingMemorySource` for ContextSynthesizer | ⬜ Open | Proposed in deep research plan; not implemented. |

### 4.5 Autonomous infrastructure (from ecosystem assessment §3.3)

| Item | Status | Notes |
|------|--------|-------|
| GoalManager auto-decomposition | ⬜ Open | `auto_decompose=False` by default in wairu. Enabling requires LLM call per sub-goal. |
| ContextSynthesizer in REPL mode | ⬜ Open | Only used in fly mode; REPL uses static prompt. |
| EscalationManager response wiring | ⬜ Open | Escalation is non-blocking; no actual response/decision UI beyond fly's approval prompt. |
| HeartbeatScheduler integration | ⬜ Open | Plugin heartbeat tasks are collected but not scheduled. |
| Semantic context source for ContextSynthesizer | ⬜ Open | Only goal + recent sources registered. |

### 4.6 Prompt management (from ecosystem assessment §3.5)

| Item | Status | Notes |
|------|--------|-------|
| Grimoire spell templates for prompt surfaces | ⬜ Open | All prompts are f-strings. Grimoire integration is config-gated. |
| Rune contracts → tool descriptions | ⬜ Open | Not consumed. |
| Bundle composition (spell + promptlets + runes) | ⬜ Open | Not used. |

### 4.7 Quality / testing

| Item | Status | Notes |
|------|--------|-------|
| Integration test for research --output end-to-end | ⬜ Open | Unit tests cover the helper; no e2e test with a mock LLM. |
| Integration test for tool calling in fly mode | ⬜ Partial | `test_manager_tool_loop.py` exists but could be extended for new tools. |
| Integration test for llmcore injection wiring | ⬜ Open | Unit test covers the helper; no e2e test that creates a full session and verifies semantiscan gets the instance. |
| Coverage report | ⬜ Open | No recent coverage measurement. Target: 70%+ for new code. |

---

## 5. Prioritized next steps

Ordered by impact-to-effort ratio. Each item is independently shippable.

### Tier 1 — High impact, medium effort ✅ DONE (2026-07-01)

Items 1–4 are complete (see "Session 2026-07-01" in §3). Kept here for reference.

1. ✅ **Wire tool calling into REPL mode (`wairu run`).**
   The tool dispatch loop in `_run_llmcore_iteration` should be extracted
   and reused in `repl/session.py`. This is the biggest usability gap —
   competitors all support tools interactively. Approach: factor the
   tool-dispatch logic out of `AutonomousSession` into a reusable
   `ToolDispatcher` that both fly and REPL can use.

2. ✅ **Fix P5: system message warning spam.** Now handled by the
   `ToolDispatcher._system_message_sent` flag (fly + REPL).

3. ✅ **Register `SemanticContextSource` in ContextSynthesizer.** Registered at
   priority 90 when semantiscan is enabled.

4. ✅ **Enable GoalManager auto-decomposition for research.** `wairu research`
   sets `auto_decompose=True` for `--depth medium|deep`.

### Tier 2 — Medium impact, medium effort ✅ DONE (2026-07-01)

Items 5–8 are complete (see "Session 2026-07-01 (cont.)" in §3).

5. ✅ **Wire `EnhancedAgentState` with working memory.** Now used with
   per-iteration accumulation in `_post_iteration`.

6. ✅ **Create a research grimoire spell pack.** Under `prompts/`, wireable via
   `[wairu.grimoire]`.

7. ✅ **Bridge llmcore sandbox tools.** `LLMCoreSandboxPlugin` (opt-in). Note:
   docker end-to-end execution is unverified in CI.

8. ✅ **Add a `WorkingMemorySource` for ContextSynthesizer.** Custom wairu
   source (llmcore has none), registered at priority 85.

### Tier 3 — Lower impact, higher effort

9. **Context windowing (P1).**
   Architectural fix in llmcore's ContextManager — sliding window over
   session history with summaries of older turns. Short-term workaround:
   set `max_context_tokens` in provider config.

10. **Goal classification + fast-path.**
    Wire `GoalClassifier` to route trivial goals to a sub-5s fast path
    and complex goals to the full cognitive cycle.

11. **Persona system.**
    Wire `PersonaManager` so the agent can adopt different personas
    (researcher, code reviewer, etc.) via config or CLI flag.

12. **Grimoire prompt registry by default.**
    Replace f-string prompts with grimoire spell templates. Config-gated
    today; could be default-on with a built-in spell pack.

13. **Provider native search routing.**
    When a model card advertises `capabilities.web_search`, route
    `web_search` tool calls to the provider's native search (Google
    Grounding, xAI live_search) instead of the external search provider.

---

## 6. Environment & conventions

### Venv

```
source /media/araray/emrys/venvs/wairu_ecosystem_3.13.13/bin/activate
cd /av/data/repos/wairu
```

All repos (`wairu`, `llmcore`, `semantiscan`, `grimoire`, `confy`) are
installed in editable mode in this venv. Do NOT create per-repo venvs.

### Running tests

```
python -m pytest tests/ -q          # full suite
python -m pytest tests/unit/ -q     # unit only
ruff check src/ tests/              # lint
```

### Committing

All work goes on branch `av/26-july_improvements`. Commit with
descriptive `feat(…)` / `fix(…)` / `docs(…)` prefixes. Commit frequently
to save progress.

### Code conventions

- `from __future__ import annotations` at top of every new file
- Ruff config in `pyproject.toml`: `select = ["E","W","F","I","C","B","A","RUF","ASYNC"]`, `line-length = 100`
- Plugin pattern: inherit `WairuPlugin`, implement `initialize()`, use `@tool` decorator
- Tools return dicts with either result keys or `{"error": "…"}`
- Read-only tools: `risk_level="low"`; mutating tools: `risk_level="medium"`, `requires_approval=True`
- Async test fixtures with `pytest-asyncio` (mode = `auto` in `pyproject.toml`)

### Adding a new builtin plugin

1. Create `src/wairu/plugins/builtin/<name>.py`
2. Inherit `WairuPlugin`, set `name`/`version`/`description`/`tags`
3. Implement `initialize()` and `@tool`-decorated methods
4. Add to `BUILTIN_PLUGINS` in `src/wairu/plugins/builtin/__init__.py`
5. If the plugin needs LLMCore, add `set_llmcore(self, llmcore)` — the session calls it automatically
6. Write tests in `tests/unit/test_<name>_plugin.py`
7. Update the system prompt tool-selection section in `sessions/manager.py` if the tool changes the agent's workflow

---

## 7. Reference documents

| Document | Location | Relevance |
|----------|----------|-----------|
| Diagnostic Report | `docs/wairu/v0.10-current/DIAGNOSTIC_REPORT.md` (external: `/av/data/repos/docs/wairu/…`) | P0–P5 issues, priority order |
| Deep Research Plan | `docs/wairu/WAIRU_DEEP_RESEARCH_PLAN.md` (external) | Full research architecture, gap analysis |
| Ecosystem Assessment | `docs/wairu/WAIRU_ECOSYSTEM_ASSESSMENT.md` (external) | Feature matrix across all 5 projects |
| Unified Ecosystem Spec | `docs/wairu/v0.10-current/UNIFIED_ECOSYSTEM_SPECIFICATION.md` (external) | 357K-char full spec |
| Execution Engine Plan | `docs/wairu/v0.10-current/EXECUTION_ENGINE_INTEGRATION_PLAN.md` (external) | Darwin integration plan |
| README | `README.md` | User-facing docs |
| USAGE | `USAGE.md` | Detailed usage guide |

External docs live under `/av/data/repos/docs/wairu/` and
`/av/data/repos/docs/organized/wairu/`.

---

## 8. Commit history on this branch

```
8ba5c12 feat(plugins): add todos + memory plugins, edit_file multi-hunk tool, fix research --output
10af4f1 feat(cli): add `wairu research` command for deep-research mode
1af5094 feat(plugins): add files + web plugins, fix llmcore injection wiring
0290bc4 Merge pull request #1 from araray/av/improvements_june-2026  (branch base)
```

---

## 9. Quick-start checklist for resuming work

```
1. source /media/araray/emrys/venvs/wairu_ecosystem_3.13.13/bin/activate
2. cd /av/data/repos/wairu
3. git checkout av/26-july_improvements
4. git log --oneline -5                      # see where we are
5. python -m pytest tests/ -q                 # confirm green baseline
6. Pick an item from §5 (Prioritized next steps)
7. Read the relevant files listed in §2 (Key files)
8. Implement, test, ruff, commit
```

---

## 10. Reference repos

llmcore in /av/data/repos/llmcore
semantiscan in /av/data/repos/semantiscan
grimoire in /av/data/repos/grimoire
confy in /av/data/repos/confy
wairu in /av/data/repos/wairu

Confy is solely for configuration management and it is used by many other projects and users elsewhere, so changes to it need to be properly planned and make a lot of sense.

Semantiscan is the RAG and memory system.

llmcore is the provider-agnostic for llm resources and other resources like data/storage, network, providers, search apis, orchestration, abstractions and cognitive for agents, swarm capabilities, observability, tracing, etc.

grimoire is our tool to manage prompts, system prompts, recipes, skills, personas/profiles, etc.

wairu is the agent itself.

---

## 11. Documentations

Lots of ideas and improvements have already been implemented and some documents are found in /av/data/repos/docs/{llmcore,wairu,semantiscan,grimoire,confy,organized,to_be_organized} dirs. The organization in these directories is awful and file names may mean nothing, so grep is your friend there. Some ideas were discarded, some were not yet implemented, etc. Your task is also organize this mess so we have a clear design and spec for all these systems.

Other documentation may be found in each app's repos in their own docs/ dir.
