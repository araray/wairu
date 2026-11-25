<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/branding/logo_dark_wairu.png">
    <img src="assets/branding/logo_light_wairu.png" alt="wairu" width="720">
  </picture>
</p>

# Wairu

**Agentic CLI for AI-assisted development**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Wairu is a command-line agent that pairs a streaming interactive REPL with an
autonomous "fly" mode, native tool calling with human-in-the-loop approval, and
a headless one-shot mode for scripting and CI. It is the CLI face of a five-repo
ecosystem: [llmcore](https://github.com/araray/llmcore) (providers, storage,
sandbox, and the Darwin cognitive cycle) is the required backbone, with optional
integrations for [semantiscan](https://github.com/araray/semantiscan)
(retrieval + long-term memory), [grimoire](https://github.com/araray/grimoire)
(typed skill/tool contracts), and confy (layered configuration).

## Highlights

- **Interactive REPL** (`wairu run`) — conversational agent with streaming
  output, native tool calling, interactive approval prompts, session resume,
  and a rich slash-command set (`/help`, `/tools`, `/cost`, `/undo`,
  `/persona`, `/memory`, `/skills`, `/resume`, and more).
- **Autonomous mode** (`wairu fly`) — goal-driven execution with resource
  constraints (iterations / cost / wall-clock), checkpoint/resume, and
  transcript export.
- **Headless / scripting mode** (`wairu -p`) — one agentic turn, no UI, plain
  text or JSON on stdout, with a non-interactive tool-approval policy. Built
  for shell pipelines and CI.
- **MCP client and server** — consume any Model Context Protocol server's tools
  (`wairu mcp add …`) and expose wairu's own tools to other agents
  (`wairu mcp serve`).
- **Deep research** (`wairu research`) — a research-tuned preset with a deduped
  citation ledger, opt-in per-run document ingestion, a claim-verification
  pass, and cited-report export (`--output report.md`). Imported passages carry
  source and excerpt digests and page numbers when available. Fresh searches
  withhold passages from changed local originals and identify downloaded copies
  as captures. Claim verification uses a bounded model assessment over fetched
  web text or verified imported passages. Wairu checks each quoted span and
  reports supported, contradicted, or insufficient evidence.
- **Long-term memory** (opt-in) — cross-session episodic/semantic memory backed
  by semantiscan, recalled into context before each turn.
- **Personas & skills** (opt-in) — named prompt/model/toolset bundles (F7) and
  Grimoire runes/rituals surfaced as skills and recipes (F8).
- **Multimodal I/O** — attach images to a prompt for vision models; OCR,
  transcription, and (approval-gated) image / speech generation.
- **Subagents** — delegate a scoped subtask, or fan a list out in parallel, to
  isolated child agents (`task` / `batch_task` tools).
- **Content moderation** (opt-in) — a two-stage input/output gateway on the
  tool dispatcher.
- **Two execution engines** — a default lite `chat()` loop and an opt-in Darwin
  8-phase cognitive engine with a streaming loop (`--engine darwin`).

Every capability beyond the core REPL/fly loop is **off or conservative by
default**; you opt in per run, per session, or in config. See
[USAGE.md](USAGE.md) for the full reference and
[docs/IMPROVEMENT_PLAN_2026-07.md](docs/IMPROVEMENT_PLAN_2026-07.md) for the
capability roadmap (workstreams F1–F12).

## Installation

```bash
# From source (development install)
pip install -e .

# With optional extras
pip install -e ".[rag]"     # semantiscan-backed memory / retrieval
pip install -e ".[research]" # PDF, EPUB and HTML ingestion for research mode
pip install -e ".[mcp]"     # MCP client + server (mcp SDK)
pip install -e ".[all]"     # everything, including dev tooling
```

Requires Python 3.11+ and `llmcore>=0.52.0`.

For the Wairu NEXT trial with AVUI, versioned roles, guarded model calls,
and indexed evidence, use the [pinned preview bundle](deploy/README.md#install-the-pinned-preview).

## Quick start

Wairu talks to whatever LLM provider you configure. API keys are read from
environment variables — never hardcode them. This example uses the remote
DeepSeek provider:

```bash
# Provide your key via the environment (or load it from a .env file)
export DEEPSEEK_API_KEY=sk-...

# One-shot headless turn (great for trying it out or scripting)
wairu -p "List the Python files in src/ and summarize what each does" \
  --provider deepseek --model deepseek-chat

# Machine-readable output for pipelines
wairu -p "Find the TODOs in this repo" \
  --provider deepseek --model deepseek-chat \
  --output-format json

# Let the agent actually run tools without a human to approve (CI / sandboxes)
wairu -p "Run the test suite and report failures" \
  --provider deepseek --model deepseek-chat \
  --permission-mode approve-all
```

Interactive session:

```bash
wairu run --provider deepseek --model deepseek-chat
# then chat naturally; use /help to list slash commands, /tools to see tools,
# /quit to exit.
```

Use `/provider` to select a configured provider and `/model` to choose a
provider, model, and reasoning effort. `/provider add` guides you through
adding an OpenAI-compatible endpoint and selecting it. Wairu reads API keys
through a hidden prompt. [Provider setup](docs/PROVIDER_SETUP.md)

In the AVUI terminal, press Enter during a chat turn to queue a separate
follow-up. `/queue` lists waiting prompts and their controls. Recorded Lite
sessions keep their follow-ups across restarts. Use `/steer TEXT` to guide
the next model step of the active recorded Lite turn.

Enter `/tasks` or `/task` to see this conversation's jobs and swarm batches.
In AVUI, Enter opens live job output or a swarm roster that updates while the
batch runs. Select an individual worker to read its result. Press `s` for job
stderr, `c` to stop the selected worker, `m` to message a worker with an
open inbox, `t` to retry an eligible worker, `r` to refresh, and Esc to go back.
Actions stay tied to the selected worker and generation. Wairu asks before
retrying an unconfirmed provider request. From a second terminal, inspect with
`wairu swarm address WORKER --parent ID`
and submit `wairu swarm stop-worker WORKER --parent ID --target BATCH/MEMBER --generation N`.

Autonomous goal:

```bash
wairu fly "Add missing docstrings to src/wairu/plugins/" \
  --provider deepseek --model deepseek-chat \
  --max-iterations 15 --max-cost 2.0
```

> The shipped `default_provider` is `ollama` (local, no key). Set your own
> provider/model in `~/.config/wairu/config.toml` (`wairu init`) or pass
> `--provider` / `--model` per invocation. Any llmcore-supported provider works
> (anthropic, openai, google, deepseek, openrouter, mistral, xai, ollama, …).

## Commands at a glance

| Command | Purpose |
|---------|---------|
| `wairu run` | Interactive streaming REPL (default when no command is given) |
| `wairu fly "<goal>"` | Autonomous goal-driven execution |
| `wairu research "<topic>"` | Deep-research preset (citations + cited report) |
| `wairu -p "<prompt>"` | Headless one-shot turn (text or JSON) |
| `wairu goal <action>` | Manage persistent goals |
| `wairu mcp <action>` | Manage MCP servers; serve wairu's own tools |
| `wairu status` | Show configuration, providers, storage, sessions |
| `wairu config <action>` | Inspect / edit / validate configuration |
| `wairu plugin <action>` | List and toggle plugins |
| `wairu daemon <action>` | Background 24/7 autonomous operation |
| `wairu init` | Create `~/.config/wairu/config.toml` (+ `WAIRU.md`) |

Global flags (before any subcommand): `--version/-v`, `--config/-c`,
`--verbose/-V`, `--debug`, and the headless set `--print/-p`,
`--output-format`, `--allowed-tools`, `--permission-mode`, `--image`,
`--provider`, `--model`. Full details in [USAGE.md](USAGE.md).

## Configuration

Wairu uses a layered TOML configuration. Resolution order (later wins): package
defaults → `~/.config/wairu/config.toml` → `--config`/`$WAIRU_CONFIG` file. Run
`wairu init` to generate a fully-commented starter config, then edit it.

```bash
wairu init              # write ~/.config/wairu/config.toml (+ WAIRU.md if in a project)
wairu config show       # effective config with source annotations
wairu config path       # where configs are read from
```

API keys always come from environment variables, e.g.:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...
export DEEPSEEK_API_KEY=sk-...
export OPENROUTER_API_KEY=sk-or-...
```

Every configurable behavior lives under a `[wairu.*]` section (autonomous,
darwin, context, resilience, protocol, moderation, budget, project, hooks,
router, model_tiers, grimoire, persona, memory, semantiscan, mcp, research,
plugins.*, daemon, solver, transcript). See the
[configuration reference in USAGE.md](USAGE.md#configuration-reference).

## Architecture

Wairu is a thin, opinionated CLI over llmcore's cognitive infrastructure:

```
┌──────────────────────────────────────────────────────────────┐
│                          Wairu CLI                           │
│  run · fly · research · -p (headless) · mcp · daemon · …      │
│  ── tool dispatcher (HITL approval, moderation, hooks) ──     │
│  ── plugins: shell files web semantiscan todos memory        │
│               media subagents research + MCP bridge ──        │
└───────────────┬──────────────────────────────────────────────┘
                │
   ┌────────────┴───────────┐   ┌──────────────┐   ┌───────────┐
   │        llmcore         │   │ semantiscan  │   │ grimoire  │
   │ providers · storage ·  │   │ retrieval +  │   │ typed     │
   │ sandbox · Darwin       │   │ long-term    │   │ skill/    │
   │ 8-phase cognitive cycle│   │ memory       │   │ tool runes│
   └────────────────────────┘   └──────────────┘   └───────────┘
```

- **llmcore** (required): provider abstraction, session/vector storage, code
  sandbox, and the Darwin cognitive cycle
  (PERCEIVE→PLAN→THINK→VALIDATE→ACT→OBSERVE→REFLECT→UPDATE).
- **semantiscan** (optional, `[rag]` extra): retrieval strategies and the
  four-tier memory store behind long-term memory.
- **grimoire** (optional): typed tool/skill contracts (runes) and recipes
  (rituals).

Ask `wairu index search 'what transitively imports src/store.ts?'` to trace live
source dependencies without building an index. JavaScript and TypeScript use
static imports and re-exports with explicit relative filenames. They can cross
between JavaScript and TypeScript files. The graph skips `node_modules` and
reports unresolved relative specifiers, including extensionless imports and
TypeScript extension substitutions. CommonJS calls, dynamic imports and package
aliases are outside this graph. Save source-verified edges with `--receipt FILE`.

Ranked working-tree searches check up to three candidates per requested hit
so stale or missing files can yield to lower-ranked current excerpts. Each hit
includes `next_read` arguments for reopening the same revision with
`read_file_lines`. The original candidate rank stays visible when earlier
candidates are withheld. `verification_candidate_limit` means the search
exhausted its candidate window before filling the requested result count.

In Lite turns, code synthesis and query rewriting use the provider and model
that requested the tool. Recorded turns retain those chat usage receipts for
`/usage`. Budgeted turns use live or keyword code search for evidence and
leave the synthesis to the budgeted parent model.

With `[wairu.research] ingest = true`, add `--evidence-output evidence.json`
to `wairu research "TOPIC" --output report.md` to preserve imported passages
after the run's temporary index is deleted. The receipt is private and
includes exact excerpts, document and excerpt digests, page ranges when
available, and references from the report's claim verification table.

```bash
wairu verify-research evidence.json --expect "$RECEIPT_SHA256" --source "$DOCUMENT_SHA256=copy.pdf"
```

Repeat `--source` for other original documents. Verification checks the
archived excerpts and the bytes of each supplied file. Page ranges are
recorded at extraction time. The offline verifier reads the documents as
bytes and uses the stored page ranges without running extraction again.

## Development

```bash
git clone https://github.com/araray/wairu.git
cd wairu
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest tests/                      # run the suite
pytest tests/ --cov=wairu          # with coverage
ruff check src/ tests/             # lint (must be clean)
mypy src/wairu                     # type check
```

Live-provider and sandbox end-to-end tests are gated behind opt-in markers
(`live_llm`, `sandbox_e2e`) and are not run by default.

## Requirements

- Python 3.11+
- llmcore >= 0.52.0
- typer >= 0.12, rich >= 14.3, prompt_toolkit >= 3.0, pydantic >= 2.0

## See also

- [USAGE.md](USAGE.md) — full command, slash-command, tool, and config reference
- [docs/IMPROVEMENT_PLAN_2026-07.md](docs/IMPROVEMENT_PLAN_2026-07.md) — the
  master plan and capability roadmap (F1–F12)

## License

MIT License — see [LICENSE](LICENSE) for details.
