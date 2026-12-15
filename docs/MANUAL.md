# Wairu manual

Each section links to the guide or reference for that part of Wairu.

1. [What Wairu is](#1-what-wairu-is)
2. [Surfaces: pick how you drive it](#2-surfaces-pick-how-you-drive-it)
3. [Engines and the tool loop](#3-engines-and-the-tool-loop)
4. [Recording, sessions and recovery](#4-recording-sessions-and-recovery)
5. [Safety: approvals, budgets, checks](#5-safety-approvals-budgets-checks)
6. [Multi-model work: Swarm and Council](#6-multi-model-work-swarm-and-council)
7. [Evidence: context, usage, traces](#7-evidence-context-usage-traces)
8. [Configuration and extension](#8-configuration-and-extension)
9. [Feature status](#9-feature-status)

## 1. What Wairu is

Wairu is a general-purpose agent harness. Software development is its
main focus. You can also use it to investigate a question, compare sources,
run a repeatable workflow or moderate a discussion. It sends your request and the
permitted tool catalog to a model through [llmcore](https://github.com/araray/llmcore),
runs the tools the model asks for (subject to approval), feeds results back,
and repeats until the model answers or a limit is reached.

![Wairu architecture. Terminal, headless CLI and ACP feed the recorded Lite loop, which uses the tool and approval dispatcher, the private journal and llmcore model requests.](diagrams/entry-points-runtime.svg)

The recorded Lite loop is available from the terminal, headless CLI and ACP
editor. It dispatches approved tools, records activity in the workspace
journal and uses llmcore for model requests. The companion host reads and
controls recorded work. The MCP server exposes selected Wairu tools to
other clients. Darwin is available on the surfaces that offer engine selection.

## 2. Surfaces: pick how you drive it

| You are | Use | Starts with |
|---|---|---|
| A person in a terminal | Interactive terminal (AVUI, Textual or classic) | `wairu-next` or `wairu-next run` |
| A script or CI job | Headless one-shot turn | `wairu-next -p "…" --output-format json` |
| An agent supervising Wairu | Headless JSONL + `turn` commands | [AI agent guide](AGENT_GUIDE.md) |
| An editor user | ACP agent (conditional) | `wairu-next acp` — [guide](guides/editor-acp.md) |
| A local tool or dashboard | Companion host | `wairu host`, `wairu.host.client` — [API](reference/python-api.md) |
| Another agent wanting Wairu's tools | MCP server (conditional) | `wairu mcp serve` |
| A long-running goal | Fly / daemon | `wairu-next fly "GOAL"`, `wairu daemon` |

`wairu` and `wairu-next` are the same program. `wairu-next` changes defaults:
recorded Lite turns, scoped workspace instructions, batched reads, and AVUI on
a TTY. See [CLI reference](reference/cli.md#entry-points).

## 3. Engines and the tool loop

- **Lite** (default): Wairu's own loop over llmcore chat. In the `coding`
  tool loop, each step can call tools until `max_tool_rounds` (default 5);
  the last request has tools disabled so the model must answer.
- **Darwin** (`--engine darwin`): llmcore's 8-phase cognitive cycle. Opt-in.
  Recorded resume and saved routes use Lite.
- **auto**: try Darwin, fall back to Lite.

Loop guards stop wasted work: repeated identical failures or unchanged reads
end tool use with a `tool_stop` reason (headless exit 6), and malformed tool
proposals end with exit 7.

## 4. Recording, sessions and recovery

A **recorded turn** stores its requests, proposals, approvals and settled
outcomes under `$XDG_DATA_HOME/wairu/journal`. Interactive turns belong to
**conversations**. Headless recording also works for standalone turns. Use
`turn recovery` to inspect interrupted work, then continue from the saved
boundary, authorize an eligible provider resend, or archive as appropriate.
[Recover, approve and steer](guides/recover-a-turn.md)

## 5. Safety: approvals, budgets, checks

| Control | Interactive | Headless |
|---|---|---|
| Gated tools (edits, shell, MCP) | Prompt per call; `/permission` for scoped grants | `--permission-mode`, `--allowed-tools`, or `--review-tools` |
| Persona tool allowlist | `--persona`, `/persona` | same profile |
| Spending ceiling | `--budget ID` | `--budget ID` |
| Proof of completion | `/verify`, `--require-check` | `--require-check "CMD"` (exit 9 if unmet) |
| Answer shape | `/schema FILE` | `--response-schema FILE` (exit 4 if invalid) |

## 6. Multi-model work: Swarm and Council

**Swarm** fans independent read-only reviewers over assignments and saves
their reports with read receipts. **Council** asks named model seats to vote on
options and seals a memo that preserves dissent. Swarm findings and cited
passages can be handed to a council as pinned evidence. Both are
experimental. Guide: [Swarm and Council](guides/swarm-and-council.md).

## 7. Evidence: context, usage, traces

Preview a request before sending (`/context`, `--preview-context`), read
usage and tool receipts from the journal (`turn usage`, `turn tools`), and
opt into private trace captures for timing and context comparison
(`--trace-file`, `--trace-dir`). Guide:
[Inspect context and traces](guides/inspect-context-and-traces.md).

## 8. Configuration and extension

Layered TOML: packaged defaults → `~/.config/wairu/config.toml` →
`--config` / `WAIRU_CONFIG`. Keys come from the environment, the keyring, or
an explicitly named dotenv entry. Extend with `WAIRU.md`, skills, personas,
MCP servers and hooks. See [Configuration](reference/configuration.md),
[Providers and secrets](guides/providers-and-secrets.md),
[Customize](guides/customize.md).

## 9. Feature status

| Area | Status on this branch |
|---|---|
| Interactive terminal, headless `-p`, recorded Lite turns, recovery | Core |
| JSON / JSONL output v1, exit codes | Core, versioned |
| `wairu-next` defaults | NEXT preview profile |
| AVUI terminal | Conditional (`avui` package, pinned preview) |
| ACP (`wairu acp`), MCP (`wairu mcp`) | Conditional (extras) |
| Swarm, Council, budgets, workflows, worktrees, goal runs | Experimental |
| Darwin engine, fly, daemon, research | Opt-in |
| Memory, retrieval, indexed evidence | Conditional (extras + config) |

Plans and design notes under [`docs/`](README.md) describe direction, not
shipped behavior. If a plan and `--help` disagree, trust `--help`.
