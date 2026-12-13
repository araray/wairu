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

Wairu is a coding agent for your terminal. You can chat with it
interactively, run one headless turn from a script or CI job, or connect it
to an editor or another agent. It calls tools natively, asks for approval
before gated actions, and records turns so you can inspect and resume
interrupted work.

[llmcore](https://github.com/araray/llmcore) is the required backbone. It
provides provider adapters, routing, storage, spending guards and the Darwin
cognitive cycle. [semantiscan](https://github.com/araray/semantiscan)
(retrieval and memory), [grimoire](https://github.com/araray/grimoire) (typed
skills and workflows) and confy (layered configuration) complete the
ecosystem.

## Wairu and Wairu NEXT

Wairu installs two commands that run the same program with different default
profiles.

| Command | Defaults |
|---|---|
| `wairu` | Uses the defaults from your profile. |
| `wairu-next` | Defaults to recorded Lite turns in the interactive terminal, with scoped workspace instructions, batched reads and AVUI on a TTY. Without the `avui` package, it falls back to the classic terminal. Use `--record-turn` to record a headless turn. |

Examples below use `wairu-next`. See
[CLI reference: entry points](docs/reference/cli.md#entry-points).

## What it does

- **Interactive terminal** (`wairu-next run`): streaming chat with tool
  approvals, slash commands, queued follow-ups and steering. It uses AVUI,
  Textual or the classic terminal.
- **Headless turns** (`wairu-next -p`): one turn per process with `text`,
  `json` or versioned `jsonl` output and
  [documented exit codes](docs/reference/headless-output.md#exit-codes).
- **Recorded turns and recovery**: inspect, resume, pause, steer or archive
  saved work with `wairu-next turn …`. A provider request is sent again only
  after you authorize it.
- **Guards**: approval policies, workspace budgets, required shell checks
  (`--require-check`), JSON Schema answers (`--response-schema`) and loop
  stops for repeated tool work.
- **Evidence**: context previews, usage and tool receipts, private traces
  (`wairu-next trace`), and a workspace code index (`wairu-next index`).
- **Multi-model review** *(experimental)*: read-only reviewer swarms
  (`swarm`) and voting councils (`council`). Swarm findings and cited passages
  can be passed to a council as pinned evidence.
- **Integrations**: ACP editor agent (`acp`), MCP client and server (`mcp`),
  a local companion host (`host`, `web`), Git worktree assignments
  (`worktree`) and Grimoire workflows (`workflow`).
- **Opt-in extras**: the Darwin engine, `fly` autonomous goals, `research`
  with cited reports, long-term memory, personas, skills, multimodal I/O
  and moderation.

The [feature status table](docs/MANUAL.md#9-feature-status) shows which
features are core, conditional, experimental or opt-in.

<p align="center">
  <img src="docs/diagrams/entry-points-runtime.svg"
       alt="The terminal, headless CLI and ACP editor share the recorded Lite loop. llmcore delivers model requests, Wairu handles tool approvals and execution, and the private journal preserves committed evidence."
       width="900">
</p>

The terminal, headless CLI and ACP editor can use the recorded Lite loop.
The companion host inspects and controls recorded work, and the MCP server
exposes selected tools to other agents. Use `--engine darwin` on commands
that offer engine selection.

## Quickstart

The released version is on PyPI. It needs Python 3.11 or newer:

```sh
python -m pip install wairu "namandu-llmcore[openai]"
wairu --version
```

Each provider's SDK is an extra of `namandu-llmcore`; `openai` is the one
used in the examples below.

To work from the `main` branches instead, use the installer script. On
Windows, run this from PowerShell with Python 3.11 or newer and Git
available. If your GitHub access uses SSH, pass `--ssh`.

```powershell
py -3.11 .\scripts\install_next.py "C:\Dev\Wairu"
& "C:\Dev\Wairu\.venv\Scripts\wairu-next.exe" --version
```

The script clones the `main` branches of Wairu, Confy, Grimoire, and llmcore
from GitHub. It installs all four checkouts in editable mode in the
destination's `.venv`. Run it again to fast-forward existing checkouts and
refresh the environment. A clean Wairu checkout on the retired NEXT branch
moves to `main` when its commits are already included there. The
`openai` extra supplies the SDK used by OpenAI, DeepSeek, and Kimi. Pass
`--llmcore-extras openai,anthropic` to include Anthropic or
`--llmcore-extras=` for a base install.

The installer checks the runtime APIs used by recorded turns, research,
and personas before it prints the launcher path. If a branch is too
old, the installer lists the missing capabilities. Use `--help` for the
per-repository branch options. Some qualified and published checkouts
report the same package versions, so the installer checks the actual
capabilities. Use the pinned preview while the GitHub branches lack
these APIs. [Build the pinned preview](deploy/README.md#install-the-pinned-preview)
[Windows preview setup](deploy/README.md#windows-pinned-preview)

**1. Use an existing virtual environment.** In this workspace, use
`/av/venvs/wairu`. On other machines, choose a dedicated venv you already
have.

```sh
WAIRU_VENV=/av/venvs/wairu          # or your own dedicated venv
"$WAIRU_VENV/bin/python" -m pip install -e .   # from this checkout, if not yet installed
. "$WAIRU_VENV/bin/activate"
```

For the pinned NEXT preview with AVUI, guarded llmcore and indexed evidence,
use the [preview bundle](deploy/README.md#install-the-pinned-preview).

**2. Inspect the current configuration.** This command runs locally
without a model call.

```sh
wairu-next status
```

**3. Connect a provider.** Keys come from the environment, the system
keyring or a dotenv entry you name. Replace the placeholder with your
provider's key for this shell.

```sh
export DEEPSEEK_API_KEY='YOUR_KEY_HERE'
wairu-next status --check-provider deepseek --check-chat
```

Without a key, the shipped default provider is local `ollama`.

**4. Run a turn.** Routes use `INSTANCE:MODEL`. The model ID can include
slashes, as in `openrouter:z-ai/glm-5.3-flash`.

```sh
# Headless and read-only: deny-all removes gated tools such as edits and shell
wairu-next -p "Summarize each package under src/ in one line." \
  --model deepseek:deepseek-chat --permission-mode deny-all

# Machine-readable progress for scripts and agents
wairu-next -p "Find the TODOs in this repo" \
  --model deepseek:deepseek-chat --permission-mode deny-all --output-format jsonl

# Interactive terminal (/help, /model, /tools, /quit)
wairu-next run --model deepseek:deepseek-chat
```

For the full walkthrough, see [Getting started](docs/guides/getting-started.md).

## Integrate and deploy

| Goal | Start here |
|---|---|
| Scripts and CI | [Automate Wairu](docs/guides/headless-automation.md), [headless output and exit codes](docs/reference/headless-output.md) |
| Supervise Wairu from another agent | [AI agent operating guide](docs/AGENT_GUIDE.md) |
| Editors (ACP) | [ACP editors](docs/guides/editor-acp.md) |
| Python clients and the companion host | [Python and integration API](docs/reference/python-api.md) |
| MCP servers, skills, personas, hooks | [Customize Wairu](docs/guides/customize.md) |
| Pinned preview and the systemd service | [deploy/README.md](deploy/README.md) |

## Documentation

- [Documentation index](docs/README.md): every guide and reference, by task
- [Manual](docs/MANUAL.md): how Wairu works, in nine short sections
- [Getting started](docs/guides/getting-started.md): install, connect a provider, run a first task
- [Cheat sheet](docs/CHEATSHEET.md): one page of commands, flags and exit codes
- [AI agent guide](docs/AGENT_GUIDE.md): safe automation patterns for agents
- [CLI command reference](docs/reference/cli.md) and
  [configuration reference](docs/reference/configuration.md)
- [Python and integration API reference](docs/reference/python-api.md)
- [USAGE.md](USAGE.md): long-form reference for every feature

For the exact options of any command, run `wairu-next COMMAND --help`.

## Development

Use an existing dedicated venv. In this workspace, that is `/av/venvs/wairu`.

```sh
WAIRU_VENV=/av/venvs/wairu
"$WAIRU_VENV/bin/python" -m pip install -e ".[dev]"

"$WAIRU_VENV/bin/pytest" tests/                  # run the suite
"$WAIRU_VENV/bin/pytest" tests/ --cov=wairu      # with coverage
"$WAIRU_VENV/bin/ruff" check src/ tests/         # lint (must be clean)
"$WAIRU_VENV/bin/mypy" src/wairu                 # type check
```

Live-provider and sandbox end-to-end tests are behind opt-in markers
(`live_llm`, `sandbox_e2e`) and do not run by default.

Requirements: Python 3.11+, namandu-llmcore >= 0.55.0, typer >= 0.12,
rich >= 14.3, prompt_toolkit >= 3.0 and pydantic >= 2.0. Source:
<https://github.com/araray/wairu>.

## License

MIT License. See [LICENSE](LICENSE) for details.
