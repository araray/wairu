# Getting started

Install Wairu, connect a provider, and run your first task from a project
checkout.

## 1. Install

### Release or linked source checkouts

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
these APIs. [Build the pinned preview](../../deploy/README.md#install-the-pinned-preview)
[Windows preview setup](../../deploy/README.md#windows-pinned-preview)

### From an existing checkout

Use the virtual environment you already have for Wairu. In the shared
development workspace it is `/av/venvs/wairu`. Elsewhere, set
`WAIRU_VENV` to a dedicated environment on your machine and create it with
`python3.11 -m venv "$WAIRU_VENV"` if needed.

```sh
# From a Wairu source checkout
WAIRU_VENV=/av/venvs/wairu    # set this to your existing environment
"$WAIRU_VENV/bin/python" -m pip install -e .
. "$WAIRU_VENV/bin/activate"
```

Optional extras (combine as needed, e.g. `pip install -e ".[mcp,acp]"`):

| Extra | Adds |
|---|---|
| `mcp` | MCP client servers and `wairu mcp serve` |
| `acp` | `wairu acp` for ACP editors |
| `tui` | Textual full-screen client |
| `rag`, `index-evidence`, `research` | Semantiscan retrieval, indexed evidence, document ingestion |
| `all` | Common extras and dev tooling. Add `index-evidence` for indexed evidence. |

Requires Python 3.11+. llmcore (`namandu-llmcore>=0.55.0`), confy
(`namandu-confy`) and grimoire (`namandu-grimoire`) are installed
as dependencies. The AVUI terminal comes from a separate `avui` package that
ships in the [pinned preview bundle](../../deploy/README.md#install-the-pinned-preview);
without it Wairu uses the classic terminal.

Check the install:

```sh
wairu-next --version
wairu-next status
```

## 2. Connect a provider

Use a provider you have access to. Set its environment variable through
your secret manager or use the hidden keyring prompt below. Keep secrets
out of the command line, profile and shell history. Skip `auth add` if
the provider is already configured.

```sh
wairu-next auth add deepseek

# Confirm Wairu sees it, then make one bounded test call.
wairu-next auth list deepseek
wairu-next status --check-provider deepseek --check-chat
```

The shipped default provider is local `ollama` at
`http://localhost:11434`. For any OpenAI-compatible gateway, run `/provider
add` inside the terminal. Details: [Providers and secrets](providers-and-secrets.md).

## 3. First headless task (one turn, then exit)

```sh
wairu-next -p "List the Python packages under src/ and summarize each in one line." \
  --model deepseek:deepseek-chat --permission-mode deny-all
```

`--model INSTANCE:MODEL` selects the configured provider instance and the
exact model in one value. `deny-all` removes approval-gated tools (edits,
shell) from the catalog; ungated readers stay available. Add
`--output-format json` to get a single JSON object you can pipe into `jq`.

## 4. First interactive session

```sh
wairu-next run --model deepseek:deepseek-chat
```

Useful first commands inside the terminal:

| Type | To |
|---|---|
| `/help` | List commands |
| `/model` | Pick provider, model and reasoning effort |
| `/tools` | See which tools the model may call |
| `/status` | Route, tool limits, recording state |
| `/quit` | Exit |

When the model asks to run a gated tool (edits, shell), you approve or deny
it inline. `wairu-next` records each Lite turn, so an interrupted turn can be
reopened later with `wairu-next run --continue`.

## 5. Where to go next

| I want to… | Read |
|---|---|
| Fix a small bug under supervision | [Verify a change](verified-fix.md) |
| Explore the terminal | [A first session](terminal.md) |
| Script Wairu or use it in CI | [Automate Wairu](headless-automation.md) |
| Reopen interrupted or stuck work | [Recover a turn](recover-a-turn.md) |
| Get several models to review a change | [Swarm and Council](swarm-and-council.md) |
| See what the model was sent | [Inspect context and traces](inspect-context-and-traces.md) |
| Use Wairu inside an editor | [ACP editors](editor-acp.md) |
| Add skills, personas, MCP servers | [Customize Wairu](customize.md) |
| Look up a flag | [CLI reference](../reference/cli.md) · [Cheat sheet](../CHEATSHEET.md) |
