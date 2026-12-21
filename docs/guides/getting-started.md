# Getting started

[Documentation](../README.md) · [FAQ](../FAQ.md) · [Terminal walkthrough](terminal.md)

In this walkthrough you will inspect a request locally, ask a model to
trace a policy through source and tests, then find the evidence after the
terminal closes. Use a checkout you may share with the chosen provider.

**Prefer a discussion?** Try the [library voting lab](https://x-y.dev/projects/wairu/lab/)
without installing anything. For a complete exercise with your own
models, follow [Six more hours](research-and-deliberation.md).

## 1. Install

### Release or linked source checkouts

Use Python 3.11 or newer. For a fresh POSIX environment, run
`python3 -m venv ~/.venvs/wairu` and `. ~/.venvs/wairu/bin/activate`.
On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`
in PowerShell. In the active environment install the release from PyPI.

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
& "C:\Dev\Wairu\.venv\Scripts\wairu.exe" --version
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

If you have cloned the repository, activate a dedicated environment.
From the repository root, install the source and the SDK for this exercise.

```sh
python -m pip install -e . "namandu-llmcore[openai]"
python -m pip check
```

Optional extras (combine as needed, e.g. `pip install -e ".[mcp,acp]"`):

| Extra | Adds |
|---|---|
| `mcp` | MCP client servers and `wairu mcp serve` |
| `acp` | `wairu acp` for ACP editors |
| `tui` | Textual full-screen client |
| `next` | AVUI and the four Wairu NEXT views |
| `rag`, `index-evidence`, `research` | Semantiscan retrieval, indexed evidence, document ingestion |
| `all` | Common extras and dev tooling. Add `index-evidence` for indexed evidence. |

Requires Python 3.11+. llmcore (`namandu-llmcore>=0.57.0`), confy
(`namandu-confy`) and grimoire (`namandu-grimoire`) are installed
as dependencies. The AVUI terminal comes from a separate `avui` package that
ships in the [pinned preview bundle](../../deploy/README.md#install-the-pinned-preview);
use `wairu run --no-tui` to select the classic terminal explicitly.

Check the install:

```sh
wairu --version
wairu status
```

### Install the four NEXT views

For the published package, use an active Python 3.11+ virtual environment.

```sh
python -m pip install "wairu[next]==0.5.0"
wairu-next --version
wairu-next
```

The `next` extra brings in [AVUI](https://pypi.org/project/avui/).
Press Alt+V to choose a view. The ordinary `wairu` entry point stays available.

For a source installation, use a Wairu checkout with Python 3.11 or later, Git and access to the selected repositories. The installer uses an isolated environment in the destination. Add `--with-avui` when creating or refreshing the checkout to include the terminal. It installs the Python project in `avui/python`. The default four-repository install remains available for a lightweight setup.

```sh
python scripts/install_next.py --with-avui "$HOME/dev/wairu-next"
. "$HOME/dev/wairu-next/.venv/bin/activate"
python -m wairu.preview_check --editable --avui
wairu-next
```

On Windows, use the launcher inside the destination.

```powershell
py -3.11 .\scripts\install_next.py --with-avui "C:\Dev\Wairu"
& "C:\Dev\Wairu\.venv\Scripts\wairu-next.exe"
```

For a specific AVUI branch, use `--avui-branch BRANCH` in place of `--with-avui`. The installer checks that the workflow inspector opens and that the NEXT theme picker draws earlier choices when Farol is preselected. An older AVUI build can have the same package version and still fail that check. If `avui_next_views` is unavailable, verify the selected branch and repeat the installation with the terminal enabled. On a system that cannot build the Unicode dependency, see the [pinned preview](../../deploy/README.md#install-the-pinned-preview).

Open `wairu-next` in an interactive terminal. **Minuano** is the default, even when you have a classic palette saved. If you previously saved a NEXT view, `/theme minuano --save` selects Minuano for this and future launches. [See it build and test a command-line project](next-live-session.md). Press **Alt+V** to reach Farol, Revoada and Cais. Use `/theme status` to inspect a saved preference or `/theme motion off --save` to keep a still illustration. The regular `wairu` launcher retains its own defaults. See the [illustrated guide and local tour](next-views.md) to try Swarm and Council without connecting a model account.

## 2. Connect a provider

Use a provider you have access to. Set its environment variable through
your secret manager or use the hidden keyring prompt below. Keep secrets
out of the command line, profile and shell history. Skip `auth add` if
the provider is already configured.

```sh
wairu auth add deepseek

# Inspect the key source. The final command makes a billable chat probe.
wairu auth list deepseek
wairu status --check-provider deepseek --check-chat
```

The shipped default provider is local `ollama` at
`http://localhost:11434`. For any OpenAI-compatible gateway, run `/provider
add` inside the terminal. See [Providers and secrets](providers-and-secrets.md) for other routes.

## 3. Inspect a draft, then run it

Use the Wairu checkout for this example or substitute a question about a
file in your own project. In a POSIX shell, keep the prompt identical
between the preview and the live turn.

```sh
question='Read HeadlessApprovalPolicy in src/wairu/sessions/approval_policy.py. Which check decides whether deny-all overrides an allowed tool? Cite a matching test.'
wairu --model deepseek:deepseek-chat --permission-mode deny-all \
  --record-turn -p "$question" --preview-context --output-format json
```

Check the route, instructions and active tools. The preview makes no chat
request. `deny-all` removes gated tools such as the shell. Ungated readers
remain available, so file contents can reach the provider during the next
step. Run it only if you are comfortable sharing those inputs.

```sh
wairu --model deepseek:deepseek-chat --permission-mode deny-all \
  --record-turn -p "$question"
```

Find `approves` in [the policy](../../src/wairu/sessions/approval_policy.py).
It returns early for `deny-all`. Does the answer also identify a test in
[test_headless.py](../../tests/cli/test_headless.py) that combines the flags?
If the answer says all readers disappear, check `can_advertise`. A short
example gives you a way to evaluate the model before trusting a larger job.

Keep the turn ID printed on stderr. In the same directory, run
`wairu turn tools TURN_ID` and `wairu turn usage TURN_ID --attempts`.
One prompt can lead to multiple requests as the model reads the files.

## 4. First interactive session

```sh
wairu run --record-turns --model deepseek:deepseek-chat
```

Inspect the session before sending a prompt.

| Type | To |
|---|---|
| `/help` | List commands |
| `/model` | Pick provider, model and reasoning effort |
| `/tools` | See which tools the model may call |
| `/status` | Route, tool limits, recording state |
| `/quit` | Exit |

Set `/permission ask`, then try “Draft two sentences of CLI help that
explain the allowlist rule. Keep all files unchanged.” Read the wording.
Would a newcomer understand whether a reader can still access files?

Use `/quit` after the reply and `wairu run --continue` from the same
directory. Check that you can find the exchange. For a task interrupted
during an operation, inspect `/recovery` before trying it again.

## 5. Where to go next

| I want to… | Read |
|---|---|
| Fix a small bug under supervision | [Verify a change](verified-fix.md) |
| Explore the terminal | [A first session](terminal.md) |
| Script Wairu or use it in CI | [Automate Wairu](headless-automation.md) |
| Reopen interrupted or stuck work | [Recover a turn](recover-a-turn.md) |
| Design a reusable specialist | [Personas](personas.md) |
| Compare independent reviews | [Swarm](swarm.md) |
| Evaluate alternatives and objections | [Council](council.md) |
| See what the model was sent | [Inspect context and traces](inspect-context-and-traces.md) |
| Use Wairu inside an editor | [ACP editors](editor-acp.md) |
| Add skills, personas, MCP servers | [Customize Wairu](customize.md) |
| Look up a flag | [CLI reference](../reference/cli.md) · [Cheat sheet](../CHEATSHEET.md) |
