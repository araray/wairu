<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/wairu-dark.svg">
    <img src="docs/brand/wairu-light.svg" alt="Wairu" width="760">
  </picture>
</p>

<p align="center">
  <a href="https://x-y.dev/projects/wairu/">Project</a> ·
  <a href="docs/README.md">Docs</a> ·
  <a href="docs/MANUAL.md">Manual</a> ·
  <a href="docs/REFERENCE-CARD.md">Reference card</a> ·
  <a href="docs/FAQ.md">FAQ</a>
</p>

# Wairu

Wairu is a terminal coding agent for Python 3.11+. Give it a repository
and a task. You can inspect the context it will send, approve an exact
edit, require a check, and pick up a recorded turn after an interruption.
Drive the same work from an interactive terminal, a script or an editor.

**Try a small case.** A checkout charges 34 cents for three items that
should cost 30. [Reproduce the bug and supervise the fix](docs/guides/verified-fix.md),
[ask two reviewers to read the source](docs/guides/swarm.md), or
[put the disputed interpretation to a vote](docs/guides/council.md).

## What it does

| When you need to… | What makes the difference in Wairu |
|---|---|
| Define what “done” means | [Require an edit and a passing check](docs/guides/verified-fix.md). Review the proposed tool calls from another terminal and inspect a structured stop if evidence is missing. |
| Recover after a disconnect | [Read the journal](docs/guides/recover-a-turn.md) to distinguish a saved result from a request whose outcome is unknown. Replay a closed turn locally. |
| Understand a model’s blind spots | [Preview the context budget](docs/guides/inspect-context-and-traces.md) and compare selected material with tool receipts from the run. |
| Reuse a specialist | [Pin a persona revision](docs/guides/personas.md) with separate contracts for invited advice, source review and voting. |
| Divide a review | [Swarm](docs/guides/swarm.md) can require each worker to read specific lines and preserve those reads alongside its answer. Follow up with one member. |
| Decide under disagreement | [Council](docs/guides/council.md) can vote on a frozen selection of Swarm evidence. Inspect dissent, audit a ballot and keep an unresolved result. |

[Feature status](docs/MANUAL.md#9-feature-status) distinguishes core,
conditional and experimental paths. This guide tracks the checkout.
The published package may have a different command set.

## Quickstart

### Install and check locally

```sh
python -m pip install wairu "namandu-llmcore[openai]"
wairu --version
wairu-next status
```

`wairu` follows your profile. `wairu-next` uses the same program with
recorded Lite turns in the interactive terminal, scoped workspace
instructions and batched reads. On a TTY it prefers AVUI and falls back
to the classic terminal if AVUI is absent. Headless recording is explicit
with `--record-turn`. The plain status command makes no model call.

For the current branches, the installer links Wairu, llmcore, Confy and
Grimoire in a dedicated environment and checks the capabilities they
provide. From this checkout on Windows with Git available, run

```powershell
py -3.11 .\scripts\install_next.py "C:\Dev\Wairu"
& "C:\Dev\Wairu\.venv\Scripts\wairu-next.exe" --version
```

[Installation options and provider extras](docs/guides/getting-started.md) ·
[Pinned preview with AVUI](deploy/README.md#install-the-pinned-preview) ·
[Windows preview](deploy/README.md#windows-pinned-preview)

### Ask a question

Use a configured `INSTANCE:MODEL`. This example uses the OpenAI-compatible
SDK installed above. If needed, run `wairu-next auth add deepseek` to enter
the key at a hidden prompt. The following commands use a live provider and
may incur charges. Start in a directory you are comfortable sharing with it.

```sh
# One answer. Gated tools such as shell and edit are unavailable.
wairu-next -p "Summarize the packages in src/ and cite their paths." \
  --model deepseek:deepseek-chat --permission-mode deny-all

# A conversation. Try /help, /model, /tools and /quit.
wairu-next run --model deepseek:deepseek-chat
```

Ungated readers can still send content to the model. Check
[provider routing and secrets](docs/guides/providers-and-secrets.md)
before sharing private code. For an offline exercise,
[parse a saved JSONL stream](docs/examples/README.md).

## Documentation

| Your next task | Start here |
|---|---|
| Work in a terminal | [First session](docs/guides/terminal.md) · [Slash commands](docs/reference/repl.md) · [Cheat sheet](docs/CHEATSHEET.md) |
| Automate and supervise | [Headless guide](docs/guides/headless-automation.md) · [Events and exits](docs/reference/headless-output.md) · [Agent guide](docs/AGENT_GUIDE.md) |
| Coordinate a team | [Personas](docs/guides/personas.md) · [Swarm → Council](docs/guides/swarm-and-council.md) · [Decision methods](docs/COUNCIL_DECISION_METHODS.md) |
| Integrate and deploy | [Python client](docs/reference/python-api.md) · [ACP](docs/guides/editor-acp.md) · [MCP, skills and hooks](docs/guides/customize.md) · [Services](deploy/README.md) |
| Investigate behavior | [Architecture](docs/architecture/README.md) · [CLI](docs/reference/cli.md) · [Command map](docs/reference/commands.md) · [Configuration](docs/reference/configuration.md) · [Full usage guide](USAGE.md) |

## The name

Wairu is a neologism inspired by South American Indigenous mythology and
the Quechua word *wayra* (wind). The project imagines a wind-like spirit
that whispers knowledge to people. [Read the story, sources and visual
identity guide](docs/brand/README.md).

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
