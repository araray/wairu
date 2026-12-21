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

**Wairu is an open-source, general-purpose AI agent harness with a
primary focus on software development.** It connects the models you
choose to tools, files and each other. Give an agent a goal, decide
what it may do, and follow the work from the first question to the
evidence behind its answer.

In a repository, Wairu can trace a bug across files, propose a patch,
run tests and ask independent reviewers to challenge the change. At a
research desk, it can collect sources, compare claims and produce a
cited report. In a discussion, you can invite specialists with different
perspectives, question their assumptions and ask a Council to weigh
options without losing the minority view.

> **Why Wairu?** We coined the name from *Wayra* (also written *Waira*),
> the Quechua word for wind. Drawing on South American Indigenous mythology,
> we imagined a spirit that carries knowledge on the wind, whispering an
> idea from one person to another. [Name, sources and visual identity](docs/brand/README.md)

![From the same harness, software work leads to a patch and tests, research to a cited report, and deliberation to a decision memo](docs/diagrams/harness.svg)

[Get started](#quickstart) · [Investigate a real codebase](#which-flag-wins) ·
[Host a discussion](#what-if-the-question-has-no-test-suite) ·
[Work with reviewers](#one-question-three-kinds-of-help) ·
[Automate](#from-a-terminal-to-a-pipeline) ·
[Architecture](docs/architecture/README.md)

## What it does

Imagine you maintain a library. You want to retire a flag, but you have a
few thousand lines of tests, a CLI wrapper and years of callers to consider.
Here is how you could approach the change with Wairu.

| What you need | What Wairu lets you do |
|---|---|
| **Understand the old behavior** | [Preview the model’s context](docs/guides/inspect-context-and-traces.md). Ask for a trace from the parser to the implementation and compare it with the actual lines a worker read. |
| **Put a specialist on the case** | [Publish a persona](docs/guides/personas.md) for compatibility reviews. Invite it into a conversation, assign it a source review or give it a vote, with separate instructions for each job. |
| **Review more than one angle** | Let a [Swarm](docs/guides/swarm.md) inspect callers and regression tests in parallel. Require source ranges, follow up with one worker or give a writer its own Git worktree. |
| **Choose between designs** | Give a [Council](docs/guides/council.md) competing migration plans and a fixed set of evidence. Inspect votes and dissent, ask for missing evidence or leave the question open. |
| **Check a research claim** | Pair a [cited Markdown report](docs/guides/research-and-deliberation.md) with its evidence record. Reopen retained artifacts by digest and trace a conclusion back to a source. |
| **Define a successful change** | Require [a native edit and a passing command](docs/guides/verified-fix.md). Review the proposed patch separately from the command that will run against it. |
| **Finish after an interruption** | [Resume recorded work](docs/guides/recover-a-turn.md) from the saved state. Check whether a command ran, a reviewer is waiting or a model request may already have been charged. |

## Quickstart

### Install

Use Python 3.11 or newer in a dedicated environment. The release and the
SDK for OpenAI-compatible routes can be installed together.

```sh
python -m pip install wairu "namandu-llmcore[openai]"
wairu --version
wairu status
```

`status` reads local configuration without a model call. These docs follow
the main branch. Features in the release can differ. Check your installed
`--help` and the [feature status table](docs/MANUAL.md#9-feature-status).

<details>
<summary><strong>Current source, Windows and the pinned preview</strong></summary>

From a Wairu checkout on Windows with Git available, the installer links
Wairu, llmcore, Confy and Grimoire in a dedicated environment and checks
their runtime capabilities.

```powershell
py -3.11 .\scripts\install_next.py "C:\Dev\Wairu"
& "C:\Dev\Wairu\.venv\Scripts\wairu.exe" --version
```

[Source install and SDK choices](docs/guides/getting-started.md) ·
[Pinned preview with AVUI](deploy/README.md#install-the-pinned-preview) ·
[Windows preview](deploy/README.md#windows-pinned-preview)

</details>

### Pick a model and open a repository

Wairu uses [llmcore](https://github.com/araray/llmcore) to talk to
providers. You can use a hosted model, your own OpenAI-compatible endpoint
or a locally served model. A route like `deepseek:deepseek-chat` names the
configured instance on the left and the model on the right. The model
portion can contain slashes. Choose a tool-capable model for coding tasks.

```sh
# If the key isn't already available, enter it at a hidden keyring prompt.
wairu auth add deepseek

# Run this from the project you want to work on.
wairu run --record-turns --model deepseek:deepseek-chat
```

The first three lines below are terminal commands. The last is a request
to the model. Replace it with a question about your own code.

```text
/status
/tools
/permission ask
Trace one CLI option from its declaration to the code that acts on it. Show me the files and tests. Leave the workspace unchanged.
```

Use `/context` followed by your draft to preview what will be sent. Live
requests can incur charges and disclose file contents to your provider.
For a first look without a provider, try the [offline examples](docs/examples/README.md).

Use `wairu run --record-turns` to keep interactive Lite turns for
recovery. A one-shot command uses `--record-turn` instead.
[Provider setup](docs/guides/providers-and-secrets.md) ·
[Terminal guide](docs/guides/terminal.md)

## Watch Wairu NEXT build a ferry clock

`wairu-next` opens in **Minuano** by default. In this 42-second recording,
OpenAI `gpt-6.2-sol` writes a Python ferry clock, adds midnight tests and
runs both the suite and the 23:58 example. The live terminal was 123 × 42.
Typing and waits are shortened. [Read the session in stills](docs/guides/next-live-session.md)
for the prompt, four approvals, ticket and usage dashboard.

[![Minuano in a live coding session, from the empty composer to a tested Guaíba ferry ticket](docs/guides/next-views/minuano-live/cais-live.gif)](docs/guides/next-live-session.md)

A saved NEXT view takes precedence. Use `/theme minuano --save` to return
to Minuano on future launches. The regular `wairu` launcher keeps its own
palette.

## Follow the team in Wairu NEXT

[![Revoada showing a Swarm at work with one reviewer selected](docs/guides/next-views/roster.png)](docs/guides/next-views.md)

[Install the terminal](docs/guides/getting-started.md#install-the-four-next-views)
with `python scripts/install_next.py --with-avui`. Open `wairu-next` in that
environment. Press Alt+V to switch among
Minuano, Farol, Revoada and Cais. Follow individual workers with F2 during
a Swarm, or use F5 to inspect a decision and prepare a follow-up poll.
The [illustrated walkthrough](docs/guides/next-views.md) covers the example
above, saved preferences, motion and the review before a vote.
Open the [offline gallery](docs/guides/next-views/gallery/index.html)
from a checkout to compare 20 screens in all four views.
Use Alt+K to find a command or Alt+U to inspect token usage.
Try [comparing two recorded turns](docs/guides/next-views.md#compare-two-recorded-turns)
offline with `python -m benchmarks.next_tour usage`.

## What if the question has no test suite?

A public library can add six opening hours a week. Should it open on
Sunday or stay open two hours later on three weekdays? In this fictional
case, 72 of 120 visitors surveyed at the front desk chose Sunday. The
branch wants to reach residents who **cannot visit during current hours**.
That group is missing from the survey.

Ask a community outreach specialist **how to reach those residents**.
Ask an operations planner **what makes the two schedules cost different
amounts**. Ask a research reviewer **what could change their mind**.
These are useful conversations even if you never take a vote.

With Wairu, a persona defines each perspective. You can address one
invited participant by name, ask another to respond to its argument, and
choose which replies to bring back to the main conversation. When you
need a decision, preview the Council’s sources and voters, then keep the
reasons and objections alongside the result.

**[Try the library debate in your browser](https://x-y.dev/projects/wairu/lab/)**
without an account or model call. Change a vote, remove an independent
model or require the operations seat. Then [run the discussion in
Wairu](docs/guides/research-and-deliberation.md) with the sample brief.

In the [worked example](docs/examples/library/outcome.json), two reviewers
read the same eight lines. The staffing review found that both plans need
at least 12 staff-hours. The survey review challenged the assumption that
current visitors represent new ones. Two scripted model replies then split
the Council vote 1–1. Both asked the branch to measure first-time visits
and paid hours. That gives the team a next step even with no winner.

### Research before deciding

A vote cannot establish how many residents would actually visit on
Sunday. Use research to identify what other libraries measured, then
check whether their methods apply to your branch.

```sh
wairu research "How have public libraries evaluated Sunday opening hours? Compare study designs, cite primary reports and identify limits." \
  --depth shallow --max-iterations 5 --output hours.md \
  --evidence-output hours-evidence.json
```

Research uses your configured route and available search or retrieval
tools. Check credentials and costs first. Review the sources before
passing excerpts to a Council. Its members represent analytical
perspectives. Only actual readers and staff can report their needs.

## Which flag wins?

Here is a real question you can answer in this checkout. A CI wrapper
passes `--allowed-tools run_command`. A particular job adds
`--permission-mode deny-all`. **Can the model still run the shell?**

```sh
wairu --model deepseek:deepseek-chat --permission-mode deny-all \
  --allowed-tools run_command \
  -p 'Trace HeadlessApprovalPolicy in src/wairu/sessions/approval_policy.py. If run_command is explicitly allowed and the mode is deny-all, can it execute? Find the test that proves your answer and explain what readers can still do.'
```

Check the answer against two independent pieces of evidence.

1. [`HeadlessApprovalPolicy.approves`](src/wairu/sessions/approval_policy.py)
   returns false for `deny-all` before checking the allowlist. The gated
   shell tool cannot run. The adjacent `can_advertise` check still admits
   ungated readers.
2. [The CLI tests](tests/cli/test_headless.py) exercise the combination
   and check the actual calls. Run these in a development environment
   without a paid model.

```sh
python -m pytest -q tests/cli/test_headless.py \
  -k 'deny_all_mode_overrides_allowed_tools or catalog_keeps_ungated_tools'
```

Both tests pass on the checkout used for this guide. One detail matters
for privacy. Removing shell and edit access still leaves the model able
to request file contents. Choose the workspace and provider accordingly.

### Turn the finding into a patch

Suppose you want the CLI help to explain that precedence. Start an
interactive session on a working branch and enter the following. The
first line sets the command Wairu must run successfully.

```text
/verify python -m pytest -q tests/cli/test_headless.py
Clarify the help for --permission-mode in src/wairu/cli/main.py. Explain which setting wins when an allowlist is present. Preserve behavior. Show the proposed wording before editing and run the required check.
```

Inspect the wording and proposed diff. If the agent starts changing the
policy itself, send `/steer Keep the change to CLI help only`. Check the
next shell proposal, including redirections and chained commands. After
the run, inspect `/diff workspace --unstaged` and the test output. Verify
the help with `wairu --help`. Passing policy tests alone cannot tell
you whether anyone can understand the new wording.

**Prefer to experiment outside this repository?** The
[disposable two-file lab](docs/guides/verified-fix.md) walks through two
approvals, the recorded edit, the test and a replay that uses no new
model requests.

## One question, three kinds of help

The policy tests answer what the flags **do**. Whether a future release
should reject that combination is a different question. A strict error
could catch a mistake. It could also break every wrapper that sets a
shared allowlist. Wairu gives you three ways to investigate that trade-off.

### Personas · Keep a specialist’s expertise

A persona can serve as a colleague you address by name. You can ask a
compatibility reviewer for an opinion and decide which reply to carry into
the main conversation. Publish a versioned persona when you want to use
the same specialist again with a particular set of instructions.

![One persona maps to three contracts for advice, investigation and voting](docs/diagrams/persona-contracts.svg)

[Build the compatibility reviewer](docs/guides/personas.md) using the
[persona definition](docs/examples/roles/compatibility.json) and
[role instructions](docs/examples/roles/compatibility.spell.md). The
workshop covers invitations, budgets, revision pins and handoffs.

### Swarm · Split the investigation

Give one reviewer the policy and another the tests. The reviewers can
use different models. In this first run both use the same route, so the
difference is what you ask each to investigate.

```sh
wairu swarm run \
  --task 'Trace allowlist precedence in src/wairu/sessions/approval_policy.py. Cite the relevant branch.' \
  --task 'Read tests/cli/test_headless.py. Identify the behavior a CI wrapper can rely on.' \
  --member-role 1=wairu/subagents/roles/explore \
  --member-role 2=wairu/subagents/roles/regression \
  --model deepseek:deepseek-chat --require-complete
```

Replace `BATCH` with the returned `batch_id`. Read each result with
`wairu swarm result BATCH 1` and `wairu swarm result BATCH 2`.
Use `wairu swarm reads BATCH --member 2` to check whether the second
worker actually saw the regression tests. For a patch review you can
also start from `--staged`, `--unstaged` or `--changes main..HEAD`.

### Council · Compare solutions and keep the objections

Preview how two models would evaluate the trade-off. This step resolves
the routes and selected reports without sending ballots. It can require
configured credentials for both providers.

```sh
wairu council run --preview-roster \
  --question 'Which behavior best protects existing CI wrappers when deny-all and an allowlist appear together?' \
  --option keep-and-document --option reject-combination \
  --seat maintainer=deepseek:deepseek-chat \
  --seat critic=openai:gpt-4o-mini \
  --seat-role critic=wairu/council/roles/skeptic \
  --swarm-evidence BATCH --member 1 --member 2
```

Review who receives which reports. You can attach exact passages, pin
the roster and evidence by digest, and inspect the ballots afterward.
In an ordinary two-seat Council, a split leaves the question open. You
can request more evidence, invite a workgroup for a later poll, or record
why you chose a different course.

![Two independent models, two aliases and an abstention can lead to different recommendations](docs/diagrams/council-quorum.svg)

[Run a Council](docs/guides/council.md) ·
[Choose a decision method](docs/COUNCIL_DECISION_METHODS.md) ·
[Follow the evidence](docs/guides/swarm-and-council.md) ·
[Try the interactive voting lab](https://x-y.dev/projects/wairu/lab/)

## Pick up where you stopped

A recorded turn keeps track of model requests, tool proposals, approvals
and outcomes. After an interruption, open the same workspace and profile.

```sh
wairu session list --pending
wairu turn recovery TURN_ID
wairu turn diff TURN_ID
wairu turn usage TURN_ID --attempts
```

If an edit completed but verification did not, check the diff and continue
from the saved boundary. If a shell action has an unknown outcome, inspect
its effects first. Repeating a deployment or migration can do more harm
than waiting. If a provider reply went missing, a retry can cost money
even if the original answer never reached your screen.

[Recovery decision tree](docs/diagrams/recorded-turn-recovery.svg) ·
[Recovery and approval recipes](docs/guides/recover-a-turn.md)

## From a terminal to a pipeline

The interactive terminal is one client. The same repository can be
worked on through an ACP editor, a headless process or a companion client.

```sh
wairu --model deepseek:deepseek-chat --record-turn \
  --permission-mode deny-all --output-format jsonl \
  -p 'Review the public API for incompatible changes. Cite sources and label uncertainty.' \
  > review.jsonl
```

Keep stderr separate. Check both the process exit and the final event.
A script can refuse incomplete work, distinguish a failed verifier
(exit 9) from a missing required edit (exit 11), or require a structured
answer with `--response-schema`. Keep output files private. The
[Python stream reader](docs/examples/read_stream.py) includes fixtures
you can run without a provider.

| If you want to… | Use |
|---|---|
| Work inside an editor | [ACP setup](docs/guides/editor-acp.md) with the optional `acp` package extra |
| Build a client that inspects or supervises work | [Companion protocol and Python API](docs/reference/python-api.md) · [Runnable reader](docs/examples/inspect_turn.py) |
| Connect external tools or expose Wairu tools | [MCP client and server, skills and hooks](docs/guides/customize.md) |
| Start with a plan and track current verification | [OpenSpec and Spec Kit](docs/guides/spec-workflows.md) · [Grimoire workflows](USAGE.md#workflow) |
| Isolate a writer’s changes before landing | [Git worktrees](USAGE.md#worktree--isolated-git-assignments) · [Review and delivery diagram](docs/diagrams/worktree-delivery.svg) |
| Explore longer tasks | [Goals](USAGE.md#goal) · [Fly](USAGE.md#fly--autonomous-mode) · [Research](USAGE.md#research--deep-research) · [Execution engines](USAGE.md#execution-engines-lite-vs-darwin) |

## Documentation

Start with the [documentation map](docs/README.md) or the
[manual](docs/MANUAL.md). Keep the [reference card](docs/REFERENCE-CARD.md)
and [cheat sheet](docs/CHEATSHEET.md) nearby.

[CLI](docs/reference/cli.md) · [All commands](docs/reference/commands.md) ·
[REPL](docs/reference/repl.md) · [Events and exits](docs/reference/headless-output.md) ·
[Configuration](docs/reference/configuration.md) · [Agent guide](docs/AGENT_GUIDE.md) ·
[Automation](docs/guides/headless-automation.md) · [Full usage guide](USAGE.md) ·
[Deployment](deploy/README.md)

## Development

Activate a dedicated Python 3.11+ environment in the checkout. Install the development extras, then run the checks relevant to your change.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q tests/unit/test_documentation_examples.py

python -m pytest tests/
python -m pytest tests/ --cov=wairu
ruff check src/ tests/
mypy src/wairu
```

The documentation tests exercise the example streams and SVG descriptions.
With Node.js installed they also check all 108 voting lab combinations
against Wairu’s ordinary Council rules. They work offline.

Live-provider and sandbox end-to-end tests are behind opt-in markers
(`live_llm`, `sandbox_e2e`) and do not run by default.

Requirements: Python 3.11+, namandu-llmcore >= 0.56.0, typer >= 0.26.0,
rich >= 14.3, prompt_toolkit >= 3.0 and pydantic >= 2.0. Source:
<https://github.com/araray/wairu>.

## License

MIT License. See [LICENSE](LICENSE) for details.
