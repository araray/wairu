# Wairu documentation

[Install](guides/getting-started.md) · [Manual](MANUAL.md) · [FAQ](FAQ.md) · [Command card](REFERENCE-CARD.md) · [Visual atlas](diagrams/README.md) · [Website](https://x-y.dev/projects/wairu/)

Wairu connects models with tools, source material and each other. You can
follow a proposed change through review and testing, run a research
investigation or invite specialists into a discussion. Choose a question
below and follow the evidence to an answer you can check.

[![From a task to a patch, research report or decision memo](diagrams/harness.svg)](diagrams/README.md)

**Using Wairu NEXT** · [Live Minuano session and screenshots](guides/next-live-session.md) · [Four terminal views, worker progress and Council polls](guides/next-views.md) · [Maintain a screen or add a theme](guides/next-theme-authoring.md)

## Pick a first exercise

| You have… | Start here | By the end |
|---|---|---|
| A browser, no provider | [Change the votes](https://x-y.dev/projects/wairu/lab/) · [Offline file](lab/index.html) | Explain why two agreeing seats can leave a Council undecided |
| A terminal and Python | [Read a saved event stream](examples/README.md) | Distinguish success, interruption and a missing final result |
| A model and the checkout | [Investigate two conflicting CLI flags](guides/terminal.md) | Check a policy against its tests and improve the explanation |
| A disposable directory | [Supervise one edit](guides/verified-fix.md) | Review a patch and a verifier separately, then replay a closed turn |
| A question without a test suite | [Give a library six more hours](guides/research-and-deliberation.md) | Challenge a survey, compare workers' claims and interpret an actual split vote from a scripted run |

## Work with specialists

**Start with a disagreement.** What could break if a CLI flag changes?
Who is missing from a survey? Ask for competing interpretations while
the question is open. Once it is precise, divide the investigation.
Only call a vote when the alternatives and evidence are ready.

1. [Personas and participants](guides/personas.md) · Publish a role and choose
   its conversation, review or voting contract.
2. [Swarm](guides/swarm.md) · Give two workers different assignments,
   compare their read receipts and follow up with one member.
3. [Council](guides/council.md) · Preview costs and evidence, read the
   strongest objection and check the voting rule.
4. [Advanced coordination](guides/swarm-and-council.md) · Work with
   managed writers, restricted passages and pinned handoffs.

Use the [library case files](examples/library/README.md) for a discussion
away from software. For a deeper look at the decision record, see
[methods](COUNCIL_DECISION_METHODS.md), [workgroups](COUNCIL_WORKGROUPS.md),
[evidence requests](COUNCIL_EVIDENCE_REQUESTS.md), [follow-up polls](COUNCIL_POLLS.md)
and [usage and spending](COUNCIL_USAGE.md).

## Operate Wairu

| Before a run | During a run | After a run |
|---|---|---|
| [Choose providers and credentials](guides/providers-and-secrets.md) | [Use the terminal](guides/terminal.md) | [Recover, resolve or archive](guides/recover-a-turn.md) |
| [Add skills, hooks and MCP tools](guides/customize.md) | [Work in an ACP editor](guides/editor-acp.md) | [Inspect usage, context and traces](guides/inspect-context-and-traces.md) |
| [Select a spec and verifier](guides/spec-workflows.md) | [Automate from scripts and CI](guides/headless-automation.md) | [Check output and exit codes](reference/headless-output.md) |

## Look something up

| Question | Reference |
|---|---|
| What do I type? | [CLI guide](reference/cli.md) · [Command directory](reference/commands.md) · [REPL and slash commands](reference/repl.md) |
| What can I print? | [A4 card](diagrams/reference-card.pdf) · [Accessible text card](REFERENCE-CARD.md) · [Cheat sheet](CHEATSHEET.md) |
| Where did this setting come from? | [Configuration](reference/configuration.md) · [Provider walkthrough](PROVIDER_SETUP.md) |
| How can another program use Wairu? | [Python and host API](reference/python-api.md) · [Agent guide](AGENT_GUIDE.md) · [Runnable examples](examples/README.md) |
| How does the harness work? | [Architecture and design](architecture/README.md) · [Illustrated workflows](diagrams/README.md) |
| What else is available? | [Full usage reference](../USAGE.md) · [Feature status](MANUAL.md#9-feature-status) |
| Where does the name come from? | [Wairu, Wayra and the visual identity](brand/README.md) · [Identity sheet](brand/identity.pdf) |

## Implementation notes and design history

These documents capture individual implementation decisions and proposals.
For current behavior check the relevant guide and your build's `--help`.

- [Fresh goal rounds](FRESH_GOAL_ROUNDS.md) · [Skill pack review](SKILL_PACK_REVIEW.md) · [Tool inventory](TOOL_INVENTORY.md)
- llmcore integration · [Buffered native replies](LLMCORE_BUFFERED_NATIVE_REPLIES.md) · [HTTP observation](LLMCORE_HTTP_OBSERVATION.md)
