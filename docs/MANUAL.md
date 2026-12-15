# Wairu operator manual

[Documentation](README.md) · [Set up a provider](guides/getting-started.md) · [Printable card](REFERENCE-CARD.md) · [Troubleshooting](FAQ.md)

A useful way to learn Wairu is to follow a change through its entire life.
A teammate asks whether a CI job can invoke a shell. You inspect the policy,
ask a reviewer to challenge your interpretation, change one line of help,
verify the result and leave a record another maintainer can check. Which
parts of the job should a model do? Where would you want to intervene?

This manual follows those choices. The [terminal walkthrough](guides/terminal.md)
uses the Wairu checkout. The [six-hour library case](guides/research-and-deliberation.md)
gives you a subject to investigate without changing code.

[1 · Goals](#1-what-wairu-is) /
[2 · Clients](#2-surfaces-pick-how-you-drive-it) /
[3 · Execution](#3-engines-and-the-tool-loop) /
[4 · Recovery](#4-recording-sessions-and-recovery) /
[5 · Controls](#5-safety-approvals-budgets-checks) /
[6 · People and roles](#6-multi-model-work-swarm-and-council) /
[7 · Evidence](#7-evidence-context-usage-traces) /
[8 · Setup](#8-configuration-and-extension) /
[9 · Availability](#9-feature-status)

## 1. What Wairu is

Wairu is a general-purpose agent harness built around software development.
It connects models through [llmcore](https://github.com/araray/llmcore),
makes tools available under a policy you control and can keep a journal
of requests, decisions and results. You choose the question, the authority
to grant and what will count as evidence.

![Three paths through Wairu lead to a verified patch, a cited report or a decision memo](diagrams/harness.svg)

Start with a task someone else could evaluate. For a code investigation,
give the actual combination of flags and a way to disprove the answer.

> Our wrapper allows run_command. A job adds deny-all. Read
> HeadlessApprovalPolicy and the CLI tests. Can the model run the shell?
> Find a tool that could still work, cite the lines and leave files unchanged.

For a research question, define the population and what the available
sources can establish.

> Our branch can staff six more hours. Based on the supplied survey,
> what do we know about people who cannot currently visit? Separate
> observations from assumptions and propose a way to test each assumption.

These prompts bound the intended work. Check the actual tool policy,
the workspace and the information each route will receive before sending.

## 2. Surfaces: pick how you drive it

| You need to… | Start here | Retain |
|---|---|---|
| Examine and adjust a task as it unfolds | [Terminal](guides/terminal.md) with `wairu run --record-turns` | Session and turn IDs |
| Run one task in CI | [Headless](guides/headless-automation.md) with `wairu -p "TASK" --record-turn --output-format jsonl` | stdout, separate stderr and process exit |
| Supervise through another agent | [Agent guide](AGENT_GUIDE.md) and `wairu turn` | Last reviewed journal cursor and decision receipts |
| Work in an editor | [ACP](guides/editor-acp.md) with `wairu acp` | Editor session and recorded turn |
| Build a local dashboard | [Companion host](reference/python-api.md) with `wairu host` | Negotiated capabilities, cursor and snapshot boundary |
| Offer Wairu tools to an external client | [MCP](guides/customize.md) with `wairu mcp serve` | Selected tool definitions and server configuration |

### First five minutes in a repository

Run the first block at a shell in the project root. Use a configured route
in place of `INSTANCE:MODEL`. The preview inspects a draft without sending
the model request. Keep its output private.

```sh
wairu status
wairu --model INSTANCE:MODEL -p "Can deny-all override an allowed tool?" --preview-context
wairu run --record-turns --model INSTANCE:MODEL
```

At the Wairu prompt, inspect the environment before entering your task.

```text
/status
/tools
/permission ask
/context Can deny-all override an allowed tool?
```

Read the provider name, working directory, tools and instructions. Enter
the full investigation from section 1 as a normal message when ready.
The provider can bill this request. For the current implementation you
should find that a gated shell stays blocked while an ungated reader can
remain available. Ask for the test that would fail if the order changed.

During a recorded task, `/steer TEXT` supplies a correction for the next
model boundary. In AVUI, `/queue add TEXT` saves a later task and
`/btw QUESTION` opens a separate exchange. A correction cannot alter a
request that has already left the process. [All slash commands](reference/repl.md)

## 3. Engines and the tool loop

![Clients send work through the runtime to the model, policy checks, tools and journal](diagrams/entry-points-runtime.svg)

In **Lite**, the model sees a draft, applicable instructions, selected
history and a tool catalog. It may answer immediately or propose one or
more calls. Wairu checks the arguments and policy, asks for a decision
where required, executes admitted work and supplies the results to a
later request. A single user message can therefore incur several charges.

The coding loop defaults to eight tool rounds for new recorded Lite
turns and five for unrecorded turns. See the [implementation defaults](../src/wairu/sessions/tool_outcomes.py)
and check `wairu config explain wairu.protocol.max_tool_rounds` for
overrides. A round can contain several proposals. A limit on rounds
cannot tell you the cost or how many tools succeeded.

- **Repeated failures or unchanged reads** can stop tool use. Inspect
  `tool_stop`, the failed path and the most recent result. Correct the
  premise before raising a limit.
- **A rejected proposal** calls for inspecting the tool name, argument
  shape and supported model capabilities. A command printed in a reply
  has no execution receipt.
- **A truncated or empty response** can follow a successful edit. Inspect
  the file and journal before retrying the original task.

**Darwin** uses llmcore's phased engine. Choose it explicitly with
`--engine darwin` when the surface supports it. Review phase and
iteration limits. Recorded Darwin has its own recovery actions for shell
effects, edits and hooks. When reopening a turn, keep the saved engine.
[Runtime architecture](architecture/README.md) traces both execution
and recovery boundaries to source.

## 4. Recording, sessions and recovery

A **session** groups a conversation. A **turn** starts with one request
from the operator and can span several model calls, reviews and tools.
A **receipt** records one event such as a settled tool result. A standalone
headless turn can have a journal even when you never open an interactive
conversation.

Use `--record-turns` on `wairu run` or `--record-turn` on `wairu -p`.
Keep the same resolved directory, data home and profile. Record the
turn ID somewhere private if you need to find it from another process.

![A recorded request branches to settled results, operator review or an unresolved effect](diagrams/recorded-turn-recovery.svg)

```sh
wairu session list --pending
wairu turn list
wairu turn recovery TURN_ID
wairu turn show TURN_ID
wairu turn diff TURN_ID
```

Replace `TURN_ID` with the actual identifier. Read the last two results
together. If an edit settled but a later request failed, the edit may
already be on disk.

| Last known state | Operator action |
|---|---|
| Conversation closed cleanly | `wairu run --continue` opens the latest. Use `--resume SESSION_ID` for a particular conversation |
| Paused headless turn | Inspect the boundary, then `wairu --resume-turn TURN_ID` |
| Review pending | Read `wairu turn approval TURN_ID` and decide using its request ID and current cursor |
| Provider response missing | Determine whether another charge is acceptable. Use the retry action offered by recovery only after deciding |
| Tool started, outcome unknown | Check files, process state or the external service. Supply the observation through the offered resolution command |
| Work is obsolete | Inspect archive eligibility. Archiving preserves history and leaves file changes in place |

A JSONL frame number is local to one invocation. A journal cursor refers
to durable state. If a decision using `--at` is rejected, reread the
proposal before using a newer cursor. [Recovery recipes](guides/recover-a-turn.md)
cover questions, approval, cancellation, partial patches and stale reviews.

## 5. Safety: approvals, budgets, checks

### Decide what may happen

Interactive `/permission ask` lets you examine gated actions. In headless
mode, `default` and `allow-low` admit gated tools by low risk or explicit
name. `deny-all` overrides the allowlist for gated tools. `approve-all`
permits all approval-gated calls within the available catalog. An ungated
tool can still read data. Inspect its scope and what may be sent to the
provider. A shell grant can execute arbitrary project code.

Use `--review-tools` for a human decision from another terminal. Keep it
separate from `--permission-mode deny-all`. The [two-terminal lab](guides/verified-fix.md)
walks through actual edit and shell receipts, including what a second
observer can see.

### Decide what counts as finished

In a Wairu development checkout, configure the verifier before asking
for the help change.

```text
/verify python -m pytest -q tests/cli/test_headless.py
/verify reserve
```

Ask for the smallest change that explains precedence. Inspect the proposed
diff, then the command and the code it will run. Finish with `/diff`,
`/diff workspace --unstaged`, `/usage last` and `/verify off`.
Check the help text yourself. A test of runtime behavior can pass while
the explanation is still wrong.

| Requirement for a headless run | Evidence to inspect | If unmet |
|---|---|---|
| Machine-readable response | `--response-schema FILE` and `response_validation` | Exit 4 |
| Named file changed through a native edit in Lite | `--require-edit PATH` and `required_edits` | Exit 11 |
| Specific command succeeded | `--require-check "CMD"` and `required_check` | Exit 9 |
| Same inputs still in place | [Spec status and fingerprints](guides/spec-workflows.md) | Investigate changed inputs and verify again |

The [exit table](reference/headless-output.md#exit-codes) covers cases
where execution stops before these checks. For multi-step work, give the
job a budget via `--budget ID` where supported. Inspect reservations and
settled usage before retrying. An unresolved provider attempt can leave a
hold even when no answer was printed.

## 6. Multi-model work: Swarm and Council

Suppose your review finds that an operator might wrongly infer
“deny-all prevents any file from reaching the model.” You have a factual
question about behavior and a design question about how to explain it.

1. **Define a perspective.** Give a [compatibility persona](guides/personas.md)
   the instruction to name a caller that would break under each proposal.
   Give a documentation reviewer the job of finding the likely misreading.
   Invite either as a participant while the question is still evolving.
2. **Separate investigations.** Assign a [Swarm](guides/swarm.md) worker
   the policy and another the CLI tests. Require source ranges. Ask the
   first for the order of checks and the second for an observable behavior
   that would change if those checks moved.
3. **Inspect the handoff.** Compare each report with its delivered lines.
   A reader test explains why “disables all tools” would mislead users.
   Include that counterexample when previewing the evidence packet.
4. **Ask a decision.** Give a [Council](guides/council.md) two options,
   a short precedence note in help or an expanded example. State the
   audience and space constraint. Inspect the evidence digest, support
   thresholds and required seats before sending.
5. **Read the dissent first.** A reviewer might agree with the behavior
   but object that “gated” means little to a first-time user. Test the
   recommended wording with a fresh reader. Keep the unresolved concern
   even if the vote passes.

![Select worker reports and source reads, pin an evidence packet, then inspect ballots and dissent](diagrams/swarm-council-evidence.svg)

A single reviewer can be enough for a small change. Spend the extra
model calls when distinct questions or competing priorities justify
them. With no code at all, try [the library case](guides/research-and-deliberation.md).
A split vote there points to a missing group of people in the survey.
Use the [voting lab](https://x-y.dev/projects/wairu/lab/) to see how
aliases and required seats change the result.

## 7. Evidence: context, usage, traces

```sh
wairu turn usage TURN_ID --attempts
wairu turn tools TURN_ID
wairu turn receipt TURN_ID RESULT_SEQUENCE
```

Ask three questions in order. **What did the model receive?** Compare
the preview with retained request evidence, if captured. **What actually
ran?** Locate the proposal, approval and settled result in the journal.
**What did it cost?** Check how many attempts have provider usage, how
many estimates were used and which outcomes remain unknown.

![A measured draft where the available tool schemas cost more context than the question](diagrams/context-budget.svg)

For a long conversation, preview `/compact --preview --keep-recent 6`
and inspect which constraints survive. Reuse the reviewed digest and
options if you commit the proposal. The journal can retain history beyond
the selected model window. Reducing future context does not erase private
material from stored traces. [Context and trace guide](guides/inspect-context-and-traces.md)

## 8. Configuration and extension

Start with `wairu config path` and `wairu config validate`. Compare the
CLI view with `wairu config snapshot --scope runtime` if a route changes
between commands. In CLI scope an explicit profile overlays your user
configuration. In runtime and MCP scopes it replaces the user file.
A partial explicit profile can therefore omit a provider.

| Need | Appropriate place | Inspection |
|---|---|---|
| An instruction for this repository | `WAIRU.md` | Preview from the actual launch directory |
| A repeatable role with a defined output | [Persona](guides/personas.md) | Inspect the revision and contract for this job |
| A reusable procedure or additional tool | [Skills, hooks and MCP](guides/customize.md) | Review the code, arguments, side effects and effective catalog |
| A provider or alternative endpoint | [Providers and secrets](guides/providers-and-secrets.md) | Verify the instance, SDK and credential source |
| A checklist and a revision-aware verifier | [OpenSpec or Spec Kit](guides/spec-workflows.md) | Compare `spec context` before and `spec status` after |

For planned automation, review the [full usage guide](../USAGE.md) and
check the installed `--help` before scheduling repeated work. Establish
a manual stop condition, a spending ceiling and a destination for private
records in a small supervised run first.

## 9. Feature status

| Area | Status on this branch |
|---|---|
| Interactive terminal, headless `-p`, recorded Lite turns, recovery | Core |
| JSON / JSONL output v1, exit codes | Core, versioned |
| AVUI terminal | Conditional on the `avui` package and pinned preview |
| ACP and MCP | Conditional on installed extras |
| Swarm, Council, budgets, workflows, worktrees, goal runs | Experimental |
| Darwin, Fly, daemon and research | Opt-in |
| Memory, retrieval and indexed evidence | Conditional on extras and configuration |

These pages follow the checkout. Verify availability in the build you
are running with `wairu --version` and the relevant `--help`. Start at
the [CLI directory](reference/commands.md) for a command, the
[FAQ](FAQ.md) for a symptom or the [architecture guide](architecture/README.md)
for an implementation decision.
