# How Wairu turns a request into recorded work

[Documentation](../README.md) / Architecture · [Manual](../MANUAL.md) · [Client API](../reference/python-api.md)

A terminal window can disappear while a model is thinking. A process can
exit after a file changes but before a test runs. Two reviewers can agree
because their routes resolve to the same model. These are different
failures. Wairu needs a record of who requested which action, which
evidence reached a participant, and how far execution actually got.

This chapter follows the recorded Lite path through the checkout. It also
identifies where Darwin, research, workflow and team operations have
different ownership. Source links describe implementation. For integrations
use the [public CLI](../reference/cli.md), [event contract](../reference/headless-output.md)
or [companion API](../reference/python-api.md).

## 1. One request, several clients

![Terminal, CLI, editor and companion paths through the runtime](../diagrams/entry-points-runtime.svg)

| Boundary | Owns | Start reading |
|---|---|---|
| Command and session admission | Option validation, profile and workspace, engine selection, launch or resume | [CLI](../../src/wairu/cli/main.py), [interactive](../../src/wairu/cli/commands/run.py), [headless](../../src/wairu/cli/commands/print_cmd.py) |
| Model input | Instructions, active persona, available tools, selected history and model limits | [Workspace instructions](../../src/wairu/workspace_instructions.py), [context window](../../src/wairu/sessions/context_window.py) |
| Provider boundary | Model adapters and transport through llmcore, recorded request and attempt state in Wairu | [Recorded provider](../../src/wairu/sessions/recorded_provider.py), [provider replay](../../src/wairu/sessions/provider_replay.py) |
| Tool execution | Validate a proposal, apply policy, dispatch the tool, convert its outcome to model feedback | [Dispatcher](../../src/wairu/sessions/tool_dispatch.py), [approval policy](../../src/wairu/sessions/approval_policy.py) |
| Durable state | Ordered event streams, command receipts, conflict detection and reconstructed turn state | [Journal](../../src/wairu/sessions/journal.py), [coding receipts](../../src/wairu/sessions/coding_receipts.py) |
| Inspection and control | Read committed state or submit a decision bound to that state | [Host protocol](../../src/wairu/host/protocol.py), [Python client](../../src/wairu/host/client.py) |

The host can outlive a viewer. It does not need to reconstruct a turn by
parsing the terminal. An ACP editor acts as a client of the coding flow.
An MCP server has a different responsibility. It exposes selected tools
to another process, which can have its own agent loop.

## 2. Where a tool call can stop

Follow `run_command` from a request to its result. Each step answers a
different question. Collapsing these into “the AI ran a command” hides
which failure needs repair.

1. **Availability.** Does the installation supply the tool? A plugin can
   be missing or disabled. A persona or admission policy can narrow the
   effective catalog further. Inspect the catalog for the actual attempt.
2. **Proposal.** Did the provider return a recognized call with acceptable
   arguments? A textual suggestion is different from a native proposal.
   A rejected proposal can stop before any local side effect.
3. **Authority.** Does the current policy admit this operation? A deferred
   decision records the pending request. The reviewer sees the arguments
   and, for a supported edit, the proposed change.
4. **Execution.** Does the target still match the reviewed input? File
   operations can reject a stale revision. An approval cannot guarantee a
   valid patch or a zero shell exit.
5. **Settlement.** What result did Wairu capture? A saved exit, an error and
   an unresolved effect call for different next steps.
6. **Feedback.** What portion of the result reaches the next request?
   Tools can return more text than fits. A saved artifact or read receipt
   can preserve access to details outside the immediate excerpt.

### A policy decision you can trace in code

In [HeadlessApprovalPolicy](../../src/wairu/sessions/approval_policy.py),
`approves` checks the unconditional modes before the allowlist and risk.
`can_advertise` also accounts for ungated definitions and named reviews.
That separation is essential. A tool can be visible so it can be proposed
for human review. Visibility alone grants no right to execute.

| Condition in a headless run | What follows |
|---|---|
| The catalog excludes a gated shell tool | The model cannot use it through that catalog |
| The call requires a deferred decision | Inspection can show a proposal with no command result yet |
| A file changed after review | Inspect its current revision and request a new proposal |
| The command finished, but the model response disconnected | Look up the settled receipt before considering another command |
| The command began and no result is known | Investigate its external effects before any retry |

The [two CLI regression tests](../../tests/cli/test_headless.py) for
`deny_all_mode_overrides_allowed_tools` and `catalog_keeps_ungated_tools`
exercise different boundaries. [Dispatcher tests](../../tests/unit/test_tool_dispatch.py)
cover approval, deferred feedback and execution. A parser test alone
would give little confidence about an effect.

## 3. Why the journal and the stream have different numbers

![Observed stream and journal positions for two reviews](../diagrams/verified-fix.svg)

A single invocation can emit several progress frames while one operation
is pending. In the [supervised edit lab](../guides/verified-fix.md), the
edit result appeared on frame 13 with journal result sequence 12. The
shell result appeared on frame 22 with journal sequence 18. Four model
requests produced the original turn. A closed replay produced a new
output stream with no new model request.

| Identifier | Scope | Correct comparison |
|---|---|---|
| Frame `seq` | One JSONL invocation | Order and continuity of this process’s output |
| Journal sequence | One recorded stream | A receipt belongs to a particular turn and position |
| Conversation position | Across the linked turns | Resume browsing at the last processed position |
| Command ID | One logical control operation | Look up whether that intent was already accepted |
| Digest | The bytes or plan to which the operation is bound | Detect drift between preview and use |

The SQLite [journal](../../src/wairu/sessions/journal.py) coordinates local
writers and records ordered, idempotent command receipts. This provides a
boundary for checking a repeated local request. It cannot put a provider,
a child process, a network service and a filesystem in one transaction.
An unanswered request therefore needs an explicit unknown state. Treating
it as an automatic failure would invite duplicate side effects.

### Four interruption points

| Last evidence | What is safe to conclude | Read next |
|---|---|---|
| Exact pending proposal | The action is awaiting a decision | [Deferred approvals](../../src/wairu/sessions/deferred_approvals.py) |
| Started model request, missing final evidence | The provider may have accepted the request | [Recovery view](../../src/wairu/sessions/turn_recovery.py) |
| Started shell or MCP operation, missing result | The effect might already exist | [Shell](../../src/wairu/sessions/shell_recovery.py) · [MCP](../../src/wairu/sessions/mcp_recovery.py) |
| Settled tool result, missing later response | The result can inform continuation | [Recorded provider](../../src/wairu/sessions/recorded_provider.py) |

[Darwin recovery](../../src/wairu/sessions/darwin_recovery.py) also deals
with engine-specific phases. A saved phase can carry work beyond the last
visible text. Follow the actions offered for that recorded engine.
[Recovery recipes](../guides/recover-a-turn.md) cover incomplete grouped
patches, post-tool hooks and manual reconciliation.

## 4. History is larger than any one model request

The launch directory controls the instruction chain when scoped
instructions are enabled. The recorded turn keeps the policy and inputs
selected for that work. A fresh turn can see a changed instruction file.
An old result remains a statement about earlier inputs.

![A measured context budget with a separate view of the allocated portion](../diagrams/context-budget.svg)

In the [measured example](../guides/inspect-context-and-traces.md), a draft
with only 335 estimated message tokens used 3,383 more for tool schemas.
Trimming the question by half could save fewer than 170 tokens. Changing
the catalog could matter more. Compare before and after with the same
route and draft, then check which capabilities disappeared.

[Context selection](../../src/wairu/sessions/context_window.py) and
[context observation](../../src/wairu/sessions/context_observation.py)
serve separate purposes. The former decides what fits. The latter helps
explain a particular request. Usage reported by a provider may cover
different tokens or only some attempts. An estimate cannot settle a bill.

## 5. The coordination boundary

![Worker evidence is selected and reviewed before reaching Council](../diagrams/swarm-council-evidence.svg)

Worker assignments are independent units with their own routes, grants
and histories. A follow-up can need an older read even when the live file
has changed. The batch, member and generation identify the relevant
report. A cited read adds source coordinates and evidence of delivery.

- [Swarm assignments](../../src/wairu/sessions/swarm_assignments.py),
  [streams](../../src/wairu/sessions/swarm_streams.py) and
  [evidence](../../src/wairu/sessions/swarm_evidence.py) connect worker
  activity to the batch. A confirmed read proves delivery. It cannot prove
  a correct inference.
- [Personas](../../src/wairu/personas.py) map a revision to roles and
  output contracts. A conversation reply, worker report and ballot have
  different consumers. A role name alone does not let one substitute for
  another.
- [Council](../../src/wairu/sessions/council.py) builds per-option support.
  [Decision rules](../../src/wairu/sessions/council_decision.py) count
  agreeing seats, serving routes and model identities and check required
  seats. The typed ballot can be valid even when its reasoning is weak.
- [Audit](../../src/wairu/sessions/council_ballot_audit.py) and
  [follow-up polls](../../src/wairu/sessions/council_polls.py) preserve
  what was known at the original decision. A later assessment should not
  silently rewrite the earlier question.

The [offline lab](../lab/index.html) deliberately narrows the model to
three fixed routes, one possible identity alias and an optional required
seat. Its 108 input combinations exercise the same support checks for
a completed ordinary vote. Fixed decision methods follow separate rules.

## 6. Verification and publication are separate operations

![A worktree review binds to the tested base and head](../diagrams/worktree-delivery.svg)

A successful [required check](../../src/wairu/sessions/required_check.py)
describes an observed command. A [spec workflow](../../src/wairu/spec_verification.py)
also compares fingerprints of selected inputs. A managed
[worktree](../../src/wairu/sessions/worktrees.py) associates verification,
review and landing with Git revisions. Moving the target changes the
question being reviewed, even if the patch text looks familiar.

This is why a model's recommendation, a passing process and a decision to
integrate deserve separate records. A companion client should display all
three without letting one stand in for the others.

## 7. Where to start a change

| Symptom | Inspect first | Cross-check |
|---|---|---|
| A client displays old results twice | Its stored cursor and reconnect logic | [Host paging example](../reference/python-api.md#cursor-contract) |
| A model never proposes an expected tool | The inventory for that attempt | Role, plugin, route capability and approval policy |
| An approved call has no visible result | Journal settlement and any active job | Recovery and retained output before re-execution |
| A review misses a relevant change | The worker's source revision and grant | Diff base, member generation and delivered ranges |
| A majority produces no recommendation | Per-option supporting routes and reported identities | Required seats, abstentions and missing assessments |
| A green check appears stale | Which files were in scope and when they changed | Compare `spec status` with the saved exit |

[Operator manual](../MANUAL.md) · [Visual atlas](../diagrams/README.md) · [Source-level usage reference](../../USAGE.md)
