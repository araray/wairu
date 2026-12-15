# Wairu questions and troubleshooting

[Documentation](README.md) · [Reference card](REFERENCE-CARD.md) · [Exit codes](reference/headless-output.md#exit-codes)

If a run stopped unexpectedly, preserve stdout, stderr and the exit code
separately. Return to the directory where it started. Keep the same
profile and data home. Read `wairu turn recovery TURN_ID` before repeating
the prompt.

[Setup](#getting-started) · [Unexpected behavior](#tools-and-verification) ·
[Interruptions](#recovery-and-history) · [Group decisions](#personas-swarm-and-council) ·
[Costs and privacy](#costs-context-and-privacy) · [Automation](#scripts-and-clients)

## Getting started

### Can I try it without a provider account?

Open [the Council lab](https://x-y.dev/projects/wairu/lab/) or download
[its single HTML file](lab/index.html) and open it locally. Change an
abstention to a vote. Then alias two seats to the same model. You can
explore the decision rule without paying for a ballot. For a CLI exercise,
use `wairu status` and the [two example streams](examples/README.md).
The lab simulates the voting rule. It never generates model replies.

### Can I use Wairu outside a software repository?

Yes. Choose a folder for the material you are willing to share. Give
reviewers a small brief, define which claims need source lines and ask
each for a different kind of analysis. The [public library exercise](guides/research-and-deliberation.md)
does this with two text files. Git comparisons and managed worktrees
require an appropriate repository.

### My installed command differs from this guide. Which should I trust?

Run `wairu --version` and the exact subcommand's `--help` in the environment
that launches the job. Compare the executable selected by `command -v wairu`
on POSIX or `Get-Command wairu` on PowerShell with the environment you
installed into. These guides track the checkout. Some commands require
extras or a newer build. [Installation options](guides/getting-started.md)

### Status works, but the first request exits 3. Why?

Local inspection can succeed before provider or storage initialization.
Look at `state` in the structured result. For `provider_credentials_required`
check the named variable in the **launching process**. For
`provider_dependency_missing` check the package in that interpreter.
For `storage_unavailable` inspect the configured session and vector
backends. A replacement API key will not repair a missing storage adapter.
[Provider setup](guides/providers-and-secrets.md)

### Why did a custom profile lose a provider?

Check `wairu config path` and `wairu config snapshot --scope runtime`
with the same `--config` or `WAIRU_CONFIG` as the failing process.
The runtime and MCP scopes use the explicit file in place of the user
file. The CLI scope overlays it. Supply the full runtime settings you
intend to use and keep credentials in their configured secret source.
[Precedence](reference/configuration.md#layers-and-precedence)

## Tools and verification

### I allowed run_command. Why can't the model see it?

Check the engine, model capability, available plugins, persona contract
and permission mode. Under headless `deny-all` an explicit allowlist
cannot restore a gated tool. Under `default` or `allow-low` an explicit
tool name can admit it. A tool offered for deferred review may still
need a human decision. [Trace the actual checks](architecture/README.md#2-where-a-tool-call-can-stop)

### Why did a file read succeed under deny-all?

An ungated tool can still be offered. Approval policy governs gated
actions. It provides no isolation from data a permitted reader can see.
Start in a directory containing only the intended sources, inspect
instructions and narrow the effective catalog. Review the chosen
provider before sending any prompt.

### Wairu proposed the right patch. Why is the file unchanged?

Inspect `wairu turn diff TURN_ID`. A pending review has no confirmed
write. A denied proposal, a target edited after review and a partial
group each need a different response. Compare the current file with the
saved proposal before asking for a fresh one. A patch printed as prose
also cannot establish that it reached disk.

### The tests passed and the run exited 11. Is that possible?

Yes. A command can exit zero on the original code. A required edit needs
a confirmed native change for the requested path. A shell write or a
change later reverted can leave that requirement unsatisfied. Compare
`required_edits.missing` and any unconfirmed paths with the receipts and
the current diff. [Edit and verifier exercise](guides/verified-fix.md)

### The model says “done” and CI reports exit 9. Which result matters?

Read `required_check`. Compare the required command with the command
that ran, its working directory, exit code and place in the turn. A
different test or a successful test before a subsequent edit may leave
the final change unverified. Review any changes to the test itself.
For a specification, inspect [freshness](guides/spec-workflows.md#3-recheck-freshness-before-release)
before publishing.

### Should I just raise the tool limit after exit 6?

Look at `tool_stop`, then the last two rounds. If both read the same
unchanged lines, point to the missing test or decision. If both commands
failed during collection, resolve the environment or target first.
Increasing a round limit cannot supply missing dependencies. Use
`wairu trace loops --turn TURN_ID` where trace data is available.

## Recovery and history

### My terminal closed. Will reopening it run an edit twice?

Find the recorded turn. Use `wairu session list --pending` for unfinished
conversations and `wairu turn list` for standalone work. Inspect
`turn recovery` and `turn diff`. A settled operation has evidence that
can be reused. A started operation without a result needs investigation.
Opening a fresh prompt begins new work and may repeat the effect.
[Engine-specific recovery](guides/recover-a-turn.md)

### Why is my Council history empty when I have a memo?

Check the workspace, session and data home. The conversation view can
show a narrower set than the workspace. A closed memo has different
visibility from an open round. Try `wairu council show COUNCIL_ID` from
the original directory. On POSIX, an explicit `XDG_DATA_HOME` follows
you even if you change `HOME`. The journal otherwise defaults to
`~/.local/share/wairu/journal`.

### Is it safe to retry an unknown outcome?

| Missing evidence | What to establish first |
|---|---|
| Provider reply | Whether a second charge or duplicate request is acceptable |
| Shell exit | Whether the process is still running and what files or services changed |
| MCP response | Whether the remote tool already created, updated or sent something |
| Local control acknowledgement | Whether the original command ID was accepted |
| Final JSONL frame | Whether the producer exited, detached or left a recoverable turn |

An unknown outcome leaves more than one explanation open. Use the action
offered by recovery for that specific boundary. [Provider retry and effect resolution](guides/recover-a-turn.md)

### My approval was rejected as stale. Can I substitute the latest number?

Read the new approval in full. The pending request, arguments or file
revision may have changed. Use the current reviewed cursor only after
confirming the decision still applies. A JSONL frame's `seq` counts output
from one invocation. It cannot stand in for `through_seq`.

## Personas, Swarm and Council

### Do I need three models to hear three perspectives?

A participant binds a name and role to a route. Different roles can use
the same model to explore distinct arguments. The same underlying model
can share blind spots across all three replies. Council can require
distinct supporting routes and model identities. Inspect what actually
served the ballots before claiming independent support. [Persona guide](guides/personas.md)

### Should I use a discussion, a Swarm or a Council?

If the question keeps changing, invite participants. If a claim can be
checked independently, give a worker the source and a specific assignment.
If the alternatives are clear, convene a Council with a shared brief and
explicit options. You can stop after any step. A good discussion can
reveal that the proposed decision is premature.

### A worker cited the right line but drew the wrong conclusion. What now?

Open `wairu swarm reads BATCH --member 1`. Retrieve the relevant receipt
and compare the delivered range with the report. In the library case
the front-desk survey describes **current visitors**. Even a perfect
quotation cannot establish what absent visitors want. Ask the worker
which population the claim covers. Keep the original generation so the
correction can be compared. [Follow-up choices](guides/swarm.md#4-pick-the-next-operation)

### Can a reviewer write to my checkout?

The ordinary review assignment uses read-only tools. A writer needs an
explicit managed worktree assignment. Inspect the proposed base, worktree,
check result and resulting head before reviewing a landing. A passing
writer check describes that revision. [Worktree workflow](guides/swarm-and-council.md)

### Why did two votes for one option produce no recommendation?

Read the per-option support, required seats, routes, reported model
identities and missing assessments. Two aliases may resolve to the same
model. A required seat can also withhold support. Inspect the memo before
deciding whether to collect more evidence, change the question or accept
an unresolved result. [Try the voting lab](https://x-y.dev/projects/wairu/lab/)

### Does every voter see all of my worker reports?

Review the evidence packet and grants for each seat. A worker's access
does not automatically carry over to a voter. Check generation, read
range, brief, evidence digest and destination before sending. If the
preview changed, review it again. [Pin a Council plan](guides/council.md)

### How should I report a tie?

Name both options, the strongest objection to each, the shared finding
and the next observation likely to change the outcome. In the
[worked split vote](guides/research-and-deliberation.md#5-read-a-split-vote),
the seats prefer different schedules but both lack crucial evidence.
A later [poll](COUNCIL_POLLS.md) can test a narrower question while
preserving the original disagreement.

## Costs, context and privacy

### Is a three-seat discussion three model calls?

An ordinary complete three-seat voting round schedules three. The fixed
facilitated method with three voters schedules seven. Repeated rounds,
evidence requests, corrections and audits can add work. Compare the
preview with `wairu council usage COUNCIL_ID --attempts`. Track workers
separately with `wairu swarm usage BATCH --attempts`. [Spending guide](COUNCIL_USAGE.md)

### Does zero usage mean a run was free?

Check `tokens_used_source` and per-attempt coverage. A provider may omit
usage or a connection may drop before settlement. Estimates, reported
fees and reserved budget measure different things. Reconcile incomplete
attempts against provider records before deciding to retry.

### Why is a short question taking so much context?

The request can include tool schemas, repository instructions, selected
history and earlier results. Compare the same draft with different
catalogs. Check what capability disappears before narrowing the tool set.
[Measured example](guides/inspect-context-and-traces.md)

### What can I share in a bug report?

Start with the version, OS, selected engine, a minimal synthetic input,
exit code and a redacted error. Keep raw journals, traces, arguments,
source excerpts, environment values and private objections out of public
issues. Inspect exported memos for identifying details even when using
a shareable view.

## Scripts and clients

### My JSON parser failed on a valid run. What should I check?

Keep stderr separate. Read `json` once after exit or `jsonl` one complete
line at a time. A usage error can leave stdout empty. For a stream,
validate the version and sequence, require a terminal result and save
the producer's exit separately. [Try the broken-stream exercise](examples/README.md)

### My dashboard duplicates entries after reconnecting. Which ID should I save?

Persist the host cursor only after processing the corresponding records.
Keep the snapshot boundary while paging. Use the client pagination
contract for the selected view. A new invocation can restart frame
numbers from one. [Python example and cursor contract](reference/python-api.md#cursor-contract)
