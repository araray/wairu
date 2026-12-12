# Recover, approve and steer recorded work

Recorded Lite turns keep model requests, tool proposals, approval decisions
and settled outcomes in a private journal. Recovery reuses settled results
and gives you a separate path for an effect whose outcome is unknown.

![Recorded turn lifecycle: a prompt opens a turn; each step records a model request, tool proposals, approvals and results in the journal; the turn either closes with a result or stops at a recoverable boundary that you inspect with turn recovery and continue with --resume-turn, retry-provider, or archive.](../diagrams/recorded-turn-recovery.svg)

A recorded turn alternates between model requests and tool work until it
answers. Wairu records requests and approvals at admission and commits
their outcomes as they settle. If the process stops, use `turn recovery`
to see the last settled boundary and the available recovery actions.

## Which work is recorded?

| Surface | Recorded by default? | Turn on |
|---|---|---|
| `wairu-next run` (Lite) | Yes | `--no-record-turns` to opt out |
| `wairu run` | Per profile (`[wairu.interactive] record_turns`) | `--record-turns` |
| `wairu -p` / `wairu-next -p` | No | `--record-turn`, or any flag that implies it |
| `wairu acp` | Yes (recorded Lite sessions) | |
| Swarm batches, councils with `--record` | Yes | |

Recovery commands must run in the **same workspace** (the resolved current
directory) with the **same profile**.

## Find the turn

```sh
wairu-next turn list                      # newest first, JSON
wairu-next session list --pending         # conversations with unfinished turns
wairu-next status --workspace             # conversations and headless work here
```

A headless run prints `Recorded coding turn TURN_ID` on stderr.

## Look before you continue

```sh
wairu-next turn recovery TURN_ID          # next boundary, incomplete work, spending holds
wairu-next turn show TURN_ID              # committed call states and through_seq
wairu-next turn watch TURN_ID --once      # current cursor and activity
wairu-next turn diff TURN_ID              # reviewed file changes and outcomes
```

The recovery view lists edits with a saved review, including edits still
awaiting approval and edits stopped as stale before dispatch. Follow the
`turn diff` command in **Details** to see the original reviewed patch.

Most control commands take `--at N`, the **journal cursor you reviewed**
(`through_seq` in `turn show`). If the turn moved since you looked, the
command is rejected and you re-read. Reuse `--command-id UUID` to retry a
submission safely.

## Common situations

### The process died or the terminal closed

```sh
wairu-next run --continue                 # reopen the latest conversation here
wairu-next run --resume-turn TURN_ID      # reopen one interactive turn
wairu-next --resume-turn TURN_ID --output-format jsonl   # headless
```

Settled tool results are reused. Completed turns replay their saved result
without contacting the provider.

### The provider outcome is unknown

The request may or may not have been processed (and billed). Wairu will not
resend on its own. The process exits 1. JSON output carries
`state: "provider_outcome_unknown"` and, when a pinned resend is possible,
`recovery.through_seq`; the JSONL `result` frame adds `status: "unsettled"`.
Text mode prints this hint on stderr:

```text
To retry the provider at this boundary, run with the same profile:
  wairu --resume-turn TURN_ID --retry-provider-at THROUGH_SEQ
Resending may incur a second provider charge.
```

Equivalent two-step form: `wairu-next turn retry-provider TURN_ID --at
THROUGH_SEQ`, then `--resume-turn`. In the terminal: `/recovery`, then
`/retry-provider CURSOR --resume`.

### Approve a tool call from another terminal

Start the run with `--review-tools` (optionally `--review-only TOOL,...`):

```sh
wairu-next -p "Implement and verify the change" --review-tools --output-format jsonl
# second terminal, same workspace
wairu-next turn approval TURN_ID                          # private arguments and diff preview
wairu-next turn decide TURN_ID REQUEST_ID allow --at SEQUENCE
wairu-next turn decide TURN_ID REQUEST_ID deny --at SEQUENCE --reason "Add a depth limit first"
```

`--review-tools` cannot be combined with `--permission-mode deny-all`.

### Answer a question the model asked

Start with `--allow-questions`, then:

```sh
wairu-next turn question TURN_ID
wairu-next turn answer TURN_ID QUESTION_ID --at REVISION --choice CHOICE_ID
wairu-next turn answer TURN_ID QUESTION_ID --at REVISION --text "Use the 2D board"
printf '%s' '{"text":"Use the 2D board"}' | wairu-next turn answer TURN_ID QUESTION_ID --at REVISION --answer-file -
```

### Correct the model mid-run

Start with `--allow-steering`, then:

```sh
printf '%s\n' 'Cover the invalid-input case before finishing.' |
  wairu-next turn steer TURN_ID - --at SEQUENCE
```

Corrections join the next model request. Up to eight per turn, 4,096 UTF-8
bytes each. In the terminal use `/steer TEXT`.

### Pause or stop a headless turn

```sh
wairu-next turn pause TURN_ID --at SEQUENCE     # original process exits 10 (paused)
wairu-next --resume-turn TURN_ID                 # continue later
wairu-next turn cancel TURN_ID --at SEQUENCE    # original process exits 130 (cancelled)
```

Both work even if the owning process already exited.

### An interrupted shell command or MCP call left an unknown effect

```sh
wairu-next turn resolve-shell --help
wairu-next turn resolve-mcp --help
```

Inspect the workspace, then attach what you observed so the turn can
continue without repeating the effect.

`turn recovery TURN_ID` prints the command for the current boundary.
For headless Darwin it uses the invocation ID and reviewed journal cursor.
For Lite it uses the effect sequence and reviewed cursor. Supply
`--result FILE` with the observed exit or `--unknown REASON` when the
exit is uncertain. Add `--json` to read the action programmatically.

### A file changed before an interactive Darwin edit ran

Run `/resume-turn` in the original conversation. Darwin records the old file
review as stale and sends that outcome to the model at the original tool call.
The model can re-read the current file and submit a new proposal for approval.
Use `/recovery` or `wairu turn show TURN_ID` to find the stale review receipt.
The original decision stays in the journal, and the stale edit stays blocked
even if the file returns to its earlier contents.

### A post-tool hook was interrupted after an edit or command

For a recorded Darwin turn, open `/recovery`. If the hook has yet to
start and its input is saved, `/resume-turn` runs it and continues
from the original tool result.

If the hook might have started, inspect its effects first. When
`/recovery` offers `skip-hook`, use
`/recovery skip-hook CURSOR --resume` to continue from the original
result. The receipt distinguishes an unstarted hook from one whose
outcome is unknown.

From another terminal in the same workspace, use
`wairu turn show TURN_ID` to read `through_seq`, then run
`wairu turn skip-hook TURN_ID --at SEQUENCE`. The conversation can
then continue with `/resume-turn`.

For a recorded headless Darwin shell call or file edit, use
`wairu --resume-turn TURN_ID` to continue. A saved and unstarted
post-tool hook runs before the turn observes the original result. If the CLI asks for a
reviewed skip, use the same `turn show` and `turn skip-hook` commands
after inspecting the hook's effects. An interrupted pre-tool hook or
a shell command with no confirmed exit still requires inspection.

For a policy-approved built-in single-file edit, Wairu can resume when
the edit receipt is saved or the file matches the exact approved
post-image. If the file differs and the receipt is missing, Wairu stops
for inspection. A verified post-image can recover the edit after a cut
before tool settlement. In that case a configured post-tool hook needs
a reviewed skip because its original input was never saved.

### Recover a grouped patch from the Darwin terminal

In a recorded Darwin session, ask Wairu to use `patch_files` for a
change that spans several files. AVUI shows one approval with the full
diff. If you enabled shared approvals, `wairu turn review TURN_ID
--socket SOCKET` shows that same diff and gives you the review ID for
`--approve` or `--deny`.

Reopen the same conversation and run `/recovery`, then `/resume-turn`.
Wairu reports which approved file images reached disk. If the group
only partly applied, Darwin can re-read and patch the remaining files
with a fresh approval. When a review became stale before dispatch, the
original call has zero writes and the replacement gets its own diff.

Run `/diff TURN` for the saved reviews and outcomes. To undo a settled
local file edit with retained images, select it in the diff view, press **u** to preview
the reversal, then **a** to apply. `/undo TURN --operation N` shows the
same preview as a terminal command. A stopped group can restore its
confirmed writes while preserving changes from later operations.

### Recover a grouped patch from headless Darwin

```sh
wairu --engine darwin --record-turn -p "Update both modules and verify them." \
  --allowed-tools patch_files,run_command --require-check "python -m pytest -q"
wairu turn recovery TURN_ID
wairu --resume-turn TURN_ID
```

After a stop during `patch_files`, resume checks the approved file
images and gives the original tool call a result. A partial patch
leaves completed writes in place. Darwin can re-read the unfinished
files and propose a new patch against their current revisions. If
the review became stale before dispatch, the original call receives
`stale_target` and Darwin can propose a replacement. The required
check runs under its own policy.

### Recover a source page from a headless Darwin turn

Set `[wairu.darwin].headless_read_observation_bytes = 4096` in the
profile used to open the recorded turn. The limit is pinned at opening.
After a successful local `read_file_lines` or `read_file_ranges`, the
turn can resume from the saved page even if the live file changed. Use
`wairu turn show TURN_ID` to inspect the saved reader, iteration and size.
A new read checks the current revision before editing it. The default
limit is zero, so retaining these pages is opt-in.

### Give up on the turn but keep the conversation

```sh
wairu-next turn archive TURN_ID --session SESSION_ID --at SEQUENCE
```

The interrupted turn stays in the journal, workspace edits stay on disk, and
the conversation continues from the verified pre-turn history. In the
terminal: `/archive-review`, then `/archive CURSOR`.

## Exit codes that mean "look at the journal"

| Exit | Meaning | First command |
|---|---|---|
| 1 + `unsettled` | Unknown provider outcome or other recoverable state | `turn recovery TURN_ID` |
| 6 | Tools stalled on repeated work | `trace loops --turn TURN_ID` |
| 8 | Incomplete answer | `turn usage TURN_ID --attempts` |
| 9 | Required check did not pass | `turn show TURN_ID` |
| 10 | Paused | `--resume-turn TURN_ID` |
| 130 | Interrupted or cancelled | `turn recovery TURN_ID` |

## Related

- [Headless output and exit codes](../reference/headless-output.md)
- [Inspect context and traces](inspect-context-and-traces.md)
- USAGE sections: [Review one tool call](../../USAGE.md#review-one-tool-call-in-a-headless-run),
  [Pause](../../USAGE.md#pause-a-recorded-headless-turn),
  [Stop](../../USAGE.md#stop-a-recorded-headless-turn).
