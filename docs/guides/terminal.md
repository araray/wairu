# Work in the terminal

[Documentation](../README.md) / [REPL directory](../reference/repl.md) / Terminal guide

Imagine a reviewer just asked why a three-item order costs 34 cents instead
of 30. You want to understand the bug before authorizing an edit. Use the
[two-file exercise](verified-fix.md#1-reproduce-a-small-failure) or substitute
a small test and implementation from your own checkout.

## Set the boundary

Start `wairu-next run --model INSTANCE:MODEL` in the project root.
In a compatible terminal the NEXT profile uses AVUI when installed. The
classic terminal also accepts slash commands. Use `/help COMMAND` without
a second slash, for example `/help permission`.

```text
/status
/tools
/permission ask
/context Why does quote(12, 3, 2) return 34?
```

Check the provider, working directory, recording state and effective tools.
The last line previews the draft locally. To send the actual question,
type it without `/context`. Start with “Read quote.py and verify.py. Explain
the arithmetic and propose a test. Leave both files unchanged.” Deny an
unexpected write. Plain-language instructions express intent, while
the approval policy determines which tools can execute.

## Turn the explanation into a change

```text
/verify python -B verify.py
/verify reserve
```

Then ask “Apply the discount to each item, floor the discounted unit price
at zero, and preserve verify.py.” Inspect the changed expression and the
entire verifier command in the approval views. A shell command can execute
project code. If a verifier will import a modified file, review that file
before approving the command.

```text
/diff
/diff workspace --unstaged
/usage last
/verify off
```

The first diff follows saved edit operations. The second includes current
unstaged Git changes, even those made outside Wairu. If the two differ,
establish why before undoing anything. `/verify off` affects new turns.

## Choose when a message should take effect

| Situation | Action | What happens |
|---|---|---|
| The active task needs a correction | `/steer Keep the function signature` | A recorded turn takes the correction at its next model boundary. A request already in flight keeps its original input |
| The next task is independent | `/queue add Review the floor case` | AVUI keeps the follow-up for a later turn. Inspect with `/queue list` |
| You need a short clarification | `/btw Why round in cents?` | A separate question uses recent completed exchanges. It can incur another model charge |
| Work must stop | `/cancel` in the owning AVUI terminal | Stops the active turn and pauses queued follow-ups. Inspect existing effects before continuing |

In AVUI, Escape hides the side pane, `/btw` reopens it, and `/close` in
the pane ends it. A new `/btw QUESTION` starts a fresh side exchange.
Use `/queue manage` to review waiting prompts before resuming the queue.

## Keep a long investigation legible

Use `/quote quote.py 1 2` in AVUI to stage the exact lines in an unsent
draft. To reduce old context in Lite, first inspect what would be carried
forward.

```text
/compact --preview --keep-recent 6
/compact history
```

If the preview offers a proposal and it includes the relevant constraints,
use `/compact --commit PROPOSAL --keep-recent 6` with that proposal digest.
Keep options consistent. Check `/compact show` and `/context DRAFT`.
The journal retains the full conversation. Only the selected handoff and
recent context need to fit the next request.

## Leave and return

`/quit --after-turn` waits for the current AVUI turn. At the shell,
`wairu-next run --continue` reopens the latest conversation.
For a particular one, use `wairu-next session list` and
`wairu-next run --resume SESSION_ID`. Inside the conversation use
`/recovery` to inspect pending work. A provider retry is a separate
decision that can cost money. [Recovery guide](recover-a-turn.md)
