# Work in the terminal

[Documentation](../README.md) / [REPL directory](../reference/repl.md) / Terminal guide

A shared CI wrapper allows `run_command`. One job adds `deny-all`. You
need to tell the team whether the shell is available, then improve the CLI
help so the next reader can find the answer. Use a working branch of
Wairu with its development dependencies installed. For a smaller standalone
practice project, use the [disposable edit lab](verified-fix.md).

For `wairu-next run --tui-backend avui` see the [illustrated NEXT guide](next-views.md).
It covers the theme picker, active worker progress and the Council follow-up browser.

## Set the boundary

Start `wairu run --record-turns --model INSTANCE:MODEL` in the project root.
Use `--tui-backend avui` to select AVUI when installed. The
classic terminal also accepts slash commands. Use `/help COMMAND` without
a second slash, for example `/help permission`.

```text
/status
/tools
/permission ask
/context Does deny-all override an explicitly allowed tool?
```

Check the provider, working directory, recording state and effective tools.
The last line previews the draft locally. To send the actual question,
type it without `/context`. Try “Read HeadlessApprovalPolicy and its
CLI tests. Explain whether an allowed shell tool can run under deny-all.
Give me the relevant lines. Leave the working tree unchanged.” Deny an
unexpected write. Plain-language instructions express intent, while
the approval policy determines which tools can execute.

## Turn the explanation into a change

```text
/verify python -m pytest -q tests/cli/test_headless.py
/verify reserve
```

Then ask “Improve the permission mode help in src/wairu/cli/main.py.
Preserve the existing policy and its tests.” Inspect the new wording and
the entire verifier command in the approval views. A shell command can execute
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
| The active task needs a correction | `/steer Keep the policy unchanged` | A recorded turn takes the correction at its next model boundary. A request already in flight keeps its original input |
| The next task is independent | `/queue add Check the new help against --allowed-tools` | AVUI keeps the follow-up for a later turn. Inspect with `/queue list` |
| You need a short clarification | `/btw Which tools are ungated?` | A separate question uses recent completed exchanges. It can incur another model charge |
| Work must stop | `/cancel` in the owning AVUI terminal | Stops the active turn and pauses queued follow-ups. Inspect existing effects before continuing |

In AVUI, Escape hides the side pane, `/btw` reopens it, and `/close` in
the pane ends it. A new `/btw QUESTION` starts a fresh side exchange.
Use `/queue manage` to review waiting prompts before resuming the queue.

## Keep a long investigation legible

Use `/quote src/wairu/sessions/approval_policy.py 65 75` in AVUI to stage the exact lines in an unsent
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
`wairu run --continue` reopens the latest conversation.
For a particular one, use `wairu session list` and
`wairu run --resume SESSION_ID`. Inside the conversation use
`/recovery` to inspect pending work. A provider retry is a separate
decision that can cost money. [Recovery guide](recover-a-turn.md)
