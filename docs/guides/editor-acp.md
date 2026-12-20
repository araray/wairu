# Use Wairu from an ACP editor

> **Conditional feature.** `wairu acp` needs the `acp` extra
> (`pip install -e ".[acp]"`, which installs `agent-client-protocol`). Without
> it the command prints `Install Wairu with the acp extra to use this command.`
> and exits 2. There is no `acp serve` subcommand.

`wairu acp` runs Wairu as an [Agent Client Protocol](https://agentclientprotocol.com/)
v1 agent on stdio. Wairu uses recorded Lite by default. The editor sends
prompts, reads responses and tool status, and receives requests for
one-time permission on gated tools.

## Register the agent

Use absolute paths. Example for Zed's `agent_servers` setting (paths are
placeholders):

```json
{
  "agent_servers": {
    "Wairu": {
      "type": "custom",
      "command": "/absolute/path/to/venv/bin/wairu",
      "args": ["--config", "/absolute/path/to/profile.toml", "acp", "--workspace", "/absolute/path/to/project"]
    }
  }
}
```

- `--workspace DIR` binds the process to that checkout (default: the
  editor's working directory).
- Global options such as `--config` go **before** `acp`.
- Model, tools, and hooks come from the Wairu profile, not the editor.

Open a Wairu thread and type `/` in the editor's message box to see the
commands for that session's engine. The command list is also available
when you reopen the thread.

Wairu keeps an idle SQLite journal connection open while the editor is
connected. Each receipt commits independently. Set
`[wairu.protocol].keep_journal_open = false` in the launch profile and
reconnect to use per-operation connections.

## Run recorded Darwin in the editor

Add `--engine darwin` after `acp` in a separate agent entry. Create a new
editor session with that entry. Darwin accepts text, inline images,
resource links, embedded resources, and the `wairu.dev/responseSchema`
extension. Image prompts need a direct model with known vision support.
The recorded turn keeps the original attachments for recovery. The
conversation shows the prompt caption, and later turns have their own
attachments.

Before applying an approved native
single-file or grouped change, Wairu checks the input buffers and
revalidates the reviewed file images on disk. Save or reconcile a
conflicting buffer, then send `/resume` to continue the original review.

Grouped patches use one approval for the whole diff. After an
interruption, Wairu inspects each saved file image before reporting the
result to Darwin. Review the reported paths if only part of the patch
landed. Resume observes the recorded operation without replaying its writes.

Add `--edit-handoff` to give the editor ownership of approved file changes.
In standard ACP, apply and save the reviewed diff in the editor and choose
**Verify saved edit** or **Verify saved patch**. An editor that negotiates
`wairu.dev/versionedEdit` can compare the input revisions and apply the
reviewed text directly. A lost reply keeps the same request ID and file
images on resume. Wairu checks the editor buffers and saved files before
reporting the outcome to Darwin.

When the editor advertises ACP file reads, Darwin can use
`read_editor_lines` to inspect unsaved workspace text. Numbered pages
include an editor revision and a revision-pinned continuation. To recover
the exact bounded tool result after an interruption, set
`repl_read_observation_bytes = 4096` under `[wairu.darwin]`. This setting
limits how many bytes per read can be saved in the private journal. The
default of zero disables these read checkpoints. Resume with an editor
that still advertises file reads.

Use `/recovery` to see a pending approval or an unconfirmed provider
attempt. `/retry-provider TURN_ID NUMBER` authorizes one resend of the
original request and continues the turn. Cancelling a Darwin prompt
stops its coordinator and leaves its durable work available to resume.
Reopen the session using the same Darwin agent entry.

The editor displays tool calls as Darwin records them. Pending
approvals, running tools and recorded outcomes use the same cards after
recovery. Reopening restores the latest turn's tool cards. A tool with
an unconfirmed outcome remains available for inspection. Clients that
opt in to `wairu.dev/darwinActivity` and ACP notices can also show live
model phases and reported token counts.

Use `/archive-review` to inspect the last settled exchange, recorded
effects and outstanding work. If you want to continue with a fresh
prompt, send the exact `/archive TURN_ID SEQUENCE` shown in the review.
Wairu closes the interrupted turn and keeps its receipts and workspace
effects. The fresh prompt can use the earlier settled dialogue. If a
coordinator still owns the turn, cancel it or wait and review again.
In editors that handle slash commands locally, enter `archive-review`
and `archive TURN_ID SEQUENCE` in the composer.

From a terminal in the same workspace, use `wairu turn show TURN_ID`
to read the current `through_seq`, then run
`wairu turn steer TURN_ID --at SEQUENCE "Your correction"`. An ACP
client can send the same correction while a prompt is running through
`wairu.dev/darwinSteer`. Wairu applies it at a later model boundary and
keeps the original review for any pending tool. `/recovery` shows the
receipt. Set `[wairu.darwin].repl_editor_steering = false` to disable
steering for new editor turns.

Optional launch flags: `--edit-handoff` (the editor applies and saves
approved edits; Wairu verifies the saved bytes), `--trace-dir DIR` plus
`--trace-context`, `--trace-http`, `--trace-http-bodies MINUTES`,
`--trace-workers`.

## What the editor can send

| Input | Notes |
|---|---|
| Text | Ordinary prompt. |
| Images | PNG, JPEG, GIF, WebP as base64 blocks; up to 8 images and 10 MiB decoded per prompt. Needs a vision route. |
| File mentions / resource links | Resolved inside the workspace; opened only through normal tools and permissions. |
| Embedded text | Used verbatim, including unsaved buffer changes. Text and resources share a 32 KiB prompt limit. |

## Lite recovery commands typed in the editor

Send these as their own prompts in the original editor session:

| Prompt | Does |
|---|---|
| `resume` | Continue an interrupted turn, reopen a pending approval or question, or run a ready background answer. |
| `resume TURN_ID` | Run an exact prompt queued by a companion client. |
| `recovery` | Refresh recovery coordinates for an unsettled request. |
| `retry-provider TURN_ID CURSOR` | Authorize one resend (may be billed twice), then send `resume`. |
| `archive-review`, then `archive TURN_ID CURSOR` | Abandon the interrupted turn and continue from verified history. |
| `answer ID JSON` | Answer a recorded question when the editor has no form UI. |
| `questions`, `question` | Browse background questions (with `background_questions = true`). |

## Profile settings that matter for editors

```toml
[wairu.protocol]
tool_loop = "coding"
interactive_questions = true     # blocking questions (forms or text fallback)
# background_questions = true    # let a turn finish while a question stays open
# accept_attached_prompts = true # run prompts queued by a companion client
```

Use a profile without pre-tool or post-tool hooks for `--edit-handoff`.

## For editor integrators

- Wairu advertises its extensions under `agentCapabilities._meta` with the
  `wairu.dev/` prefix.
- `_meta["wairu.dev/responseSchema"]` on a fresh `session/prompt` requests a
  validated JSON answer; the result carries
  `_meta["wairu.dev/responseValidation"]`.
- `_meta["wairu.dev/trace"].file` names the trace capture when `--trace-dir`
  is set.
- Editors that advertise `"wairu.dev/versionedEdit": 1` and `fs.readTextFile`
  receive `_wairu.dev/applyReviewedEdit` requests for approved edits.

The full message shapes are in
[USAGE: Run Wairu in an ACP editor](../../USAGE.md#run-wairu-in-an-acp-editor).
