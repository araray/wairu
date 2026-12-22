# Wairu Usage Guide

[Documentation](docs/README.md) · [Manual](docs/MANUAL.md) · [FAQ](docs/FAQ.md) · [Cheat sheet](docs/CHEATSHEET.md) · [Printable card](docs/REFERENCE-CARD.md)

This is the detailed operating reference for the source checkout. The examples
use `wairu`. Check the [profile settings](docs/reference/configuration.md)
for recording and terminal preferences. Check the
installed build with `wairu COMMAND --help` before scripting a preview
feature. An instance and a model are separated by a colon. Replace uppercase
placeholders with values from your configuration or the current run.

## Find what you need

| If you are here to… | Follow a guide | Jump to the details |
|---|---|---|
| Get a first answer | [Install](docs/guides/getting-started.md) · [Terminal](docs/guides/terminal.md) | [First run](#first-run) · [REPL](#repl-slash-commands) |
| Fix a bug under supervision | [Worked example](docs/guides/verified-fix.md) | [Approval policy](#tool-approval-policy) · [Exit codes](#exit-codes) |
| Reopen or diagnose a run | [Recovery](docs/guides/recover-a-turn.md) · [Inspect context](docs/guides/inspect-context-and-traces.md) | [Traces](#trace-inspection-and-context) · [Host](#clients-and-companion-hosts) |
| Give a reviewer a specific role | [Persona workshop](docs/guides/personas.md) | [Catalog and invitations](#personas-and-conversation-participants) |
| Split work across reviewers | [Swarm](docs/guides/swarm.md) | [Worker history](#swarm-assignments-and-worker-history) · [Worktrees](#worktree--isolated-git-assignments) |
| Investigate a question beyond code | [Six more hours](docs/guides/research-and-deliberation.md) · [Discussion kit](docs/examples/library/README.md) | [Research](#research--deep-research) · [Evidence](#deep-research-details) |
| Resolve a disagreement | [Council](docs/guides/council.md) · [Handoff](docs/guides/swarm-and-council.md) | [Decisions](#council-decisions-and-evidence) · [Recovery](#council-recovery-and-source-audits) |
| Automate checks | [Python examples](docs/examples/README.md) · [CI](docs/guides/headless-automation.md) | [JSONL](docs/reference/headless-output.md) · [API](docs/reference/python-api.md) |
| Work from a specification | [OpenSpec and Spec Kit](docs/guides/spec-workflows.md) | [Spec-driven workflows](#spec-driven-workflows) |

## Table of Contents

**Use Wairu** · [Getting Started](#getting-started) ·
[Global Options](#global-options) · [Commands](#commands) ·
[REPL Slash Commands](#repl-slash-commands) ·
[Headless / Scripting Mode](#headless--scripting-mode) · [Troubleshooting](#troubleshooting)

**Commands by name** · [run](#run--interactive-repl) · [fly](#fly--autonomous-mode) ·
[research](#research--deep-research) · [workflow](#workflow) · [worktree](#worktree--isolated-git-assignments) ·
[goal](#goal) · [status](#status) · [config](#config) · [plugin](#plugin) ·
[mcp](#mcp) · [daemon](#daemon) · [init](#init) · [All commands](docs/reference/commands.md)

**Follow work** · [Coding turns and recovery](#coding-turns-and-recovery) ·
[Swarm](#swarm-assignments-and-worker-history) · [Workspace changes and jobs](#workspace-changes-and-jobs) ·
[Trace inspection and context](#trace-inspection-and-context) ·
[Council](#council-decisions-and-evidence) · [Participants](#personas-and-conversation-participants) ·
[Source audits](#council-recovery-and-source-audits) · [Clients](#clients-and-companion-hosts)

**Extend and configure** · [Execution engines](#execution-engines-lite-vs-darwin) ·
[Plugins and tools](#plugin--tool-catalog) · [Personas and skills](#personas--skills) ·
[Long-term memory](#long-term-memory) · [MCP](#mcp-client--server) ·
[Multimodal I/O](#multimodal-io) · [Moderation](#content-moderation) ·
[Model router](#smart-model-router) · [Project intelligence and hooks](#project-intelligence--hooks) ·
[Configuration](#configuration-reference) · [Spec-driven workflows](#spec-driven-workflows)

## Getting Started

### Prerequisites

1. Python 3.11 or later.
2. `namandu-llmcore >= 0.56.0` (installed with wairu).
3. A configured LLM provider and any credentials it requires.

### Provider configuration

Provider keys can come from environment variables, a session-only key, or
the system keyring. Use `wairu auth list` in a shell or `/auth` in a conversation
to inspect the credential sources.

```bash
# Use a configured instance. The keyring prompt hides the key.
wairu auth add deepseek
wairu auth list deepseek
wairu status
```

Inside Wairu, use `/auth session openrouter --env-file "/path/to/private.env" --env-var OPENROUTER_API_KEY_NEW`
to read one entry for the current process. Use `/auth add` with the same flags
to save that entry in the system keyring. Both flags are required. Wairu binds
the key to the selected provider and endpoint. A configured or exported key
takes precedence. Then `/model openrouter:z-ai/glm-5.3-flash` selects the exact
model.

Pick a provider/model per invocation with `--provider` / `--model`, or set a
default in config (`wairu init` writes a starter file). The shipped
`default_provider` is `ollama`; change it to your preferred provider.
Passing `--provider INSTANCE` alone uses that instance's default model for
interactive chat and headless prompts. Add `--model` to choose a different model.
If the interactive terminal starts without a working model, submitting a draft
opens the model picker. After setup, edit the restored draft or press Enter to
send it. Cancelling the picker returns to the same draft.
If a provider changes the reasoning levels for a saved route, pressing Enter
opens the effort picker before sending. Choose an available level, then press
Enter again to send the preserved draft.

### First run

```bash
wairu status                                         # read-only: config + providers, no model call
wairu -p "hello" --model deepseek:deepseek-chat      # one-shot smoke test
wairu run --record-turns --model deepseek:deepseek-chat   # recorded terminal
```

`--model INSTANCE:MODEL` selects the configured provider instance and the
exact model in one value. See [CLI entry points](docs/reference/cli.md#entry-points).

## Coding turns and recovery

### Dependent tool calls and local review swarms

Lite uses the coding loop by default so the model can inspect a file, revise it
and run a verifier in one turn. `/status` shows the effective tool loop. For
unrecorded turns, select the legacy profile for a single tool round followed
by a model response with the tools disabled.

```toml
[wairu.protocol]
tool_loop = "legacy"
```

Recording a turn or setting a schema token budget enables the coding loop.
In the coding loop, each step receives the permitted tools until the round
limit. The last model request receives the remaining evidence for its answer.
A failed verifier appears as `ok: false` in headless JSON.

Set `max_tool_rounds` in `[wairu.protocol]` to change the limit for new Lite
turns in the REPL, AVUI, and `-p`. New recorded Lite turns default to eight
tool-capable steps. Unrecorded coding turns default to five. Use
`--max-tool-rounds N` with `wairu run` or `wairu -p` to override the
profile. In the terminal, use `/tools limit N` for new turns in the current
conversation and `/tools limit default` to restore the profile value. Set the
limit to `0` for a reply without tools. A legacy turn still has at most one
tool round.
`/status` shows the limit for new turns. Recorded turns resume with their
original limit and keep the existing approval and spending rules.

Use `--require-edit PATH` with `wairu run` or `wairu -p` to require a
settled native edit to an exact workspace file. Repeat the option for
each file. The option enables recording and uses the normal tool
approval rules. In Lite, if the model answers before making the required changes,
Wairu requests one correction within the turn's tool budget. A missing
edit marks the outcome incomplete and returns exit code 11 in headless
mode. Before closing a new turn, Wairu checks that the current files
still match the recorded edit results. A reverted, replaced or unreadable
file leaves its edit unconfirmed. Wairu preserves the current file and
saves the verdict for later replay. `--require-check COMMAND` can also
require a passing verifier.

When you use both options, Wairu checks the approved file images at
verifier dispatch and settlement. A zero shell exit can still leave the
required check superseded. The report names the affected paths and
headless mode returns exit code 9 when the edits themselves are confirmed.

In headless Darwin, combine `--require-edit PATH` with
`--require-check COMMAND` to finish as soon as the exact named edits pass
the host verifier. Wairu runs the check after all named files have
approved edits. A failed check supplies the repair diagnostic before
the model decides what to do next. Subsequent decisions identify the
named files that still need confirmed edits. Set
`[wairu.darwin].headless_named_edit_progress = false` to omit that
guidance from new turns.

To reserve a patch-only decision after one further iteration on a failed
candidate, enable both settings in the profile used to start the turn.

```toml
[wairu.darwin]
headless_named_edit_focus_after = 1
headless_named_edit_scope_schema = true
```

The native patch schemas list the admitted paths and revisions for that
decision. If the model needs more evidence and budget remains, it can use
the ordinary tools before returning to the focused patch. Recorded turns
keep these settings when they resume.

Add `headless_named_edit_correct_rejection = true` to the same profile to
give one correction to a focused patch refused before dispatch. When the
candidate is still current and budget remains, the next model decision
can correct the patch under the same approval rules.

When a tool group settles at the limit, Wairu asks for a final answer with
tools disabled. That request asks the model to report verified results and
any remaining work. The terminal displays the limit when reached. Headless
JSON and JSONL results include `tool_round_limit_reached`, and recorded turns
expose it in `wairu turn show TURN_ID` once the last group has settled.
Reopened AVUI conversations and session previews retain the notice.
`/usage turn TURN_ID` and `wairu turn usage TURN_ID --json` expose the same limit.
The field describes the tool boundary. Completion and verification still
depend on the results of the individual calls.

If the tools-disabled request returns no text, Wairu makes one more request
using the settled results. This shares the single retry with the output-limit
redraft. If the reply is still blank, Wairu flags the turn as incomplete
(`empty_tool_synthesis`, exit code 8) and keeps the tool results.

When llmcore saves a native stream with an output-limit ending in a recorded
Lite text conversation, Wairu asks once for a shorter answer using the
settled tool results. The retry asks the model to keep the requested
format and required fields. Use `--response-schema PATH` if the headless
answer must pass JSON Schema validation. Tools are disabled for the
redraft. Restarting between replies preserves the effects and verifier
results. If
the redraft still lacks a verified normal ending, Wairu shows the saved
answer as incomplete and pauses queued follow-ups. The turn journal and
`/trace` retain both endings.

For new unbudgeted recorded Lite turns, add `max_output_tokens = 8192` to
`[wairu.protocol]` to request an output limit on each provider call. The
selected model route is pinned for the turn. The same limit applies to tool
feedback and the final reply, including after a restart. `/usage turn TURN_ID`
and `wairu turn usage TURN_ID` show the requested limit beside measured usage.
Guarded turns use the output limit on their spending budget.

On a direct route that supports a separate reasoning limit, set
`reasoning_tokens` in `[wairu.protocol]` for new unbudgeted recorded
Lite turns. For example, `max_output_tokens = 2400` and
`reasoning_tokens = 768` leave 1,632 output tokens for the answer or
tool calls when the model uses the full reasoning allowance. A value
of `0` uses the provider default. Wairu records both limits and reuses
them on retry and resume. `/usage turn TURN_ID` and
`wairu turn usage TURN_ID --json` show the requested limits separately
from measured usage.

Recorded Swarm workers on an unguarded direct route use this setting in
both buffered and streaming mode. With an llmcore version that supports a
per-request response reserve, a new worker turn reserves the greater of its
output limit and the configured `context_management.reserved_response_tokens`.
Set `reserve_output_context = false` in `[wairu.protocol]` to use llmcore's
ordinary context reserve. A resumed worker turn keeps its original limit and
per-request reserve. If required input cannot fit, Wairu records the amount
required and available before sending a generation request. Use
`stream_idle_seconds` in the same section to limit a native stream's idle time.

If a capped tool stream reaches a verified output-limit ending, Wairu
discards the tool proposal and asks once for a summary with tools disabled.
The turn remains incomplete. Headless exits with code 8 and marks the request
and result with `truncated_tool_stream`. `turn usage TURN_ID --attempts`
identifies the original cutoff.

Direct OpenAI Responses supports that recorded headless path when
`response.incomplete` reports `max_output_tokens` and its final snapshot
agrees with the streamed response. Claude Messages supports it when the
content blocks close, the stream reports `max_tokens`, and `message_stop`
arrives. This works with the direct Anthropic provider and the Command
Code Messages route, using either the SDK or direct HTTP. A disconnect
or conflicting terminal leaves the request unconfirmed for explicit
recovery.

On a compatible llmcore build, native tool results attach to the assistant
message that requested them. A reviewer can read a file, read it again after
an edit in a later assignment, and compare both results even when the service
reuses a tool-call ID. Recorded coding turns check the feedback protocol on
recovery. Resume with a build that supports the protocol used to save the turn.

New Lite turns include a failure code in native and flattened tool feedback, such as
`invalid_args`, `denied`, `stale_target`, or `execution_failed` when available.
Unexpected tool exceptions produce a short generic failure message. Their
implementation details stay out of model feedback and new tool receipts.

#### Limit the tool schemas sent to the model

Set the schema token budget for one launch or in your profile.

```sh
wairu --tool-schema-budget 2800 -p 'Inspect the test directory.'
wairu run --tool-schema-budget 2800
```

```toml
[wairu.protocol]
tool_schema_budget = 3072
# Optional initial list for this profile
# tool_schema_eager = ["read_file_lines", "recall_conversation"]
# Optional batch lookup by exact names
# tool_search_exact_names = true
```

A positive budget enables dependent tool rounds. File reads, search, edits and
shell commands stay available, along with enabled questions and swarm delegation.
The model discovers other permitted tools with `find_tools`. Its result reports
which tools fit and will be callable on the next step. A persona that needs this
discovery tool must allow `find_tools`.

Set `tool_schema_eager` to choose which permitted tools the model sees
initially. Omit it for the usual coding catalog, or use `[]` to start
with discovery alone. The list applies when the budget is positive and
there are at least two tool rounds. Existing tool permissions and
MCP deferral settings still apply. `/tools all` shows each tool's exposure.

Set `tool_search_exact_names = true` to let the model call `find_tools` with
an ordered `names` list, such as `["read_file_lines", "patch_file"]`, when
both tools are deferred. A request can contain up to five distinct names.
Wairu loads permitted schemas in that order as the budget allows. Use `query`
for discovery by capability. Each call accepts one selector.

Use `/tools schema-budget` to see the ceiling and `/tools schema-budget 2800`
to set it for new Lite turns in the current terminal. `0` restores the regular
catalog and `default` restores the configured ceiling. Inspect the opening
schema estimate with `/context PROMPT` or `--preview-context` in a headless
launch. `wairu turn show TURN_ID` reports the recorded budget, any custom
initial list and whether exact-name lookup was enabled. A resumed turn uses
its original catalog settings and `find_tools` selections.
If Wairu recognizes an older catalog after an upgrade, the saved turn uses
that catalog under the current tool grants and checks it against the recorded
ceiling. Newly added tools are available to new turns.

Native Lite prompts use the admitted tool schemas as their catalog. The
`wairu/tools/native_guidance` Grimoire spell supplies concise workspace and
verification guidance that applies across tool rounds.

#### Choose an exact tool scope in a headless turn

Use `--tool-scope` for tasks with a known tool list. This option records
the turn. An explicit Darwin launch can expose just the parent Swarm tool
while reviewers use their configured read-only tools.

```sh
wairu --engine darwin --swarm --tool-scope agent_swarm --allowed-tools agent_swarm \
  -p 'Use a Swarm to review the CLI and API error paths independently.'
```

`--tool-scope` limits the model's catalog. `--allowed-tools` controls
automatic approval. The persona still limits the tools the parent can use.
Use `--swarm-readers` to give independent Lite or Darwin reviewers an exact
set of built-in readers within the current workspace.

```sh
wairu --engine lite --swarm --tool-scope agent_swarm --allowed-tools agent_swarm \
  --swarm-readers read_file_lines,grep \
  -p 'Review the CLI and API error paths in parallel and cite the relevant lines.'
```

The grant still uses the active persona, workflow policy, file roots and
`[wairu.subagents].allow_tools`. Lite inherits the parent readers when you
omit `--swarm-readers`. For that mode, include the readers in `--tool-scope`,
for example `--tool-scope agent_swarm,read_file_lines`. A Lite Swarm with an
explicit scope and no eligible reader fails before the model is called
unless it has a separately granted worktree. `wairu turn show TURN_ID`
displays the parent scope and any separate reader grant. Reopening restores
the saved lists. If you supply `--swarm-readers` on resume, the list must
match the original grant.

For source-dependent assignments, add `--swarm-require-reads` on the new
headless turn, or use `/swarm on --require-reads` in a recorded terminal
session. Wairu grants the workspace's numbered reader to the workers if
their policy allows it. Ask for the file and inclusive line range in each
assignment.

```sh
wairu --engine lite --swarm --swarm-require-reads --tool-scope agent_swarm \
  --allowed-tools agent_swarm \
  -p 'Assign one reviewer to read pyproject.toml lines 1–24 and report the project metadata.'
```

The native proposal lists a nonempty set of ranges for each fresh,
read-only item. Wairu pins the file revisions at batch admission and
retains the same requirements through resume. Within their normal
iteration allowance, workers can correct a report that lacks the required
reads. The parent receives a failure in place of the unverified report if
the worker cannot finish. The receipts verify which source lines reached
the worker. Use the cited lines to check the report's interpretation.

On recorded Darwin turns, checked Swarms keep complete worker reports that
fit in the admitted report history. The result lists any omitted members.
When using an exact headless tool scope, include `read_swarm_report` so
Darwin can open those reports by batch, generation and member.

```sh
wairu --engine darwin --swarm --swarm-require-reads \
  --tool-scope agent_swarm,read_swarm_report --allowed-tools agent_swarm \
  -p 'Review pyproject.toml lines 1–24 and use the saved reports for the answer.'
```

`[wairu.darwin].swarm_report_context_bytes` defaults to 16,384 for checked
Swarms. Set a positive limit to use the projection for an ordinary Swarm
or zero to use the earlier history view. `swarm_report_page_bytes`
controls the maximum encoded size of each saved report page.
`swarm_report_carry_bytes` defaults to 8,192. It keeps exact reopened pages
available after they leave ordinary decision history, including after
resume. Set it to zero to use ordinary page history. `wairu turn show`
lists the saved allowance and the last page address.

To verify a particular review in AVUI or the classic terminal, use a
recorded Darwin session and the same findings manifest as `--require-findings`.
The manifest pins each source revision and line range. It can also specify
the expected value for a check.

```text
/swarm on --require-reads
/findings run audit.json --swarm-only -- Review the declared ranges and report each required finding.
/findings show
```

`--swarm-only` gives the parent only `agent_swarm`. Use `--from-swarm` to
permit checked worker reads alongside the parent's normal tools. The approval
prompt still governs the actual worker assignments. When a Swarm-only review's
excerpts cover the manifest, Darwin prepares the findings without offering
another batch. If some source is still missing after a batch, the next
assignment can cover only the uncovered manifest lines. Corrected
assignments still need approval. With the default profile,
omitting both flags uses the parent's numbered reads. `--repairs 0` grades
the first answer. `/findings show [TURN_ID]` reopens the original quotes and
receipts from the saved contract, including after a restart.

`swarm_report_coverage_bytes` defaults to 4,096 when report projection is
enabled. The parent receives the worker completion count and which
reports are complete, excerpted, absent from its decision context, or
without saved text. A partial report lists the first uncovered character
offset. The latest successful decision's receipt appears in
`wairu turn show` and JSON output. AVUI and plain output flag incomplete
coverage. Set the allowance to zero to disable coverage for new turns.

Use `--swarm-max-batches 1` with a headless Swarm to allow one new
batch in the recorded turn. In the REPL, use `/swarm on --max-batches 1`
with recorded turns enabled. Set the profile default with
`[wairu.subagents].max_batches_per_turn`. Zero leaves the batch count
unlimited. An admitted launch consumes one slot, including a launch
recovered after an interruption. Continuing its saved batch or opening
report pages uses no additional slot. `wairu turn show` reports the
saved limit and number of starts.

#### Recover an interactive coding turn

Enable recording with `--record-turns` or the [interactive profile](#save-an-interactive-profile).
Each prompt gets a durable turn ID before dispatch. Use the same workspace and
persistent llmcore session store when reopening it. The command works in the
classic REPL and in AVUI.

```sh
wairu run --engine lite --tui-backend avui --record-turns
wairu turn list
wairu turn show "$turn"
wairu run --engine lite --tui-backend avui --resume-turn "$turn"
```

A pending approval shows a `request_id` and its tool. Use `turn show "$turn"
--events` to inspect the saved diff and arguments before deciding. In a second
terminal in the same workspace, submit one decision using the reported
`parent_session` and current `through_seq`. The original client sees the winning
decision as soon as it reads the receipt. You can also decide while the
coordinator is offline.

```sh
wairu turn decide "$turn" "$request" allow --session "$parent" --at "$cursor"
```

Use `deny` to reject the request. On resume, if a reviewed local edit's target
changed before execution, Wairu retires the original approval and reports the
stale result to the model. A replacement edit gets its own preview and approval.
If an approved built-in patch already produced its recorded post-image, resume
sends that observed result to the model and continues. Changes to the saved
model history stop recovery at the affected step. An interrupted provider
request or an unconfirmed shell effect remains visible in `turn show`. A closed
turn reopens its recorded answer without another model request.

If you need to move on from an interrupted turn, inspect its current
`through_seq` and archive it after the original client exits. Use the same
configuration and workspace. A nonempty history requires an llmcore build that
supports reserved recovery forks.

```sh
wairu turn show "$turn"
wairu turn archive "$turn" --session "$parent" --at "$cursor"
wairu run --engine lite --tui-backend avui --record-turns --session "$parent"
```

The next prompt receives the verified conversation from before the interrupted
turn. The archive keeps the original history, tool effects and unknown outcomes
available through `turn show`. An archive issues no provider turn or shell
command. If the archive itself is interrupted, repeat the same command with the
same cursor. `turn show` reports `archive_pending` and `run --resume-turn` prints
the original command with its cursor.

#### Find and reopen a recorded conversation

In AVUI, enter `/resume` or `/sessions` to browse this checkout, or
`/sessions TEXT` to search. The classic terminal shows workspace results as a
table. Highlight a conversation in AVUI and press Right to read its saved transcript.
From a search result, the transcript opens on the matching turn. Left goes
to older turns and Right returns toward the first page you opened. Use Up and
Down to scroll the text, Esc to return to the list, or Enter to reopen. If the
conversation has an unfinished turn, Wairu opens its saved recovery point.
Use `/resume SESSION_ID` to reopen the selected recorded conversation from
either terminal. Use `/image clear` first if you have staged unsent images.

When Wairu starts a new recorded conversation in a workspace with unfinished
turns, it points you to `/resume --pending`. The AVUI picker shows the pending
prompt for each conversation. Select one and press Enter to reopen it. The
classic terminal lists the same conversations. `wairu session list --pending`
returns them as JSON.

Use `/sessions --turns TEXT` to see every matching settled turn, including
several from the same conversation. In AVUI, Enter reads the selected match.
Enter again opens that conversation at its latest saved point. The classic
terminal prints the exact turn IDs for `session show --at-turn`.

```sh
wairu --continue
wairu --resume "$session_id"
wairu session list --limit 20
wairu session search 'parser update' --role assistant --since 2026-01-01
wairu session search 'parser update' --turns --role assistant
wairu session show "$session_id"
wairu run --tui-backend avui --resume-turn "$resume_turn_id"
```

From a separate terminal connected to the workspace's shared host, use
`wairu session browse --socket PATH` to browse, preview, and attach without
looking up a turn ID first. Add a search phrase, `--turns`, or `--pending`
to start from that view. Enter attaches to the current conversation, and
Ctrl+Q closes the attachment. `wairu session list`, `session search`, and
`session show` also accept `--socket PATH` and return the host's JSON pages.

`--continue` opens the newest recorded conversation in the current workspace.
A conversation can contain Lite and Darwin turns. Wairu selects the pending
turn when one exists and restores its saved engine, route, spending settings,
and recovery point. Settled replies are available from the journal. Search
results include settled turns from both engines. Use `wairu run --continue` to pass options such as
`--tui-backend avui` or `--trace-dir`. If this workspace has no recorded
conversations, start one with `wairu run --record-turns`.

`--resume SESSION_ID` opens the exact recorded conversation from `wairu session list`
in the current workspace, even when another conversation is newer. Use
`wairu run --resume SESSION_ID` to pass terminal or trace options. The top-level
`wairu --session SESSION_ID` is an alias.

Use `wairu run --resume-turn TURN_ID` to reopen the current interactive turn
by its exact ID. Read earlier settled Darwin turns with
`wairu session show SESSION_ID --at-turn TURN_ID`. Resume a pending
editor-bound Darwin turn in its original editor session.

For an unbudgeted mixed conversation, add `--engine auto` when reopening
with `--continue`, `--resume SESSION_ID`, or `run --resume-turn TURN_ID`.
For example, `wairu-next run --continue --engine auto`. The reopened turn
uses its recorded engine and route. New prompts use Auto, and opening a
conversation with `/resume` or `/sessions` from a recorded Auto terminal
keeps that mode. Use `/engine` to check it in Classic or NEXT. Budget-bound
sessions use their recorded engine and spending settings.

To reopen a settled, unbudgeted Lite conversation on another route for the current launch, use
`wairu --resume SESSION_ID --model INSTANCE:MODEL --effort LEVEL` or
`wairu --continue --route NAME`. A pending turn or a budget-bound
conversation reopens under its recorded route.

If the provider client is unavailable, Wairu can still display and export the
settled prompts, replies, and delivered steering recorded for the selected
workspace conversation and history. Restoring a provider with `/auth` or
`/model` lets later prompts use the saved model history.
Adding a key with `/auth` or `/login` restores the saved model and effort if
that route's provider configuration still matches.
If a recorded reply's model history is missing, has changed, or belongs to
a different store, Wairu keeps the saved transcript readable and stops before
sending a new turn. Reopen under the original store to continue that history.

Search matches settled user and assistant text, including delivered steering
and visible assistant messages from settled tool rounds. Steering becomes
searchable once the model step that used it and the turn have both settled.
Each result includes the latest match and the current `resume_turn_id`.
Use `wairu session show SESSION --at-turn TURN` with the result's
`match_turn_id` to read the page ending at that exact turn.
`--since` includes that UTC date and `--before` excludes it. Pass
`next_cursor` back to `list` or `search`
with the same filters to see older results from the same snapshot.
`wairu session show SESSION --cursor TOKEN` uses the `next_cursor` returned by
the previous transcript page. Transcript pages include delivered steering in
the original turn and bounded previews of settled tool-round messages. AVUI
marks clipped text as an excerpt. Reopen the conversation to read its full
saved messages.

#### Fork a conversation at a settled turn

In AVUI or the REPL, enter `/fork` to branch from the latest settled turn in
the current conversation. Use `/fork TURN --name "Alternative approach"`
to branch at an earlier Lite or Darwin reply. `/rewind TURN` creates the
branch and opens it immediately. Omit the turn to select from recent
replies. `wairu session show SESSION` lists settled turn IDs.

```sh
wairu session fork "$turn_id" --name "Alternative approach"
wairu --config "$profile" run --resume "$new_session_id" --engine auto
```

The new branch also appears in `/sessions` in the same working directory.
It keeps the conversation and paired tool history up to the chosen reply.
Saved Darwin exchanges follow the branch through their original journal
addresses. Both engines can use that dialogue under the active context
limits. Reopen the branch in its original workspace and journal to read it.
It uses the checkout's current files, instructions, and approval policy.
Pending work and tool decisions stay with the original conversation.
Repeat the same turn and name to recover or reopen the same copy.

#### Reopen a legacy conversation in recorded Lite

Use `/resume legacy SESSION_ID` with a saved Wairu or llmcore session ID
from the configured store. From a shell, run `wairu session migrate SESSION_ID`
and open the returned ID with `wairu --resume ID`. The copy appears in
`/sessions`, where you can search its imported user and assistant messages.
Repeat the command to reopen the same copy in this checkout and store.

Wairu keeps the original session and checkpoint files. The copy carries the
settled transcript and any complete native tool exchanges as historical
messages. It uses the current checkout's instructions and approval policy.
The migration receipt lists any checkpoint counters and the number of
messages omitted after the last settled reply. Historical effects are
unverified, and checkpoint token counts are independent of recorded spending.

#### Park an unfinished prompt

In Classic or NEXT, type the prompt and stage any images. Press **Alt+Z**
to put a `/draft save -` line at the top, then press Enter to park it. Use
`/draft save NAME TEXT` to name it directly, or put a multiline prompt below
`/draft save NAME`. The save publishes a local snapshot and clears the
composer once it commits.

Reopen the same conversation in the same checkout and profile. A conversation
without a settled turn can reopen with `run --session ID`, using the ID from
the original prompt or session banner. `/draft list [QUERY]` filters by name.
`/draft restore NAME` puts the saved prompt and images in the composer.
Clear any currently staged images before restoring. Review and edit the
prompt, then press Enter to send it using the current route. `/draft drop NAME`
removes the saved copy. Restoring or sending leaves the copy available until
you drop it.

Saved drafts stay in the profile's private journal and are excluded from
session exports and model history. Their text limit is 32 KiB. Use
`[wairu.drafts]` to adjust the defaults of 16 snapshots and 96 MiB of encoded
payload per conversation. [Limits](docs/reference/configuration.md#section-index)

#### Move a conversation between profiles

Run `/session export ./conversation.json` in an idle REPL or AVUI session.
From another terminal, `wairu session export SESSION ./conversation.json`
uses the workspace session ID from `wairu session list`. Wairu writes a private
archive at a new path with the text and complete native tool exchanges.

If the conversation has settled Darwin replies, the archive also carries
the settled Lite and Darwin dialogue through the current branch boundary.
After import, either engine can use that history under the destination
profile's context and disclosure settings. The imported dialogue has local
history references. Pending work, approvals, and tool permissions stay
with the original conversation. Settle or archive an in-flight turn before
writing a private archive.

Use `--include-images` on `session export` to transfer the original bytes
of saved Lite and Darwin images. In the REPL or AVUI, run
`/session export --include-images ./conversation.json`. Image archives
are private and share the 16 MiB archive limit.

To revisit an imported Darwin image, run `/image-ref list` in the imported
conversation. Use a displayed `/image-ref REF` command to stage that image,
then send your question on a direct vision route. Attach more than one image
by staging each one in the order you want the model to receive it. Ordinary
follow-ups use the imported text dialogue.

```sh
wairu session inspect ./conversation.json
wairu --config "$destination" session import ./conversation.json
wairu --config "$destination" run --tui-backend avui --resume "$imported_id"
```

Use the `session_id` printed by `session import`. Inspection verifies the file
without opening a session store. Repeating the import in the same checkout and
store returns the same session. Imported history appears immediately in
`wairu session list`, `wairu session search`, and AVUI `/sessions`. In AVUI,
press Right to preview a search result or Enter to reopen it. The destination
supplies its own system instructions, model settings and approvals. The archive
can contain sensitive conversation and tool result text. The transfer requires
an llmcore build with reserved archive imports.

#### Continue a Kimi Code or DeepSeek Harness conversation

Run these commands from the destination checkout. Pass the Kimi Code session
directory containing `state.json` and `agents/main/wire.jsonl`, or pass a
DeepSeek Harness session export ZIP or its root `session.v4.jsonl`.

```sh
wairu session inspect --from kimi "/path/to/kimi/session"
wairu session import --from kimi "/path/to/kimi/session"
wairu session import --from deepseek "./deepseek-session.zip"
wairu --resume SESSION_ID
```

In an idle terminal, use `/import-sessions kimi PATH` or
`/import-sessions deepseek PATH` and then `/resume SESSION_ID`. The copy is
searchable in `/sessions` immediately and uses the destination profile and
checkout. Import keeps human prompts and final text from completed turns,
along with the source title when available. It skips tool history, hidden
reasoning, attachments, worker sessions and unfinished exchanges. Source
effects remain unverified. The same transcript snapshot in the same checkout
and store reuses its session ID. Inspecting or importing uses local data and
sends zero model requests.

The readers accept Kimi wire protocol 1.5 and DeepSeek session format v4.
Logs are limited to 16 MiB and ZIPs to 64 MiB. A larger DeepSeek export
can be imported from the root JSONL file within the log limit.

#### Export a redacted transcript

Use the recorded conversation ID from `wairu session list` in the current checkout.

```sh
wairu session export SESSION share.json --redacted --redact-file omit.txt
wairu session inspect share.json
```

In AVUI or the classic terminal, use `/session export --redacted --redact-file omit.txt "share.json"`.
`--redact-file` is optional. The UTF-8 file lists one literal per line, with
case-sensitive matching. Wairu includes settled prompts, delivered steering
and final answers. It omits native tool exchanges, hidden reasoning, source
metadata and original timestamps. It masks common credential formats, matching
environment secrets, the absolute checkout path and the supplied literals.
Review the remaining transcript text before sharing it. This export works
from the recorded journal when the provider is unavailable. `session import`
can open it as a text-only conversation in a new profile.

#### Review a plan before allowing edits

Use recorded Lite or Auto with native tool feedback. The default
`[wairu.protocol]` setting `tool_role = "auto"` enables it on compatible routes.

```sh
wairu run --engine auto --record-turns --session project-plan
wairu-next run --engine auto --record-turns --session project-plan
```

Send `/plan on`, then describe the task. The model can inspect files and
submit a plan for review. Run `/plan show` to read the stored Markdown and see
its revision and digest. Copy the displayed accept command to approve that
revision. To request changes, copy the revise command and replace `FEEDBACK`
with your feedback. Then send a prompt asking the model to revise the plan.

Use `/plan off` to leave an unaccepted plan and return to ordinary chat. The
proposal stays in the conversation journal. `/plan show` identifies the
discarded revision after reopening the conversation. Settle or archive a
pending turn through `/recovery` before leaving plan mode.

The plan and its review survive reopening the same recorded session. Once you
accept, send a new prompt to begin implementation. The first execution turn
receives the accepted plan, and tools that require approval still ask for it.
In Auto, planning and the first execution turn use recorded Lite. Auto
routes later prompts as usual. If either engine has a pending turn, use
`/recovery` before changing the plan. An ACP session with recorded Lite uses
the same `/plan` commands.

##### Link acceptance criteria to verifier checks

When drafting the plan, give the planner the check names from the managed
worktree's verifier profile and ask for acceptance criteria. A criterion can
require several checks, such as `syntax` and `behavior` for one observable
result. `/plan show` displays the mapping and includes mapping changes in
the revision diff. Accept the revision and digest that covers both.

After you track the plan, `/goal status` shows the named criteria and their
supporting checks. With `--verify-rounds`, it also shows the criteria observed
on the writer's candidate. The committed check receipts and eligible waivers
govern goal completion. Use `/goal history` to see how a new verifier round
or an operator waiver changed a criterion.

##### Track tasks across recorded turns

In a recorded Lite session, ask the model to keep a task list and link work
to the criterion IDs in your approved plan. Use `/todos` in AVUI or ACP to
see the saved list and each linked criterion's latest observed evidence.
From the same workspace, run `wairu todos --session project-plan` for JSON.
An item marked `completed` can still show `criterion … pending` while its
required checks wait for evidence.

The native `todo_read` returns the current list revision as `at`. The native
`todo_write` replaces the ordered list using that value as `expected_at`.
Keep each item's `id` stable. When linking an item by `criterion_id`, copy
`plan_at` and `plan_digest` from the accepted plan shown by `todo_read`. If
the plan is approved again, a link to the old acceptance displays as `stale`
until a fresh write explicitly links it to the current plan.

If the configuration uses pre-tool or post-tool hooks, the builtin todo tools
use their in-memory list so those hooks keep running.

In a recorded headless Lite run, ask Wairu to track the work in its task list.
Use `wairu todos --turn TURN_ID` from the same workspace to read the latest
revision while the run is active or afterwards. `--resume-turn TURN_ID`
keeps the same list and returns any settled task write as native tool feedback.
`wairu turn usage TURN_ID` shows the revision and counts by status.

#### Complete a goal with worktree verification

Accept a plan in a recorded session and choose a managed worktree assignment
created with `--verifier-profile`. Every check in the pinned profile is
required for completion. Use the plan revision and digest shown by `/plan show`.

```sh
wairu goal track "$assignment" "$plan_revision" "$plan_digest" --session "$session"
wairu worktree verify-profile "$assignment" --base "$base" --head "$head"
wairu goal status --session "$session"
wairu goal complete "$goal_revision" "$base" "$head" --session "$session"
```

Use the `at` value from status as `goal_revision`. Completion checks the
latest verifier round for the exact target base and clean assignment head.
A missing, unfinished or failing round leaves the goal active and reports
the check states. Refresh the goal revision before retrying. Use a fresh
`--round-id` on `worktree verify-profile` to run another round on the same pair.

In AVUI or ACP use `/goal track`, `/goal status` and `/goal complete` with
the same operands. `/goal pause AT`, `/goal resume AT` and `/goal cancel AT`
record lifecycle changes using the displayed revision. A paused goal can
observe a verifier finish and can resume later in the same session.

##### Run bounded work on a verified goal

Start with a clean managed assignment at its recorded base with no assigned writer. Use a priced
guarded-stream route and a workspace budget created with `wairu budget create`.
The first invocation records the total round limit, route, and budget.

```sh
wairu goal run "$goal_revision" --session "$session" --rounds 2 \
  --route "$instance/$model" --budget "$budget_id"
wairu goal status --session "$session"
wairu swarm timeline "$batch_id" --tree
```

The worker can read and make revision-checked edits in the assigned checkout.
Edits stay in the worktree for review. Each later round continues the same
worker from its saved transcript and checkout. The goal stays active until
you commit the candidate, run the verifier profile, and record completion.

Use the latest `at` from status after an interruption. The original limit and
authority still apply. A pause or cancellation stops later admissions. The
already admitted round can settle. After pausing, resume the goal first, then
explicitly run it again.

```sh
wairu goal run "$goal_revision" --session "$session"
```

The CLI reports `limit_reached`, `disarmed`, `failed`, or `pending`. For a
pending round, inspect the recorded batch and reason before resuming. Native
worker recovery reconciles recorded effects and preserves an uncertain
provider attempt.

If the writer finished before the coordinator exited, `goal run` can publish
its saved result and run or reopen the pinned verifier checks locally. Wairu
opens a model client when the current round still needs a request or when
it starts another round. A changed candidate requires new verification.

In a recorded Lite AVUI or ACP session, arm the same driver from the composer.
The command returns immediately so goal controls and ordinary prompts stay
available. Each later round waits for the foreground conversation to settle.
AVUI also waits while you have a draft or an inspection open.

```text
/goal run AT --rounds 2 --route INSTANCE:MODEL --budget BUDGET
/goal status
/goal pause AT
```

Append `?effort=LEVEL` to pin a supported reasoning level for the goal's
workers. The older `INSTANCE/MODEL` form remains valid. Use the revision
shown by `/goal status` for each decision. After
`/goal resume AT`, get the current revision and explicitly send `/goal run AT`.
Closing the client disarms its local driver. Reopening the client restores the
recorded round and history, ready for an explicit rearm.

##### Use verifier feedback between goal rounds

Add `--verify-rounds` to the first CLI `goal run` or foreground `/goal run`
to use the enrolled verifier profile between writer rounds. The checks run
with your local permissions against copies of the exact settled candidate.
Each check starts from a fresh copy, and the assignment stays available for
your review and commit.

If a check fails, the next worker round receives the check names and outcomes.
Set `goal_feedback = "diagnostics"` on a check in `checks.toml` before creating
the worktree to include its failed exit code and redacted output. Apply this
setting to checks whose output you want sent to the worker's model. Wairu
includes up to 2 KiB from each saved stream and identifies the original
check receipt. Checks with `report = "counters-v1"` also report their measured
counts in goal status and in the next round's instructions.

Passing checks stop the runner at `ready_for_review`. For a new run, if the
writer leaves a failed candidate unchanged and a round remains, Wairu uses the
next round to try a repair with the original failed check evidence. It skips
the duplicate checks. If the repair leaves it unchanged again, the runner
stops at `blocked`. Checkout drift and interrupted checks also block the
runner. The original cap and verifier policy carry across rearm.

```sh
wairu goal checks "$verification_id" "$check_name" --session "$session"
```

Copy the candidate verification ID from goal status or history to inspect the
local receipt and its captured output. After reviewing a passing candidate,
commit it and run `worktree verify-profile` before recording `goal complete`.

Open goal status while a round is checking to see each admitted check. A check
shows `running` while its coordinator holds the check lease. An admission with
no saved result or live lease shows `unconfirmed`. Finished checks show their
recorded duration. The CLI JSON includes timestamps and durations in
microseconds under `check_activity`, grouped by `baseline` and `candidate`.

During the worker round, goal status shows its current provider request or
pending tool group. Prepared input estimates and provider timing appear when
the receipts contain them. A stopped coordinator leaves the worker's last
observation available.

```sh
wairu goal watch --session "$session"
wairu goal watch --session "$session" --json
```

The watcher prints changes for the selected goal. It follows an interrupted
round across a coordinator restart and exits when the run reaches an outcome
or the goal leaves its active state. Press Ctrl-C to close the watcher.

##### Check the original worktree before the first goal round

Set `goal_baseline = true` on the checks in `checks.toml` that should run
before the first goal worker. Wairu uses the exact original Git revision and
records that baseline in goal status and history. For checks with
`goal_feedback = "diagnostics"`, the first worker sees the saved failure
excerpt in its opening request. Candidate validation then runs the full
pinned profile after each writer round. This works with CLI, AVUI and ACP goal
runs and uses the same round limit. The baseline does not consume a round.

Resume the recorded goal revision to reuse a settled baseline. An uncertain
check or a changed starting worktree blocks the first worker. You can inspect
the saved check with `goal checks` using the baseline verification ID.

##### Give each goal round a fresh worker

```sh
wairu goal run AT --session SESSION --rounds 3 --route INSTANCE:MODEL \
  --budget BUDGET --fresh-rounds --deadline-seconds 600
```

Use the same flags with `/goal run AT` in a recorded AVUI or ACP session.
Each round opens a fresh worker conversation in the assigned worktree. After
a failing check, the next worker receives the accepted plan, exact candidate
identity and named check outcomes. `--fresh-rounds` enables candidate
verification with the same check reporting settings as `--verify-rounds`.
As with other verified goals, commit and verify a passing
candidate to complete the goal. [Fresh rounds contract](docs/FRESH_GOAL_ROUNDS.md)

##### Trace verified goal workers

Add `--trace-dir DIR` to `goal run` to capture context and HTTP metadata
for each worker. Add `--trace-http-bodies MINUTES` to retain supported
request and response bodies for 1 to 1,440 minutes. You can select capture
settings again when resuming a goal with its recorded revision. In AVUI and
ACP, `/goal run` honors the launcher's `--trace-dir` and `--trace-workers`
options, including `--trace-worker-http-bodies`.

```sh
wairu goal run "$at" --session "$session" --trace-dir "$trace_dir" --trace-http-bodies 30
wairu swarm timeline "$batch" --tree
wairu trace wire-size "$capture" 1.1 --tree
```

The first command resumes an enrolled goal. Use `goal history` to find its
round and batch. History shows baseline and round elapsed times, verifier
durations, worker attempts, tool results and recorded context compactions.
Use `/goal history` in AVUI or ACP for the same summaries. The swarm timeline
finds the worker capture automatically and shows the goal's baseline and
candidate check receipts when available.
The capture's existing `trace` commands open the supporting model and tool
evidence.

##### Compact longer verified goal runs

Verified goals honor `[wairu.swarm_compaction]` from the first run. This
example compacts older settled exchanges while preserving the newest tool
feedback and the full accepted assignment.

```toml
[wairu.swarm_compaction]
auto = "literal"
keep_recent = 2
rolling_threshold_tokens = 2600
continuation_threshold_tokens = 6000
```

The goal records its policy for all remaining rounds. Resuming uses that
policy and any saved cuts. `swarm timeline` shows the measured pressure and
the exact read pages kept by each cut. `swarm receipt` can still open the
original tool result. [Worker compaction options](#compact-recorded-swarm-worker-history)

Set `reactive = true` in `[wairu.swarm_compaction]` to let a native streaming
worker recover once per recorded turn by default after a definitive provider context
rejection. Wairu keeps the admitted route, current assignment, and tool
feedback. It journals the smaller history cut before retrying. A second
rejection or an unavailable cut stops the worker. `goal status` and
`goal watch` show the rejection and saved retry, including after a restart.
`swarm timeline` links the rejected request and the retry. Goal history shows
how many requests were rejected, prepared for retry, and stopped.

With reactive compaction enabled, set `direct_input_window_preflight = true`
in `[wairu.swarm_compaction]` to check each recorded direct Lite worker request
against the serving model window before sending. The batch pins the route and
policy. A retry can shorten saved history or page the current tool output. Use
`swarm usage BATCH --attempts` to see local preparation and native input
refusals in the worker's attempt history.

Set `max_context_retries` in `[wairu.swarm_compaction]` to allow a Lite worker
to recover at more than one step in a recorded turn. The default is one. Each
additional retry needs a later step, a settled earlier retry, and a verified local
refusal before transport. `swarm status` shows the admitted limit when it exceeds
one. `swarm timeline` links a later retry to any earlier history handoff it still
uses.

Fresh verified goal workers can use `glob` and `grep` in their assigned
checkout when the workspace and persona permit them. A grep hit carries
the file revision for a targeted read or guarded patch. Search paths use
the worktree root and the existing assignment grants.

##### Give a writer a pinned local keyword index

Build a keyword index from the original checkout, then select its
collection in `[wairu.goal]` for a new verified goal.

```sh
wairu index build tests --collection repair --keyword-only --foreground
```

```toml
[wairu.goal]
code_index = "repair"
```

Use `repair@GENERATION` to select a particular retained generation. Goal
resumes keep the configured index that was admitted on the first run.
A standalone managed worker can select the same index with
`wairu swarm run --code-index repair --worktree "1=$assignment" ...`.
The worker gets `search_review_index`, which returns revision-bound
matches from its assigned checkout. Files edited after the index was
built remain searchable through `grep` and the native file reader.

With `rolling_reopen_text_reads = true` and a Swarm rolling watermark in
`[wairu.swarm_compaction]`, a later history cut can keep a
`saved_text` link to a settled `search_review_index` result. Workers can
use it to reopen the original ranked excerpts after an edit or restart.
Use a fresh numbered read to see the assigned checkout's current bytes.

##### Waive a goal criterion

Run `goal complete` to record the current check results. To accept the
candidate with a specific non-passing check, use its name and the new `at`
revision, then give a one-line reason.

```sh
wairu goal waive "$goal_revision" "$check" "Reason for this exception" --session "$session"
wairu goal status --session "$session"
wairu goal complete "$new_goal_revision" "$base" "$head" --session "$session"
```

The waiver covers that exact candidate and check result. After a new round,
review its results and make a fresh decision. Before completion you can run
`goal revoke-waiver AT CHECK`, and `goal history` shows the decisions by
revision. AVUI and ACP support the same commands as `/goal waive`,
`/goal revoke-waiver`, and `/goal history`. Managed worktree review evaluates
its own passing checks before publication.

##### Sign and share a goal waiver

Use an existing OpenSSH signing key or its agent-backed public key and an
allowed signers file that authorizes the exact principal. Run `goal complete`
first to record the candidate's check results. To require signatures on the
active goal, enroll the trust file and principal at its current revision.

```sh
wairu goal-waiver require --session "$session" --at "$goal_revision" \
  --principal "$principal" --allowed-signers "$allowed_signers"
wairu goal-waiver sign "$check" "Reason for this exception" --session "$session" \
  --at "$new_goal_revision" --principal "$principal" \
  --allowed-signers "$allowed_signers" --key "$signing_key"
wairu goal-waiver export "$waiver_revision" --session "$session" > waiver.json
```

Use the `at` revision returned from enrollment for `new_goal_revision` and
the `at` revision returned from signing for `waiver_revision`. The signature
covers the exact candidate, plan, check result and reason. The existing goal
completion command applies the waiver to current evidence.

A reviewer can verify the exported decision from another directory using an
independently trusted allowed signers file. Check goal history for later
revocations or replacement decisions.

```sh
wairu goal-waiver verify waiver.json --principal "$principal" \
  --allowed-signers "$reviewer_trust"
```

#### Budget a recorded interactive run

Choose an existing workspace budget and a priced native OpenAI Responses,
Kimi or DeepSeek Chat Completions route, a [configured OpenRouter endpoint](#budget-openrouter-coding),
or an explicit llmcore pool. The budget covers every model round in the recorded Lite run,
including the reply after approved tools finish.

For native OpenAI Responses or managed OpenRouter, pass `--effort LEVEL` at
launch or use `/model INSTANCE:MODEL --effort LEVEL` before a new turn.
A recorded headless turn accepts the same launch flag. Resume loads the
effort from the journal. For native OpenAI, the budget's per-request output
limit covers both visible and reasoning tokens.

Small budgets can use a tighter input reservation by setting
`guarded_responses_input_count = true` under `[providers.openai]` in the
Wairu profile. llmcore sends the prepared input and tool schemas to
OpenAI's free count endpoint on the same instance before reserving
generation. `wairu budget show BUDGET_ID --attempts` shows the admitted
input limit and charge. The default uses the card's full input window.
That ceiling also applies when counting is unavailable or the caller
requires approval before sending any input.

For recorded Lite turns with reactive compaction and
`[wairu.protocol] direct_input_window_preflight = true`, the provider count
also checks the native context allowance. If the input is too large, Wairu
records the local estimate and the provider count before dispatching a
generation request. A compacted retry keeps the original route and budget
and requires a fresh count that fits. The replayed headless events, context
inspector and native timeline show both measurements.

If the workspace journal is busy during spending admission, recorded Lite
turns check the original ledger entry. A verified absence permits one
automatic retry on the original route when `[wairu.resilience] max_attempts`
allows retries. A committed hold stays attached to its original attempt.
If the lock persists, the terminal shows `budget_admission_busy` and
`/resume-turn` checks the ledger again before continuing.

```sh
wairu run --engine lite --record-turns --budget BUDGET_ID \
  --provider deepseek --model deepseek-chat --tui-backend avui
wairu turn show TURN_ID
wairu budget show BUDGET_ID --attempts
wairu run --engine lite --resume-turn TURN_ID --tui-backend avui
```

To use a configured pool such as `review`, inspect the member quotes before
starting the run. Pass `--pool` on its own as the route selector.

```sh
wairu budget quote BUDGET_ID pool:review
wairu run --engine lite --record-turns --budget BUDGET_ID --pool review --tui-backend avui
```

Pool quotes and recorded Lite pool turns work when the default provider is
unavailable. Configure every member of the named pool before starting the turn.

Use the original workspace and route settings on resume. Wairu loads the
budget and any recorded pool from the turn and uses them for later prompts in
that interactive process. A fallback can leave a hold on an earlier attempt
while the serving member settles its own charge. `turn show TURN_ID` and
`budget show BUDGET_ID --attempts` link the proposal to that charge.

The saved model round needs a matching within-budget settlement before Wairu
can show, approve or apply its edit. Second-terminal approvals use the ordinary
`turn decide` command and check the settlement at the reviewed cursor. For a
pool, the transaction also checks the serving instance and its recorded tariff.

The guarded route accepts text input and supports proactive compaction. If
the run uses a pool, proactive compaction measures against its smallest
admitted input limit. If model-assisted compaction has no summary budget
configured, it uses the run’s budget. Reactive compaction can retry a
supported guarded stream on the member that refused the input. Separate
model-using tools have their own enrollment.

#### Recover a budgeted Lite pool input refusal

Set `wairu.protocol.coding_pool_input_limit` for new foreground Lite turns
with `--record-turns` or `--record-turn`, `--budget`, and `--pool`. Use a
positive estimated-token cap or set it to `"model-window"` to use each
member's resolved window after reserving space for its response. The same
option is available as `wairu.protocol.worker_pool_input_limit` for guarded
Lite Swarm workers. Set either value to `0` to disable the check for new
turns. Use a pool whose routing enables `reroute_on_context_overflow`.

Wairu records the input limit policy at the turn's start and can move the
same step to another admitted member after a proved input refusal before
transport.

Inspect the rejected member, measured tokens and attempt position with
`wairu turn recovery TURN_ID`. Resume the saved turn in AVUI or with
`--resume-turn TURN_ID` for a headless invocation. Wairu preserves saved
tool results, the recorded input policy and the pool's attempt ceiling. It skips
a refused member on recovery only when the original input still matches
and the interrupted request has no spending admission.

With reactive compaction enabled, Wairu can use its one saved context
retry when a pool walk ends in a local input refusal and no member
has a spending admission for that step. The retry keeps the member whose
refusal ended the walk and its original input limit. If required tool
feedback is too large during preparation, Wairu can shorten it and give
the model a way to page the saved result. Headless JSONL reports
the individual refusals and links the reactive rejection to its source
receipt. Earlier settled charges are kept.

When a native input check still needs room after a history cut, Wairu can
also shorten pageable tool feedback in the same saved retry. The trace
shows both changes. The original tool result is available at its saved
receipt or through its permitted reader.

#### Load nested workspace instructions

Enable scoped guidance for new recorded Lite turns with a compatible llmcore.

```toml
[wairu.project]
scoped_instructions = true
```

Launch Wairu from the task directory with `wairu run --engine lite --record-turns`.
It reads `AGENTS.md` followed by `WAIRU.md` in each directory from the nearest
checkout root to that directory. Outside Git it uses the launch directory.
The chain prefers specific files within its byte budget and marks clipped
sources. A turn keeps its original instruction policy and bytes when you
resume it through either launcher. The next admitted turn reads the current
files. Set `scoped_instructions = false` to use the startup project loader.

Headless Lite with `scoped_instructions = true` uses the same launch-directory rules.
A headless `--record-turn` saves the instructions and can activate narrower
rules after verified file operations. Resuming that turn uses the saved
instructions. A fresh turn reads the current files.

Headless Darwin uses the launch directory chain in planning, tool
selection and final synthesis. This also applies when `--engine auto`
selects Darwin. Enable the chain with the setting above.

The interactive Darwin engine uses the same chain alongside the active
persona's prompt. Classic Lite also receives the chain as request guidance.
Both take a fresh snapshot for each new turn. Darwin distinguishes
checkout-relative guidance labels from launch-relative tool paths. With
`[wairu.darwin] tool_argument_feedback = true`, a failed native read can
suggest an existing permitted path under the launch directory. When a
native patch or edit repeats that prefix, Darwin supplies the correction
before review. The corrected proposal follows the usual approval flow.

Darwin tells the planner that Wairu already loaded the quoted instruction
files. When a decision has native tool schemas, a compatible llmcore uses
its native decision prompt. To use the legacy ReAct prompt, set
`repl_native_decision_prompt = false` under `[wairu.darwin]`.

Inspect Darwin requests from `wairu run --engine darwin` or `--engine auto` with
`--trace-dir DIR --trace-context --trace-http`. On `auto`, the directory
captures turns that select Darwin. Choose recorded Lite to journal the
scope and recover it after a process restart.

During recorded Lite turns, successful built-in line reads and file edits can
activate more specific rules for the following request. Wairu uses the resolved result path and the
active file grant. Discovery stays inside the launch checkout. Each directory
keeps the revision first captured during that turn, and a restart reuses already
journaled captures.

`wairu turn show "$turn"` lists the source paths, captured byte counts and
digests, including the file operation that activated each new scope.
`--events` includes the exact private guidance. These rules apply
under the current tool grants and approval policy. To start with the scoped
chain alone when switching from the startup project loader, use a fresh
parent session.

#### Capture a recorded interactive turn

Give the Lite REPL or AVUI a directory for private captures. If the directory
is new and its parent exists, Wairu creates it with mode 0700. Wairu prints
the capture path for the current turn. Use `--trace-context` to include
normalized preparation evidence such as history cuts, native tool pair counts
and token estimates.

```sh
wairu run --engine lite --tui-backend avui --record-turns --trace-dir .wairu-traces --trace-context
wairu run --engine lite --tui-backend avui --resume-turn "$turn" --trace-dir .wairu-traces --trace-context
wairu trace show "$capture" --tree
```

Each admitted turn or reopen gets an exclusive mode-0600 file. After a restart,
the files share the recorded turn ID and have separate run IDs. An interrupted
file reports the observations it captured, and `turn show "$turn"` reports the
durable state. Model call numbers restart in each file. When Wairu cannot open
the trace file, it reports the capture failure and continues recording the turn
in its journal.

Use `/trace recent` to list the conversation's registered captures, then
`/trace latest` or `/trace open CAPTURE_ID` to inspect one after reopening
the conversation. Use `/trace "PATH"` to open a capture by file path.
Preparation fingerprints support comparisons inside one file. To share a
report with turn IDs and context fingerprints removed, use `wairu trace export "$capture"
--profile shareable --output "$report"`.

#### Save a conversation handoff

From Classic or NEXT in recorded Auto, use `/compact --preview` to review a
cut of the saved Lite history. Use `/compact --commit PROPOSAL` to publish the
reviewed cut, `/compact audit` to inspect it and `/compact restore SEQUENCE`
to restore an earlier cut. Auto uses that handoff for later Lite requests.
Darwin continues to read its bounded dialogue from the recorded conversation.
NEXT can queue Lite compaction while a foreground turn runs. Publication
waits for the current turn to settle, and manual preview, commit and restore
require an idle conversation on both engines.

In the same workspace and with the same configuration, select the latest closed
recorded interactive turn. Preview an extract of older messages. The preview
includes the exact private handoff text, original message occurrences, retained
message count and local token estimate. It makes no model request.

```sh
wairu turn handoff "$turn" --session "$parent" --keep-recent 8
wairu turn handoff "$turn" --session "$parent" --keep-recent 8 --commit "$proposal"
wairu run --engine lite --tui-backend avui --record-turns --session "$parent"
```

Copy `proposal` from the preview after checking the quoted constraints and
verification results. The cut keeps at least the requested recent messages,
keeps native tool exchanges whole and stops before inline media or authority
messages. User text in the cut stays verbatim. Long assistant replies and tool
results keep their opening and tail. A pending turn, changed transcript or newer
closed turn requires checking the current conversation again.

New handoffs include the saved task revision and recent verified command-output
references when available. `recovery_footer` in the private preview shows the
snapshot. Use `/todos` for the current list. Each retained output reference has
its original turn and artifact ID for `wairu turn output TURN_ID ARTIFACT_ID`.
With a handoff that grants output access, the recorded Lite model can request
the same artifact ID with `read_tool_output`. Each fresh page verifies the
original result and retained bytes. References can outlive the retained bytes.
The same snapshot is reused after a restart and stays outside the request to
a separate summary model.

Add `--offload-images` to the preview and commit commands to replace older
local inline images with references. Inspect `offloaded_images` in the preview
for the exact message, image index and reference. `keep_recent` still protects
recent attachments. Set `offload_images = true` under `[wairu.compaction]` to
allow the same selection in automatic handoffs and enabled history retries.

With `reactive = true` and `offload_images = true`, set either
`max_request_images` or `max_encoded_image_bytes` to guard native Kimi and
DeepSeek Chat Completions and unbudgeted OpenAI Responses requests over the
SDK. The byte limit counts the full serialized inline data URLs. Wairu
checks the limit before sending and can retry on the same route and API
after offloading the selected older images. `turn show` reports the counts
and whether the refusal happened before send. `turn watch TURN_ID --json`
includes the image count, encoded bytes and number of images selected for
offload. Current attachments and the retained suffix still need to fit.

In the same recorded Lite session, enter `/image-ref REF [message]` on a
direct vision route. A reference alone queues the image for your next prompt.
An inline message sends that prompt with the image. Wairu verifies the saved
bytes and requires them at request preparation. If that request cannot fit,
`turn show` reports `inline_images` as the preflight source. The reference
survives subsequent handoffs that include its original occurrence.

Subsequent recorded lite turns use the handoff in provider requests while keeping
the full saved transcript. `turn show` identifies the exact handoff admitted for
each turn. A restart checks the original store and source before dispatch.
If a route cannot fit the required handoff, `last_context_preflight` reports the
refusal. A handoff belongs to its original conversation, so a recovery fork can
get a new handoff after a turn in that fork settles.

To request a model draft, set an exact llmcore target in your Wairu config.
This sends the bounded extracts of the selected history to that configured
instance, including the covered user messages. Enable it when that route may
receive the conversation.

```toml
[wairu.compaction]
summary_route = "review-deepseek:deepseek-chat"
```

```sh
wairu turn handoff "$turn" --session "$parent" --keep-recent 8 --summarize
wairu turn handoff "$turn" --session "$parent" --keep-recent 8 --commit "$proposal"
```

You can add `--budget "$budget"` to the draft command to require a reservation
against an existing workspace budget. Inspect `summary.outcome`, the actual
route, usage, and the literal citations before committing. The draft keeps
covered user messages verbatim. An unavailable route during dispatch, invalid
citation, or draft with no additional token savings returns the literal extract
for review when it reduces the estimate. If neither version reduces it, the
result has no proposal ID. A repeat of the same draft reopens its result. If the host
dies after recording the summary result and before the proposal is ready, rerun
the same draft command. Wairu uses the recorded result and rechecks the current
source and retained output without sending another request. If the host died
before recording a result, Wairu marks the attempt interrupted and offers the
literal extract when it reduces the estimate. Committing a saved proposal uses
its exact text and can run after the summary route has been removed.

For recorded lite sessions, set `auto = "literal"` in `[wairu.compaction]`
to enable automatic handoffs before the first model request of a turn.
`auto = "model"` explicitly enables use of `summary_route` and can bind an
existing workspace budget by its `summary_budget` ID. The default threshold
is `0.8` of locally estimated usable input and `keep_recent` defaults to eight
messages. The estimate includes current guidance and tool schemas. Wairu
uses the exact model's window when you select a provider and model directly.
Wairu keeps a candidate only when it reduces the current projection and fits the
estimated input ceiling. `wairu turn show "$turn"` reports the decision,
the estimates, and the handoff pinned for replay. The provider still applies
its actual context limit.

In a recorded interactive Lite turn, set a rolling watermark to shorten
settled exchanges before the next dependent model request.

```toml
[wairu.compaction]
interactive_threshold_bytes = 128000
keep_recent = 8
```

Use `interactive_threshold_tokens` for an additional token watermark.
Set `interactive_tokenizer = "provider"` to use that route's tokenizer for
active-turn continuations. Select an exact route with `/model INSTANCE:MODEL`
or launch with `--model INSTANCE:MODEL`. For vLLM, set
`rendered_chat_tokenizer = "auto"` on the provider. A pinned guarded route
also works. Set `interactive_tokenizer_timeout_ms` to change the 5,000 ms
comparison deadline. The active turn keeps the measured cut or a recorded
fallback to local estimates through restart.
When a measured projection still exceeds the serving limit, Wairu can use an
excerpt of current shell output or a saved local file read and measure again.
The matching `read_tool_output` or `read_saved_text` grant keeps the original
bytes available. Set `interactive_tokenizer_offload_feedback = false` to keep
full current feedback in this comparison.
With `auto = "literal"` or `auto = "model"`, the byte watermark also applies
to the opening request. Wairu measures replay of completed-turn history
before sending the new prompt. A cut can trigger on bytes while the
token estimate is below `threshold`. `/context DRAFT` shows the opening
estimate and the projected cut.
Wairu keeps the original task, the separately published conversation handoff,
workspace guidance, delivered steering, recent history and the current tool
result. It records the cut or the reason it could find no smaller projection.
The original transcript remains available, and `/resume-turn` reuses the saved
cut and admitted watermarks after a restart.

Set `interactive_reopen_text_reads = true` to include receipt-backed historical
`read_file`, `read_file_lines` and `read_file_ranges` feedback in compacted
history. The model can use `read_saved_text` while the original direct
reader and every source grant for the selected result are active.
Use `/context --recovery`, `/usage last`, or `wairu turn watch ID`
to see the local projection estimates. The serialized Chat Completions estimate,
HTTP byte count and provider-reported token usage are separate observations.

Set `interactive_reopen_shell_commands = true` to publish references to up
to 16 covered local shell completions. The model can use
`read_saved_command` to page the exact command or its recorded feedback,
with the original working directory and shell exit. This requires an active
rolling watermark, the native shell and current tool grants without hooks.
The reader withholds text that matches known secret patterns or active
provider credentials. Each reference is scoped to the projected cut. Use
the live workspace and an independent verifier to check the current result.

Add `reactive = true` under the same section to allow one context retry per
recorded turn after a definitive native Kimi or DeepSeek chat completions
rejection. This requires an llmcore build with native context recovery. Wairu
preserves the active tool exchange and uses the rejected route. The provider
adapter sends the retry only when the prepared native input is smaller.
`turn show` lists the rejection, the saved comparison, and any stop reason.

For a recorded direct Lite route, set `direct_input_window_preflight = true`
under `[wairu.protocol]` while reactive compaction is enabled. llmcore checks
the serialized input against the resolved model window after reserving room
for the response. Wairu can use its one saved context retry after this local
refusal. The retry keeps the original route, tool call and result receipt.
`/context --recovery` and headless JSONL show the available tokens and whether
the refusal measured mandatory messages during preparation or estimated
tokens after native serialization.

Unbudgeted direct `openai` SDK routes also support reactive recovery.
Profiles using the Responses API keep that API on retry. Profiles with
explicit `responses_api = "never"` use Chat Completions. The native
rejection must arrive before the reply starts. An in-stream failure
keeps the unconfirmed attempt available for inspection.

Direct Kimi and DeepSeek SDK profiles with `responses_api = "always"`
also support this recovery for unbudgeted recorded turns. Both launchers
show `Responses API` in `/context --recovery`. A prepared retry preserves
the native tool call and its recorded result, including after a restart.

Direct `anthropic` profiles on the SDK can also recover an unbudgeted
recorded turn after Claude returns its Messages API prompt-length
rejection. The retry stays on Messages and keeps signed thinking and
the active tool exchange. The same recovery applies when a recorded
stream is refused during opening. `/context --recovery` and
`turn watch --json` identify the Messages receipt.

If there is no smaller history handoff, a newly recorded interactive turn can
shorten the active shell result or a revision-bound file page and retry on the
same route. The retry uses the existing tool call and receipt. The model can
page through the retained result with the available reader. `/context --recovery`
shows the saved feedback projection, which `/resume-turn` reuses after a restart.

With `wairu run --budget`, the same recovery works for recorded text turns on
a pinned Kimi or DeepSeek destination or on a configured pool of those routes.
A pool can fall back after a rate limit on the original request. If the member
that receives the request then rejects its context, the smaller retry uses
that exact member and its configured request parameters. A rate limit on the
retry leaves the turn pending. The prior reservations stay held as unknown
until billing is confirmed. The smaller retry needs a fresh reservation in
the same budget. If it cannot reserve enough, Wairu sends no retry.

Recorded headless runs (`wairu --record-turn -p '…'`) also use `reactive = true`.
A headless turn starts with a fresh conversation. Wairu keeps the original
task in the required input on each follow-up and preserves the active tool
exchange. It first looks for earlier complete
exchanges it can shorten within the turn. If there is no smaller history
projection, it can shorten a retained shell result or revision-bound file
page in the active exchange while keeping its native call ID. Use the
result's paging tool to read the remaining bytes, or `wairu turn output` for
shell artifacts. The headless retry uses literal excerpts and the member that
rejected the request. `--resume-turn` reuses the saved projection, and the JSONL
stream reports the rejection and retry preparation.

For recorded interactive turns, set `retry_target` to authorize an exact
configured native Chat Completions target, such as
`"deepseek:deepseek-chat#deepseek-long"`. This uses the single retry on that route
and retains the prior history projection. llmcore checks for a strictly larger
usable window and protects the current query, tool feedback, and media before the
send. The remaining steps of that turn stay on the authorized route. The next
turn follows its own routing settings.

#### Recover a headless coding turn

Use `--record-turn` to enable the lite coding loop and save the prompt, attachments,
model steps, approvals and tool results locally. Wairu prints the turn ID to stderr
before the first model request. From the same working directory, you can inspect
progress in another terminal or continue after a process crash.

```bash
wairu -p "Fix the failing test and run it" --record-turn --allowed-tools patch_file,run_command
wairu turn list
wairu turn show TURN_ID
wairu --resume-turn TURN_ID --output-format json
```

New headless Lite recordings restore the original approval mode and allowlist.
If you pass either option again for a pending turn, it must match the saved setting.
For older recordings, supply their original approval options. Use the original
configuration and provider route. Wairu checks the effective tool policy, prompt,
catalog and saved llmcore history. A settled call
keeps its result. If an approved built-in file edit has started and the file matches
its expected post-image, feedback includes `recovery: post_image_observed`. This
describes the bytes Wairu found on restart. An unexplained change to the saved
session, a changed file or an interrupted command without a result stops recovery.
Inspect `last_recovery_block` with `turn show`. Resuming a closed turn prints the
saved answer, including the original token and tool summaries.

New recorded headless turns save the rendered Grimoire instructions before
their first model request. Resume uses the saved system prompt, continuation,
and any verifier or response-schema instructions. A later overlay edit takes
effect for new turns. `turn show` reports the saved prompt receipt number.
Use `turn show TURN_ID --events` to see its private text and spell revisions.
With `--trace-context`, `trace timeline --turn TURN_ID --tree` shows whether
each observed route's prepared system slot matched the saved text.

For an approved local built-in shell call, `turn show` can show a
`shell_completion` on the settled call. The shell capture committed the exit
status and output before returning to the coding loop. Resume reuses that
receipt, including a nonzero exit or a timeout, and continues with the saved
result. A configured post-tool hook runs after the exit is saved. Resuming
from that receipt skips the hook and uses the original result.
For supervised foreground jobs, recovery can also reattach to the original
job under a pre-tool or post-tool hook policy. The successor reads the
supervisor's state and output. With tool hooks configured, a queued job
without a live supervisor requires manual recovery.
When neither the journal nor a supervisor can establish the result,
recovery reports `outcome_unknown`.
For an approved local shell call offered by `/recovery pick`, choose **Supply
result** and open a JSON file containing the outcome you observed. For example,
`{"returncode": 0, "stdout": "12 passed", "stderr": ""}`. The file limit is
8 KiB. If you cannot verify the exit, choose **Record unknown shell outcome**
in the same menu. After either action, resume the turn. Wairu preserves the
outcome and its provenance in the original conversation, `/tools checks`,
and `wairu turn show`.

`wairu turn recovery TURN` shows the effect receipt and review cursor for
`wairu turn resolve-shell TURN EFFECT --at CURSOR --result FILE.json`.
Use `--unknown "REASON"` in place of `--result FILE.json` to record an
unverified exit. In chat, use `/resolve-shell TURN EFFECT CURSOR --unknown "REASON"`.

For a recorded headless Darwin turn, `wairu turn recovery TURN` prints the
same command with the saved invocation ID as `EFFECT` and the reviewed
sequence as `CURSOR`. Resume with `wairu --resume-turn TURN`.
Darwin delivers the observation to the original tool call and labels it
as operator evidence. The interrupted command and its post-tool hook
are skipped, and any separate required check retains its own policy.

After a crash, try ordinary resume first. With compatible llmcore, Wairu can
recover a reply saved for the exact recorded attempt. Any tools in
the reply still go through catalog validation and the original turn's approval
policy. `turn show` lists these recoveries in `reconciled_model_steps`.

The native Kimi and DeepSeek Chat Completions adapters, OpenRouter Chat
Completions, and the OpenAI adapter with `responses_api = "auto"` or `"always"`
also support recovery of a text-only stream in a recorded interactive turn.
A persona with `tool_allow = []` leaves the tool catalog empty. Wairu settles the reply after
checking the saved terminal completion. Scoped workspace guidance and admitted
compaction are applied to the request before the stream opens. The original
user message stays in the saved conversation. Routes without a verified stream
capability use buffered replies with saved completions. Interrupting the
stream leaves the original session available for an explicitly authorized
retry. An authorized retry uses the saved request's transport, including if
you reopen it with `--no-tui` or have changed your streaming preference.

Recorded interactive coding streams native tool rounds by default on supported
direct routes. Kimi and DeepSeek can also use their native SDK Responses
route when the provider configuration sets `responses_api = "always"`.
Use `wairu run --engine lite --record-turns --no-tui` for Classic or
`wairu-next run --engine lite --record-turns` for NEXT. To use buffered
tool requests on an unbudgeted route, set the following option.

```toml
[wairu.protocol]
stream_tools = false
```

The stream preview shows prose while the provider assembles a tool call.
The whole call group must be saved and validated before the first approval or effect. Direct
feedback rounds reuse the saved calls and provider replay data. A reasoning
effort selected with `/model` or `/effort` can stream on a direct route with
completion receipts. Wairu pins the provider instance, model and effort for
that turn. Buffered dispatch covers adapters without completion receipts and
reactive context recovery. Guarded pools use their own admitted streaming profile.

Use `run --resume-turn TURN_ID` in either launcher to continue the same
turn. The saved tool catalog governs recovery, including the implicit NEXT
range reader when the turn used it. The current file grants and any explicit
`[wairu.plugins.files] batch_reads` setting still apply.

An OpenRouter turn with the default `responses_api = "never"` can use the
OpenAI-compatible SDK, direct HTTP, or the OpenRouter SDK. For example, use
`/model openrouter:google/gemini-3.5-flash --effort high` when that effort is
available for the selected provider instance. Wairu replays the provider's
reasoning details with their original tool calls and results when you resume.

If resume reports `provider_outcome_unknown`, inspect `turn recovery`.
When it offers a resend, use the displayed cursor with the original options.
The provider may have billed the unanswered attempt.

```bash
wairu turn recovery TURN_ID
wairu --resume-turn TURN_ID --retry-provider-at THROUGH_SEQ --allowed-tools patch_file,run_command --output-format json
```

When recovery shows a retained card-priced reply, use ordinary `--resume-turn`.
If the reply completes the recorded turn, Wairu settles its original charge
and returns the answer from local storage, even if the provider key is
unavailable. If tools or further model work are pending, the turn resumes
through the usual provider and approval path.

To authorize a resend for later, use `wairu turn retry-provider TURN_ID --at
THROUGH_SEQ`. This saves the authorization without contacting the provider.
For a recorded REPL or AVUI turn, use `wairu run --resume-turn TURN_ID` after
authorizing. Recovery reuses the settled tool results and verifies the recorded
history, tool catalog, input and provider configuration before sending. This
also applies to the model request that corrects a rejected tool proposal.
If the resend also loses its response, inspect the new cursor before deciding again.
An older reply or a session change without matching completion evidence stops
with `history_changed` and leaves the session intact.

On a local SQLite session store, choose write-ahead logging in the Wairu
profile when using an SQLite build with the WAL-reset fix. llmcore opens
this mode with FULL synchronization. The store keeps its existing session
history and can reopen an unfinished turn at the same path.
[SQLite WAL requirements](https://sqlite.org/wal.html)

```toml
[storage.sqlite]
journal_mode = "wal"
```

For fresh built-in local `read_file` calls with an exact scope, recorded
Lite commits the effect and its result in one transaction. Resume can
repeat a read interrupted before that commit and reuse a committed
result. Set `pair_whole_file_read_receipts = false` under
`[wairu.plugins.shell]` to use separate commits for these reads.

On a recorded headless Lite turn using vLLM's direct HTTPX transport, you can
set a different read timeout for the authorized request while reusing the
saved route, input and tool results. Use the `through_seq` from `turn recovery`.

```bash
wairu --resume-turn TURN_ID --retry-provider-at THROUGH_SEQ --retry-read-timeout 120 --allowed-tools read_file_lines --output-format jsonl
```

This also works with the latest cursor of an authorized retry that is waiting
to start. `model.started` and pending recovery show `http_read_timeout` in
seconds. Set Wairu's separate model progress deadline with
`[wairu.protocol].stream_idle_seconds` in the Wairu profile. [HTTPX read timeout](https://www.python-httpx.org/advanced/timeouts/)

For recorded headless Lite turns there is an opt-in automatic version of the
same resend. Set:

```toml
[wairu.protocol]
headless_retry_idle_once = true
```

The choice is snapshotted into the turn's opening. If the stream idle watchdog
(`stream_idle_seconds`) then verifies that a model request stopped making
progress, and no ordinary response text was delivered in that attempt
(reasoning and incomplete tool arguments do not count), Wairu authorizes one
resend of the exact recorded request itself and emits one
`model.retry_scheduled` JSONL event with a `stream_idle` reason; the resend may
incur an additional provider charge. A second expiry, visible output, or any
other timeout or provider failure keeps the manual `--retry-provider-at` cursor.

An unbudgeted recorded Lite step on a direct native route can retry once
after a confirmed HTTP 429. Wairu requires complete rejection evidence from
llmcore and a verifiable original request. The retry keeps the original
conversation input, tool results and transport. The terminal announces an
automatic retry while it waits. `/status` shows the remaining cooldown, which
honors `Retry-After` across a restart. In AVUI, `/cancel` archives the turn and
stops the scheduled retry. Completed edits and tool receipts are preserved.
A cooldown longer than the interactive wait limit
leaves the turn pending. Resume it when the cooldown has elapsed. Partial
responses and ambiguous delivery use normal recovery.

When Wairu schedules an OpenRouter request, it owns the retry and records
the rejected HTTP exchange. Account cooldowns apply to configured aliases
across checkouts. A rate limit explicitly attributed to the upstream
provider applies to the affected model route.

`benchmarks/replacement.py --cut post-edit-429` compares the public headless
entry points against a loopback provider. After the model receives the edit
result, the fixture returns HTTP 429 with a two-second retry delay. Use
`--cut post-verifier-429` to inject the same response after the verifier has
already run. The grader checks elapsed wait, the native tool exchange, the
exact workspace diff, and the verifier count at refusal and completion. It
records full request equality separately.
For Wairu it also checks the durable retry receipt and replays the closed
turn. Pass the executable and build label for each arm you want to compare.
Use `post-edit-429-restart` or `post-verifier-429-restart` with `--wairu`
alone to kill the host after it commits the retry receipt. The grader opens
the turn with its saved route and original tool approval options and verifies
that the same request waits for the saved deadline. It also checks that the edit
and verifier each run once and that replay sends no new request.

From the owner terminal, `/recovery` shows the pending turn's journal cursor,
approval or question, tool work awaiting a result, and recorded provider or
context recovery. For budgeted turns it shows the turn's settled charges and
holds alongside the available workspace balance. `/status` shows the current
recovery phase. Use `wairu turn recovery TURN_ID --json` for the same local
report in scripts, including on recorded headless turns.

Recovery shows recent edits and shell checks once a journal receipt records
their start. Inspect proposals awaiting approval in their approval view.
A file's confirmed post-image describes the saved edit result.
Shell checks show an exit code, timeout, or unconfirmed outcome as recorded.
Use `/diff TURN_ID` and `/tools checks TURN_ID` to inspect the underlying
diffs and command output. The CLI recovery report prints a `wairu turn receipt`
command for the latest visible shell result. Run it to read the redacted saved
output before deciding whether to authorize a resend.

In either terminal, `/recovery pick` opens the report with actions for the
current turn. The classic terminal uses a numbered menu. Pressing Enter on a
blank line closes it and keeps your chat draft.
**Review provider resend** opens the authorization for the displayed request.
Choose **Authorize resend and resume** in either terminal to save one
authorization and reopen the reviewed turn immediately. To save the
authorization for later, choose **Authorize one resend** in AVUI or
**Authorize one provider resend** in Classic.
**Resume saved turn** reopens the turn and checks for a saved reply first.
If the recorded provider needs a key, **Set key for PROVIDER** opens the
hidden input and refreshes the recovery panel. Smart-routed turns show the
provider and model selected for that turn. If the conversation's startup
provider also needs a key to reopen, recovery asks for that one first.
If a recorded request received HTTP 401, recovery identifies the rejected
route and the current credential source. **Replace key** opens the masked
prompt for a supported direct route with a session or keyring credential.
For an exported key, recovery names the environment variable to replace
before reopening the conversation.
Key setup preserves the saved route and leaves any provider resend authorization
for you to review separately.
**Review archive** shows how much history will be kept and which effects remain
unresolved before you decide whether to keep that prefix. Use **Refresh recovery** after
the turn advances and Esc to leave a review without authorizing anything.
Opening the panel or choosing the authorization-only action makes no provider request.

In AVUI, **Archive and choose another model** appears in the archive review
for an interrupted prompt whose first model step never settled and whose tools
have not run. It archives the old turn and restores the original text and any
locally staged images saved with the prompt. Image drafts open the vision model
picker. Press Enter in chat to send the draft as a new turn.
In the classic REPL, choose **Review archive** in `/recovery pick` and type
`draft` to restore the prompt and open the numbered model picker.
`/recovery route` opens the model-change review directly in either terminal.
It shows the failed route and what the archive will retain. Confirm the archive
to restore the original draft, then choose a model and press Enter in chat when
ready to send. A turn with a saved reply should be continued with `/resume-turn`.
`/recovery draft TURN_ID` retrieves the draft again from the archived turn in
the same conversation in either terminal, including after a restart.

On supported Lite transports, the journal also keeps the latest eight
observed routes for each recorded model request. `/recovery` shows the
latest request's observed routes in order, including fallback, HTTP status
when reported by the adapter, and elapsed time when measured. `/status`
shows the latest observed route on a pending turn. These rows are available
after restart without enabling trace capture. Wairu saves checkpoints as
the HTTP request, response headers, and response end are observed, and
updates the summary when the model attempt exits. After a hard stop, the
last saved checkpoint can show an HTTP status with an unconfirmed reply.
Reply verification, retry eligibility, and spending come from their own
receipts.

`/status attempts [INSTANCE]`, `/recovery`, and `wairu turn recovery TURN_ID --json`
also show the HTTP exchanges observed for each saved route on supported adapters.
A model request can contain several exchanges, such as SDK retries. Each row
shows the HTTP status, response ending, and elapsed time when measured. A
stream can fail at the model layer after HTTP 200, so Wairu shows both outcomes.
These diagnostics retain up to eight exchanges per route and no request or
response contents. Use `wairu turn tools TURN_ID --attempt N` to inspect an
earlier request by its receipt number. Use opt-in trace capture for detailed
HTTP evidence.

When a recorded request raises a recognized provider error, `/recovery` and
`/status attempts --turn TURN_ID` show its saved diagnosis. This can distinguish
an account quota or billing limit from throttling, or an unverified stream
ending from an HTTP failure. The diagnosis uses fixed text and typed metadata.
When a throttled or unavailable provider supplies a retry interval, Wairu
shows the original interval live and in the saved diagnosis.
Recorded Lite can retry a proved HTTP 429 once on the original direct
unbudgeted route, including buffered OpenAI requests. After a tool step it
resends the saved native tool feedback without running the tools again.
The attempt's saved reply, billing and resend eligibility come from their
own receipts.

Use `/resume-turn` to reopen the saved turn. If a resend is eligible,
`/retry-provider CURSOR` authorizes one resend at the reviewed cursor. The
next `/resume-turn` checks for a saved reply first. Use
`/retry-provider CURSOR --resume` to authorize and reopen in one command.
The earlier request may already have incurred charges.

AVUI can also finish a retained final answer for a recorded Lite budget turn
from its local session store and ledger. Reopen the conversation, or use
`wairu run --resume-turn TURN_ID`. The final answer and its original charge
can be recovered with the serving key unavailable. A retained proposal
that still needs tool review stays pending in `/recovery`.

For recorded Darwin, `/recovery pick` opens actions for the displayed
turn and journal position. **Resume saved turn** uses the saved route and
reuses any confirmed reply. **Review provider resend** is available when
an unbudgeted attempt has an unconfirmed reply and room for another
attempt. Review its phase and confirm the resend. The classic terminal
uses the numbered menu and asks for `confirm`. A receipt arriving after
the review requires a fresh review. When the profile enables shared
Darwin retry, the same action writes the ordinary owner authorization
before resuming the saved request.

If a guarded Darwin reply is missing and its charge is unresolved, the
menu shows the phase, route, charge state and budget inspection command.
**Review abandoning the turn** closes the conversation's pending work
after confirmation and preserves the existing effects and charges.

If the closing model request is interrupted after a required check passes,
the recovery notice reports both facts. Reopening the turn uses the saved
verifier result and resumes the tools-disabled summary.

To continue from the verified pre-turn conversation, use `/archive-review`
and then `/archive CURSOR`. The review lists unconfirmed model work and tool
effects. If the scheduler or spending ledger proves a request stopped before
dispatch, the archive records why. Earlier attempts with an unknown outcome
stay visible. `wairu turn recovery TURN_ID` shows the archived outcome.
The archive keeps the original turn and workspace effects available
for inspection. If Wairu already reserved the archive, use the original cursor
shown in the review to finish it.

**Budget a recorded headless turn.** Add `--budget BUDGET_ID` to a new
`--record-turn` invocation. Choose a priced Kimi or DeepSeek Chat Completions
route with native tool feedback or [configure OpenRouter](#budget-openrouter-coding).
Every model round uses a guarded stream and
the normal approval policy still applies. The budget covers the recorded
model rounds. Any separate model-using tools have their own enrollment.

```sh
wairu --record-turn --budget BUDGET_ID --provider deepseek --model deepseek-chat \
  --allowed-tools patch_file,run_command -p 'Fix the failing test and verify'
```

Resume with the original provider, model and approval settings. The journal
supplies the budget. `wairu turn show TURN_ID` lists pending and settled model
attempt IDs. Match them against `wairu budget show BUDGET_ID --attempts`. A
saved reply with no matching within-budget receipt cannot release tools. A
provider charge can settle before the assistant is saved. Retrying that lost
reply at the journal cursor can create a second charge.

When the spending ledger records no admission for an interrupted budgeted
request, `turn show` reports `provider_admission: not_recorded`. Resume the
turn normally. Wairu rechecks the original request and the ledger before
trying again under the same budget. For a pool, it checks every candidate
charge ID. An earlier member's held or settled charge still requires the
usual resend review if the reply is missing.

<a id="budget-openrouter-coding"></a>

**Budget OpenRouter coding.** Set `guarded_endpoint` on the configured
OpenRouter provider instance. Use an exact endpoint tag that advertises native
function tools for the selected model. Keep the full OpenRouter model ID after
the provider separator, for example `openrouter:namespace/model`.

```sh
wairu budget quote BUDGET_ID openrouter:namespace/model
wairu --record-turn --budget BUDGET_ID --model openrouter:namespace/model \
  --allowed-tools patch_file,run_command -p 'Fix the failing test and verify it'
wairu run --engine lite --record-turns --budget BUDGET_ID \
  --model openrouter:namespace/model --tui-backend avui
wairu turn usage TURN_ID --attempts
wairu budget show BUDGET_ID --attempts
```

The quote reads the selected instance’s guarded endpoint and checks its public
tariff and native function support without sending a model request. Pass
`--endpoint TAG` to inspect a different public catalog entry.

Wairu rechecks the exact endpoint price before each model request and confirms
the generation's managed charge before releasing tools. When OpenRouter is
late publishing a charge for a saved reply, Wairu polls for that generation
without resending the prompt. The pinned route uses text input and local
functions. Use an effort level the selected endpoint advertises.
OpenRouter requests billed through bring-your-own-key are ineligible for this
budget mode.

New budgets allow up to 180 seconds of saved-reply accounting recovery in
recorded coding turns, managed swarm workers and recorded OpenRouter councils.
Set a different limit with `wairu budget create --usd 0.25 --accounting-wait-seconds 240`.
Budget output reports the effective value in `accounting_wait_seconds`. Existing budgets
without a stored value use the original 95-second policy. A value of 0 skips
polling after the first lookup. Resuming explicitly still checks once. If the
window ends before verification, Wairu keeps the hold and the saved reply for
the next resume. Ctrl+C, a swarm member deadline or a council seat timeout
can end the wait earlier.

When the live guard has confirmed usage or a verified charge, a new CLI
budget allows up to 15 seconds to acquire the local journal write lock.
Set `[wairu.budget].settlement_wait_seconds` or pass
`wairu budget create --usd 0.25 --settlement-wait-seconds 30`. The budget
stores the value and `wairu budget show` displays it. Use zero to select
the journal default. The wait covers the local write for the original
attempt.

Enable `[wairu.compaction] reactive = true` to recover once from a typed
OpenRouter context rejection before streaming starts. Wairu keeps the same
endpoint and tries a smaller history or linked tool result. It reuses the
settled tool effect and keeps the first reservation held. Use
`wairu turn show TURN_ID` to inspect the rejected request and its retry.

For a verified HTTP 429 before streaming, Wairu can retry the same model step
once after the provider's cooldown. The previous reservation remains held, and
the budget must cover a new reservation. If the cooldown exceeds the configured
wait, `turn show` reports the deadline and the held attempt. Resume the turn
with its original route and approval settings after that deadline.

**Use a configured pool for a recorded headless turn.** Set explicit configured
instances and models in llmcore's `[routing.pools.review]` section. Every member
needs a supported native Chat Completions adapter and a USD tariff.

```sh
wairu budget quote BUDGET_ID pool:review
wairu --record-turn --budget BUDGET_ID --pool review \
  --allowed-tools patch_file,run_command -p 'Fix the failing test and verify'
```

The quote lists each member's ceiling against the current balance. Each
dispatch reserves at that member's own tariff. A verified HTTP 429 received
before the provider starts a response can move the request to another member.
The earlier hold remains in the budget. Resume with the same configuration
and approval settings using `--resume-turn TURN_ID`. The journal supplies the
pool. `turn show` lists its possible charge IDs while the model reply is pending.
The [Lite pool input cap](#recover-a-budgeted-lite-pool-input-refusal)
also applies to this entry point.

With a compatible llmcore, the current native assistant request and its tool
results must fit together on the serving route. If a recorded turn reports
`context_feedback_overflow`, that model step stopped before dispatch.
`wairu turn show TURN_ID` lists the required and available input estimates
under `last_context_preflight`. Resume with the original settings once the
route can hold the input. Wairu reuses the recorded tool results.
Ordinary protected feedback calls use the buffered routing path. A recorded
budgeted pool uses the guarded native stream path for the same tool exchange.

When the built-in shell clips stdout or stderr in a new recorded Lite turn,
the inline excerpt keeps the beginning and end within the configured
per-stream character cap. The marker gives the number of omitted decoded
characters. This keeps final verifier diagnostics in the tool feedback.
Output within the cap is returned in full. On resume, a settled tool result
supplies the same excerpt and exit status.

When the built-in shell's display cap clips a stream in a recorded turn,
`wairu turn show TURN_ID` lists it under `tool_output`. From the same workspace,
read the original bytes using the listed artifact ID.

```bash
wairu turn output TURN_ID ARTIFACT_ID --offset 0 --limit 4096
```

Use `wairu turn artifacts TURN_ID` to list settled captures with their
availability. Add `--socket SOCKET` to either command to read from a
companion host in the original workspace. Add `--tui` to the catalog command
to open it in AVUI.

The JSON page contains a half-open byte range and its `base64` data. Wairu
verifies the stored stream against the settled receipt on each read. The
capture caps are 64 MiB per stream and 128 MiB per turn. The receipt reports
the number of observed and retained bytes and any storage or quota gap.
On Windows, the journal must be on a filesystem that supports Windows file
ACLs. Retained files are created with a private access list. Reads check
ownership and access on the opened objects before verifying their bytes.
Artifact reads expire after 24 hours. A 512 MiB workspace limit includes
retained files and active capture reservations. Wairu reclaims expired output
and abandoned staging files before a new capture. On POSIX it also starts a
detached cleanup worker for the private journal. The worker checks inactive
workspaces, waits for live publishers to release their leases, and removes
expired bytes while preserving the catalog and tool receipts. It exits when
there is no pending cleanup. The next retained capture starts it again after
a system restart. Run `wairu turn clean-output` for an immediate sweep in the
current workspace.

New recorded turns can also advertise `read_tool_output` to the model when its
current persona allows both that reader and `run_command`. Native feedback
and flattened coding feedback both include the artifact reference while the
reader is callable. In a flattened batch it appears in the matching shell
result. The reader accepts
an artifact ID and a byte range of up to 4 KiB. It can read artifacts from the
current turn and from that turn's admitted handoff when the footer grants them.
It returns a continuation offset plus UTF-8 text or base64 for a binary range.
Historical results identify the original turn and result sequence.
New recordings also accept `find` in `read_tool_output`. It searches the
verified retained bytes for the first case-sensitive literal at or after
`offset` and returns a bounded excerpt and the exact match byte range. Use
`next_match_offset` to look for another non-overlapping match. A null match
means the search found nothing in the retained range. Search the same bytes
with `wairu turn output TURN_ID ARTIFACT_ID --find TEXT` or
`wairu artifact open KIND STREAM ARTIFACT --find TEXT`. Both accept
`--socket PATH` for read-only companion access. In the AVUI artifact browser,
open a text artifact and press **Ctrl+F**. Use **Next match** and
**Previous match** to move between verified excerpts.
New recordings retain streams of at least 4 KiB even when they fit the shell's
display cap, so a smaller model window can still use a compact result.

If preflight proves the entire model request stopped before dispatch, Wairu
can retry once with a smaller result from that receipt. For shell output it
preserves exit status, excerpts and an artifact ID. For a built-in file page
it keeps the opening rows and supplies bounded `next_read` arguments for
the original file revision. For workspace `search_code` results it preserves
ranked matches and citations and lets the model read omitted excerpts with
their saved `next_read` arguments. A later edit causes that continuation to fail.
`last_context_preflight.compacted_feedback` identifies this path. An explicit
resume after a second refusal reuses the saved compact feedback and the
settled tool result.

Recorded interactive Lite turns can also shorten the tool catalog when the
compacted feedback still fails local preflight. Wairu keeps the tool names,
the first sentence of each description, and every argument constraint. It
omits top-level parameter descriptions and uses the shorter catalog for the
rest of the turn, including after a restart. `wairu turn show TURN` reports
the change under `tool_schema_recovery`. Set `compact_tool_annotations = false`
under `[wairu.protocol]` to keep the full descriptions in new turns.
New recorded Lite Swarm workers with an admitted response reserve can
also shorten the catalog after a local
refusal of the first request. They retry with the complete assignment and
the same tool validation rules. A reopened worker keeps the saved reduction
through its next native tool call.

New guarded Lite workers require the complete role and assignment on the
opening request and throughout native tool follow-ups. Before reserving
spend, llmcore checks the priced ceiling and any smaller verified serving
window. If the follow-up is too large, Wairu can reuse a smaller,
revision-bound page of a saved read and shorten tool descriptions. Both
changes keep the original assignment and apply on resume. Set
`[wairu.protocol] require_guarded_feedback_input = false` to keep the
mandatory check on opening requests only, or
`require_guarded_opening_input = false` to opt out for new workers.

In a new recording, `turn show` includes a zero-based `step` beside each
provider call `id`. For example, a read at step 0 and an edit at step 1 may
both be named `call_0` by the provider. Each has its own result, and the edit
needs its own approval. This requires an llmcore completion receipt that
identifies the saved assistant message. Without that evidence Wairu rejects a
repeated ID. Two calls with the same ID in one response are always rejected
by the coding loop before either runs. This build also reads and resumes older
version 1 recordings under their original ID rules.

The private SQLite journal lives under `$XDG_DATA_HOME/wairu/journal` when
`XDG_DATA_HOME` is an absolute path. Otherwise it uses
`~/.local/share/wairu/journal`. Set the same data directory in every process
that launches, resumes, or inspects an isolated run. The llmcore session store
must also persist the conversation across processes. Use
`wairu turn show TURN_ID --events` to read the complete local event payloads,
including prompts and tool output. Add `--trace-file NEW_FILE` to the original
run or a resume to capture metadata privately. In a recorded turn, `wairu trace show
NEW_FILE` includes the same turn ID. Recovery events carry the journal sequence
of the observed post-image, suspension or replay. Use a fresh trace file per process.

Journal write acquisition has a 60-second total cap. After WAL is ready,
an ordinary writer waits up to 7.5 seconds for the lock while the journal
is idle. Commits by other processes can renew that window. Writers
that join an uninitialized journal can use the full cap for their first
acquisition. Set `WAIRU_JOURNAL_MAX_WRITE_WAIT_SECONDS` to change
the total cap for the process. A value of `0` uses the fixed 7.5-second
window. Operations with their own explicit timeout retain it.

## Swarm assignments and worker history

### Local review workers

In a Lite conversation, `/swarm Review the parser and formatter independently`
enables swarm for that turn. The batch still goes through the usual approval
policy. A budgeted recorded turn shares its workspace budget with the temporary
swarm. The swarm inherits the parent route or pool when there is no separate
worker selection. Its grant expires when the turn finishes. With `--record-turns`,
`--resume-turn` restores the admitted grant and any pending approval.

Use `/swarm on` for a grant that stays active across turns. A one-turn task
reuses an existing grant, including its roles and routes. Use `/swarm task TEXT`
when the task starts with a swarm subcommand such as `status`.

In interactive Darwin, enable `[wairu.darwin].repl_record_turns` to use
either command. Darwin records the approved launch and sends workers their
own assignments. If the parent stops, `/recovery` shows the batch ID.
Use `/swarm recover BATCH` for a saved launch before workers opened, or add
`--generation G` for an open batch. Then use `/resume-turn` to continue
the original conversation. A sealed batch is available to `/resume-turn`
directly. Full worker reports remain available under `/swarm result`.

Use `wairu index build --keyword-only --collection review --foreground` to publish a local code index,
then `/swarm on --code-index review` before asking independent read-only
workers to review code. Each approved batch pins one generation. Workers use
`search_review_index` to find current excerpts from it, then pass the returned
`next_read` arguments to `read_file_lines` to verify the exact file revision.
The indexed directory must fit within their numbered file grants. This lookup
uses local keywords and works in buffered and guarded recorded workers.

Use `/swarm pick --code-index review` to inspect and select the **Code explorer**
with a keyword index. The picker resolves the active generation before enabling
the grant. It shows the exact collection, generation, source directory, and
reader tools. The explorer can query the index and read the cited lines when
the session grants both operations. The planner keeps its directory and line
readers. A rebuild can publish a new generation while the selected grant
continues to use the one you reviewed.

Use `/swarm on --code-index review@GENERATION` to choose an exact retained
generation for new batches. Find IDs with `/index list --collection review`
or `wairu index list --collection review`. In either terminal, type
`/swarm launch --code-index review@` and use Tab to select an available
generation. The index listing shows active and retained generations in the
file scope, along with source directories, chunk counts
and keyword snapshot availability. Use the reported cursor with `--before`
for older generations. If the selected snapshot is unavailable, Wairu
refuses the batch before dispatch.

`/swarm status BATCH` shows the admitted code index. A rebuild can publish a
new generation while workers run. Pruning preserves the admitted generation
after a coordinator crash and after an unsuccessful batch closes. The report
shows the batch ID and either `retained_for_swarm` for an open batch or
`retained_for_swarm_retry` for a closed one. Add
`--discard-closed-swarm-retries` to `wairu index prune` if you want to reclaim
the indexes for closed batches at the cost of losing their retries.
An index required by a saved reviewer stays available for follow-ups. The
prune report lists its batch as `retained_for_swarm_followup`. Use
`--discard-saved-swarm-followups` to reclaim that generation at the cost of
losing indexed follow-ups against it. Both options still protect open batches.

In an ACP editor, send `/swarm task TEXT` or `/swarm TEXT` and review the batch
through the editor's permission prompt. The grant lasts one recorded turn.
The editor receives a tool row for each worker after admission and updates it
as committed states change. The row keeps its ID on retry and reconnect. An
unconfirmed dispatch appears as awaiting recovery after a process loss.
Worker updates carry the parent tool call, worker ID, ordinal, and generation
under `wairu.dev/swarmWorker`.
`/swarm status` shows the latest turn's swarm. Add a batch ID to inspect one
admitted by an older turn in the same session. The response includes the
recorded turn ID, batch generation, and worker states under `wairu.dev/swarm`.

After a process interruption, reload the editor session and send `/resume`.
If workers remain unsettled, use the displayed batch ID and generation with
`/swarm recover BATCH --generation G`. Use `--member N` for each selected
worker, and `--retry-unknown` to authorize resending an unconfirmed request.
The original permission, settled worker results, and batch ID carry through
recovery. The resulting report returns to the original conversation.

While the owner prompt is running, an ACP client can call
`_wairu/swarm/stop` or `_wairu/swarm/steer`. The initialization response
advertises both names under `wairu.dev/swarmControl`. Send `sessionId` and the
worker row's `batchId`, `ordinal`, and `generation`. For steering, also send
`messageId` and `text`. Reuse the message ID with the same payload to retry
the submission. A stop receipt confirms the request was recorded. A steering
receipt gives the inbox sequence. The swarm applies the instruction at the
worker's next safe model boundary.

From a second editor that has loaded the same session, use these commands
while the original prompt runs.

```text
/swarm stop BATCH --member 2 --generation 1
/swarm steer BATCH --member 3 --generation 1 -- Recheck the output against the release criteria
```

Each worker receives its own expanded prompt, session and permitted local file readers. A batch
of entirely new reviewers takes 2–128 distinct items. The default concurrency is three, configurable
with `[wairu.subagents] max_parallel`. Results preserve input order and include
the member's actual tool usage and completion status. The owning AVUI terminal
shows live swarm progress above the composer. Press F2 or enter `/swarm watch`
to open the active roster. For scheduled routes the footer distinguishes workers
doing work, waiting for provider capacity, cooling down after a rate limit,
or held before dispatch. The roster shows the affected route and when its
cooldown ends. Use the arrow keys and Enter for worker details,
`o` for a saved result, and Esc or F2 to return to your draft. Press `c` to
stop the highlighted worker, or use Space to mark several workers first.
In a saved result, press `t` to open the worker timeline at that result's
exact journal receipt. Esc restores the same result page. This also works
on a read-only shared host with timeline support.
When the batch supports steering, highlight one queued or running worker and
press `m`, type a follow-up instruction, and press Enter to queue it for that
worker's current generation.
When no swarm is active, `/swarm watch` opens this workspace's saved batches.
Use `/swarm watch history` to browse while another swarm runs, or `/swarm watch
BATCH` to open a saved roster by ID. Select a batch by description and press
Enter. Esc returns to the same place in history. Tab completes saved batch IDs
for `watch`, `status`, `result`, `diff`, `compare`, `timeline`, `tree` and
`usage` in this checkout. After a batch ID, `result`, `diff` and `compare`
show worker numbers with their assignments. `/swarm list` prints descriptions,
states and full batch IDs in either terminal. Use the displayed `/swarm list
--before BATCH` command to see older batches. `/swarm off` closes new
admissions. Switching engine or attaching
to another session clears the setting. The journal records local review progress
across restarts.

When you enable a local review swarm, Wairu saves its approved template, item order,
worker summaries and reported usage in a private SQLite journal under the Wairu data
directory. From a second terminal in the same working directory, run the following.

```bash
wairu swarm list
wairu swarm status BATCH_ID
```

Each member keeps its batch ID and ordinal. A `started` member has no committed result
yet. A batch can remain `open` after a host crash. Inspection reads its receipts
without launching any work or contacting a model.

```bash
wairu swarm usage BATCH_ID --member 2 --generation 1 --attempts
wairu swarm usage BATCH_ID --text
wairu swarm usage BATCH_ID --tree --attempts --text
```

Use `/swarm usage BATCH_ID` in AVUI, the classic REPL, or the ACP editor
session that authorized the batch. `/usage swarm BATCH_ID` opens the same
report in both terminals. The report shows recorded tokens, settled local
charges, and holds by route, member, and generation. Started and
unknown charges remain visible in the held amount after recovery. The
default includes all generations, and `--attempts` shows the receipts that
support the totals. Unbudgeted swarms show observed tokens where available.
With `--attempts`, recorded workers also show their observed provider requests
by member, generation and turn step, including HTTP outcomes and timing where
available. A rejected request can appear here even when it produced no usage.
Assignment counts include workers that have yet to start or finish. The
member and generation filters apply to assignments, usage and tool results.
The tool section counts recorded worker results by outcome and by tool.
It identifies failed invocations even when a handler returned normally with
an error. The coverage line shows which started assignments have associated
worker journals. Older batches without worker journals show unavailable
coverage. Tool arguments and result contents stay in their private receipts.
The report shows cache reads, reasoning tokens and fees where the provider
reports them. The fee subtotal includes the number of requests with a fee.
Use `--tree` with the root or any verified child ID to include the
leads, nested reviewers, and activated peer wakes in one report. Total
tokens, spending, tool outcomes, and timing use one saved snapshot, with
batch IDs on member and request rows. Use member and generation filters
with an individual batch. In an attached roster, use `/usage --tree`.

In `wairu swarm attach BATCH_ID`, Tab to the composer and use `/usage`
with the same optional filters. `/usage --member 2 --attempts` shows that
member's receipts and serving routes in a full-screen report. Use Page Up and
Page Down to scroll, Home or End to jump, and Escape to return to the roster.
Both the usage report and wake history are available over a read-only
companion socket.

With `wairu run --engine lite --record-turns`, an approved `agent_swarm` call
also reserves a batch ID in the coding turn. `wairu turn show TURN_ID` displays
it as `swarm_batch`. `wairu run --resume-turn TURN_ID` restores a pending
approval or returns the batch’s sealed result to the model. If it reports
`swarm_pending`, use `wairu swarm status BATCH_ID` from a second terminal in
the same working directory. Copy the generation and the unfinished member
numbers. In the reopened AVUI, enter the following with your inspected values.

```text
/swarm recover BATCH_ID --generation 1 --member 2 --member 3 --retry-unknown
```

Use `--retry-unknown` only to authorize retrying started work whose provider
outcome could not be confirmed. Omit `--member` to select all eligible work.
When the roster contains both saved work and an unconfirmed request, select
both workers and name only the one allowed to resend.

```text
/swarm recover BATCH_ID --generation 1 --member 2 --member 3 --retry-unknown-member 3
```

In the original recorded Lite or Darwin AVUI conversation, `/swarm watch
BATCH_ID` lets you mark the same workers and press `r` to stage that command.
Enter grants resend permission to the named worker. Pending results that the
roster marks for offline settlement can be published with the command shown
by `/swarm recovery` before you select the remaining workers.

Once the batch seals, the same AVUI delivers the full report, including the
settled findings, to the original parent turn. Recovery uses that turn's saved
roles, routes, worktrees, and tool catalog. You can use `/swarm on` to select a
different grant before `/swarm recover`. The new grant applies to your next
turn. Use F2 during recovery to inspect and control the batch being recovered.

For a headless turn, keep the worker selection in one argument.

```sh
wairu --resume-turn TURN_ID --swarm-retry 'BATCH_ID --generation 1 --member 2 --member 3 --retry-unknown-member 3'
```

If the process exits after admitting that selection, inspect `wairu swarm
recovery BATCH_ID`. Headless Lite reattaches with `wairu --resume-turn
TURN_ID`. Headless Darwin also needs `--swarm-retry BATCH_ID`. In a recorded
Darwin conversation, use `/swarm recover BATCH_ID`. These commands pick up
the same generation and grant for prior attempts. A request interrupted
after that grant was recorded may need a new inspected retry.

`/resume-turn` and the recovery picker also keep an active Swarm grant when
reopening the same recorded Lite conversation. Wairu revalidates the grant
after recovering the pending turn. A retired role or a changed route binding
leaves the future Swarm disabled and reports the reason.

When an entire native read round is saved and the next model request
remains unsent, `swarm recovery` shows **saved read feedback**. Use its
ordinary resume command. Wairu revalidates the saved reads, including
historical file pages and keyword excerpts, and sends the pending feedback.
If the next request has started and its outcome is unconfirmed, use the
appropriate saved-reply lookup or explicit resend option.

Recorded buffered swarms with `worker_checkpoint` in their status can retain
an interrupted worker's native file results. Wairu verifies file revisions and
rechecks the exact `grep` or `glob` page before sending saved feedback. A worker
shown as **saved tool request** can resume a round of line reads and searches
with `/swarm recover` or `/swarm resume` without
`--retry-unknown`. If the roster reports `worker_source_changed` or
`worker_read_unverifiable`, open `/swarm watch BATCH_ID` in the owning AVUI
conversation. Select the affected read-only worker and press `r` to stage
a fresh restart. Enter starts a new child session. Select fresh restarts
and workers continuing their checkpoints together to recover both in one
generation. In a typed command, repeat `--member` for all selected workers
and use `--restart-member N` only for the workers that need fresh reads.
If the owning Wairu process exits after admitting this mixed recovery,
`wairu run --resume-turn TURN_ID` continues the admitted generation with the
same worker histories and deadline. A request interrupted after that admission
may still need a new explicit retry.

```text
/swarm recover BATCH_ID --generation 2 --member 3 --restart --retry-unknown
/swarm recover BATCH_ID --generation 2 --member 2 --member 3 --restart-member 3 --retry-unknown
```

The restart keeps the member's public identity and opens a new child session.
Previous results and attempts stay in the roster history. Use `--retry-unknown`
when authorizing another attempt for unresolved provider work.

Use `/swarm recovery BATCH_ID` to see which workers can resume, which need
fresh reads, and what is blocking recovery. Repeat `--member N` to focus on
specific workers. The report shows commands with the observed generation and
journal cursor. `wairu swarm recovery BATCH_ID` returns the same report as JSON.
Add `--text` for the terminal view. In the conversation that submitted a
background Swarm, the report gives `/swarm retry` and `/swarm settle` commands
you can run there. Inspect the report again after recovery advances the roster.

If one saved result needs repair, inspect just the finished siblings with
`/swarm recovery BATCH_ID --member N`. Run the offered settlement in
Classic or NEXT, or use `wairu swarm resume BATCH_ID --generation G --at SEQ
--settle --member N`. Repeat `--member` to publish several selected results
together. Settlement preserves their generation and leaves other workers
available for recovery. A refusal identifies the member whose saved
transcript or verified checkout needs attention.

When every worker in a recorded Swarm has a settled outcome, settlement
saves the report for its original parent call. In Classic or NEXT,
`/resume-turn` can finish this handoff when Darwin stopped just after the
last worker. It can also publish a worker's verified final reply from the
original session store. Headless Darwin uses `wairu --resume-turn TURN_ID`.
If a checked checkout changed, ordinary Darwin resume can publish other
verified results and report the blocked member and settled count. The
parent receives the report in its original tool call when the roster
settles. For workers that still need execution, `/swarm recovery BATCH_ID`
offers the eligible retries.

To keep the current checkout and continue without a saved checked
writer report, run `/swarm recovery BATCH_ID --member N` and use the
offered `/swarm withhold BATCH_ID --generation G --at SEQ --member N`
command. The journal records the owner's decision and preserves the
original verification, worker history and usage. It can use the saved
worker turn if the Swarm coordinator stopped before retaining the report.
Resume the parent to deliver the other reports. The standalone
`wairu swarm withhold` command accepts the same arguments.

If a managed writer stops before saving its file-tool result, recovery can
show each affected path's current state once the coordinator has exited.
It identifies verified installed images, files that match the original
image, and files whose publication is unconfirmed. The report includes the
effect's journal sequence. Viewing it leaves the checkout and receipts alone
and requires no model call.

After a recorded Lite parent receives its result, restore the original
Swarm grant in that conversation. The recovery report offers `/swarm
resume` for unfinished workers. In the owning AVUI roster, select a worker
and press `r` to stage the same command. Read the recovered result in the
Swarm roster. The recorded parent answer and completed sibling receipts
remain available from their original generation.

If local context preflight refused the latest worker request before send,
the report shows the required and available input tokens and offers ordinary
resume. A later request start supersedes that evidence.

When a guarded worker has a spending record and an unconfirmed reply,
the report offers two commands for that worker. Ordinary resume checks for
the saved reply. The command with `--retry-unknown` explicitly authorizes
another provider request and a possible charge. In the AVUI roster, the
ordinary retry shortcut keeps the lookup behavior. Open `/recovery` in
the roster composer to review the available commands.

To retry the original assignment in its parent session and working directory, enter `/swarm on`
and then `/swarm resume BATCH_ID`. Wairu starts fresh review attempts for queued
and failed members under the original reader, route and budget settings.
Completed members keep their results. The roster retains the previous generation.
When a worker cannot resume, the terminal lists its original member number
and the reason beneath the detailed result.
If the provider outcome is unconfirmed, that attempt may already have incurred
provider charges. To authorize another attempt for it, use
`/swarm resume BATCH_ID --retry-unknown`. Only one local coordinator can own
the batch. To retry individual members, copy their original numbers and the generation
from `wairu swarm status BATCH_ID`, then run the following in the parent session.

```text
/swarm resume BATCH_ID --generation 2 --member 4 --member 7
```

In the owning AVUI conversation, `/swarm watch BATCH_ID` opens the saved
roster. Highlight a worker or mark several with Space, then press `r`.
Wairu stages recovery in the chat composer with the inspected generation,
journal cursor, and selected ordinals. Press Enter to authorize it. An
unconfirmed attempt can incur another charge. If the roster changes before
you send, reopen it and review the new selection. For an unrecorded parent,
enable `/swarm on` first.

Wairu checks every selection before starting the next generation. A stale generation,
completed member or ineligible entry rejects the whole request. Previous summaries
and unselected work keep their original positions. Add `--retry-unknown` only when you
intend to send a selected member whose previous dispatch has no confirmed result.

### Choose a separate model for fresh swarm workers

Use `/secondary-model` to pick a configured provider, model, and supported effort.
For example, `/secondary-model deepseek:deepseek-v4-pro --effort max` pins the
worker effort. `/secondary-model openrouter:thinkingmachines/inkling-2-mini`
keeps the namespace as part of the model ID and uses the provider's default
effort. The parent keeps its own model and effort.

`/secondary-model show` displays the conversation's saved preference and
`/secondary-model default` clears it. The preference survives reopening the
conversation in the same checkout and config profile, and carries into `/new`.
If the provider's destination or configuration identity changes, Wairu shows
a notice and uses inherited routing until you choose a worker route again.
A plain `/swarm on` or one-turn
`/swarm TASK` uses it for fresh independent workers with no explicit model choice.
Inline and guided `/swarm launch` use the same preference for fresh assignments.
A swarm preset supplies its own default. An explicit route allowlist takes precedence
when it excludes the session preference. `/swarm status` shows the active grant.

For a new `agent_swarm` call on an unguarded parent turn, fresh workers without a
separate model choice use the provider instance and model that served the parent
request. After `/model`, this can differ from the profile's startup route.
The parent's serving route must be confirmed and allowed by any active route
list. Forked workers also inherit their parent's history. Continued workers keep
their admitted routes under the current grants, even in a batch with fresh
workers. Guarded workers use their admitted route, destination and workspace budget.

For a direct unbudgeted `agent_swarm` call, the approval review lists the
resolved provider and model for each worker in launch order, including
continued worker IDs and explicit effort selections. Open the AVUI review
with `Alt+R`. The review ties execution to those routes and any supported
destination fingerprints. If the route changes before launch, Wairu asks
the model to submit a new proposal for approval.

### Let a reviewer delegate a nested review

Open a recorded lite turn. Enable the guarded swarm and set the total number
of nested reviewers each approved root batch can admit.

```text
/swarm on --guarded-stream --budget BUDGET --route INSTANCE/MODEL --nested-reviewers 4 --nested-depth 2
```

When you approve the root `agent_swarm` call, its read-only reviewers can use
`delegate_review`. Set `--nested-depth` to 1, 2, or 3 extra levels. The default
is one. Nested reviewers inherit the delegating worker's reader grants, review
system, route or pool, and workspace budget. Each admitted child uses one slot
from the same 1–16 reviewer allowance across the whole tree.

For an evidence-checked review, add `--require-nested-reads` to
`/swarm on`. Ask the lead to give each child a workspace-relative
file and inclusive line range. The lead supplies the ranges in the
`delegate_review` request, in the same order as its assignments.

```json
{
  "description": "Verify the documented release limit",
  "prompt_template": "Review {{item}} and cite its numbered source.",
  "items": ["the release limit in src/limits.py"],
  "member_required_reads": [[{"path": "src/limits.py", "start": 12, "end": 24}]]
}
```

Wairu pins the admitted revisions and checks that the child's model
received the complete numbered ranges. A missing range produces a
failed child result with an evidence diagnostic. Verified siblings
remain available. Use `wairu swarm status CHILD_BATCH` to see required
ranges and coverage for each child. Without the flag, new grants
allow the field by default. Set `nested_read_policy = "off"` under
`[wairu.subagents]` to remove it from new grants, or set it to
`"required"` to enforce ranges by default.

Ask the lead to include `member_required_findings` when a child must
return an exact quotation. Use one list per child in item order and an
empty list for a child that only needs source coverage. Each check
names one or more of that child's required ranges by one-based index.
For the example above, add this field to `delegate_review`:

```json
{
  "member_required_findings": [[{
    "id": "release-limit",
    "question": "Quote the release-limit definition.",
    "ranges": [1]
  }]]
}
```

The lead receives verified quotations and a diagnostic for each failed
check. Free-form claims alongside a quotation are advisory. If the
assignment already identifies a literal, set `citation_literal` to
extract it from the verified quote, or set `literal` to require the
worker to submit it as a value. `wairu swarm status CHILD_BATCH` retains
the full check evidence. Set `[wairu.subagents].nested_findings` to
`false` to disable this field on new grants. The opening read and the
repair and synthesis excerpt limits are also configurable there.
Set `nested_findings_allow_prose = false` to require the report to
start without introductory text. The lead only receives the checked
report projection in either mode.

In a recorded Darwin terminal, `/findings run MANIFEST --swarm-only -- PROMPT`
can verify its final answer using checked child quotations from a
guarded `--require-nested-reads` Swarm. Ask the lead to name the ranges
and finding checks in `delegate_review`. Wairu checks the sealed child
result and its original read receipts, then sends only cited lines
within the final findings manifest into Darwin's decision context.
The journal keeps the original child and source receipts for replay.
If a batch leaves sources uncovered, Darwin lists those line intervals
in `required_findings_swarm_gaps`. A fresh root call uses the optional
`nested_read_targets` array of workspace-relative `{path, start, end}`
objects to select the missing intervals. Wairu checks the proposed ranges
before approval and checks every child assignment against those exact
approved bounds. The follow-up can use one lead. It preserves evidence
already verified in earlier batches.
New nested Darwin reviews accept one fenced JSON report with surrounding
prose. Set `[wairu.protocol].repl_nested_findings_allow_fenced_prose`
to `false` for a strict report envelope on new reviews.

For a recorded headless Darwin review, grant a separate worker budget
and enable nested source checks on the new prompt.

```sh
wairu --engine darwin --swarm --swarm-budget BUDGET \
  --swarm-route INSTANCE:MODEL --swarm-nested-reviewers 4 \
  --swarm-require-nested-reads --swarm-max-batches 2 \
  --tool-scope agent_swarm --allowed-tools agent_swarm \
  --require-findings findings.json --findings-from-swarm -p 'Review the pinned findings.'
```

`--swarm-nested-depth` sets the number of delegation levels below a
lead. Its default is one. Use `--budget` with recorded Lite to share
the headless turn's budget with its nested reviewers. On resume, pass
the turn ID with `--resume-turn` to recover its original grants and
checked source receipts.
With `--tool-scope agent_swarm`, headless Darwin switches to a
tool-free final decision once all required lines fit. Set
`[wairu.protocol].headless_findings_synthesize_when_covered` to
`false` to keep the Swarm tool available at that decision.
The two-batch allowance leaves room for one follow-up after an incomplete
initial batch. Set `[wairu.protocol].headless_findings_target_missing` or
`repl_findings_target_missing` to `false` to disable automatic gap checks
for that entry point. Set `[wairu.subagents].nested_read_targets` to
`false` to omit root source targets from new grants.

For checked workspace reviews, the numbered reader fills a missing
`limit` from the assigned range that covers the requested offset. If
the worker also omits `offset`, it starts at the earliest assigned
range in that file. A worker can request a wider page explicitly with
`limit`. The default is recorded when each worker turn opens. Set
`[wairu.protocol].required_read_page_defaults` to `false` to use the
ordinary paging defaults for new worker turns.

If `[wairu.swarm_compaction]` is enabled when the parent turn is recorded,
the approved tree inherits that exact compaction policy. In model mode every
descendant uses the same pinned summary destination and summary budget. A
child starts with its own assignment and compacts the history it builds from
that assignment. Recovery reuses any handoff the child already published.

Add `--peer-messages` before recording the root turn to let siblings in
each delegated batch share observations through `send_peer_message`. They
address members and generations of their own batch. Revoke new sends across
the tree with `wairu swarm revoke-peers ROOT --parent SESSION --generation G`.
Earlier observations keep their original sender and delivery receipt.

To share findings across branches, add `--peer-group GROUP` to the recorded
root configuration. Use `wairu swarm status BATCH` to find each reviewer's
stable `agent_id` and `peer_tree_root`, then link the two addresses with
`wairu swarm link-peers GROUP SENDER RECIPIENT --parent SESSION`. Each link
allows one direction between batches under the same approved root. Reviewers
can discover and send to active, linked recipients through
`list_peer_workers`, `send_worker_observation`, and
`broadcast_worker_observation`. A linked direction can also get a separate
`grant-peer-wake` approval for a parked nested reviewer while the original
root is running. Reusing a group ID in another review tree leaves the trees
isolated. `wairu swarm revoke-peer-group GROUP --parent SESSION` revokes future sends in every batch
enrolled in that group.

`wairu swarm tree BATCH --text` shows the original review tree and its recent
peer wakes from any batch in the tree. In AVUI, use `/swarm tree BATCH` in chat
or `/tree` in an attached swarm. Each wake identifies the earlier parked
position, the sender, and the delivery receipt. Wakes retain their original
reviewer depth and leave the fresh reviewer count unchanged. Browse older wakes
with `--before SEQUENCE` or **Older peer wakes** in AVUI. The timeline for
each batch shows the originating worker and exact tool receipt.
Recover an interrupted child through the original root reviewer with
`/swarm recover ROOT --generation G --member N`. The tree shows finished
reviewers whose results are saved but still awaiting publication. A root
retry reuses those results in their original child generation. Inspect an
unconfirmed child request before authorizing the root retry with
`--retry-unknown`.

<a id="run-exact-swarm-assignments-from-a-file"></a>

### Run exact swarm assignments

Use `wairu swarm run` when you already know what each reviewer should do.
Give one reviewer an assignment directly with `--task`, or repeat the flag
for several independent reviews. Select a common `--model INSTANCE:MODEL`
or give one `--model` per assignment in order. Use `--role` for a common
Grimoire role, or `--preset` to use a preset's default worker.

```sh
wairu swarm run --task 'Check the retry boundary in src/parser.py' \
  --model deepseek:deepseek-flash --role wairu/subagents/roles/recovery
```

Use a shared template when only the target changes. Each `--item` becomes one
assignment, in the order you supply it. Wairu replaces each literal
`{{item}}` in the template once and preserves the substituted text.

```sh
wairu swarm run --template 'Review {{item}} for regressions and cite source lines.' \
  --item src/parser.py --item src/formatter.py --model deepseek:deepseek-flash
```

The same arguments work with `/swarm launch`. In AVUI, omit `--item` to enter
items separated by blank lines, or add `--draft` to edit supplied items.
Press **F2**, select a worker, then **F8** to see its expanded assignment
before launch. Use **F2** to choose routes and roles in the draft, or supply
per-position options in a direct launch.

To compare implementations of the same brief with `wairu swarm run`, repeat
the task and give each matching position its own managed `--worktree`. Set
`--member-engine` per position to compare Lite and Darwin on the same route.

For a recorded direct Lite swarm, reserve part of the total generation cap
for reasoning with `--reasoning-tokens`. The model has the remaining tokens
for native tool proposals and the answer. The setting applies to each
request, including requests after tool feedback.

```sh
wairu swarm run --task 'Check the retry boundary in src/parser.py' \
  --model local-vllm:qwen4 --max-output-tokens 2048 --reasoning-tokens 512
```

For a profile default, set `max_output_tokens` and `worker_reasoning_tokens`
in `[wairu.protocol]`. Use `--reasoning-tokens 0` to share the total for one
run. A manifest can set `worker_generation_budget` with `max_output_tokens`
and `reasoning_tokens`. The separate allowance requires a provider that
supports `thinking_token_budget`. `swarm status` exposes the saved budget
that resumed workers use. Both flags are also available in `/swarm launch`.

For a budgeted swarm, set the output cap with `wairu budget create
--max-output-tokens`. This budget applies to Lite and Darwin workers as
well as mixed rosters. The profile's direct Lite reasoning allowance does
not apply to these runs. For OpenRouter, use `wairu model endpoint-profile`
to save an exact upstream for budgeted dispatch. The budget must cover
one input and output reservation for every request that can run at once.

For a reusable roster, save a manifest as `reviews.json` using configured
routes and workspace paths. A manifest can contain a single assignment.

```json
{
  "description": "Review parser and formatter changes",
  "prompt_template": "Review {{item}} for regressions and cite the relevant lines.",
  "items": ["src/parser.py", "src/formatter.py"],
  "model": "deepseek:deepseek-flash",
  "member_roles": ["wairu/subagents/roles/regression", null]
}
```

```sh
wairu swarm run --manifest reviews.json
wairu swarm status BATCH_ID
wairu swarm attach BATCH_ID
wairu swarm resume BATCH_ID --generation 1 --member 2
```

The command sends the assignments directly to the workers. Replace `BATCH_ID`
with the `batch_id` from the JSON report or find it in `wairu swarm list` while
the batch runs.
Each worker uses built-in readers within the current workspace and any narrower
configured roots. The manifest accepts a single `model` or one `member_models`
route per fresh item. Use `INSTANCE:MODEL` for the route, including model IDs
with their own slashes. Existing `INSTANCE/MODEL` manifests also work.
A concrete Wairu default provider and model can supply the
route when both fields are omitted. Use `--budget ID` for guarded streaming or
for a `pool:NAME` route. The unbudgeted path uses persistent llmcore storage for
native recovery.

A read-only manifest can add new evidence requirements to a continued reviewer.
With `resume_agent_ids`, give `member_required_reads` and
`member_required_findings` in roster order, starting with the continuation
entries in the order written in the manifest, followed by the fresh `items`.
Use an empty range array or a null finding policy for members without that
requirement. Arrays with only as many entries as there are fresh items apply
to those items. A continued reviewer receives its saved conversation and the
new requirements. Reads from the saved conversation do not satisfy a new
required range. Omit `--stream` for continuations.

If a finished worker's result is still pending, run
`wairu swarm recovery BATCH_ID --text` and use its `resume --settle`
command. Wairu uses the exact saved result after an interruption or a
failed publication. It closes the original generation when every
outcome is known. If siblings still need work, the generation stays open.
Settlement works with the provider offline or its key removed. If dispatch
is paused,
run `wairu swarm continue BATCH_ID --generation N` and inspect recovery
again before settling. To continue work that still needs a worker, use
the separate selective resume command.

For a standalone guarded Lite reviewer, `--settle` also checks the
original llmcore session when the worker stopped before recording its
result. Run `wairu swarm status BATCH_ID` for the generation and
`through_seq`, then use the same configuration as the original launch.

```bash
wairu --config PROFILE swarm resume BATCH_ID --generation G --settle --at SEQ
```

Wairu checks the saved final answer, its original budget admission and any
required evidence. It can settle a retained card-priced reply using its
verified token usage, or recover an OpenRouter draft with recorded
accounting. A final answer saved after context recovery must belong to the
exact recorded retry. `swarm recovery` offers an offline check for such
saved replies. Tool proposals and replies that still need provider
accounting or more work remain available for selective resume.

An interrupted batch can also settle this way from a Lite worker's saved
local context stop, including when the host exited before writing the
member result. Every worker in the batch needs a terminal result or a saved
stop that proves its last request was unsent.

Add `--stream` to a fresh standalone read-only batch to receive live output
while keeping saved replies and file-read evidence. A JSON manifest can set
`"stream": true`. Use a qualified exact route, such as
`openrouter:z-ai/glm-5.3-flash` through the OpenAI-compatible OpenRouter
backend, `anthropic:claude-sonnet-4-6` through the direct Messages SDK,
or `openai:gpt-6-luna` through the direct Responses SDK. Command Code works
with a Messages route such as `commandcode:claude-haiku-5-5?effort=low`
on either HTTPX or the SDK. Keep the original gateway URL and Messages
selection when reopening that batch.
Wairu saves this mode with the batch. Run `swarm resume` as usual
after an interruption. A saved completion is recovered directly. An
unconfirmed request requires `--retry-unknown` before Wairu resends it.

```sh
wairu swarm run --stream --manifest reviews.json
wairu swarm watch BATCH_ID --member 1
wairu swarm live BATCH_ID 1 --follow
```

Add `--require-complete` to `wairu swarm run` or `wairu swarm follow` when a
script needs every reviewer to finish. Exit status 0 requires a completed
batch with every worker completed. Otherwise Wairu prints the saved JSON
report to stdout, lists incomplete workers on stderr, and exits with status
1. Completed siblings stay in the report. Reusing the same request ID applies
the exit check to the saved outcome. Invalid arguments and admission errors
still exit with status 2. Foreground commands default to success when they
produce a report. Background Swarm review jobs always check completion and
AVUI links an incomplete job notice to its roster.

Use `--key-from-dotenv FILE VARIABLE` on `swarm run`, `swarm follow`, or
`swarm resume` when the selected workers share one direct provider instance.
This uses the named value for the current launch and binds it to that
instance's configured endpoint. The launch rejects an existing conflicting
credential source. For a follow-up or resume with this flag, the original
launch must have saved the same provider destination. `--trace-dir DIRECTORY`
saves private worker context and HTTP metadata. Add `--trace-http-bodies MINUTES`
to retain request and response bodies for that duration.

Use `wairu swarm usage BATCH_ID --member 1 --generation 1 --attempts --text`
to see the model-card estimate and the provider's observed fees with
separate coverage counts. A budgeted batch also shows workspace ledger
settlement and holds. `swarm result BATCH_ID 1` and the AVUI result show
the worker session's totals, including earlier calls restored on resume.
Use the usage command to isolate the calls sent by a particular generation.

To watch from before admission, generate a UUID and use it in both terminals.
The watcher waits in the same workspace and uses the same Wairu journal home.

```sh
wairu swarm watch --request-id UUID --wait-for-start 30 --recorded-captures
wairu swarm run --request-id UUID --manifest reviews.json --trace-dir .worker-traces
```

In the owner terminal, `/swarm launch --manifest reviews.json` starts the same
batch as a background job. You can keep chatting and leave the
terminal while it runs. Add `--stream` for a fresh read-only swarm without
a workspace budget, or press **F9** in an eligible AVUI draft. Add `--watch`
to open the roster after queueing and press **L** on an active streaming
worker to follow its response. Use `/swarm status BATCH_ID` to check the roster and
`/swarm result BATCH_ID MEMBER [--generation N]` to read a worker's saved
result as soon as it settles. The same command is available from a shell as
`wairu swarm result BATCH_ID MEMBER`. Long reports show a `Next page` command
with the result's original generation and journal receipt. Copy it to continue
reading the same result even if the worker has since been retried. In AVUI
`/tasks`, enter the swarm, select a worker and press `o` to read its saved
result. Use Left and Right to turn pages and `[` and `]` to move between saved
generations. The foreground conversation and worker histories
are separate. A completed job posts a link to its batch in AVUI.

Add `--member-timeout SECONDS` to `wairu swarm run`, `wairu swarm follow`,
`/swarm launch`, `/swarm follow` or `/swarm on` to limit how long each
reviewer can run. The JSON manifest accepts the same
setting as `member_timeout_seconds` (1–7,200). Each reviewer’s clock starts
when it gets a worker slot. The limit includes any provider waits after
that point and remains bounded by the batch deadline. A timed-out reviewer
settles with partial usage while its siblings continue. The roster shows the
limit and the member’s outcome. `wairu swarm timeline BATCH` shows the
recorded deadline and the timed-out settlement. `swarm watch` and
`swarm usage --attempts` identify a recorded request whose deadline
passed in the route queue before it received a slot. The worker can
resume that request with its saved tool feedback under the original
limit. If a request might have reached the provider, review the roster
and use `--retry-unknown` to authorize a resend.
With `/swarm on`, the setting applies to new model-delegated swarms in that
conversation. A recorded turn keeps the setting it opened with.
With `swarm follow`, the setting applies to the new assignment and
is bound to its request ID.

Scheduled Darwin workers also honor `wairu.protocol.stream_idle_seconds`
after they obtain a provider slot. Wairu closes the stream if no model
output advances, including streams that keep sending transport
keepalives. The original reply remains unconfirmed, and
`wairu swarm timeline BATCH` shows the idle timeout.

If the whole swarm generation reaches its deadline, completed worker results
remain available. A recorded parent waits at the original swarm call while
any unstopped workers need recovery. Run `wairu swarm recovery BATCH_ID`
to see the eligible positions and the command for the original turn. An
unconfirmed provider send may require `--retry-unknown`.

Use `/swarm find "retry behavior"` to search completed findings in this
workspace, including earlier worker generations. Add `--batch BATCH_ID`
to search one roster. Search matches a literal phrase without regard to case.
In AVUI, press Enter on a match to open the page containing it. Esc returns
through the roster to the search results. Use **Space** to mark matches across
pages and batches. Press **a** to add the matched pages to your unsent chat
draft, or **v** to open a council draft with the full reports from those exact
generations and receipts. With no marks, the same keys act on the focused
match. They also work inside a completed report. Esc from the council draft
returns to the view it opened from.
In a shell, use
`wairu swarm find "retry behavior" [--json]` for the same search and exact
generation, receipt, and page. Follow the older-matches cursor to continue.

Select an active guarded worker in the AVUI `/tasks` swarm roster or in
`wairu swarm attach` and press `L` to watch its current response. This also
works on a read-only local shared host.
From a shell, use `wairu swarm live BATCH_ID MEMBER --follow` for changed JSON
snapshots, or omit `--follow` for one snapshot. The preview keeps up to 32 KiB
of visible text from one admitted attempt. It omits model reasoning and tool
payloads. It stays in memory and ends when the worker settles or the selected
generation ends.
Between responses, the live view shows how many tool calls in the current
step have started or settled. The JSON snapshot includes the worker turn and
proposal receipt so you can identify the exact round.
Buffered workers provide their saved results through `swarm result`.

In the swarm roster, press **d** on a saved result, select another reviewer,
and press **d** again to compare both reports. The roster heading shows the
pinned generation. Press **d** on that same saved result to clear it.
You can also press **d** in the
result reader after selecting a saved generation with **[** or **]**. AVUI
shows each report's outcome, receipt, and recorded route and role when
available. Use **Tab** to switch reports and **Left** or **Right** to change
the focused report's page. The selection stays on the original receipts
if a retry starts while you are reading.

With two completed findings open, press **v** to bring both exact reports
into the council picker. Enter a question and options, then preview and
approve the vote. You can compare findings from two generations of the same
reviewer. The brief sends anonymous summaries and the local memo keeps the
generation and receipt for each one.

To review a whole batch, select the batch row at the top of the swarm roster
and press **v**. This works in `/swarm watch BATCH` and the task browser.
The council draft starts with every completed finding shown by the roster,
bound to its saved generation and receipt. In `/swarm watch`, press **v** on
a worker or historical generation to start with just that report. Under **Blind swarm
findings**, you can inspect each summary and remove any you do not want to
send. If the selection exceeds the 64 KiB evidence limit, remove findings
before previewing the vote. **Esc** returns to the roster.

For `wairu council run` or `/council run`, select the same reports with
`--swarm-evidence BATCH --blind-swarm --finding 1@1 --finding 1@2`.

#### Compare models on one assignment

```sh
wairu swarm run --compare-models --task 'Find regressions in the parser' \
  --model deepseek:deepseek-flash \
  --model openrouter:thinkingmachines/inkling-2-mini
```

Wairu gives each selected route the same assignment in a separate read-only
worker. Choose two or more distinct provider, model, and effort combinations.
`--role` applies one Grimoire role to all reviewers. `--budget` shares a workspace
budget across the batch. Independent reads of live files can observe later edits.
For the same captured patch, use `--changes HEAD --change-path PATH` with a
single file. In a manifest, set `"compare_models": true`, provide one `items`
entry, and list the routes in `member_models`.

In AVUI, open `/swarm launch --compare-models` and write one assignment.
Press **F3** for each model you want to add. Use **F2** to review the roster,
**Enter** there to replace a model, or **Delete** to remove it. The slash command
also accepts inline `--task` and repeated `--model` flags. Use
`/swarm compare BATCH 1 2` to open two saved findings, then **a** to quote them
in chat or **v** to start a blind council draft with both reports.

Use `/swarm compare BATCH 1@1 2@3` to compare specific saved generations.
`wairu swarm compare BATCH 1@1 2@3` gives the same comparison in text.
Omitting `@GENERATION` uses the member's current generation. Add
`--left-page N` or `--right-page N` to open either report at a later page.
Use `OTHER_BATCH:2@3` to read a report from another batch in this workspace.
Add `--metrics` to the same command in the shell or terminal to compare
recorded requests, provider tokens and fees, estimated cost, HTTP request bytes, and time
from member start to result. Its per-request rows label prepared-token
estimates separately and show the serving route. The measurements cover
requests started in the selected generations. Use `--metrics --json` in the
shell for receipt coordinates, coverage, and the underlying measurements.
For a continued worker, use `/swarm compare BATCH 1 previous` to compare its
result with the exact predecessor receipt that supplied its history. In a
local AVUI swarm roster, open the continued worker's saved result with **o**
and press **b** for the same comparison. **Esc** returns to the saved result.
For a saved background reviewer owned by this conversation, press **f** in
the `/swarm watch` result to write a follow-up. Enter adds that reviewer to
the next swarm draft. Add fresh assignments or other saved reviewers, then
press Enter in the draft to launch. The follow-up binds to the result you
opened and asks you to reopen the current result if the reviewer advances.

In either terminal, press Tab after `/swarm follow` or
`/swarm launch --continue-worker` and a space to see reusable reviewers from
this conversation. Type the start of a worker ID to search older results.
The choices show the assignment, generation and route. Enter a quoted
instruction after the ID. Typed commands resolve the reviewer's latest
position when submitted.

In chat, press **a** in either comparison to add both displayed completed
findings to the draft. Each quote carries its batch, member, generation and
receipt.

For the source behind a finding, open `/swarm watch BATCH`, select the
worker, and press **l**. Open a confirmed file read and choose **Quote**.
Wairu appends the historical rows with their path, revision, and receipt.
Edit the draft before sending it. Use `wairu swarm read BATCH READ_ID --quote`
to obtain the same quote from a shell.

For a quick review, put the exact assignments in the command.

```text
/swarm launch --task "Check retry behavior in src/parser.py" --task "Review error messages in src/formatter.py"
```

To review Git changes with one read-only worker per file, use
`/swarm launch --changes HEAD --review "Find regressions and missing tests"`.
`HEAD` compares tracked working-tree changes, including staged additions, with
the base commit. Use `--changes main..HEAD` for a commit-to-commit review.
Repeat `--change-path PATH` to scope the comparison to literal paths in the
current workspace. In AVUI, press **F2**, then **F8** on a worker to read its
captured assignment and patch. Remove rows from the draft to skip files.
Press **Enter** from the draft to launch. The queued assignments retain the
captured patches if the checkout changes afterward.

In the AVUI task roster or a saved result, press **x** to reopen that worker's
recorded assignment and page through the captured patch with **Left** and
**Right**. From a completed result, **a** adds the displayed assignment page
and finding to your unsent draft. Each quote identifies its original admission
or result receipt. In chat, use `/swarm assignment BATCH MEMBER --page N`.
The shell command `wairu swarm assignment` also accepts `--sha256 DIGEST`
to verify the assignment and `--json` to read its original text.

For a direct shell run, use
`wairu swarm run --changes main..HEAD --model INSTANCE:MODEL`.
Git reviews accept 1–128 files, up to 48 KiB of patch per file and 384 KiB
across the review. Use `--change-path` to review a single file or narrow a
larger comparison. Multiple `--model` flags apply in sorted path order.

For a commit-to-commit review, `read_review_file` opens a workspace-relative
path at the captured head by default. Set `side` to `base` for the older
version or a deleted file. Each page identifies the commit, blob and content
revision. The tool uses the numbered file reader's directory grants.
Ordinary file reads still show the live checkout. A resumed review or its
follow-up keeps the original commit pair after `HEAD` moves. The swarm report
shows the pair under `review_commits`.

Use `wairu swarm reads BATCH --member 1` to list the worker's committed
pages. In the AVUI roster, select the worker and press **l**. Open a
confirmed page to see the exact numbered rows sent to the model together
with the Git side, commit and blob. `wairu swarm read BATCH READ_ID --quote`
includes those identifiers in a chat-ready quote. To cite the page in a
council, pass `--cite-read SEAT=BATCH/READ_ID`. Wairu uses the commit
printed on the receipt. Repeat the option to give a seat both the base
and head pages. `--source-ref COMMIT` requires every Git grant to match
that commit.

Repeat `--require-read SIDE:PATH:FIRST-LAST` to require verified coverage of
specific lines in a commit review. Each reviewer must receive all requested
ranges before Wairu accepts completion. The AVUI launch preview shows the
requirements, and the completed worker lists the receipts that covered them.

```text
/review main..HEAD --require-read base:tests/test_engine.py:38-44 --require-read head:tests/test_engine.py:40-48
```

Add `--verification ASSIGNMENT/RUN_ID` to either launch command to give
reviewers a recorded worktree check for the exact commit pair. Use a
commit-to-commit `--changes` selection. Repeat the option to select up to
eight completed checks from the same assignment. Wairu checks that
each receipt is current at capture time and includes its status, exit
code, and bounded diagnostic excerpts with known secrets masked. The
review uses the saved output and makes no new verifier invocation.
In AVUI, **F8** shows the evidence in each captured assignment before launch.

In AVUI, `/swarm` lists the conversation's recent review batches. Press **F2** to open
a new review draft, **Enter** to inspect an existing batch, or **Esc** to chat
while the workers run. Press **r** to refresh the list.

Add `--watch` to `/swarm launch` to open the review as soon as it is queued.
For example, `/swarm launch --changes HEAD --watch` opens the captured Git
draft and follows the selected reviewers after you submit it. The watch switches
to the live roster when the batch is admitted. In the roster, select a completed
reviewer and press **o** for its saved finding. If launch stops before admission,
press **s** to read the job's stderr. **Esc** returns to chat while reviews continue.
You can reopen queued or unsuccessful launches from `/swarm`.
In either REPL, `/swarm status BATCH` also reports the original conversation's
queued, stopped, or interrupted launch before a roster exists. If it says
**Swarm launch never started**, use `/swarm relaunch BATCH` to submit the saved
job to the supervisor again. Wairu keeps the original job, assignments, routes and
budget and checks the launch when it runs. `/jobs stop JOB` cancels the saved launch.
For stopped launches or unknown outcomes, follow the reported
`/jobs read JOB stderr` command to inspect what the supervisor recorded.

In AVUI, `/swarm launch` with no assignments opens a draft. Enter one
assignment or separate distinct assignments with a blank line. Use Ctrl+J to
insert newlines, Enter to queue the review and Esc to discard the draft.
The heading shows the configured model or preset and the workspace budget.
You can open the draft with `--model`, `--role`, `--preset`, `--budget`,
`--code-index` or `--request-id`. A queue error leaves the assignments
available to edit or retry.

Use `--code-index COLLECTION[@GENERATION]` with `/swarm launch` or
`wairu swarm run --manifest FILE` to give read-only workers
`search_review_index`. A manifest can also set `"code_index"`. Build a
keyword index with `wairu index build --collection COLLECTION --keyword-only`.
If you omit the generation, Wairu pins the active one at batch admission.
Recovery and follow-ups keep that generation. When continuing several saved
reviewers together, choose reviewers with the same original index grant.
In the AVUI draft, press **F11** to browse active and retained keyword
generations across collections. Choosing a row pins that exact generation.
The draft shows the inherited generation when you continue saved reviewers.

Press **F3** in the assignment editor to choose one provider, model and effort
for all fresh assignments that use the shared route. Per-worker selections
made with F2 take precedence. A named preset supplies its own routes.
Filter for **Saved routes** in either picker to reuse a route from `/model save`.
Wairu checks the provider configuration before queueing and again before the
background coordinator starts the workers. A queue-time change leaves the draft open.
Press **F7** to browse workspace budgets by available balance and output cap,
or restore the conversation default. Saved reviewers keep their original budget.
`wairu budget list` shows the same balances in JSON.
With a budget selected, the shared and per-worker route pickers also show
configured `pool:NAME` routes. Select a pool to check its candidates, output cap,
and per-attempt spending ceilings before applying it to the draft.

Press F2 in the draft to see each assignment's worker model and role. Select a
worker and press Enter to choose its provider and model, or F3 to choose a
Grimoire role. Delete resets that worker to the launch defaults. Press Esc
to return to the draft. Choices follow the exact assignment text when you
reorder it. If you change an assignment's text, it uses the launch defaults
until you select new choices. A worker preset supplies its own routes and roles.

Use `/swarm launch --reuse BATCH` or press **R** in a settled read-only swarm's
roster to open a fresh AVUI draft. The draft brings back the expanded
assignments, recorded worker routes and pinned Grimoire roles. Divider lines
preserve blank paragraphs within each assignment. Use **F2** to review or change
the worker choices. If a recorded destination changed, choose the route again
before launch. Editing an assignment returns it to the launch defaults.
The new run starts with fresh workers, the current launch budget, and no saved
worker context or index grants. Use `--budget ID`, `--preset NAME`, or the draft
pickers to choose settings for this run.

For `/swarm launch --preset NAME`, **F2** shows the named profiles and their
routes and roles. Enter on a worker selects one of those profiles. Unassigned
workers use the preset default. The draft binds the preset revision it
displays. If the preset changes before launch, press **F5** in the draft to
reload it and **F2** to review the updated profiles. An explicit `NAME@SHA256`
continues to require that revision when you reload.

Each `--task` supplies one worker's full assignment. They use the `/secondary-model`
selection when set and otherwise inherit the conversation's route. Pass
`--model INSTANCE:MODEL` once for all tasks, or repeat it once per task in the
same order. `--role ROLE` applies
one Grimoire role to every task. `--preset NAME` selects a configured preset
with its own model and role. Inline assignments are retained in the local job
journal and limited to 16 KiB in total. Use a manifest for larger submissions.

For an explicit worker route, append `?effort=LEVEL` to the model, for example
`--model deepseek:deepseek-v4-pro?effort=max`. Use the same suffix in a swarm
manifest. The AVUI worker picker offers the levels supported by the configured
adapter and model card. Retries and follow-ups use the saved worker effort.

Add `--continue-worker WORKER "INSTRUCTION"` for each saved reviewer you want
to include. Use the stable `agent_id` from the roster. The batch can also
include fresh `--task` assignments. Continued reviewers appear first in the
roster, keep their original histories and routes, and share their original
reader scope and budget with the new batch. Model and role choices apply to
fresh tasks.

```text
/swarm launch --continue-worker WORKER "Check whether your finding still applies" --task "Review the new regression test"
/swarm launch --draft --continue-worker WORKER "Check whether your finding still applies"
```

In AVUI, `--draft` lets you add and configure fresh assignments before you
queue the batch. From any launch draft, press **F4** to pick a reviewer from
the current conversation's background jobs. Choose **Older reviews** to
page back through saved results. The follow-up editor shows the earlier
finding. Press Tab to focus and scroll it. Enter in the editor adds the
instruction and returns to the list.
Delete removes a selected reviewer. Esc returns to the assignment editor,
where Enter can launch the selected reviewers with or without fresh tasks.
If a reviewer advances while selected, reopen the picker and select its latest
settled result. The queued job checks the saved positions again before dispatch.

The launch uses the budget from an active `/swarm on --budget ID` grant,
falling back to the conversation's workspace budget. Use `--budget ID` to
choose another budget for that launch. AVUI drafts keep the budget resolved
when they open. `/status` and `/usage run` show a separate balance when the
default background-review budget differs from the conversation's budget.
Detached workers use keys from the environment, configuration, or system
vault. If a new `/swarm launch` selects a session-only key, use
`/auth save INSTANCE` to save that key or choose another route. A follow-up
or retry that uses a session-only key on its saved route shows the same
credential error before queuing a job. Return to chat and save the key,
then submit the action again.
Use the same `--request-id UUID`
for a repeated launch. The worker process checks the assignments against their
launch digest before admitting it. Inspect startup errors with
`/jobs read JOB_ID stderr` and recover an admitted interrupted batch with
`wairu swarm resume`. Use `/jobs stop JOB_ID` to stop the whole launch, or
`wairu swarm stop BATCH_ID --member N` to stop one worker.

Give the parent conversation `JOB_ID` and ask it to use the reviewers' findings while the batch
runs. Its `wait_swarm` tool takes one to four member numbers, returns their
states in the requested order, and includes a bounded summary for each
settled member. It defaults to waiting for any selected member. Use `mode=all`
to wait for all of them, or `wait_seconds=0` for a snapshot. A wait lasts up to
ten seconds and leaves the reviewers running if it times out or you steer the
parent. After a retry, use the current batch generation shown by the tool.
The tool accepts job IDs from the conversation that launched the reviews.

If the coordinator exits after saving every worker result, `wait_swarm`
reports `ready_to_settle`. The owning agent can call it again with
`settle_ready=true` and the reported batch generation. Wairu closes the
batch from its saved results and returns the same selected members at
their original receipts. The supervisor's process exit stays visible.

In a [recorded Lite session](#capture-a-recorded-interactive-turn), you can
ask Wairu to propose a background review directly in chat.
Set `background_reviews = false` under `[wairu.plugins.jobs]` to hide the
background review tools from the model. General background shell tools still
use their own `enabled` setting.

`start_swarm_review` takes a common `prompt_template` with `{{item}}` and
two or more distinct `items`. Review the assignments, model routes, reader
roots and active budget at the usual tool approval. If a route uses a
session-only key, Wairu reports it before showing the approval, and checks
again before launching the approved job. Save the key with
`/auth save INSTANCE` or ask for a review using another route. The serving
model is the default reviewer route. A proposal can also select a configured
`INSTANCE:MODEL` for all reviewers or one per item. The adapter must provide
a destination revision so recovery can verify the same endpoint was used.
After approval the model can use `wait_swarm` to collect results. The parent’s
history stays with the parent session. Use `/swarm status`, `/swarm result`
and `wairu swarm resume`
with the returned batch ID.

AVUI and ACP editors that support notices show each completed reviewer as its
result is saved. In AVUI, `/notices` shows the full result command, including
the member and generation. The batch can still be running when that notice
appears. Use `/tasks reviews` to browse saved completions, including ones
that arrived while the terminal was closed. The same notices and history
include managed worktree writers launched from this conversation and any
read-only reviewers in their batch. `/usage session` and `/usage recorded`
include usage for both kinds of worker. AVUI opens the selected worker's
exact result with Enter. Use `[` for older results, `]` to return to a newer
page, and `r` to refresh. The classic REPL prints a command for each result.
`wairu jobs reviews --session CONVERSATION_ID` returns the same result
receipts as JSON, newest first. Pass `next_before` as `--before` for the
next page. Use `wairu jobs completions --reviewers --session CONVERSATION_ID`
with `--after` to follow completions in arrival order.

In AVUI, press `a` on a completed worker result to add the displayed page to
the chat draft. In a side-by-side comparison, `a` adds both displayed pages.
Each quote includes its batch, member, generation, receipt and page. Press
`F7` from the chat composer to browse tasks while keeping the current draft.
Edit the draft as needed and press Enter to send it.

To synthesize an entire review, select the batch in `/swarm watch BATCH` and
press **a**, or run `/swarm brief BATCH`. In the roster, focus one worker or
mark several with Space to stage just their saved reports. The draft includes
an excerpt, worker generation and result receipt for each saved report. A
whole-batch brief also shows which workers are still pending. Add `--focus
"Which issues block release?"`
to set the review question. Repeat `--member N[@GENERATION]` to compare selected
workers or earlier results. `wairu swarm brief BATCH` prints the same prompt
for use outside AVUI. The brief uses the local journal. In AVUI, edit it before
pressing Enter to send it to the conversation's model.

Add `--read-bytes 4096` to include verified historical source pages within a
4,096-byte budget. Wairu checks that each archived page was confirmed in one
of the selected result generations. The draft carries numbered rows, their
file revision, and the read receipt. Use `--member 2@2` to select a recovered
result explicitly. Check the current file revision before applying a change
based on the historical excerpt.

In the AVUI roster, press `a` for a brief or `Shift+A` for a brief with source
rows. The second action uses `wairu.interactive.swarm_brief_read_bytes` from
your active profile. Set it to zero to hide the action. For workers that used
private persona lessons, inspect archived reads locally with `l` in the roster
or `wairu swarm read BATCH READ_ID`. Wairu keeps their quotes out of chat drafts
and Council source grants.

In recorded Lite chat with `wait_swarm` available, Wairu also includes recent
reviewer notices in the next model request. The notice identifies the job,
member and worker generation.
The `read_swarm_result` tool opens the exact completed report. For a background
review, supply `job_id`, member and worker generation from the notice or a
`wait_swarm` member row. For a foreground review, use `batch_id` from the
recorded `agent_swarm` result with the member and generation. Pass the
returned `receipt` and `next_page` to continue reading the same report,
even after another worker retries. `wait_swarm` reports the current batch
generation for waiting or steering.

The conversation's agent can pass `read_bytes` to `read_swarm_result` to
retrieve verified historical source quotes alongside the report. The quotes
carry the original rows, revision, and read ID. The agent chooses an allowance
per call and can cite the archived evidence when the question is about what
the worker saw. Check the current file revision for workspace changes.

To review a larger archive, ask the agent to call `read_swarm_result`
with a positive `read_bytes` and `source_cursor="start"`. It can reuse
`historical_sources.next_cursor` for the same worker and result receipt
until that cursor is empty. Large archived reads come back in labeled
fragments so the agent can collect the rest within its next allowance.

To give a private Council the same historical evidence, enable its tool
with `--consultation --source-archive --cite-read SEAT=BATCH/READ_ID`.
Use the read ID from the result, or `BATCH/#SEQUENCE` from the read
inspector. Repeat `--cite-read` to choose each recipient. This works
for a recorded foreground Swarm and a background review owned by the
conversation. The Council cites the original file line and read ID.

In recorded Lite or Darwin chat, you can also ask the agent to propose an archived
read for named seats of a private Council. After locating the read in a
foreground or background result, the agent uses `read_swarm_result` with
`council_read_id` and `council_seats`. When its turn settles, review the proposal with
`/council tool proposal PRESET --budget ID`. The preview lists the exact
read and recipients. Press Enter in AVUI to enable the reviewed grant, or
submit the printed command in the Rich REPL. Approve the subsequent
`agent_council` request to run the consultation. Add `--archive-proposal TURN#RECEIPT`
to the preview command to select an earlier proposal by its displayed reference.
To review several reads together, ask the agent to call `propose_council_reads`.
One proposal can combine foreground and background reads from this conversation.
The agent supplies the exact read ID, worker member and generation, and recipient
seats for each read. The same `/council tool proposal` preview shows the full group.
`[wairu.plugins.jobs].council_archive_proposals = false` disables the grouped tool.
For Darwin, `[wairu.darwin].repl_swarm_result_observation_bytes` controls
how much tool feedback can be retained. It defaults to 24,576 bytes.
Set it to zero to disable saved Swarm result reads in Darwin.

For private consultations, `[wairu.coordination].council_tool_repair_finding_brace`
allows one extra closing brace after an otherwise complete unstructured
finding object. The saved result retains the provider reply and records
the correction. Set it to `false` for strict parsing.

Wairu starts tracking notices with the first eligible recorded request and
carries pending notices across turns in that conversation. The notices use
normal model steps. If a notice will not fit, Wairu defers it to a later step.

While a chat-launched reviewer is running, ask the parent to send it an instruction.
`steer_swarm` uses the job ID, member number and current generation from
`wait_swarm`. Approval shows the text and the original model route and budget.
The receipt confirms the instruction was queued. The reviewer picks it up at
a model boundary and keeps its saved tool results. `/swarm status BATCH_ID`
shows the message's delivery state. The trace links to the inbox sequence
without including the instruction text.

In AVUI, open the swarm from `/tasks`, select a worker and press `i` to see
its inbox. Enter opens the selected receipt's text, sender and delivery
attempts. The delivery state updates while the inbox is open. Press `r` to
refresh or Esc to return to the roster. You can use the inbox while the parent
agent is busy.

If the swarm can delegate reviews, press `n` from its roster to open the
recorded tree. Select a batch and press `o` to open its worker roster, or
press `r` to refresh the tree. You can read a completed nested worker's
report while the root swarm is still running. Esc from a nested roster
returns to the root roster.

Ask the parent to give one or more settled chat-launched reviewers a follow-up.
It proposes `follow_swarm_review` with each stable `agent_id` from `wait_swarm`
and the new instruction. The usual tool approval shows the source position and
generation. The new job keeps the reviewers' own saved conversations, reader
scope, configured destinations and original budget. `wait_swarm` reads the
new job with the same stable reviewer IDs. Reviewers in one follow-up must
share the same reader scope and budget. The chat tool follows reviewers from
that conversation's background jobs. Use `wairu swarm follow` with a stable
reviewer ID to follow a reviewer from the shell.

To continue reviewers and add fresh ones in the same background job, pass
`resume_agent_ids` alongside `items` and `prompt_template` to `start_swarm_review`.
For independent assignments use `prompt_template: "{{item}}"` and put each
assignment in `items`. Continued reviewers appear first. The whole batch uses
their original reader scope and budget. Fresh reviewers can use a different
configured model and a Grimoire `role` or one `member_roles` entry per fresh
item. Use `null` for an ordinary reviewer. Approval shows the pinned role
revisions. `wairu swarm roles` lists the configured review roles.

To use a [named roster](#reuse-named-swarm-workers), set `"preset": "audit"`
in the manifest or pass `--preset audit` on the command line. Use `worker` for
one profile across all fresh items or `member_workers` for one name per item,
such as `["regression", "recovery"]`. Omitting both uses the preset default.
`audit@SHA256` selects an inspected preset revision. A named roster supplies
the model and role fields for each item.

Supply `--request-id UUID` if you want repeat invocation to return the same
batch from the journal. A different manifest or preset selector under that ID
fails. `swarm resume` reads the admitted workers from the journal, including
when the preset catalog has changed. Inspect the current `generation` and
select unfinished members explicitly or use `--failed`. `--retry-unknown`
authorizes a retry when a previous request may already have reached the provider.
New swarms with pinned routes check the selected workers' configured instances
and destinations. A selected pool retains its original route offers. Older
recordings may require the provider configuration that was active at launch.

Use `--retry-unknown-member N` on a standalone batch to recover saved work
alongside a worker whose request needs explicit resend permission. Select
every worker with `--member`, then grant resend permission only to the
positions you reviewed. `swarm recovery` shows the combined command when
both kinds of pending work are present. If a selected worker's saved reply
is unavailable, the resume error names the scoped resend flags and lists the
selected workers that can resume on their own.

```sh
wairu swarm resume "$batch" --generation 1 --member 1 --member 12 --retry-unknown-member 12
```

Here worker 1 can recover its saved reply, and only worker 12 can resend its
unconfirmed request. The admission is visible in `swarm timeline`.

To give one settled operator reviewer a new assignment, copy its `agent_id`
from the roster and run this from the same workspace.

```sh
wairu swarm follow "$agent_id" "Recheck the regression against the latest test output."
```

The worker keeps its saved history, role, route, and existing budget. You can
also give a new assignment to a recorded reviewer that stalled on repeated
reads or failures once Wairu has verified and saved its conversation. Wairu
checks the full saved conversation again before sending the follow-up. Use
`--request-id UUID` to reopen the same follow-up receipt on a repeated invocation.
Use `/swarm follow` to list saved reviewers or page back with
`/swarm follow --before CURSOR`. In either terminal,
`/swarm result BATCH_ID MEMBER` supplies the
stable reviewer ID. Run `/swarm follow WORKER "INSTRUCTION"` to start a
background follow-up from that reviewer's latest settled result. The follow-up
uses the original spending budget even if the parent chat has another one.
If another follow-up has already advanced the reviewer, the queued job stops
before sending the instruction. Inspect that job with `/jobs read JOB_ID stderr`.
In AVUI, open `/tasks`, enter the background swarm, select a settled reviewer,
and press `f` to write a follow-up. Enter queues it from the result you selected.
The task list opens admitted background swarms as rosters. Use `o` or `s` on
the task to read its job's stdout or stderr.
When a background swarm shows **ready to settle**, the journal has
finished results or enough saved outcomes to close the generation. Run the
`/swarm settle` command from `/swarm status BATCH` or open the AVUI task roster
and press `S`. Wairu publishes the saved results without contacting a
provider and closes the generation once all members have a terminal outcome.
Use `resume_agent_ids` in a fresh manifest to follow up with several reviewers
or mix them with new assignments.

To recover unfinished background reviewers, open the swarm in `/tasks`.
Press `t` on one eligible worker, or press Space on each worker you want to
mark before pressing `t`. If any marked worker has an uncertain provider
outcome, Enter confirms the reviewed selection. Wairu queues one job using
each selected worker's saved history, route and budget. A mixed selection
names the unconfirmed workers and grants resend permission to those workers
only. Other workers keep their results.
In `/swarm watch BATCH`, press `r` on an eligible worker in your background
batch, or mark several with Space first. For an unconfirmed outcome, the
roster fills in the exact retry command and waits for Enter before queuing it.
The job can finish after you close the terminal. Its ID links to stderr if
the reviewed roster or original configuration changed before recovery.
If a selected worker fails or remains unfinished, the retry job exits with
code 1. The CLI prints the saved roster on stdout for either outcome. In the
AVUI roster, press `s` after a failed retry to open its stderr. After reopening
Wairu, select the retry job in `/tasks` and press `s` there.
In either terminal, select one or more unfinished members by ordinal.

```text
/swarm retry BATCH_ID --generation 1 --at CURSOR --member 2
```

Copy the generation and cursor from `/swarm recovery BATCH_ID` so Wairu can
refuse a stale selection before queuing it. Add `--retry-unknown` to authorize
another attempt when the previous request may have reached the provider.
For mixed recovery, repeat `--member` for the entire selection and use
`--retry-unknown-member N` only for each worker whose request may be resent.
With buffered checkpoints, `--restart-member N` starts a fresh session for
that selected read-only worker while the others resume their saved sessions.

### Give a previous reviewer a new assignment

In the same lite parent session, enable `/swarm on` and ask Wairu to follow up
with a named reviewer. Copy its `agent_id` from `wairu swarm status BATCH_ID`.
For example, ask the reviewer who checked the parser to explain an edge case
and ask a fresh reviewer to inspect the formatter. The approval screen shows
the two assignments in one `agent_swarm` call. Replace the example ID with
the ID in your roster.

```json
{
  "description": "Check the parser finding and review the formatter",
  "resume_agent_ids": {
    "0123456789abcdef0123456789abcdef/1": "Which inputs reproduce the parser finding?"
  },
  "prompt_template": "Review {{item}} for formatting regressions",
  "items": ["src/formatter.py"]
}
```

The follow-up reviewer sees its own saved messages and file-tool results, on
the configured instance that served its last answer. The fresh reviewer starts
with its own empty conversation. For a follow-up alone, omit `prompt_template`
and `items`. The combined limit is 128. Results list follow-ups in submission
order, then fresh items in their listed order.

Restore the original route grant for a worker with an explicit model, the
original budget for a budgeted worker and `--fork` for a worker that inherited
parent history. Each continuation checks the parent session and reader policy.
The stable `agent_id` follows later work. Each roster entry also has its own
`id`, with `source_id` and `continued_as` linking adjacent batches. A selected
member must have a settled result and a verifiable saved conversation. A worker
interrupted during a follow-up can be retried from the new batch with
`/swarm resume BATCH_ID --retry-unknown`. Wairu reuses the admitted instruction
and prefix. The earlier uncertain charge stays visible.

### Share a task board across swarm workers

From the workspace, create a board for the recorded conversation and add
tasks. `--depends` names a prerequisite on the same board and can be repeated.

```sh
wairu swarm board create --parent "$session"
wairu swarm board add "$board" inspect "Inspect the changes" \
  --description "Summarize the behavior change and cite the relevant files." --parent "$session"
wairu swarm board add "$board" review "Review the findings" \
  --description "Review the submitted evidence." --depends inspect --parent "$session"
```

In the recorded Lite conversation, enroll that board in the guarded swarm.
Use the ID from `board create` and your existing workspace budget and route.

```text
/swarm on --board BOARD_ID --guarded-stream --budget BUDGET_ID --route INSTANCE/MODEL
```

To import the open tasks from an OpenSpec change or Spec Kit feature, use
the current conversation's `/spec board` command, or specify the owner
with `--parent` from the shell.

```sh
wairu spec board openspec --item service-health --parent "$session" \
  --depends 2.1=1.1 \
  --source 1.1=openspec/changes/service-health/proposal.md:5-7
```

Repeat `--task` to choose a subset. `--preview` checks the graph and
`--expect-plan SHA256` pins a preview before publishing. The command
returns the board ID. Use `--board ID` to add tasks to a board in the same
conversation. The worker can open the stored requirement excerpts with
`team_task_list` for a specific task. An OpenSpec task such as `1.1`
appears as board ID `1-1` and retains its original ID in the task detail.

Ask Wairu to put work on the shared board. The recorded coordinator can use
`team_task_board` and `team_task_create` to publish an ordered graph in one
call. It can use an accepted plan's criterion IDs when they apply.

If you want to see a draft first, say so. The coordinator can use
`team_task_propose`, then you can press **p** in `/swarm board BOARD_ID` to
inspect and accept or reject it. A changed board or linked plan requires a
fresh draft. From the command line, use `wairu swarm board proposals`,
`wairu swarm board proposal`, and `wairu swarm board decide-proposal`.

Ask the coordinator to start a swarm and have workers use `team_task_list`
and `team_task_update`. Workers claim ready tasks by revision and submit
reports for review. If a worker recovers, it adopts its original claim at the
new generation before submitting. A newer claim or task revision fences old
updates. Use `/swarm board BOARD_ID` in AVUI while a batch is running, or
attach from a second terminal with `wairu swarm board attach "$board" --parent "$session"`.
Add `--socket PATH` to use an owner-private Wairu companion host.

To assign a ready task, copy the stable `agent_id` from the enrolled swarm
roster. Select the task in the board, press **a**, and enter
`/offer WORKER_ID`. Use `/withdraw` in the same view to reopen the task to
other workers. The offered reviewer sees it in its ready list and claims the
displayed revision. An offer follows the same worker through recovery or an
enrolled continuation. You can also ask the recorded coordinator to use
`team_task_assign` with the task's current revision and that worker ID.

```sh
wairu swarm board assign "$board" inspect "$revision" --worker "$worker" --parent "$session"
wairu swarm board assign "$board" inspect "$new_revision" --withdraw --parent "$session"
```

The graph displays prerequisite edges, readiness and task revisions. Use
**Enter** to inspect a task, **l** to browse its original revisions and **w**
on a worker event to open the matching native result. Press **a** on a
submitted report and enter `/accept REASON` or `/return REASON`. On a claimed
task, the review offers `/release REASON`. Each decision uses the revision
shown when you opened the review. If another client advances the task,
reopen the current report before deciding. **Esc** backs out one view.

You can also review from the CLI. Accepting the submitted revision unlocks
its dependents. Use `return` with a reason to send it back to the ready queue.

```sh
wairu swarm board show "$board" --parent "$session"
wairu swarm board update "$board" inspect "$revision" accept \
  --reason "Checked the report against the diff." --parent "$session"
wairu swarm board history "$board" --parent "$session"
```

When a writable worker submits a report, Wairu records its checkout contents.
Commit those same changes in the assigned worktree and run its verification.
Press **a** on the report to see the exact commit, check states and receipt
numbers. If the worktree requires verification, passing checks unlock
`/accept`. A newer check round requires reopening the review.

```sh
wairu worktree verify-profile "$assignment" --base "$base" --head "$head"
wairu swarm board evidence "$board" inspect "$revision" --parent "$session"
```

`board update … accept` records the passing receipts with the decision. Add
`--evidence DIGEST` to require the snapshot returned by `board evidence`.

The board tracks assignments and review decisions. Files and commands still
use the authority from each worker's separate approval or worktree grant.

### Choose different models for review workers

In the lite REPL, grant the routes that this session may use. Replace the example names
with configured llmcore provider instances and model IDs. Repeat `--route` for each choice.

```text
/swarm on --route kimi:modelA --route deepseek:modelB
```

The colon separates the configured instance from the entire model ID. For
example, `openrouter:thinkingmachines/inkling-2-mini` keeps the embedded slash.
Use Tab after `--route` for models and after `?effort=` for available effort
levels. The older `INSTANCE/MODEL` spelling still works.

For an official OpenRouter instance, **Refresh from provider** makes its listed
reasoning levels available in the worker picker. The direct route syntax is
`INSTANCE:team/model?effort=high`. Wairu validates a level available only through
the catalog before creating a batch and before retrying a saved worker. If the
level is withdrawn, the request stops before dispatch and the saved generation
stays available for inspection.

Ask Wairu to review two files, with Kimi reviewing the first and DeepSeek the second.
On the approval screen, the `agent_swarm` arguments should include
`"member_models": ["kimi/modelA", "deepseek/modelB"]` alongside the two items. A single
`"model": "kimi/modelA"` assigns all fresh workers to Kimi. If you omit both fields,
fresh workers use the configured worker default or the parent route allowed by the grant.
With `--budget ID` and a single `--route`, fresh independent workers use that granted
route by default. The budget checks the selected tariffs and charges the workers to
one ledger. Continued workers keep their admitted routes. Parent-history forks have
their own inherited route.

The roster and attached AVUI detail show the requested route and the last model receipt.
`reported_model` is the identifier supplied by the provider when available. To resume,
grant the routes used by the members you plan to retry. A previously completed sibling
can keep a receipt for a route you no longer grant. Enabling again replaces the grant list.
Fresh direct workers bind the native destination when their adapter can identify it.
This also applies without a shared budget. Recovery checks the original destination
even when the provider instance and model names are the same.

### Reuse named swarm workers

Put frequently used worker models and roles in your Wairu configuration.
Use configured `INSTANCE:MODEL` routes. Each worker profile can also name a
read-only Grimoire role.

```toml
[wairu.swarm.presets.audit]
default = "regression"

[wairu.swarm.presets.audit.workers.regression]
route = "deepseek:deepseek-flash"
role = "wairu/subagents/roles/regression"

[wairu.swarm.presets.audit.workers.recovery]
route = "review-lane:deepseek-flash"
role = "wairu/subagents/roles/recovery"
```

```text
/swarm on --preset audit
/swarm Ask recovery to check restart behavior and regression to review the parser.
```

`wairu swarm presets audit` or `/swarm presets audit` shows the effective
definition and its digest. Select `audit@SHA256` if you want activation to
require that definition. A batch can name one worker for all fresh items or
different workers for each item. Omitting the choice uses the preset default.
Add `--budget BUDGET_ID` to use guarded streaming and admit pool routes.

In an AVUI `/swarm launch` draft, press F6 to browse configured presets and
their default routes and roles. After choosing a preset, press F2 to assign its
profiles to fresh workers. Choose **Custom worker settings** in F6 to return
to your manual routes, roles, and worktree choices. If the chosen preset
changes before launch, F5 reviews its current definition. Saved reviewers in
the draft keep their original assignments.

Recorded turns keep the preset, bound routes and exact role instructions. `wairu swarm
status` and the attached AVUI graph show the selected profile for each fresh
worker. A continued worker carries its admitted role and route.

Use `/swarm pick` to enable foreground workers for the conversation. Choose a
configured preset, one specialist role, or the standard worker. AVUI shows
the selected roster and routes as you move through the list. Enter applies
the selection and Esc cancels. The classic terminal uses a numbered list.
Options such as `/swarm pick --budget BUDGET_ID` apply to the same grant.
The picker pins the selected preset or role revision before applying it.

### Give swarm workers different review roles

The bundled **Code explorer** traces entry points and callers.
The **Implementation planner** reads the current code and proposes an ordered
change and verification plan. The explorer gets glob, grep and numbered file
reads when the parent permits them. The planner gets directory listings and
numbered file reads. AVUI shows the effective readers when choosing a role
and in the saved worker detail.

Run `wairu swarm roles` to list the installed review roles. In a lite session use
`/swarm roles` to see which ones its current readers can support. Inspect a single
role to see its exact system message, source layer, revision, required runes and
SHA-256 digest. For example, try this in either terminal UI.

```text
/swarm roles wairu/subagents/roles/recovery
/swarm on --role wairu/subagents/roles/recovery --role wairu/subagents/roles/regression
```

Ask for one reviewer to follow an interrupted operation through retry and another
to trace a regression from its caller to its test. The approval shows `member_roles`
in fresh-item order, with each selection in the form `qualified/id@digest`.
A `null` entry keeps the ordinary worker. The `role` argument applies a single
selection to all fresh items. Add `--route` and `--budget` to the same enable
command to grant model choices and spending. Each `/swarm on` replaces the
session’s grants for new workers.

A published Grimoire persona with a `swarm_worker` mode appears in
`wairu swarm roles`, `/swarm roles` and AVUI's worker role picker. Use its
`persona:ID@SHA256` selector where you would pass a role. For example,
`--member-role 2=persona:ID@SHA256` assigns that revision to the second
worker. The persona supplies instructions and identity. The host still
applies the selected route, allowed readers, budget and worktree grant.
Saved worker details preserve the persona revision used for that run.

To supply your own role, save a spell in the configured Grimoire user pack.
Use `wairu.swarm.review.v2` to restrict its tools to the intersection of the
parent's permitted readers and the role's `requires_runes` and `suggests_runes`
lists. Required readers must all be available. Suggested readers are optional.
The host saves each worker's resulting tool list for retries and continuations.
These specialists handle their own reads. Standard reviewers can still delegate
when nested reviews are enabled.
For an agent-initiated background review, the approval checks the role's
required runes against the local readers and roots granted to that job.

This role uses only Wairu's numbered line reader.

```markdown
---
id: reviews/persistence
name: Persistence reviewer
version: 1.0.0
requires_runes: [wairu/plugins/files/read_file_lines]
attributes:
  grimoire_role:
    schema: grimoire.role.v1
    output: wairu.swarm.review.v2
    effects: [read_fs]
---

# SYSTEM
Follow one saved operation from commit through restart. Cite the lines that
establish which steps can repeat and record where the evidence ends.
```

Use `/swarm roles reviews/persistence` in the session after loading the pack.
Existing `wairu.swarm.review.v1` roles continue to inherit the parent's reader
catalog and use their rune lists for requirements and suggestions.
A scoped role can declare `wairu/swarm/search_review_index` alongside
`wairu/plugins/files/read_file_lines`. It receives the search tool when the
swarm has a pinned index and the role also receives the line reader.
If a role changes or a persona is retired, inspect the catalog and use
`/swarm on` to grant the current revisions before starting a new recorded
turn. A pending recorded approval can finish with its saved instructions
even if the original pack disappears. Workers keep their admitted
instructions across continuation and retry.
`wairu swarm status BATCH` and `wairu swarm attach BATCH` show its role and model.
Selecting the worker’s report for a council includes its role identity and hashes.

### Fork completed parent history

To let a review reuse the completed conversation, use `/swarm on --fork` in the
lite REPL and ask Wairu to fork the parent history for the batch. Each approved
`agent_swarm` call with `fork=true` freezes the history from before the dispatching
turn. Workers share that starting point and inherit the requested route. Each gets
its own llmcore session, worker instruction and read-only tool catalog. The batch
roster reports the snapshot ID, message count, route and content digest.
Re-enable `/swarm on --fork` before resuming a forked batch. Eligible workers retry
from the pinned parent snapshot. Their earlier failed attempts remain in the roster.
This option requires persisted llmcore history and a build supporting
`fork_session(system_message=...)`.

### See which swarm workers are waiting for a provider

From a second terminal in the same workspace, follow the recorded batch with
`wairu swarm watch BATCH_ID`. Add `--json` for changed snapshots as JSONL,
`--once` for one snapshot, or repeat `--member N` to select workers.
The watch shows each member's generation, scheduling state, current provider
request or pending tool calls when Wairu has a matching checkpoint. The
attached AVUI roster displays the same activity
in each worker's detail. If the coordinator exits while the batch is open,
the watch labels the last known activity and waits for a new observation.
After the batch closes, `--once` still shows the last recorded activity for
unfinished workers. A provider wait includes the preceding tool group's saved
result cursors, when available. For a rejected proposal, the watch gives the
recorded reason, the public tool name when available, and the journal position.
The next request shows when Wairu admitted an inline correction. A failed
worker keeps the rejection and closing receipt visible after the batch ends.
A failed worker's context retry remains visible after the batch closes.
The watch gives the stop reason and links to the rejection and saved retry
in the worker journal. Use `wairu swarm timeline BATCH_ID --member N` to
follow those receipts.

For a worker with a required edit, the watch counts recorded model requests,
successful read and search results, and successful native edit results in its
latest turn. The same counts remain available after the worker settles. The
worktree change and its verifier still determine whether the assignment is complete.
A worker left outside a selective retry keeps
its original generation and checkpoint. The saved results show what is in the
journal. Use a recorded capture to inspect what arrived in the prepared input.

For a checked writer, the watch and AVUI roster show the named baseline or
draft check while its verifier owns the run. If that lease disappears before
settlement, the outcome is unconfirmed. `swarm timeline` shows the elapsed
time recorded for each settled check alongside its receipt.

When a recorded worker runs with `--trace-workers` or
`--trace-worker-http-bodies`, add `--recorded-captures` to watch its native
provider attempts, context preparation and tool phases from the same terminal.
The watch discovers successor captures after a restart. Each observation
carries the original member, generation, iteration and worker turn. Trace
state records show the private capture path. With body retention enabled,
use the reported attempt and exchange with `wairu trace prompt FILE ATTEMPT EXCHANGE`.

Run `wairu swarm status BATCH_ID` in another terminal in the same workspace,
or enter `/swarm status` in the AVUI composer during a review. Each route
reports this generation's active and waiting members, the shared concurrency
limit and the earliest eligible retry. The JSON roster also reports the
generation deadline as a Unix timestamp. Member numbers refer to the original
item order, including after a selective resume.

With a scheduling-capable llmcore, swarms sharing a journal and workspace queue
calls in arrival order for each provider instance and model. The initial limit
is three. A retryable rate limit reduces the limit and pauses only that route.
The first throttle on a healthy route uses the provider's positive retry
delay when available. Repeated throttles use adaptive backoff and still honor
the provider's full delay. A resumed worker joins the back
of the queue. Local tool work and other routes can continue. After a quiet
period, successful calls gradually reopen capacity. An operator-authorized
resume starts a new two-hour generation. An outstanding cooldown survives it.

Kimi and DeepSeek expose rate limits to the scheduler on non-streaming chat
and Responses calls. Other adapters may retry internally. A concurrency slot
can be recovered after process death. Any uncertain provider charge remains
held under the separate spending ledger. Existing batches admitted without
route scheduling retain their original concurrency policy.

Recorded Swarms can settle up to eight queued admission checks in one
journal transaction. Set `route_admission_batch_size` under
`[wairu.subagents]` to change that maximum. A value of `1` uses one
transaction per check. Control simultaneous provider requests with
`swarm capacity`.

Set `route_wait_batch_size` under `[wairu.subagents]` to let queued
tickets share a read-only capacity snapshot. It defaults to
`route_admission_batch_size`. Use `1` for one snapshot per check.
Tickets in one snapshot also share probes of the same
blocking coordinator lease. If a read hits temporary SQLite contention,
an enrolled ticket retries the read within its existing deadline. Grants
still use the scheduler's write transaction.

When both batch sizes exceed `1`, a read group can pass an eligible FIFO
prefix to the writer to fill several open slots in one commit. The writer
checks each ticket against the current queue, limits, and permissions.

Set `route_release_batch_size` under `[wairu.subagents]` to control how
many ready slot releases share a write. It defaults to
`route_admission_batch_size`. Use `1` for individual release writes.
The scheduler saves each terminal state and any cooldown before waking
local waiters on the affected route or shared capacity group. Waiters
also check the journal on their timer for changes from other processes.

Set `journal_append_batch_size` under `[wairu.subagents]` to commit
ready Swarm events and completion records together. The default is `1`.
Each write still checks its own roster or stream and applicable
authorization. A value above `1` also groups starts from the same roster.
A worker can send only after its start commits. Its retained completion
can be published only after the completion's transaction commits.

Set `provider_checkpoint_batch_size` under the same table to share
transactions for in-progress provider diagnostics. The default is
`8`, and `1` uses individual writes. Ready final Swarm diagnostics
share a separate transaction with the same cap. Each worker waits for
its final checkpoint write before continuing. Live progress and trace
capture run independently.

#### Share a concurrency limit across models and provider instances

If several models or configured provider instances draw on one account quota,
create a capacity group using their exact instance names. One instance name
covers every model on that instance.

```sh
wairu swarm capacity set kimi-team --limit 2 kimi kimi-secondary
wairu swarm capacity list
wairu swarm capacity remove kimi-team
```

The default route ceiling is three in-flight model requests. Set an exact
workspace route's ceiling to match a serving deployment. Shared quota
limits and adaptive cooldowns also apply. Lowering the ceiling lets
active calls finish and makes later calls queue until there is room.

```sh
wairu swarm capacity set-route colab-model:qwen4-35b-a3b --limit 4
wairu swarm capacity list-routes
wairu swarm capacity reset-route colab-model:qwen4-35b-a3b
```

For a route that loses connections under load, enable overload
backpressure on that exact workspace route.

```sh
wairu swarm capacity set-route colab-model:qwen4-35b-a3b --limit 12 \
  --overload-failures 3 --overload-window 10 --overload-cooldown 5
```

After three qualifying failures within ten seconds, queued calls wait
five seconds. Then one request tests recovery. A successful probe
restores normal admission. Existing in-flight requests finish under
their original rules. An uncertain provider reply keeps its original
recovery requirements. `list-routes` reports the cooldown or probe state.
Set `--overload-failures 0` to disable the policy.

`set` replaces the complete group. An instance can belong to one group in
this workspace. Wairu stores the public instance names, group name and limit
in the local journal. Setting or inspecting a group works offline. Use instance
names shown by `/provider` and use a group name such as `kimi-team`.

Every scheduled request must have room under both its model's route limit and
the shared limit. The oldest eligible request in the group goes first. A model
waiting out a provider cooldown or using all its route slots leaves other
models eligible. The rules apply across processes that use the same Wairu
journal and workspace, including scheduled swarm workers, council seats,
workflow model steps, recorded Lite turns, model-assisted compaction,
and Tower draft requests. Buffered Council seats honor configured groups
and explicit route ceilings, including runs without `--record` or `--budget`.
The CLI and interactive host check configured groups and exact route limits
when a recorded turn starts or resumes. Model-assisted handoff summaries and
Tower drafts use those limits on their selected route. Each covered request
waits before sending or reserving spend. Tool execution and approvals take place
between slots. Queued work can be cancelled before dispatch. A running stream
holds its slot until it closes. Lowering a limit lets active calls finish and
defers new calls until usage drops below the new limit.

`wairu swarm capacity list` shows active and waiting ticket counts across each
group. `/swarm status`, the AVUI swarm view, and the JSON roster also show shared
occupancy alongside the selected model's route limit. Keep using the spending
budget to cap cost. Shared capacity limits concurrency for scheduled requests.

#### Share provider capacity across workspaces

Use `--account` when multiple checkouts use the same provider account. Name
each configured instance that draws on that quota. All workspaces using the
same private Wairu journal share the limit for those names.

```sh
wairu swarm capacity set kimi-account --account --limit 2 kimi kimi-secondary
wairu swarm capacity list --account
wairu swarm capacity remove kimi-account --account
```

Requests must have capacity under their route, workspace group and account
group when each applies. A throttle on an active account-group member can
pause all of its aliases across workspaces. The provider's delay sets a
minimum wait when available. The scheduler also keeps local route cooldowns,
including OpenRouter rejections explicitly attributed to the upstream
provider. A waiter whose account is cooling down leaves unrelated
requests eligible. Active calls keep their slots.

The account view shows aggregate ticket counts and any recorded cooldown
deadline. Use distinct provider instance names for separate accounts.
Wairu stores group names, limits, admissions and cooldown deadlines.
Credentials and spending ledgers retain their existing scopes.

Ordinary recorded Lite turns in AVUI, ACP, the classic terminal and headless
print share these slots with workers and councils. A saved native stream waits
before opening the provider connection and keeps its slot until the response
closes. Live text, tool proposals and recovery use the turn's original stream
contract. This requires the scheduled native-stream support in the pinned
preview llmcore build.

A scheduled guarded pool can choose a ready member while another
member's account is cooling down. If every otherwise eligible member
must wait, the pool queues on the earliest account deadline. The
account group remains the source of admission and cooldown state
across sessions.

If a process dies while an ordinary recorded request is waiting for capacity,
`wairu turn show TURN_ID` reports `provider_wait: capacity` where the journal
proves that no provider call was admitted. Resume the turn normally. Wairu
rechecks the saved input, rejoins the queue, and records the recovery in the
turn's trace. If any slot was granted and a reply is missing, use the usual
provider recovery review to decide whether to authorize a resend.

### Send an instruction to a running reviewer

In the parent AVUI composer, enter `/swarm steer 2 Check the migration against the old schema.`
while the batch runs. The receipt identifies the selected member and its generation.
The worker finishes its current request and any approved file reads before it sees
your instruction. For recorded buffered and guarded workers, a message queued
before request admission can reach the first request alongside the original
assignment. Once Wairu admits a request, later messages wait for the next request.
Legacy buffered workers start consuming messages after their first serving route
is known.

An instruction to a nested reviewer requires an open delegation chain. A stop
on a delegating reviewer closes the child's inbox to new instructions even
before the child records its own stop. Earlier receipts remain inspectable.
An undelivered instruction is shown as parked. When compaction covers a
delivered instruction, the child retains it in quoted history.

In a second terminal in the same workspace, copy the parent session ID, batch ID,
generation and member ordinal from the roster. Supply your own message ID to make
resubmission safe if the terminal disconnects before printing the receipt.

```sh
wairu swarm status BATCH_ID
wairu swarm steer BATCH_ID 'Check the old schema.' --parent SESSION_ID --member 2 --generation 1 --message-id schema-check
wairu swarm message BATCH_ID schema-check --parent SESSION_ID
```

A managed Darwin writer with `phase_steering = true` in
`[wairu.swarm_darwin]` accepts the same command. It receives the
instruction at its next prepared model phase. The receipt is confirmed
when that phase settles. If Wairu already saved the reply when the host
stopped, resume can acknowledge it from the original phase. Inspect
`engine_policy.phase_steering` in the roster and the phase's inbox
delivery in `swarm timeline`.

When the assignment requires an edit, `reserve_edit_tool_positions`
in `[wairu.swarm_darwin]` keeps a tool position available for the first
successful write. A decision that proposes too many inspections returns
the remaining inspection allowance before running any of the calls.
Set the reserve to `0` to disable it.

With `narrow_edit_corrections` and `narrow_excess_inspection_corrections`
enabled, the first correction with inspection space left can propose
a smaller read or an edit. A repeated over-budget proposal gets an
editor-only correction when the decision includes numbered source from
an owned file and a proposal retry remains. The correction uses the
saved revision and original approval path. The next ordinary decision
can spend its remaining positions on inspection or verification.
`swarm timeline` records the rejection and the editors offered.

With `correct_inline_edit_proposals` enabled, a Darwin worker whose
inspection correction already offers only editors keeps those editors
after a promise to edit, an empty reply, or a patch with identical
text. It can still report `NEEDS_ESCALATION`. If its original retry
allowance runs out, the timeline reports that the required edit is
pending.

Set `reuse_numbered_read_probe_bytes` to a positive byte limit in
`[wairu.swarm_darwin]` to reuse saved numbered pages in a mixed batch
of reads. Wairu checks the file revision through the worker's current
read scope. A call fully covered by saved pages keeps its original
position in the batch and spends zero native tool positions. New
reads still use the normal tool dispatcher. `swarm timeline` links
reused reads to the original receipts.

On a checked Darwin draft retry, `focus_draft_repair_paths = true` uses the
worker's settled edits to name outstanding `--require-edit-path` files.
The retry retains the assignment and verifier diagnostics. It uses the
saved sources first and can still inspect or repair other authorized
files when the verifier points to them.

For a Darwin worker with a required edit, `scope_reserved_edit_decisions = true`
offers the writers when only reserved edit positions remain. Add
`correct_reserved_edit_proposals = true` and keep `max_proposal_repairs`
positive to let the worker correct an unchanged patch or a text-only reply
before spending its edit position. An explicit `NEEDS_ESCALATION` report
still reaches the operator. Resume preserves the original setting.

When the selected draft check defines completion for a required edit, set
`complete_verified_lite_draft = true` in `[wairu.protocol]` for Lite or
`complete_verified_draft = true` in `[wairu.swarm_darwin]` for Darwin. A
worker can then finish from its passing check, confirmed edits and saved
report even if the report omits `GOAL_COMPLETE`. Lite requires a settled
provider stop and an opening that pins the option and required edit
baseline. Wairu still requires every named edit and a current checkout.
`swarm timeline` shows the check and edit receipt that authorized completion.

In `wairu swarm attach BATCH_ID`, Tab focuses the composer. Type
`1 2 Check the old schema.` to address generation one, member two. The address
stays in the draft as the graph refreshes. Enter submits it. The member detail
shows message IDs, sequence numbers and attempts. The public roster omits
instruction text.

| Receipt | What to expect |
|---|---|
| `queued` | The journal accepted the instruction. Earlier messages for this worker go first. |
| `withdrawn` | The operator removed the queued instruction before it was bound to a model request. The original receipt is still available. |
| `delivered` | The pinned model call returned and the host acknowledged the receipt. The reviewer can still have work to do. |
| `unconfirmed` | The host recorded a dispatch and lacks its acknowledgement. Inspect the member and any shared spending hold before retrying it in the original parent with `--retry-unknown`. |
| `parked` | The worker stopped or the generation closed before sending the instruction. Its text is available through `swarm message`. A cancelled worker stays stopped. |
| `budget_denied` | The shared ledger refused the request before any paid admission. When funds are available, an eligible member can retry from the saved prefix. |

To withdraw a queued operator instruction, use the receipt sequence, member
ordinal and reviewed generation. For member two and inbox sequence 12 in
generation one, enter `/swarm withdraw 1 2 12` in the parent composer or
`/withdraw 1 2 12` in the swarm roster composer.

```sh
wairu swarm withdraw BATCH_ID 12 --parent SESSION_ID --member 2 --generation 1
```

The same withdrawal returns the original receipt on retry. Once Wairu
binds the message to a model request, the withdrawal is refused. Each
recipient of an operator broadcast has its own receipt. A withdrawal of
one receipt leaves the other recipients in order.

An explicit retry after dispatch can repeat the last steered model call. The
new attempt has its own generation and spending receipt. A changed saved
conversation, worker role or service prevents recovery.

### Let reviewers share an observation

In the lite session, enter `/swarm on --peer-messages` before approving a
review batch. You can combine it with `--route`, `--budget` or `--fork`.
For example, ask one reviewer to inspect the original schema and another to
inspect the migration. Ask the first to send its finding to the second while
both are working. Each worker receives its own member number, the generation
and the other positions covered by the grant.

A worker calls the native `send_peer_message` tool with arguments like these.

```json
{"member": 2, "generation": 1, "text": "The original schema has no revision column."}
```

Wairu records the sender from the worker session. The recipient sees the
attributed observation after its current model call and tool results. An
operator instruction submitted next follows it in order. Each message is
limited to 16,384 UTF-8 bytes. A grant admits 128 peer messages per generation
and eight outstanding peer messages per recipient. Operator messages use
their own admission path. Each recipient keeps its existing reader tools,
model route and spending limit.

Use `/swarm status` or `wairu swarm status BATCH_ID` to see incoming and
outgoing receipts. A send receipt means the journal queued the observation.
The recipient's `delivered` state records a model reply. To read the original
text, use `wairu swarm message BATCH_ID MESSAGE_ID --parent SESSION_ID`.

In a swarm inspector, press Tab and enter `/timeline [MEMBER]` to see the
batch and worker receipts. This works over a read-only companion socket.
Select a handoff receipt and press **R** to open its archived inbox. The host
verifies the selected delivery before returning the original message text.
Use `wairu swarm timeline BATCH_ID --member MEMBER --socket PATH` for the
same timeline as JSON, or add `--tree` for a text report.

To stop new peer sends, enter `/swarm revoke-peers 1` in the parent AVUI
composer, or Tab and `/revoke-peers 1` in the attached graph. Substitute
the generation shown in the roster. A second shell in the workspace can also run
`wairu swarm revoke-peers BATCH_ID --parent SESSION_ID --generation 1`.
Messages accepted before revocation retain their place. This action applies
to the specified batch generation. Use `/swarm on` without `--peer-messages`
to turn off permission for future batches in the session.

After a coordinator restart, enable the peer option in the original parent
before resuming the batch. Inspect the receipts first. Repeating a failed
sender that already influenced another worker, or dispatching a recipient
whose last request has an unknown outcome, requires `--retry-unknown`.
The original receipt and its attempts stay visible.

### Steer a whole swarm generation

In the owner AVUI terminal, enter `/swarm broadcast TEXT` while a batch is
running. In an attached swarm graph, use `/broadcast GENERATION TEXT` with
the generation shown in the roster. Each open inbox gets one instruction.
Closed or stopped inboxes are listed as skipped.

From a shell, send and inspect a broadcast with the same ID.

```sh
wairu swarm broadcast BATCH_ID "Check the revised requirement" \
  --parent SESSION_ID --generation 1 --broadcast-id revised-check
wairu swarm broadcast-status BATCH_ID revised-check --parent SESSION_ID
```

The attached graph also accepts `/broadcast-status ID`. Each recipient moves
from queued to delivered independently. Repeating the original broadcast with
the same ID returns its original receipt, even after the swarm moves to a new
generation.

In a new batch enrolled in a directed peer group, a reviewer can use
`broadcast_worker_observation` with several addresses from `list_peer_workers`.
Use the same `broadcast-status` command with the sender batch and its broadcast
ID to see which recipients queued the finding and which were skipped.

### Steer a reviewer by its stable worker ID

Copy the reviewer's `agent_id` and parent session from the swarm roster. A
continued reviewer keeps its ID when it moves to another batch. Inspect the
current `target` and `generation`, then use those values to send. Reuse the
same message ID and observed address to retrieve the original receipt.

```sh
wairu swarm address "$worker" --parent "$parent"
wairu swarm steer-worker "$worker" "Review the revised evidence" --parent "$parent" \
  --target "$target" --generation "$generation" --message-id revised-evidence
wairu swarm worker-message "$worker" revised-evidence --parent "$parent"
```

In an attached graph, select a worker and press **m**. Wairu resolves its
current batch and generation and fills in the command. Type the instruction
and press Enter. If the reviewer is parked and can be woken, the shortcut
prepares a wake instruction. An existing draft stays in the composer.

With that worker selected, press **i** to see its addressed message receipts
across batches. The same history is available with
`wairu swarm worker-messages WORKER --parent PARENT [--before SEQUENCE]`.
Each receipt shows the accepted position, the newest delivery attempt, and
the last confirmed generation when known. History omits instruction text.

In the parent composer use `/swarm address WORKER` and
`/swarm steer-worker WORKER TARGET GENERATION MESSAGE`. The graph composer
accepts the same commands without the `/swarm` prefix.
This works from an older batch in the same parent. A move or new generation
after inspection returns a stale-address error with the current target.
Inspect it before sending again. A settled worker can be continued with a
new assignment before receiving another message.

### Wake a parked reviewer from a saved review

Run `wairu swarm address WORKER --parent PARENT` and use the returned
`target` and `wake_generation`. Queue an instruction from the same workspace
and parent. Two instructions queued against the same completed review before
activation travel together in journal order.

```sh
wairu swarm wake-worker "$worker" "Inspect the queued change" --parent "$parent" \
  --target "$target" --generation "$wake_generation" --message-id queued-change
wairu swarm wakes --parent "$parent"
wairu swarm wake-status "$request" --parent "$parent"
```

In an attached graph, the Tab composer accepts
`/wake-worker WORKER TARGET WAKE_GENERATION MESSAGE`. The parent composer
accepts the same command with the `/swarm` prefix. Use `/swarm activate REQUEST`
in the original parent session, with the worker's original routes, readers
and budget. A replacement coordinator can reopen that parent after the
creator exits. To accept queued requests while AVUI is idle, opt in with
`/swarm on --accept-wakes` and the original route, budget and transport options.
Use `--guarded-stream` when the parked reviewer used that transport.

An owner can wake a completed nested reviewer after the delegating branch
finishes. The original parent's nested review configuration can stay enabled.
The activation verifies the original review tree and uses the recipient's
frozen reader catalog, saved instructions, route, compaction and budget. It
starts only the selected reviewer. Its status and wake receipt identify the
original reviewed root and delegating batch. The owner grants a read-only
follow-up, and the worker receives just its original readers and inbox.

Once admitted, the receipt names the new batch. If its first request has an
unknown outcome, inspect the receipt and use `/swarm resume NEW_BATCH --member 1
--retry-unknown` to authorize replay. A recorded budget denial keeps the
instruction available for a retry after funds become available.

### Let an authorized reviewer wake a parked peer

Enroll both workers under the same `--peer-group`. The target must have
a completed, sealed review under a finite `--budget`. Link the original
stable reviewer IDs in the permitted direction, then authorize the sender
to wake the parked target. This example allows one activation within 15 minutes.

```sh
wairu swarm link-peers "$group" "$sender" "$recipient" --parent "$parent"
wairu swarm grant-peer-wake "$group" "$sender" "$recipient" --parent "$parent" \
  --activations 1 --ttl-seconds 900
wairu swarm peer-group "$group" --parent "$parent"
```

The worker discovers eligible parked reviewers with
`list_parked_peer_workers` and submits an attributed observation with
`wake_peer_worker`. The coordinator runs an independent activation while
the sender can continue. A reopened parent can process its pending native
wakes by reenrolling in the group with its original reader policy and the
recipient's granted route. The recipient keeps its original transport and
budget. For a guarded sender, Wairu checks the settled sender charge when it
queues the wake and again when it admits the recipient. Use
`wairu swarm wake-status REQUEST --parent PARENT` to inspect its disposition
and delivery attempts.

For nested reviews, create the root with `--nested-reviewers` and
`--peer-group`. Both reviewers must share that approved root. A sender can
wake a completed nested reviewer after the recipient's delegating branch
finishes, while the root is still running. The recipient rejoins the original
peer group with its stable ID and frozen review scope. The sender's tool
returns the wake receipt after activation settles. If the coordinator is
interrupted, `/swarm recover ROOT --generation G` recovers the pending wake
through the original sender.

Use `wairu swarm revoke-peer-wake GROUP GRANT --parent PARENT` to revoke
the grant. The attached AVUI graph shows usage and accepts
`/revoke-peer-wake GROUP GRANT`. The parent composer takes the same command
with the `/swarm` prefix. Revocation blocks pending inputs. Once a wake has
been admitted, its receipt follows the normal stop and recovery controls.

### Inspect wake history from any related batch

```sh
wairu swarm wake-history "$batch" --tree
wairu swarm attach "$batch" --socket "$socket"
```

The history shows wakes from the selected batch's senders, wakes addressed to
its parked workers and wakes that activated the batch. An admitted wake names
its destination and exact inbox receipt. Delivery and latest attempt have
separate states, so a confirmed earlier generation stays visible when a later
attempt has an unknown outcome.

From the AVUI graph, select the batch and press `l`. Choose **Older** to
continue through the same batch's history and **Latest** to refresh from the
top. The CLI's JSON `next_before` is the exclusive cursor for `--before`.
The read-only shared host supports the same history and keeps instructions
and reply text in the original workspace.

### Review peer permissions in the attached terminal

Open `wairu swarm attach BATCH_ID` locally or connect to a writable shared
host with `--socket`. Tab to the composer.

```text
/peer-group-create
/link-peers
/link-peers SENDER RECIPIENT
/grant-peer-wake SENDER RECIPIENT COUNT TTL_SECONDS
```

Use `/link-peers` by itself to pick a live sender and a recipient in another
batch. The picker follows the inspected batch's group and approved root. The
review shows each worker's current position and generation. Choose **Confirm**
to record that exact direction. If a selected worker moves or stops, reopen
the picker and choose from the refreshed list.

You can also pass the stable worker IDs from the roster. A wake review shows
the recipient budget, activation count and lifetime.

A new group's ID appears after confirmation. Use it when admitting future
batches. If the socket disconnects after confirmation, the terminal checks for
the original receipt when it reconnects, including on a read-only host. The
`[wairu.interactive]` setting `peer_receipt_retries` defaults to two extra
lookups after temporary host errors. Set it to zero for one lookup. If the
outcome is still unconfirmed, submit the retained draft on a writable host and
confirm the recovery review to reuse the original command ID.

### Share observations between batches

Create a peer group for the same workspace and parent session as both batches.
Use that group in each coordinator's lite session before starting its batch.
Then link the reviewers' original `agent_id` values. A link grants one
direction. Add a second link if both reviewers should be able to send.

```sh
wairu swarm peer-group-create --parent "$parent"
wairu swarm link-peers "$group" "$sender" "$recipient" --parent "$parent"
wairu swarm peer-group "$group" --parent "$parent"
```

Enter `/swarm on --peer-group GROUP` in each coordinator. The link can be set
while the reviewers are running or before continuing them from enrolled
batches. A worker uses `list_peer_workers` to find the live recipients linked
to it and `send_worker_observation` to send to their inspected addresses in the
same turn. Recipients see the observation at their next model request. The
receipt shows the sender and recipient even when their generations differ.

Revoke future sends with `wairu swarm revoke-peer-group GROUP --parent PARENT`,
`/swarm revoke-peer-group GROUP` in the parent, or `/revoke-peer-group GROUP`
in the attached composer. Accepted observations keep their delivery receipts.

### Pause provider dispatch for a swarm

Enter `/swarm pause` while your conversation is running a swarm, then
`/swarm continue` when you want to release the held requests. For a
background batch, pass its ID and the generation shown in the roster.
In the AVUI roster, press uppercase **P** to run the displayed dispatch action,
or use `/pause` and `/continue` in the roster composer. The action uses the
generation shown in the graph. These controls also work in an attachment to a
writable swarm host.

```sh
wairu swarm pause BATCH_ID --generation 1
wairu swarm continue BATCH_ID --generation 1
```

Already-admitted requests can finish and save their findings. Held requests
leave room for other batches. The hold survives coordinator loss and
generation changes. Generation and member deadlines continue to apply. To
recover interrupted work, clear the hold against the generation in
`wairu swarm status BATCH_ID`, then use the batch's usual recovery command.

<a id="stop-one-swarm-member-while-the-others-finish"></a>

### Stop selected swarm members or the current batch

In the active AVUI composer, enter `/swarm status` to see member numbers and
item previews, then `/swarm stop 2` to stop the second item. The same operation
is available from another terminal in the batch's working directory.

```sh
wairu swarm status BATCH_ID
wairu swarm stop BATCH_ID --member 2 --generation 1
wairu swarm stop BATCH_ID --generation 1 --member 2 --member 3
wairu swarm stop BATCH_ID --generation 1 --all
```

In the running conversation, use `/swarm stop 2 3` or `/swarm stop all`.
Group stops are recorded together against one generation. The receipt separates
stop requests from members that already finished. A newer generation requires a
fresh selection.

To select the worker visually from a separate terminal, use
`wairu swarm attach BATCH_ID`. The AVUI graph opens on the current journal
snapshot. Move the cursor with the arrow keys, press Enter for details,
and Esc to return to the tree. Press Space on each worker to mark it, then `c`
to stop the selection. In the inspector composer, use `/stop 1 2 3` for members
2 and 3 of generation 1, or `/stop 1 all` for that generation.
Ctrl+Q closes the inspector. Closing and reopening it leaves the coordinator
running. The graph shows the current result and up to five earlier generations
per member. The JSON roster retains the full history. Older AVUI builds can
display the graph and use the separate `swarm stop` command for actions.

On the attached graph, select a worker or one of its earlier generations and
press `o` for the saved result. Use Left and Right to page through it, `[` and
`]` to move among the graph's saved generations, and Esc to return to the
roster. With `--socket PATH`, the read-only companion serves
the same pinned result and lists the available inspection commands under
the roster. An open page stays visible if the host disconnects.
After it reconnects, the next page still uses the receipt you opened.

Pass the generation from the roster to reject a stale selection. Omitting it
targets the current generation. The command returns a durable stop request.
The commit immediately retires that member's queued or held route tickets.
Read the roster again for the worker's outcome. A request already on the
wire may still be billed. A completed result that races a stop is retained.
An interrupted member with an acknowledged stop is `cancelled`. If the
coordinator dies before acknowledging a started member's stop, a successor
reports `stop_unconfirmed`. Ordinary resume and `--retry-unknown` both
respect the operator's stop. To run that item again, submit it as part of a
new batch.

`wairu swarm timeline BATCH_ID --member 2 --tree` shows the original stop
request and links it to the member start, result and generation boundaries
that were recorded. In the attached roster, enter `/timeline 2` for the
same view. `wairu swarm watch BATCH_ID --member 2` displays the request time
as soon as it appears in the roster.

For a recorded parent, `wairu run --resume-turn TURN_ID` can finish the original
swarm call as soon as every member has a result or a durable stop. The partial
report keeps completed findings and identifies any `stop_unconfirmed` outcome.
If an unstopped member still needs work, inspect the roster and use
`/swarm recover` for that member. Its work can finish in the original parent
turn while the stop remains in force.

<a id="request-a-retry-from-an-attached-swarm-terminal"></a>

### Request a retry for selected swarm workers

In the original lite AVUI conversation, enter `/swarm on --accept-retries` with
the same route, fork, peer and budget options required by the batch. While
that conversation is idle, it accepts queued retry requests. For a manual
handoff in the original REPL or AVUI, use `/swarm accept REQUEST_ID`.

In that conversation's AVUI, open `/tasks`, enter the swarm, and press `t`
on an eligible worker. Press Space to mark several workers for one request.
If any earlier provider request is unconfirmed, review the selection and
press Enter to authorize the retry or Esc to return to the roster. The
request pins the selected workers, generation and roster cursor. If the
roster changed while you were reviewing, press `r` and mark the workers
again. The roster shows the queued request and its ID.

In `wairu swarm attach BATCH_ID`, move to an eligible member and press `r`.
Use the Tab composer to select several members or explicitly retry an
unconfirmed attempt. Copy the generation and cursor from the graph details
or `swarm status`.

```text
/retry GENERATION CURSOR MEMBER MEMBER --retry-unknown
```

```sh
wairu swarm request-retry BATCH_ID --parent PARENT --generation GENERATION \
  --at CURSOR --member 2 --member 4
wairu swarm retry-status REQUEST_ID --parent PARENT
```

Use `--retry-unknown` only after inspecting the earlier attempt and its
possible charge. The retry receipt shows whether the parent admitted it,
declined it, or advanced the generation directly. A request queued before
the parent exits stays available to that conversation when it opens again.
After admission, select the batch in `/tasks`, `/swarm watch BATCH_ID` or
`wairu swarm attach BATCH_ID` to see how many selected workers completed
in the retry generation. The batch detail also shows running workers,
queued workers and outcomes that still need confirmation.

### Require numbered file reads for a swarm review

In an operator swarm manifest, add one `member_required_reads` array per
fresh assignment. Each array can contain up to 16 ranges. Use inclusive line
numbers and canonical paths relative to the launch workspace.

```json
{
  "description": "Review the move interaction",
  "prompt_template": "Review {{item}} and cite the relevant lines.",
  "items": ["browser board selection"],
  "model": "openrouter:z-ai/glm-5.3-flash",
  "member_required_reads": [
    [
      {"path": "frontend/static/js/board3d.js", "start": 1, "end": 263},
      {"path": "frontend/static/js/app.js", "start": 165, "end": 240}
    ]
  ]
}
```

Wairu pins the file revisions at launch and checks the numbered pages that
the model actually received. It can join pages from the same revision,
including pages that split a long line. A worker that reports completion
early gets the first missing position when another iteration is available.
At the iteration limit it reports `required_read_evidence_missing` and keeps
the partial finding. `swarm watch`, `swarm status` and the AVUI roster show how
many required ranges are confirmed. A range can appear as awaiting confirmation
while the model request that carries its pages is still open. The sealed JSON
result links the exact evidence IDs, which can be opened with
`wairu swarm read BATCH READ_ID --member N`.

### Finish a recorded swarm worker at the tool cap

Recorded workers that reach their tool-round limit get a final-answer request
with the settled results and tools disabled. If another worker iteration is
available, the prompt asks for the remaining work and the next tool action.
A bare escalation marker at that boundary stays a partial report. An
escalation with a reason still stops the worker. If the model returns no
visible text, Wairu can ask once more within the original deadline and budget.
The timeline identifies both requests. If the coordinator exits after saving the
empty reply, `swarm recovery` can show the pending redraft for a buffered
reader. A second empty reply reports `empty_tool_synthesis` and leaves the
original tool receipts available.

When a direct buffered Lite writer's final reply hits the output limit
after a named draft check passes, Wairu can request one shorter summary
with tools disabled. The request uses the same draft and check. If the
retry fails, `swarm recovery` shows the retained incomplete delivery.
Set `checked_draft_summary_retry = false` in `[wairu.protocol]` to disable
this for newly opened worker turns.

### Bound the tool schemas sent to recorded Lite workers

Configure a worker budget separately from the foreground Lite budget.

```toml
[wairu.subagents]
tool_schema_budget = 1200
tool_schema_eager = ["read_file_lines"]
tool_search_exact_names = true
```

The budget applies to the estimated tokens for the worker's ordinary
tool catalog. The example sends the allowed numbered reader immediately.
`find_tools` loads other permitted schemas as needed. A discovery call
uses one tool round. Omit the initial list to use the standard eager
catalog, or set it to `[]` to open with discovery. Workers in a forced
file-edit phase keep the schemas required by that phase.

The batch retains this profile for queued workers and resumes. A ceiling
too small for the initial catalog stops the worker before its first model
request. Increase the ceiling in the profile and start a fresh batch in
that case. `wairu swarm status BATCH` includes the saved profile in its
JSON output and the recorded attempts carry the requested schema digests
for each worker.

When assignments use different tools, choose the initial list per worker.

```sh
wairu swarm run --model deepseek:deepseek-chat \
  --task 'Review the complete README.' \
  --task 'Check lines 8 through 16 of the README.' \
  --member-eager-tools 1=read_file \
  --member-eager-tools 2=read_file_lines
```

In a swarm manifest, use `"member_tool_schema_eager": [["read_file"],
["read_file_lines"]]`, with one entry per fresh item. `null` inherits
the shared list and `[]` starts with discovery. The normal worker
grants determine which named tools can be offered. The roster retains
the choices for queued starts and resumes under the same batch.

In a recorded conversation with a Swarm grant, ask Wairu to use specific
tools for the assignments it delegates. For example, ask it to start one
reviewer with `read_file` and another with `read_file_lines`. With a
positive worker schema budget, Wairu's `agent_swarm` tool uses the same
`member_tool_schema_eager` array. Entries refer to newly assigned items
or board tasks in order. The usual Swarm approval applies. The recorded
parent retains the policy and the proposed lists if it needs to reopen
before the workers start.

### Keep the Lite worker's assignment with its tool results

Guarded Lite workers pin their full assignment alongside tool results by
default. For a recorded Lite profile without mandatory feedback input, set
a byte allowance to repeat the worker's exact inputs or acceptance criteria
after it uses a tool.

```toml
[wairu.protocol]
worker_feedback_assignment_bytes = 4096
```

The final user message accompanying native tool feedback repeats the
admitted assignment verbatim if it fits the allowance. Zero disables
the reminder and is the default. The allowance is captured when each
worker turn opens, so changing the profile affects later openings.

### Compact recorded swarm worker history

Set a separate policy in trusted Wairu configuration to compact saved history
inside recorded native workers. For a local extract, use `auto = "literal"`.
For a model draft, select a configured native chat instance and an existing
workspace budget.

```toml
[wairu.swarm_compaction]
auto = "model"
threshold = 0.8
keep_recent = 8
summary_route = "review-deepseek:deepseek-chat"
summary_budget = "<workspace-budget-id>"
```

The summary route receives bounded excerpts of the worker's saved history,
including older messages from an approved fork or continuation when covered by
the cut. The worker keeps its own assignment and native tool route. The full
conversation stays saved. Resume uses the batch's original policy and reuses any
published handoff. Following a crash, use `/swarm recover` on the inspected
generation. The worker timeline shows the decision and the original request
boundary. Use `swarm run --trace-dir DIR` to inspect the prepared replacement
positions in a private worker capture.

Set `rolling_threshold_tokens` to also compact settled exchanges during a
worker's tool loop. The first request after a read still gets the exact
result. Later requests can carry a shorter extract of that exchange while
the saved tool receipt retains the full result.

Set `rolling_threshold_bytes` to check an estimated serialized input size
inside the same loop. Either configured threshold can initiate a cut. A cut
must reduce every dimension over its threshold and keep the other configured
dimensions below theirs. `swarm timeline` shows before and after byte
estimates. `swarm compare ... --metrics` also shows measured peak HTTP bytes
per model start and peak provider-reported prompt tokens when captured.

Set `rolling_reopen_text_reads = true` with either rolling threshold to
let a worker reopen a compacted `read_file_lines` result. The handoff
gives the model a `saved_text` selector for that exact observation.
`read_saved_text` accepts `line` and a byte `limit` for a native numbered
window, or `match` to find a case-insensitive literal in those lines. The
result identifies the historical revision. It requires the current
reader grant, and the timeline links it to the source receipt and cut.

Set `recall_source_reads = true` under `[wairu.swarm_compaction]` to
give a continued recorded Lite worker the `read_worker_history` tool.
It lists the worker's own confirmed numbered reads from earlier work,
with an optional workspace-relative `path` and the listing's `next_before`
cursor. Pass a listed `receipt` with `line` or `byte_offset` to retrieve
the exact rows or bytes. The saved revision identifies the original file
even after the current file changes. Reopening requires the current read
grant and the original source root. Each fresh worker starts with its own
receipts. Read the current file before making an edit.

For workers with a pinned keyword index, `recall_search_hits = true`
under the same section enables `read_worker_search`. It lists the
continuing worker's earlier settled searches. Use `path` to filter or
`before` with the listing's `next_before` cursor. Pass a search `receipt`
to see its authorized hits in their original rank order. Pass the receipt
and `rank` with optional byte `offset` and `limit` to get the exact
historical excerpt. The current index and numbered reader grants apply.
This setting can be used independently of `recall_source_reads`.

Set `rolling_reopen_batch_reads = true` alongside `rolling_reopen_text_reads`
to reopen a compacted `read_file_ranges` batch. Every path in the batch
must remain within the worker's reader grants. For a batch selector,
`read_saved_text` returns the original formatted feedback with byte
`offset` paging or an exact, case-sensitive `match`. Enable
`[wairu.plugins.files] batch_reads = true` to advertise the range tool.
For standalone read-only workers, include `read_file_ranges` in
`[wairu.subagents] allow_tools`.

Set `research_reference_bytes = 1200` to retain reopening arguments for
archived passages, report pages, findings, and job status when research feedback
is covered by a handoff. The allowance applies at a follow-up's opening,
during rolling compaction, and on a reactive retry. The worker uses its
current research tool grants and can check reopened passage text against
the original quote digest. The timeline reports the number of references
retained. Zero disables the research footer.

Use `swarm run --task ... --require-workspace-read PATH:FIRST-LAST` to
require native evidence from a live workspace range. Repeat the option
for additional ranges. Wairu pins their revisions at admission and
verifies their delivery before accepting a completion. For literal
compaction, set `required_read_excerpt_bytes` to preserve the exact
required rows already delivered to the worker through rolling and
continuation cuts. Each excerpt carries its read receipt and revision.
A cut that would exceed the excerpt budget keeps the current projection.

For an unbudgeted reviewer on a direct Kimi or DeepSeek SDK route with
`responses_api = "always"`, add `--stream` to verify reads on the native
Responses request. `swarm watch` reports confirmed coverage after the
worker settles its reply. A saved context retry can reuse the original
read receipt across a restart.

For a budgeted reviewer on the same route, use `--budget ID`. The model
needs a pricing card for the configured provider. The budget supplies the
per-request output ceiling. If reactive compaction is enabled, Wairu saves
the native destination with the worker and uses it again on restart. Use
`wairu budget show ID --attempts` alongside `swarm watch` to inspect the
settled charges and any outstanding holds.

Pair required source ranges with `swarm run --findings FILE` to check
each answer's source line and exact quote. A findings contract can set
`"allow_surrounding_prose": true` to accept a short preface before a
separate final JSON paragraph, or a one-line `GOAL_COMPLETE: …` note.
Wairu still verifies the reported source against the worker's confirmed
reads. The result contains the checked findings. The full reply remains
in its turn receipt.

Set `citation_literal` on a check when the answer is an exact piece of
the cited source and Wairu should extract it. The worker supplies the
claim and quote. Wairu finds one whole occurrence of the admitted text
inside the verified quote and records its UTF-8 byte range as
`literal_extraction` in the finding evidence. Use `literal` to also
require the worker to submit the exact value, or `expected_value` when
the worker must compute an answer. Choose one mode per check.

For a computed answer that depends on more than its citation, set
`evidence_ranges` to the indices of all input ranges. Include the
allowed citation ranges in that list. For example, `"ranges": [2],
"evidence_ranges": [1, 2]` cites the tariff in range 2 and also requires
the order in range 1. Wairu carries both verified inputs into the
correction within the configured excerpt budget.

Add `"allow_calculation": true` to an integer or Boolean check with explicit
`evidence_ranges` when a worker can benefit from local arithmetic. During
correction, the worker can submit one arithmetic expression string in
`calculation` or give the typed `value`. If it submits both, they must agree.
Wairu evaluates the expression using
llmcore and verifies its result against the expected answer after checking
the required reads and citation. The checked finding retains the expression
and result. This also works in zero-tool-round corrections and after resume.

From the REPL, use `/swarm launch --task "Check the default limit" --require-workspace-read config.py:18-24 --findings checks.json`.
Replace `--task` with `--draft` to write assignments in AVUI, then use
**F2** and **F8** to inspect the selected worker's required ranges and
questions before launch. For a captured Git review, use `--require-read
head:config.py:18-24` with `--changes BASE..HEAD`. The draft keeps the
contract it loaded when it opened. To load edited checks, open a new draft.

If a read-only reviewer uses its last turn and its findings still fail,
open `swarm recovery BATCH --member N` and use the displayed resume
command. It gives that reviewer one correction turn on the original
route and budget. Wairu supplies the failed checks and the saved source
excerpts, so you can resume even after the local contract file changes.
For recorded Lite reviewers, a correction with complete saved evidence
runs with zero tool rounds. Computed checks qualify when they declare
`evidence_ranges` and every required line fits in the saved excerpts.
Set `worker_findings_answer_only = false` under `[wairu.protocol]` if
new corrections should keep their normal reader catalog.
When an answer-only correction stops normally with one complete findings
object, Wairu runs the ordinary source and value checks even if the model
omits `GOAL_COMPLETE`. The raw reply stays in the turn receipt. Set
`worker_findings_accept_unmarked_correction = false` under
`[wairu.protocol]` to require the marker on new corrections.

When repeated local reads stop the tool loop, a recorded Lite reviewer
can still complete from the tools-disabled synthesis. Wairu checks one
final report against the confirmed required ranges and keeps the stall
in `swarm timeline`. A report with incorrect findings stays eligible
for the ordinary correction path. Set
`worker_findings_check_read_stall = false` under `[wairu.protocol]`
to keep the previous stop behavior for new turns.

For an owned background batch in AVUI, open `/swarm watch BATCH`, select
the reviewer, and press **r**.

Writable worktrees keep the full numbered pages for their owned files inside
rolling handoffs. The page includes its saved revision. A recorded write or
a read of a newer revision retires the older pages from that selection.
`swarm timeline` shows how many exact pages the cut carried.
New literal worktree handoffs reference repeated user text and fully covered
read pages by their saved message IDs. Each occurrence stays in order. The
full tool results are available through `swarm receipt --output`.

```toml
[wairu.swarm_compaction]
auto = "literal"
keep_recent = 4
rolling_threshold_tokens = 12000
```

The threshold counts local estimated message tokens by default. Managed
worktree writers also use the previous direct request's provider-reported
prompt count to trigger a cut when the local estimate is still below the
watermark. The cut must reduce the current local estimate, and the
timeline shows the previous count separately. Set
`rolling_on_reported_pressure = true` with a custom rolling token threshold
to enable this behavior for other direct workers.

Set
`rolling_tokenizer = "provider"` with `rolling_threshold_tokens` to compare
the original and compacted projections using the pinned provider's chat
tokenizer where available. Eligible cuts request the serving count in
vLLM's `rendered_chat_tokenizer = "auto"` mode. The comparison includes
the tool schemas and uses the lower of the configured threshold and the
reported context window after reserving output tokens. If either
measurement is unavailable, Wairu uses local estimates for both.
Set `rolling_tokenizer_timeout_ms` to change the 5,000 ms default for the
whole comparison, including any extra candidates. Swarm records a fallback
in the worker timeline. A resumed step uses local estimates if its fallback
was already recorded, even if the tokenizer deadline changed.
If measured input still exceeds the serving allowance, a worker can send
an excerpt for a large result with an active saved reader. Enable
`rolling_reopen_text_reads = true` to make archived numbered pages
available through `read_saved_text`. Wairu measures the excerpt before
saving it and keeps the original page available after restart. Set
`rolling_tokenizer_offload_feedback = false` to disable this for new
batches. `wairu swarm timeline BATCH` links the before and after counts
to the worker's saved history decision.
With indexed saved batch reads enabled, an excerpt for a
`read_file_ranges` result lists the original `batch_index`, path,
revision and line bounds of each verified range. An unavailable range
keeps its position. Pass `batch_index` to reopen one range, using
`line`, `match` or the admitted `batch_byte_offset` option.
An unindexed `match` in a saved `read_file_ranges` result also includes
`match_source` when the matched bytes belong to one verified numbered row.
It gives the original `batch_index`, `path`, `revision` and `line` of the
match. The returned `data` and byte cursor still use the entire saved batch.
To omit these coordinates for new turns, set `headless_reopen_batch_match_sources`
or `interactive_reopen_batch_match_sources` to `false` in `[wairu.compaction]`.
For new Swarm workers, use `rolling_reopen_batch_match_sources = false`
in `[wairu.swarm_compaction]`.
When rolling compaction archives a file read, Wairu can present its
`read_saved_text` arguments alongside the next model request. The cue
names the saved selector and authorized relative paths or batch indexes.
Set `headless_saved_text_guidance_bytes` or
`interactive_saved_text_guidance_bytes` in `[wairu.compaction]`, or
`rolling_saved_text_guidance_bytes` in `[wairu.swarm_compaction]`.
The default is 1,024 bytes when archived reads are enabled. Use `0` to
disable the cue for new turns, or choose a limit up to 4,096 bytes.
Mid-turn cuts use local extracts in both modes. In `wairu swarm timeline BATCH`, find **Worker
history compacted** and follow its cursor from each affected model request.
Use `wairu swarm receipt BATCH TURN RECEIPT --output` to page the saved result.

Set `reactive = true` to allow one retry after a definitive context
rejection on a recorded Lite worker whose route supports it. This applies
to direct buffered and native streaming requests. Wairu saves the reduced
history before retrying and keeps the assignment and active tool feedback.
Use `wairu swarm timeline BATCH` to inspect the rejection and retry.

Set `continuation_threshold_tokens` to also check an absolute watermark at
the start of a worker's second and later iterations or the first request of a
followed writable worker. Wairu uses the lower of that setting and the
route-based `threshold`. After a tool-cap report that
still needs work, the next prompt restates the assignment and asks for the
remaining checks. New direct `--stream` workers and ordinary operator
follow-ups of recorded worktree writers use literal mode on compatible
llmcore versions. The default continuation watermark is 6,000 tokens, with
the latest assistant report retained. Set `[wairu.swarm_compaction]` to
choose another watermark or mode. Set `auto = false` to turn it off for
new batches.

Operator worktree follow-ups also check for rolling compaction at 24,000
estimated tokens. The current tool request and feedback stay exact.
If an opening handoff leaves too little room for new pages, Wairu can
rebuild the projection from the bound receipts and keep the latest
complete exchanges within the byte limit. Use
`rolling_threshold_tokens` to choose the rolling watermark.

The handoff into the next iteration also carries exact numbered pages from
the writable worker's owned files. In model mode Wairu attaches those pages
after rendering the summary so the next edit can use their saved revisions.

If a literal worktree handoff exceeds its byte limit, Wairu keeps distinct
user instructions, required read evidence and as many recent complete
exchanges as fit. Older groups stay in the saved conversation. Set
`worktree_archive_overflow = false` in a literal `[wairu.swarm_compaction]`
policy to keep the original history when the full handoff exceeds the limit.

For a direct literal worktree worker using the serving tokenizer, Wairu
also tries a smaller handoff if the first one exceeds the prompt budget.
Set `opening_fit_attempts` in `[wairu.swarm_compaction]` to change the
default of three extra probes, from zero through eight. The worker gets
the first measured fit. If the probes cannot fit the handoff, Wairu
reports the measured requirement and available budget before dispatch.
The Swarm timeline reports the number of fitting probes.

Both handoff modes keep previously delivered peer observations as attributed
historical evidence. For newly recorded guarded deliveries, `wairu swarm
timeline BATCH` and `/swarm lineage WORKER` list original inbox receipt numbers,
sender coordinates and delivery generations on the handoff event. This includes
operator instructions and observations from other branches. Continued workers
retain the link through the verified copy of their earlier messages. The view
keeps message text private and works without a context capture.

With `--trace-context`, a continuation also links sampled copied messages to
their original inbox receipts. In `wairu swarm lineage WORKER --tree`, find the
original batch, member and request under **Copied prefix**, then check the
prepared position and disposition for each model route. A matched copied
message stays part of the old conversation. The current request's inbox list
shows what the worker received for this request.

In the local AVUI timeline or lineage view, select a handoff event with Enter
and press `r` to open its archived inbox. If several receipts are available,
select one with Enter. Wairu rechecks the receipt before showing the saved
message. Esc returns to the same timeline row.

From the shell, use the **Recipient batch** and receipt number shown on the
archived event, with the original parent session.

```sh
wairu swarm message RECIPIENT_BATCH --sequence RECEIPT_NUMBER --parent SESSION_ID
```

For cross-batch observations the event also shows the original sending position
and the sender's stable worker ID. These can differ after a sender continues in
a new batch. The receipt still points to the batch that received the observation.

Waking a parked worker inherits the compaction admission from its settled
batch, including the summary destination and budget in model mode. The
worker's first request carries the live wake messages. The summary receives
the selected saved excerpts.

### Inspect swarm retries and retained results

Run this from the workspace that admitted the batch. Get the batch ID from
`wairu swarm list` or the active `/swarm status` display.

`wairu swarm resume BATCH_ID --generation G` can resume eligible workers
when another selected writer's managed checkout has changed. The command
returns exit 1 for the partial retry. Its JSON and `swarm status` include
`deferred_worktrees` with each affected ordinal and assignment. A deferred
worker keeps its earlier attempt and makes no model request. Once its admitted
checkout is available again, resume it from the current generation. A retry
that explicitly selects `--member` or pins a reviewed roster checks every
selected checkout before advancing.

```sh
wairu swarm timeline BATCH_ID --tree
wairu swarm timeline BATCH_ID --member 3
```

The batch rows show which original member ordinals were selected for each
retry and the exact earlier result receipts retained for other members. A
worker row identifies its ordinal, stream origin, iteration and local cursor.
A resumed worker can keep its original stream origin. An explicit restart
opens a new origin and leaves the old attempt visible. A native request start
links to the batch start for its generation. Retry authorization and adoption
of a saved reply point back to the original request in the same worker turn.
A guarded Lite worker carries confirmed operator corrections into its next
iteration or an approved follow-up of the same worker. The timeline shows
the number of inherited corrections. Set
`[wairu.protocol] retain_delivered_worker_steering = false` to disable this
behavior for new turns. A guarded wake with feedback protection keeps the
current wake assignment through its tool calls even with historical steering
retention disabled. Peer observations in the wake remain evidence.

Enter `/swarm timeline BATCH_ID [--member N]` from the lite composer. In AVUI,
use the arrow keys and Enter to inspect a receipt, Tab to read the detail and
Esc to return to your current turn or pending approval. The classic composer
prints the same detail as `--tree`. The default CLI output is JSON. The view
reads local journals and displays available batch receipts for older workers.
On new recorded worker requests, the selected model-start receipt also
shows the observed routes, HTTP exchanges, and response endings for that
worker and generation. The request's last saved checkpoint survives a
worker interruption, and a later retry has its own receipt.
With guarded streaming, the request also shows each bound operator or peer inbox
receipt, including whether it was delivered, denied by the budget, or remains
unconfirmed. This view works without a trace capture. Select a request in AVUI
and press `r` to open the exact saved message. Attached AVUI can read it from
the workspace's shared host.

For a continued worker, select its first opening row to inspect inbox
messages copied from its prior work. The row shows the original recipient,
sender and prefix position. Press `r` to open the original message. This
works without a trace capture. Use the private trace to see which copied
positions reached the provider.

Select a **Tool result recorded** row in AVUI and press **F5** to open the
redacted saved output. **F5** advances a page, **F6** goes back a page, and
**Esc** returns to the selected timeline row. From the shell, use the full
worker turn ID and journal number on the result row.

```sh
wairu swarm receipt BATCH_ID WORKER_TURN_ID SEQUENCE
wairu swarm receipt BATCH_ID WORKER_TURN_ID SEQUENCE --socket PATH --output
```

When the edit has a draft check, **F5** opens the saved exit code and
diagnostic tails with the tool output. The shell shows the same text with
`--output`. The check name, state and checked draft are visible before
opening the text.

The first command shows the tool's outcome and linked receipts. Use
`--offset` with `--output` to continue at the displayed character offset.
The address keeps pointing to the original result after a retry or restart.

Use `wairu swarm recover-draft BATCH_ID MEMBER --output` from the original
workspace to inspect the latest settled check on a writer's retained edit,
even if the worker stopped before delivering its report. The JSON includes
the exact Git commit, changed paths, worker generation, edit receipt and
verifier result. Omit `--output` to leave out the saved diagnostic text.
Inspection uses the retained Git object and journal, so later changes in the
worker's checkout do not affect the preview.

To carry forward edits without a retained verifier run, use the
Git patch command shown by `wairu swarm recovery BATCH_ID --text`.
The export matches the byte revisions from the worker's edit receipts
against its Git base and the installed files. Use `--max-bytes`
to change the input limit, which defaults to 4 MiB.

```sh
wairu swarm diff BATCH_ID MEMBER --generation GENERATION --patch > recovered.patch
git -C REPLAY_CHECKOUT apply --check /absolute/path/to/recovered.patch
git -C REPLAY_CHECKOUT apply /absolute/path/to/recovered.patch
```

Start the replay checkout at the original worker's admitted Git head.
Keep the edited files in their recorded state until export completes.
Use the ordinary `swarm diff` report to inspect receipts when the
live files have moved on.

After a context stop or an operator Swarm writer failure, run
`wairu swarm recovery BATCH_ID --text`. A recorded Lite stop shows the
step, receipt and used retry allowance. `resume --settle` can publish a
stop whose member result is still pending when the whole standalone batch
can close offline. After that result is saved, inspect the
recorded work and start a new assignment when more work is needed.
When Wairu verifies a retained check for the latest edit, the report
offers its verdict and the exact `recover-draft` command. Supply a new
worktree path to recover the checked revision. This reuses the recorded
check and leaves the original checkout available.

A parked operator instruction can block a follow-up with the original
writer. When those unsent instructions can be withdrawn, recovery lists
their receipt numbers and the exact `swarm withdraw` commands. Withdraw
only the instructions you intend to discard, then refresh recovery to
open a follow-up with the same writer and its saved check. Withdrawal
retains the instruction and its disposition in the journal.

Add `--worktree NEW_DIRECTORY` to provision a clean assignment at that exact
draft. The original batch must be idle and the selected writer must have no
unresolved native effect. The latest-draft shortcut also requires every
later edit to be covered by its selected check. To recover an earlier
revision, copy its verifier run ID from the worker timeline and pass it
explicitly.

```sh
wairu swarm timeline BATCH_ID --member MEMBER --tree
wairu swarm recover-draft BATCH_ID MEMBER --run RUN_ID --output
wairu swarm recover-draft BATCH_ID MEMBER --run RUN_ID --worktree NEW_DIRECTORY
```

The selected run must have a settled verifier result for an edit by that
worker's current stream. The new assignment keeps its file scope, verifier
profile and target. Repeating the same request at that path returns the
same assignment.

By default, Lite and Darwin writers stop when a named check on an edited
draft settles as `unavailable`. `swarm recovery` offers the saved commit
without sending another model request. Once the launcher works, recover
the draft and run `worktree verify-profile` with the returned assignment,
`target_head` as `--base` and `head` as `--head`. For a replacement profile,
pass `--verifier-profile FILE` to `recover-draft` and include the original
check in that profile. The original receipt and member result stay intact.
Set `worker_stop_on_unavailable_verifier = false` under `[wairu.protocol]`
to give future writers the diagnostic and let them continue.

If the saved check reports an unconfirmed test exit from a shell
pipeline, recover the draft with an explicit replacement profile. Set the
profile to run the test command directly or use Bash pipefail, then verify
the recovered commit.

Pass the returned `worktree.assignment` to `wairu swarm run --worktree
1=ASSIGNMENT_ID`. The fresh writer gets the saved verifier result in its
opening context. The verifier runs after new edits. For an already passing
draft, use `worktree.review_base` when reviewing or verifying the recovered
commit against its original target.

For richer provider and prepared-input traces, add `--trace-workers` to a
recorded or resumed Lite or Darwin run with `--trace-dir`. Use `--trace-http`
to include native exchange metadata. Use `--trace-worker-http-bodies MINUTES`
to enable worker capture and opt into retaining the supported request and
response bodies. Use the same options when reopening the parent to capture
new attempts by resumed workers.

```sh
wairu run --record-turns --trace-dir ./private-traces --trace-workers --trace-http
wairu swarm timeline BATCH_ID --member 3 --tree
```

Local timelines discover registered captures for the selected worker or batch.
In AVUI, select a capture or a request with an attached capture and press
**F4** to open it. **F9** reads retained request text when available. **Esc**
returns to the same timeline selection after closing the trace.

Use repeatable `--capture FILE` in CLI or AVUI to select explicit files,
including older unregistered captures. The timeline verifies the file's
worker identity and request cursors against the workspace journal. Missing
or replaced registered files keep their own status in the timeline. An
adopted response still points to the original request and its observations.
Use `wairu trace show FILE --tree` to inspect a standalone capture.

Add `--trace-context` at capture time to inspect prepared worker inputs. The
timeline identifies the archived system source and query, any bound inbox
receipts, and the previous step's saved tool results. Each provider route
shows which checks matched at adapter entry and their message positions.
Older producers can report the admission and leave feedback checks unavailable.

For an unchanged native numbered file read, the private timeline also shows
the workspace-relative path, file revision, and inclusive range of complete
lines that reached the adapter. Find them under `source_ranges` in the matched
feedback entry in JSON. Older captures may only have the feedback match.
Use the original result receipt to inspect the saved content.

When a private capture verifies a prepared history handoff, the same
timeline shows the complete source ranges carried by its saved quotes.
Find them under the route's `prepared_handoff` in JSON. The handoff and
the current native feedback may both contain the same lines.

For new literal worktree Swarms, repeated lines in a complete handoff page
can refer to matching mandatory file feedback. Wairu keeps any remaining
lines in separate numbered ranges. The timeline reports the pages, lines
and bytes saved. Set
`[wairu.swarm_compaction].reuse_required_source_feedback = false` to
send the full saved handoff on new admissions.

### Follow one worker across batches

Copy the worker's stable `agent_id` from `wairu swarm status BATCH_ID`. This
keeps its original batch and ordinal even when the worker moves to another
position in a later roster. Use that ID from the original workspace.

```sh
wairu swarm lineage AGENT_ID --tree
wairu swarm lineage AGENT_ID --capture FIRST_BATCH.jsonl --capture NEXT_BATCH.jsonl
```

In AVUI, enter `/swarm lineage AGENT_ID` with the same optional `--capture FILE`
arguments. Each batch has its own member ordinal and journal cursors. A
continuation shows the source generation, reviewed batch cursor, exact
result cursor and destination admission. The current head is the last
position. Esc returns to your composer or pending approval.

### Share one spending limit across workers and council seats

Set `[wairu.subagents] max_cost_per_child` to a positive USD amount to stop a
worker before its next model request once its observed spend reaches that
threshold. Wairu counts the reported fee for each completed request when
available and uses its estimate otherwise. A completed request with neither
observation stops further model requests. An in-flight request can take spending
over the threshold. Use a reserved workspace budget on supported routes when
you need pre-dispatch spending authorization.

From the working directory where you intend to run the review, create a budget
and copy the returned `budget_id`. The example allocates five US dollars at
the installed model-card tariffs and caps each completion at 1,200 tokens.

```sh
wairu budget create --usd 5.00 --max-output-tokens 1200
wairu budget quote BUDGET_ID deepseek/deepseek-v4-flash
wairu budget quote BUDGET_ID kimi/moonshot-v1-8k
```

The quote reads a local card and the current balance. Concurrent workers can
change that balance before a request starts. Admission happens immediately before
each SDK send. The guarded adapters support direct DeepSeek and Kimi text chat
completions with local function tools. Choose a route that your account supports.
When a model lacks a USD token tariff, add a verified model card under
`~/.config/llmcore/model_cards/PROVIDER/` and start a fresh process.

For an OpenRouter catalog preview, choose one published endpoint tag.

```sh
wairu budget quote BUDGET_ID openrouter:z-ai/glm-5.3-flash --endpoint relace/fp4
```

This compares a full-window text reservation and the budget's output cap
against the current balance. Each token rate rounds up to a billionth of a
dollar before multiplication. The report includes the model's canonical
billing ID from the public catalog and records no spending attempt.

For a budgeted OpenRouter council, set one exact endpoint tag per configured
provider instance. For example, add this to the profile used for the review.

```toml
[providers.router-review]
type = "openrouter"
api_key_env_var = "OPENROUTER_API_KEY"
guarded_endpoint = "relace/fp4"
```

Preview the roster with the model's public API ID and compare its full
reservation with the available balance. The roster also shows the billed
model when the catalog assigns a different canonical ID. When you are
ready to spend, rerun with `--expect-roster DIGEST` in place of
`--preview-roster`. The digest covers the exact endpoint, model revision,
tariff, configured route, transport and token cap.

```sh
wairu council run --method single --budget BUDGET_ID --question-file migration.md \
    --option expand-first --option cutover \
    --seat reviewer=router-review:AUTHOR/MODEL --guarded-stream --preview-roster
wairu budget show BUDGET_ID --attempts
```

Use the same route syntax for a nonvoting facilitator, or use
`--record` for a council without a named decision method. Wairu reserves
spend before each send and publishes a ballot or challenge after its
OpenRouter-managed charge is verified. It shows a held attempt after an
ambiguous reply. A confirmed charge over the quote freezes new admissions
on that budget. With `--guarded-stream`, Wairu waits for the complete text
stream and verifies the generation charge before publishing any ballot.
OpenRouter seats can share a council with native guarded seats and pools.

Add `?effort=low` to a voter or facilitator route when the model and
its exact endpoint support that effort. The roster preview pins the
selection. Reasoning and visible output share the quoted output-token limit.

If every participant uses an exact managed OpenRouter route, the council
uses the budget's output-token limit for each reply. The default is
1,200. For a model that needs more reasoning space, set
`--max-output-tokens` when creating the budget and inspect the resulting
cap and reservation in the roster preview. Mixed and pooled rosters cap
each reply at 1,200 tokens or the budget limit, whichever is smaller.

When OpenRouter has accepted a completion but its accounting record takes
longer to appear, Wairu briefly retries the lookup. It keeps a verified
completion private while its charge is pending. A council with a saved
completion can resume under the admitted brief, including after an approved
source refresh. Wairu settles the existing generation, then validates and
publishes the original response. An unchanged vote refers to its original
charge and adds zero usage to the refreshed round.

If a returned ballot or facilitator reply fails validation, `council watch`
and the private memo distinguish a provider-reported output limit from an
empty response. The diagnostic follows a saved reply through `council resume`.

```sh
wairu council resume COUNCIL_ID
```

Use the original workspace and provider profile to reconcile accounting
without opening the saved turns. Omit the attempt ID to check all pending
managed OpenRouter holds in the budget once.

```sh
wairu budget reconcile BUDGET_ID
wairu budget reconcile BUDGET_ID ATTEMPT_ID
```

The budget-wide check reports each pending attempt's outcome and the updated
balance. An unavailable generation stays held while the check moves to the
next attempt. The single-attempt command checks the bound generation and
briefly waits for the record to appear. For a historical hold with a saved
fingerprint and no lookup ID, select the attempt and add `--capture FILE
--exchange ATTEMPT.EXCHANGE` to use a matching retained private trace. A hold
with no bound generation still requires evidence from the provider.

Guarded OpenRouter streams save the lookup identity after the first
verified frame. If the stream stops early, reconcile the original
attempt to account for its charge. A confirmed cancellation still
counts toward the budget and appears in its receipt. Resuming tool
work requires a complete reply with verified settlement.

A guarded request can also retain a generation ID when OpenRouter
rejects it before the stream starts. Run the same `budget reconcile`
command. A pending accounting record leaves the reservation held.
An already authorized HTTP 429 retry uses the same input and cooldown
after reconciliation. `turn recovery` shows whether the original charge
is still unconfirmed or has settled.

If the remaining balance blocks recovery, raise the total limit on the
same budget and then resume the saved worker or session.

```sh
wairu budget extend BUDGET_ID --usd 0.25
wairu budget show BUDGET_ID --attempts --changes
```

`--usd` sets a new total ceiling. Repeating the current total leaves the
limit history unchanged. The ledger retains existing charges, holds, and
the accounting wait. A quote overrun continues to block admission.

Use `--council-max-output-tokens` on `budget create` or `budget extend`
to give new Councils a different per-request ceiling within the same USD
budget. For example, a ceiling of 19,096 can accommodate the default
15,000 answer tokens and 4,096 reasoning tokens on a compatible route.

```sh
wairu budget extend BUDGET_ID --council-max-output-tokens 19096
wairu budget show BUDGET_ID --changes
```

Swarm and coding requests use the base `output_token_limit`. A resumed
Council uses the ceiling from its original opening. The profile keys
`[wairu.budget] max_output_tokens` and `council_max_output_tokens` provide
the default ceilings of 1,200 and 19,096 tokens for newly created budgets.
Passing `budget create --max-output-tokens` explicitly sets one shared
ceiling unless you also pass `--council-max-output-tokens`. A request's
`council run --max-output-tokens` sets its answer allowance before the
roster applies the budget and the selected model card's output limit.

Enter `/swarm on --budget BUDGET_ID` in the lite REPL. Add `--fork` to allow
parent-history forks. The budget covers child model requests, including tool
feedback and resumed members. The interactive parent conversation is billed
separately. To include council deliberation in the same limit, pass the same ID
in the same working directory.

```sh
wairu council run --budget BUDGET_ID --question-file migration.md \
    --option expand-first --option cutover \
    --seat analyst=deepseek/deepseek-v4-flash --seat reviewer=kimi/moonshot-v1-8k
wairu budget show BUDGET_ID --attempts
```

Amounts are integer billionths of a US dollar. Each attempt reserves the
model's full input window plus its enforced output allowance at the highest
applicable card rates. A small prompt can therefore need a larger reservation
than its eventual charge. Matching provider-reported counts settle the attempt
at its pinned rates and release the unused allocation. `settled` measures
card-priced usage. The provider's invoice can differ.

While an AVUI turn is busy, enter `/swarm status` in the composer to read the
active batch ID, generation, worker counts and available, held and settled
amounts. A pending approval keeps its original decision ID. Each status
command takes a fresh snapshot.

Inspect `owner` to find the seat and round or the worker and generation.
`started` after a process crash and `unknown` after an ambiguous reply both
retain the full reservation. A new coordinator inherits that balance. A
reported overrun freezes new admissions. A council seat denied admission
contributes no vote, and the memo still includes the other seats. A valid
ballot can carry null usage when the provider omits counts. Worker usage
summaries flag unmetered calls alongside their known token totals.

### Stream budgeted review workers

In the lite REPL or AVUI, enable the guarded transport for a new read-only
swarm. Choose a configured Kimi or DeepSeek Chat Completions route with a
priced model card, or a [managed OpenRouter endpoint](#budget-openrouter-coding)
that advertises native tools. One granted route applies when the parent leaves the
model selection blank. With multiple grants, select a route for each member.

```text
/swarm on --budget BUDGET_ID --guarded-stream --route deepseek/deepseek-chat
/swarm status
```

The same workspace queue admits each model round. A saved provider reply can
be adopted after a restart without a resend. A worker’s read can be selected
for council evidence after the saved round proves delivery and its charge is
verified. The confirmed read keeps its original generation.

Recorded read-only Lite workers can run up to four consecutive
`read_file_lines` calls at once. Results settle as each read finishes, and
the model receives them in the order it requested them. After an interruption,
Wairu repeats unfinished reads under the original scope and checks the
recorded revisions before sending the results.

Reopen the original parent session and enable its route grants again. The
batch keeps its recorded transport and budget. Use `wairu swarm status BATCH_ID`
for the current generation and member ordinals.

```text
/swarm on --route deepseek/deepseek-chat
/swarm resume BATCH_ID --member 2
```

If the original request was admitted and its reply is missing, use
`--retry-unknown` only to authorize another send at the original input. An
earlier hold or charge remains in the ledger.

For a failed buffered Lite worker with an unconfirmed request, use
`wairu swarm recovery BATCH_ID --member N`. The ordinary resume command
checks the original llmcore session store for that request's saved reply.
If the reply is absent, the generation stays the same and no provider
request is sent. The second command authorizes a resend and reuses the
original input and settled tool results. A fresh restart also needs that
authorization when the selection includes an unconfirmed request.

If a recorded Lite worker's latest turn is settled and the next turn has
yet to open, the recovery view offers ordinary resume. Wairu continues
the original assignment or publishes the completed result from its
saved replies, tool results and spending receipts.

For a recorded Lite worker that was still in the local route queue,
`wairu swarm recovery BATCH_ID` can show that its saved request never got
a slot. Use the displayed resume command to queue the same input and
reuse its settled tool results. The timeline links the fresh request to
the saved no-dispatch receipt. Old tickets without the exact link and
requests that got a slot still use the explicit retry path.

For a recorded Darwin phase with pinned input, `--retry-unknown`
authorizes one resend if the original reply cannot be recovered. An
approval saved before a crash can be used on the next ordinary resume.
The timeline shows the authorizing generation and the original request.

For a standalone Lite worker on a supported direct route, you can give
one saved buffered or streaming request a longer HTTP read timeout.
Inspect the current generation with `wairu swarm status` first.

```sh
wairu swarm resume BATCH_ID --generation 2 --member 1 \
  --retry-unknown --retry-read-timeout 420
```

Wairu pins the timeout to the selected unanswered attempt and looks for
a saved reply before it resends. The resend keeps its original model,
provider configuration, streaming mode and tool feedback. Inspect the
saved override in `wairu swarm timeline BATCH_ID --member 1`.

#### Use OpenRouter for a budgeted swarm

Set `guarded_endpoint` on the selected provider instance. Use the same budget
for the parent and worker rounds, or start a dedicated swarm with its own
workspace budget.

```text
/swarm on --budget BUDGET_ID --guarded-stream --route openrouter:namespace/model
```

```sh
wairu swarm run --budget BUDGET_ID --model openrouter:namespace/model \
  --task 'Review tests and cite the relevant lines' \
  --task 'Review error handling and cite the relevant lines'
wairu swarm usage BATCH_ID --attempts
```

The roster pins each worker’s endpoint quote. A worker’s read becomes usable
as evidence after the model receives it in a later request with a verified
charge. A resumed worker can reuse a saved proposal and its original
settlement. While the charge is pending, other workers can use the inference
slot. The budget's `accounting_wait_seconds` and the member deadline limit
how long the worker looks for its charge. Add `?effort=LEVEL` to a managed
OpenRouter worker route to select an advertised level. The worker keeps that
choice across follow-up rounds and resume.

#### Give a reviewer a provider pool

Preview the configured pool with `wairu budget quote BUDGET_ID pool:review`.
Grant it alongside an exact route if the parent should be able to mix them.
The standalone `wairu swarm run` can open a pool with an unavailable default
provider. Every member of the pool must still resolve and pass the budget checks.

In AVUI, open `/swarm launch --draft --budget BUDGET_ID` and press **F3** to
preview a shared pool. This works before choosing a chat model. The preview
shows the candidates in configured order and their per-attempt ceilings.
Before dispatch, the background coordinator checks the reviewed order,
destinations, tariffs, output cap, and routing policy. Preview the pool again
after changing any of those settings. If a member needs a session-only key,
use `/auth save INSTANCE` to make the key available to background jobs.

```text
/swarm on --budget BUDGET_ID --guarded-stream --route pool:review --route deepseek/deepseek-chat
/swarm status
```

The parent can select `pool:review` for one worker and an exact route for
another in the same batch. The pooled worker keeps its assignment, saved
conversation, Grimoire role, and budget across fallback and recovery. Each
provider attempt reserves at its own tariff. A rejected attempt may keep a
hold even when another provider settles the response.

Repeat the same pool grant, budget, and guarded transport when reopening the
parent to resume a pooled worker. The saved offers must match the current
config. `wairu swarm status BATCH_ID` and `wairu swarm attach BATCH_ID` show
recent serving routes, generation, charge states, and outstanding holds.
`wairu budget show BUDGET_ID --attempts` includes the complete charge history.

While a new guarded batch runs, enter `/swarm steer 2 Review the changed range.`
in the parent AVUI session or send the instruction from another terminal.

```sh
wairu swarm steer BATCH_ID 'Review the changed range.' \
  --member 2 --generation CURRENT_GENERATION --parent PARENT_SESSION
```

`wairu swarm status` shows queued, unconfirmed and delivered instructions.
Wairu confirms an instruction when its model reply and charge are verified.
A correction queued after dispatch waits for the next round, even when the
current reply signals completion. Batches opened with the original guarded
transport before steering was added retain their original policy.

Add `--peer-messages` when opening a guarded batch to let its running members
exchange observations. Add `--peer-group ID` to enroll in a directed group
with other batches. Repeat the original peer options when reopening the
batch. A recipient sees each queued observation at its next model boundary
with the sender's identity. Its budgeted reply confirms delivery.

```text
/swarm on --peer-messages --budget BUDGET_ID --guarded-stream --route deepseek/deepseek-chat
/swarm revoke-peers CURRENT_GENERATION
```

Revoking same-batch messaging withdraws the grant for the rest of that
guarded batch, including resumed generations. A reopened sender can still
recover the receipt for an observation already queued. Check both sides of
the delivery with `wairu swarm status BATCH_ID`.

To activate a reviewer parked under guarded streaming, enable the same
budget and route on the original parent. Then use `/swarm activate REQUEST`,
or let idle AVUI accept matching requests with `--accept-wakes`.

```text
/swarm on --accept-wakes --budget BUDGET_ID --guarded-stream --route deepseek/deepseek-chat
```

The first request contains the ordered activation messages and the worker's
sealed history. Their delivery is confirmed together when its saved reply
and original charge agree. If the paid request lost its reply, inspect the
receipt before allowing another request with `/swarm resume BATCH_ID --member 1
--retry-unknown`.

## Workspace changes and jobs

### File revision checks

Native `grep` searches live files and returns the revision, line and Unicode
columns of each hit. New coding turns and their workers use the grouped view
by default. It puts matches under `files` and shares the path and revision
across each file's hits. To reread a grouped hit, pass `read_defaults` to
`read_file_lines` along with the group's `file` as `path` and `revision` as
`expected_revision`. Use `line` as `offset` and `content_offset` as
`column_offset`. With `view="lines"`, each flat hit carries its own
`next_read` object. If the file has changed, run the search again.

Set `before` and `after` from 0 to 24 to get numbered context in the same
`grep` call. Grouped results put surrounding lines under the file's
`context` and emit each line once per page. The flat view attaches
context to each match. A context line shows up to 200 characters and
marks a clipped preview with `truncated`. Use `read_file_lines` with the
same revision for a longer range. `next_search` carries the selected
context bounds.

`glob` searches recursively for a basename pattern such as `*.py`, and
`src/*.py` stays at one level. Directory searches include hidden and ignored
files and skip VCS metadata and symbolic links. `truncated` reports omitted
hits when a count or byte budget is reached.

New coding turns prune installed dependency and cache directories during
recursive `glob` and `grep` searches. This includes `.venv`, `venv`, and
`node_modules`. Set `include_dependencies=true` to include them. A filtered
`next_search` carries `include_dependencies=false` so later pages use the
same scope.

When `glob` or `grep` returns `next_search`, pass that object to the same tool to retrieve the next page. Both tools accept a `max_results` page size. The cursor checks the previously returned matches against the live checkout, including `grep` file revisions. If the tool reports `search_changed`, restart without a cursor.

Both tools include ignored files by default. Set `include_ignored` to `false` to apply project `.gitignore`, `.ignore`, and `.rgignore` rules. If a search reports `search_timeout`, narrow the path or simplify the pattern and retry.

To inspect the end of a log, use `read_file_lines` with `tail_lines` from 1 to 10,000. Leave `offset` and `column_offset` at their defaults. Leave `limit` at its default or set it to the same count as `tail_lines`. The newest whole rows fit within `max_chars`. If earlier rows in the requested tail were omitted, pass `next_read` to read them at the same revision. If a single newest row exceeds the page budget, start with the same `next_read` to read it in fragments.

`read_file_lines` can continue within a long line. When the text exceeds the
configured character budget, pass its `next_read` object back to the same tool.
The arguments retain the end of the requested range, the next Unicode character
position and the file revision. If another process changes the file, the
continuation asks for a fresh read. The lite coding loop and its review
workers can issue successive reads this way.

Enable the combined source reader in the active profile to request several
independent file ranges with one tool call.

```toml
[wairu.plugins.files]
batch_reads = true
```

`read_file_ranges` accepts one to four entries in `ranges`. Each entry uses
the same line, tail and continuation arguments as `read_file_lines` and a
character limit of up to 4,096. The `results` array follows request order.
Numbered and tail ranges on the same file share one scan. Each page retains
its revision and a path error occupies its original position. Pass a returned
`next_read` object as a new range to continue that page. If results disagree
on a file's revision, the affected ranges report `range_source_changed`.
Request those ranges together again.

When the line number is unknown, give a range a unique literal `anchor` and
optionally request up to 24 lines of `before` and `after` context. Leave
`offset`, `limit`, `column_offset`, and `tail_lines` at their defaults. The
result includes `anchor_line` and the revision used to read its context.
Repeated text returns `anchor_ambiguous` with the first two locations. Anchor
search uses the native search limit of 5,000,000 bytes per file.

For a named `symbol` range, a missing declaration can include suggestions
from the same file. Retry with the returned `selector` or `qualified_name`
as `symbol` and copy `revision` into `expected_revision`. A revision error
means the lookup must be refreshed before using those coordinates.

The native reader scans the file in 64 KiB blocks. A short selection in a large file
uses bounded memory and still reads through EOF to count lines and verify the
complete revision. If the file changes during the scan, the tool returns an
error and the worker can request a fresh read. Only a successful read can
supply source evidence for a council. Stopping one swarm member during a read
lets its siblings continue. Its scanner closes the file after any read already
in progress returns.

For a quick preview, `read_file` returns plain text and the byte size of the
file it opened. With a nonnegative character limit it stops after the prefix
and a one-character truncation check. A revision-bound read is the tool to use
for an edit or a council citation. The council's Git source limit defaults to
8 MiB per file. A trusted profile can raise it up to 64 MiB. The evidence packet
has a separate 64 KiB budget.

Set `max_chars` to request a smaller page. It counts the numbered prefixes
and is clamped to your configured file-read limit. The tool carries the cap
forward in `next_read`. Zero uses the configured limit. A coding turn or
steered reviewer can still resume with either previous reader schema when
it matches the complete saved contract.

`read_file_lines` returns a SHA-256 revision of the whole file, even for a single
page. Pass it as `expected_revision` on `patch_file`, `edit_file` or `write_file`.
Use `absent` to require exclusive creation. The lite dispatcher also binds a
successfully computed local edit preview to its original bytes.

In a recorded Lite turn with named required edits, a complete editable
`read_file` also returns the exact byte revision with its text. Set
`[wairu.protocol].revisioned_file_reads = true` to enable this in ordinary
recorded coding turns without named edits, or `false` to opt out for new
turns. Interrupted turns keep the setting they started with. Use
`read_file_lines` if the whole-file result has no revision.

A revision-pinned write stages the complete new image beside the target,
checks the revision again, and publishes the image atomically. Replacing
an existing file updates the reviewed directory entry. Other hard links
continue to point at the old image. Wairu preserves ordinary permissions
and ownership and requires write access to the target and its directory.
On filesystems with directory locks, concurrent Wairu patch writers share
those locks. An independent writer can still race the final revision check
and rename of an existing file.

Use `/diff` to inspect the latest recorded file edits in this conversation, or
`/diff TURN` to inspect an earlier turn. In AVUI, select an operation, press
**Enter**, and use **Left** or **Right** to page through its saved preview.
`wairu turn diff TURN --operation N --page N` works from the workspace shell
and accepts `--json`.

The view pairs each approved diff with its recorded file outcomes and receipt
numbers. It shows denied proposals, interrupted effects, and individual file
states for stopped patches. A later working-tree edit leaves these historical
results intact. Older recordings with missing previews show their available
receipts.

Recorded Darwin also saves eligible workspace previews. Set
`[wairu.darwin].reviewed_edit_preview_bytes` to set the per-review UTF-8
limit, or zero to disable local capture on new turns. Reviews containing
recognized credential values keep their receipt metadata. A companion
can open a Darwin diff when the original review was shared with it.

Use `/diff workspace` to inspect the current checkout, including changes made
through a shell command or outside Wairu. It shows staged and unstaged patches
and lists untracked paths. Add `--staged`, `--unstaged`, or repeat
`--path PATH` to narrow the view. In AVUI, choose a section and page through
the captured text with **Left** and **Right**. The classic REPL accepts
`--operation N --page N`. Reopen the view to see subsequent edits.

When a guarded edit has an undo snapshot, `/undo` compares the current bytes
against the intended post-image before restoring or deleting anything. On
conflict, it keeps both the human edit and the snapshot.

### Apply several replacements to one file

New Lite coding turns apply a built-in local `edit_file` batch as a single
change. Replacements match in order, so a later replacement can build on
an earlier one. A missing or ambiguous match rejects the batch. Wairu
returns the failed replacement and asks for unique surrounding text.
When the file can be previewed, that rejection happens before any
approval prompt. A valid batch shows the complete diff for review.

When the turn can use the built-in `read_file_lines`, the rejection can
include short read requests for the duplicate matches or a surviving
line from a missing multiline match. These reads carry the original
file revision. If the file changes, read the current version before
proposing a new batch.

### Restore a settled turn's recorded file edits

In Classic or NEXT, run `/undo TURN_ID --all` with the full turn ID from
`/diff` or the recorded session. Review the reverse diff and run the
displayed `/undo TURN_ID --all --apply DIGEST` command. Wairu checks that
every target still matches the recorded bytes and file mode before
applying a fresh restoration. If an edit replaced the same file twice,
the preview shows the change back to its original image.

The command covers confirmed local file edits with saved undo images.
Unrelated files and untracked shell effects stay outside the restoration.
An unconfirmed file effect, unavailable image, or divergent target stops
the operation. After an interrupted restoration, preview the same turn
again and apply the remaining changes with its reviewed digest. The
conversation and its original edit receipts stay available.

### Review several file edits together

When a tool needs approval in AVUI, press **Alt+R** to open its review panel.
Page Up and Page Down scroll the arguments and diff. **Alt+A** allows the
reviewed action, **Alt+D** denies it, and **Esc** returns to your draft.
An attached terminal opens its earliest pending approval with the same keys.
Read-only attachments can inspect the proposal. Slash commands continue to work.

In a recorded Lite session, ask Wairu to read the target files and propose one `patch_files` call. An existing file carries the exact revision returned by `read_file_lines`. Use `edits` for an ordered list of literal replacements, `delete=true` to remove the file, or `move_to` to move to an absent path. A move can include `edits` and uses two of the 16 allowed paths. Create a new file with `expected_revision="absent"` and `content`. Wairu creates any missing parent directories after approval. AVUI shows one combined preview and approval. Headless `--record-turn` uses its normal approval policy.

For repeated text, ask for `line_edits` using the revision and row numbers from the numbered read. For example, `{"start_line": 2, "end_line": 2, "lines": ["new value"]}` replaces the second row. Ranges are inclusive and use the original revision throughout the group. An empty `lines` array deletes the selected rows. Choose one edit form per file. Set `revisioned_line_patches = false` under `[wairu.protocol]` to use literal edits only in subsequent direct Lite turns. Resuming a turn preserves its original patch schema and any pending review.

Wairu verifies every file before installation. A move installs and verifies its destination before deleting the source, so an interruption can leave both paths present. The result labels each path `before`, `after`, or `diverged`, including after resuming an interrupted turn. Review those states when planning the next edits.

Revision-pinned file edits can wait up to half a second for a busy workspace
directory. Wairu uses the original edit approval and checks the approved
revision after it acquires the lock. `stale_target` means the file needs a
fresh read and edit proposal. `directory_busy` means the lock stayed busy
past the wait. Both appear on the settled tool receipt.

After restarting a recorded turn, Wairu can resume an approved native edit
that was still waiting for a lock. It uses the saved approval and rechecks
the revisions. If the edit already reached staging, Wairu inspects the
recorded effect and the file state before continuing.

Use `/undo` in the terminal from the same workspace to reverse its latest recorded patch. Wairu checks the saved bytes and permissions and restores removed files or move sources when their old paths are still absent. It removes a moved destination only after verifying the restored source. If any file conflicts, Wairu preserves the group and shows the saved reverse diff. Use a fresh reviewed patch to merge with newer changes. If an undo stops between files, run `/undo` again to finish any remaining exact matches.

To reverse a particular recorded file edit, open `/diff` in
AVUI and press **u** on the selected operation. The preview shows the reverse
diff and which paths can be restored. Press **a** to apply that preview, or
**Esc** to return to the saved diff. In either terminal, `/undo TURN --operation N`
shows the same preview and prints the exact command to apply it.

Applying a preview rechecks all paths against the retained images and modes.
An intervening edit invalidates the preview and leaves the files in place.
After an interrupted undo, open a fresh preview to restore the remaining
paths. The original edit receipt remains visible in `/diff`.
For a recorded Darwin or current Lite `patch_files` operation, both plain
and selected undo use the confirmed file effects under that patch's receipt.
If the patch is still unresolved, resume the original turn to settle its
file effects. Recovery checks the identity of the staged file as well as
its bytes. Undo of a partial result preserves independently changed paths
outside the confirmed effects.
New revision-guarded `patch_file`, `edit_file`, and `write_file` operations
retain their original and staged bytes and modes before publication, within
the 4 MiB image limit. The workspace keeps the most recent 20 retained
operations across these single-file edits and grouped patches.

Recorded Darwin can restore these three tools' reviewed local file effects
after restart. The effect must have a confirmed post-image. Set
`[wairu.darwin].reviewed_file_undo_bytes` to reduce the original-plus-staged
byte limit, or set it to zero to disable single-file undo capture on new
Darwin turns. Captures are skipped for editor handoffs, tool hooks, and
images that contain recognized credentials.

New recorded Lite and Darwin single-file edits verify the staged file's
identity during recovery. `/diff` shows **publication unconfirmed** when the
target matches the proposed bytes and the recorded write cannot be confirmed.
The turn receives that result and can re-read the file. Undo leaves the
independent write in place.

If recovery finds the approved original bytes, or the approved absence
of a new file, `/diff` shows **pre-image observed**. Publication remains
unconfirmed. The original tool call reports the observation so the turn
can continue. A fresh patch goes through the usual review and receives
its own result. Undo can reverse the confirmed patch.

### Navigate code with a language server

Add a profile to your Wairu config for a local language server you already use.
For example, run `wairu --config my-profile.toml lsp definition src/main.cc 12 8`
from the project directory with this profile:

```toml
[wairu.plugins.lsp]
timeout = 12
max_results = 40
max_editor_targets = 8

[wairu.plugins.lsp.servers.clangd]
command = ["clangd"]
language = "cpp"
extensions = [".c", ".cc", ".cpp", ".h", ".hpp"]
```

The `lsp` tool is available in configured sessions. Use `definition`,
`references`, `implementation` or `hover` with a one-based line and UTF-16
character. `symbols` and `diagnostics` take a file alone. The CLI reads disk
and prints JSON. In ACP, Wairu reads the editor’s current buffer when the
editor offers file reads. The tool accepts `source = "disk"` to inspect the
saved copy deliberately.

In either interactive terminal, use `/lsp definition src/main.cc 12 8` or
`/lsp diagnostics src/main.cc`. These commands read saved files and work before
you choose a model. In AVUI, use the arrow keys to select a result, Enter to
read its source, Space to add the excerpt to your unsent draft, and Esc to
return to chat. Press **Ctrl+O** to open a language-server or code-search match
in your local editor. Wairu checks the file revision before opening or quoting
the result.

Pass `--expected-revision` to the CLI or slash command, or `expected_revision`
to the tool if the query comes from an earlier read. The response identifies the text Wairu sent
and supplies both UTF-16 positions and zero-based code-point column offsets.
A change observed during the query returns `stale_document`. When a server or
operation is unavailable, use `grep` for literal matches or `search_code`
with a Semantiscan index for related code.

On Windows, Wairu pins the resolved source path while it takes a snapshot
and owns the configured language server and its workers for the lifetime
of the connection. Closing the session, timing out a query, or losing the
host shuts down the owned server processes.

For definitions, references and implementations queried from an ACP buffer,
Wairu repeats the query with the editor text of each newly discovered target
that the same server handles. `max_editor_targets` limits how many related
buffers Wairu attempts to open during the query. It defaults to 8 and accepts
0 through 32. Use 0 to skip related buffer reads. If the final answer names
another eligible target after this limit, the report sets `editor_target_limit_reached`.

Each location carries `observed_source` and `observed_revision`. Wairu omits
targets whose editor text changed during the query. If an earlier buffer
that led to a new target changed, Wairu returns `stale_document` for the query.
A saved location from an editor query carries `editor_target_status = "unavailable"` if the client could
not supply that buffer, or `"not_synchronized"` if Wairu did not request it.
If a server repeats saved coordinates that select different text in a
synchronized buffer, Wairu marks the saved location with `editor_range_conflict`.

For locations with `next_read`, use `read_editor_lines` for `observed_source`
of `editor` and `read_file_lines` for `disk`. `read_editor_lines`
is available in recorded ACP Lite sessions with editor file access and the
built-in file reader enabled. Pass its `next_read` to the same tool for the
next page. A changed buffer returns `stale_document`. Editor line and column
offsets use the same text snapshot as `lsp`.

Wairu starts the configured program on first use and keeps it warm for the
session. Use an executable you trust with the workspace. Available operations
depend on the server. Diagnostics require a full pull response or a push
notification for the version Wairu opened.

### Run commands in the background

From the workspace on Windows, Linux or macOS, start a command and copy its
returned job ID.

```sh
wairu jobs start --label "Run tests" -- python -m pytest
wairu jobs list
wairu jobs read JOB_ID --wait 5
wairu jobs read JOB_ID --stream stderr
wairu jobs wait JOB_ID --wait 5
wairu jobs stop JOB_ID
```

You can close the terminal and reopen the same workspace to inspect the job.
A timeout on `jobs read --wait` ends the read. The command keeps running until
it exits, you stop it, or it reaches its own `--timeout` in seconds. Use the
returned `next_offset` as the next `--offset`. Each stream retains its latest
512 KiB. A `gap` describes bytes that have been evicted. For exact bytes,
including a UTF-8 character split across pages, use `--base64`.

Set `startup_timeout_seconds` in `[wairu.plugins.jobs]` to give the local
supervisor up to that many seconds to claim a new job. The default is
10 seconds. For a foreground job the clock starts when Wairu dispatches
the supervisor, after the authorization writes. The job keeps its
admitted allowance across restarts. `wairu jobs show` and foreground
JSONL progress include the active startup deadline and, when observed,
milliseconds from request to dispatch and from dispatch to claim. A
recorded turn can reopen while its supervisor starts and wait on the
same job ID.

For an approved recorded foreground command, Wairu can retry when the
supervisor exits or its launch expires before the command starts. Set
`foreground_start_retries` in `[wairu.plugins.jobs]` to control the
allowance. The default is `1`.
Set it to `0` for manual recovery. Each job keeps its admitted limit and
used count across restarts. The retry uses the original command and job ID
after checking the approval again.

Windows jobs capture stdout and stderr in pipes. Use `/shell COMMAND` in the
REPL to run Windows shell text as a background job. Interactive jobs
started with `--pty` require a POSIX terminal.

To let Wairu launch background commands in chat, enable the jobs tools:

```toml
[wairu.plugins.jobs]
enabled = true
```

Ask Wairu to run a command in the background and approve the launch. The tools
and the terminal's `/jobs`, `/jobs read ID` and `/jobs stop ID` commands see
jobs owned by the current conversation. The CLI can also see jobs started
from other conversations in the current workspace. To give a CLI-started job
to a specific conversation, pass `--session CONVERSATION_ID` on launch.

Ask Wairu to wait for all or any of up to four job IDs. Its `wait_jobs` tool
returns their states and exit codes in the requested order. The wait lasts up
to ten seconds. The jobs keep running if the wait expires or you cancel the
turn. With attached steering enabled, `/steer TEXT` also releases the wait
and carries your instruction into the next model step.

In AVUI, `/jobs follow JOB_ID` opens live stdout. Add `stderr` to follow
diagnostics. Press Esc to return to chat. The same command works when you
attach to a recorded conversation through a local host. AVUI and ACP editors
that advertise notices display job completions while connected. To revisit
the committed sequence, use `wairu jobs completions --session CONVERSATION_ID
--after 0`. Pass additional IDs to `wairu jobs wait` to wait for all of them,
or add `--any` to return when the first one settles.

The local supervisor runs under your account and has the same workspace
access as a local command. If it disappears before recording an exit, you
will see `unknown` and any output captured so far.

#### Run managed Docker jobs

With an available Linux Docker engine, install namandu-llmcore's
`sandbox-docker` extra and configure a locally available Python 3.10+
image without declared volumes. An image ID keeps the target stable when a
tag changes.

```toml
[wairu.managed_execution]
enabled = true
image = "python:3.11-slim-bookworm"
workspace_root = "/tmp"
```

```sh
wairu jobs managed environment
wairu jobs managed start build-check -- python3 -c 'print("ready")'
wairu jobs managed show build-check
wairu jobs managed read build-check --base64
wairu jobs managed wait build-check
wairu jobs managed remove build-check
```

Each operation runs in a separate container with its network disabled,
closed stdin, and no mounted host checkout. `--cwd` is relative to the
configured root inside the image. Use the same workspace, image, and
operation key to reconnect after losing a reply. `show` reports the
reservation and known state. Repeating an identical start adopts its
existing generation when startup is confirmed. Wairu reports uncertainty
for a reservation whose startup could not be confirmed.

`read` pages exact bytes or decoded text using `next_offset`. Stdout and
stderr have independent cursors and retain a bounded prefix. The completed
receipt reports how many additional bytes were dropped. Use `stop` to request
cancellation and `wait` to observe settlement. `remove` clears the container
and its retained output and releases the operation key.

With the same profile, a recorded Lite turn can use `start_managed_job`,
`read_managed_job`, `wait_managed_job`, and `stop_managed_job`. The launch
approval shows the immutable image ID, container workspace root, argv and
deadline. The job belongs to the conversation. Use its owner and operation
key from the result to inspect it from a separate terminal.

```sh
wairu jobs managed --session CONVERSATION_ID show OPERATION_KEY
wairu jobs managed --session CONVERSATION_ID read OPERATION_KEY
```

On restart, Wairu checks the exact Docker admission before continuing the
native tool exchange. An unconfirmed launch stays uncertain. Set
`native = false` in the profile to disable model-controlled managed jobs.

#### Run a Docker job against committed source

Read the initial source by ref, then pass the returned commit as the job's
`--git-ref`. Wairu stages the committed files under the current workspace
in the container. Within the job, `--cwd` is relative to that staged root.

```sh
wairu jobs managed source HEAD src/example.py
wairu jobs managed start source-check --git-ref COMMIT -- python3 src/example.py
```

In recorded Lite, use `read_managed_source` to get the commit and pass it as
`git_ref` to `start_managed_job`. Approval shows the resolved commit and
archive digest. If a ref moves before launch validation, review the new
commit. Recovery checks the originally admitted archive. It can recover a
running job after the branch moves.

The snapshot accepts regular committed files, preserves executable bits,
and is limited to 4096 files and a 32 MiB archive. Edits within the job stay
in its private container. The source reader pages the committed bytes.

#### Retrieve a Docker job artifact

Declare each output with `--artifact PATH`. The command writes those files
under `$LLMCORE_ARTIFACT_DIR`. Wairu can inspect and export up to eight
declared files of up to 4 MiB each after the command settles, including
after a nonzero exit. Use the `generation` from `start` or `show`.

```sh
wairu jobs managed start build --artifact build.json -- python3 -c \
  'import os, pathlib; (pathlib.Path(os.environ["LLMCORE_ARTIFACT_DIR"])/"build.json").write_text("{}\n")'
wairu jobs managed wait build
wairu jobs managed artifacts build --generation GENERATION
wairu jobs managed export build build.json ./build.json --generation GENERATION --sha256 SHA256
```

`export` verifies the retained bytes and writes a new mode-`0600` file. It
refuses an existing destination. `--sha256` optionally pins the digest
from a prior listing. For a native job add `--session CONVERSATION_ID`
before `artifacts` or `export`. Recorded Lite can declare `artifacts` in
`start_managed_job`, list them with `list_managed_artifacts`, and read byte
pages with `read_managed_artifact`.

In AVUI, run `/jobs managed` from the conversation that owns the job.
Select a job to inspect its generation, image, source commit, and artifacts.
Open stdout or stderr to follow output, or select a ready artifact and
enter the local destination. Esc returns to the previous view. The same
inventory is available from `wairu jobs managed --session ID list`.

#### Run managed Docker jobs over SSH

Add a managed SSH target in your trusted Wairu profile. Use the verified
host key in a dedicated `known_hosts` file and a key that the selected SSH
account accepts for batch authentication. The account needs permission to
forward to the remote Linux Docker socket. The selected image must already
exist on that engine.

```toml
[wairu.managed_execution]
enabled = true
image = "python:3.11-slim-bookworm"
workspace_root = "/tmp"

[wairu.managed_execution.ssh]
host = "build.internal"
user = "builder"
port = 22
known_hosts = "~/.ssh/build_known_hosts"
identity_file = "~/.ssh/wairu_build"
socket_path = "/var/run/docker.sock"
```

Use `wairu --config PROFILE jobs managed environment` to inspect the bound
target. Run the same `start`, `list`, `read`, `wait`, and `export` commands
against that profile. Recorded Lite and AVUI use the same setting. An
unavailable SSH target fails the operation. If the host key file or engine
changes, the existing jobs stay bound to their original target.

#### Reconnect to an interactive job

Use `--pty` to run an interactive command on a POSIX terminal owned by the
job supervisor.

```sh
wairu jobs start --pty -- bash -i
wairu jobs attach JOB_ID
wairu jobs attach JOB_ID --offset NEXT_OFFSET
wairu jobs resize JOB_ID 40 120
printf 'pwd\n' | wairu jobs send JOB_ID
```

Press Ctrl+] to disconnect. The process keeps its working directory, shell
state and original timeout. While attached, Wairu forwards keystrokes and
resizes the job's PTY when your terminal size changes. Use
`wairu jobs stop JOB_ID` to stop the supervised job. For scripted input,
`jobs send` reads up to 16 KiB from stdin. The terminal's echo setting
determines whether typed input also appears in the retained output.

On Linux, Wairu keeps new terminal control sockets beside the job
journal. A client that reopens the same journal can also attach to jobs
started by older supervisors.

PTY jobs report `terminal: pty`. Both output descriptors share the
`stdout` byte cursor and `stderr` is empty. Attach replays retained terminal
bytes from the selected cursor. `jobs read` still supports exact base64
pages. Start with `--session CONVERSATION_ID` to inspect that output with
the conversation's job tools or AVUI's `/jobs follow JOB_ID`.

With the jobs plugin enabled, ask Wairu to open an interactive command.
`start_terminal` returns its job ID. Wairu can propose exact UTF-8 input
with `send_terminal` or interrupt the foreground process with
`signal_terminal`. Review the job ID and text or signal when asked for
approval. Wairu can use the existing list, read, wait and stop tools on the
same job. You can take over with `jobs attach`.

In the owner AVUI chat, type `/jobs attach JOB_ID` to take over in the
same terminal. Append a byte offset to resume from that point. Press
Ctrl+] or let the command exit to return to the conversation. The
attached view opened with `/jobs follow JOB_ID` shows output for the job.

Model-supplied input is stored as a tool argument. Use your attached
terminal for secrets. A recorded turn can recover a supervisor acknowledgment
after a restart, including after an approved signal ended the terminal job.
The action is sent once. If the acknowledgment is missing, Wairu leaves the
action uncertain. Inspect the job before continuing.
Set `terminal = false` under `[wairu.plugins.jobs]` to hide the native
terminal control tools.

Model-requested `run_command`, `start_job` and `start_terminal` omit known
provider API key variables and your configured provider's `api_key_env_var`
from the child process environment. Build variables and tools on `PATH`
remain available. Operator-started `wairu jobs start` commands inherit the
environment you supply.

`run_command` starts with closed stdin. For a command that needs terminal
input, use a PTY job or an interactive shell.

#### Isolate local build and test commands on Linux

Use this trusted profile setting to run model-requested `run_command`
and `start_job` inside a Bubblewrap workspace. It applies to direct
calls, supervised foreground jobs, and built-in local verifiers.

```toml
[wairu.plugins.shell]
isolation = "workspace"
runtime_read_only = []
```

The checkout is writable at its usual absolute path. The system compiler
and interpreter paths are read-only, the process gets a private home and
temporary directory, and it starts in its own IP network namespace. The
command receives a clean environment with a system `PATH`. For preinstalled
dependencies outside the checkout, list the required absolute files or
directories in `runtime_read_only` and invoke their tools by absolute path.
The sandbox keeps path aliases for the configured runtime mounts.

Wairu uses `/usr/bin/bwrap` as an unprivileged Linux user and requires
user namespaces. A failed namespace setup fails the command. An unstarted
recorded job needs its original isolation and invocation to resume.
Model-controlled local PTYs are unavailable in this profile. Operator jobs
and separately configured remote or plugin tools have their own policies.
Use `isolation = "host"` to select the ordinary host shell for future turns.

#### Preserve failures in shell pipelines

In a POSIX profile with `/bin/bash`, enable pipeline failure reporting for
local built-in `run_command`, including supervised foreground commands.

```toml
[wairu.plugins.shell]
pipefail = true
```

With this setting, a failing `pytest` in `pytest 2>&1 | tail -n 20` reports a
nonzero exit even if `tail` succeeds. Wairu starts Bash without startup
files or inherited Bash functions. The default uses the platform shell.
Shell control flow still determines the final status. An unconditional
`; true` after a pipeline can still mask its failure, and a short reader
such as `head` can cause an upstream command to exit on SIGPIPE. Run a
required verifier directly when possible.

When `pipefail` is off, commands such as `go test -json ./... | tail -n 1`
and `npm test --silent 2>&1 | tee verifier.log | tail -n 1` can return a
shell exit of `0` after the test runner fails. Wairu reports recognized
test pipelines as `unconfirmed` and preserves the original shell exit.
A failure visible in the captured test summary produces an
`inconsistent` result. For a pipeline that writes a log, Wairu preserves
the approved command and its output file.

For compact build or test feedback, call the command directly with
`output_tail_lines`. For example, `run_command` accepts
`{"command":"python -m pytest -q","output_tail_lines":20}`. Wairu returns the
command's exit code and up to 20 final lines from each output stream. The
current output cap still applies. A recorded shell result can give the model
a `read_tool_output` artifact ID for direct or settled supervised output.
When the supervisor evicted the beginning of a stream, `source_offset`
gives the original byte position of artifact offset zero. Use `read_job`
to follow a detached job when the jobs tools are enabled.
For a test you name in a task, ask Wairu to send the command exactly as
written and take the exit code from the structured tool result. This keeps
exit reporting in Wairu and lets the command focus on running the tests.

Recorded Lite turns flag a conflict when the shell exits zero and a
supported test reporter shows failures. The tool feedback preserves the
shell exit and tells the model to verify using the test runner's own
exit status. The terminal displays `test output conflicts` alongside the exit.

#### Prefer native tools for source inspection

In a recorded Lite profile, enable source-read advice to present native
alternatives for common file inspections before requesting shell approval.

```toml
[wairu.plugins.shell]
native_read_advice = true
```

Wairu recognizes plain `cat` on literal relative file paths, bounded
`sed -n` ranges, and simple `grep` searches with supported context flags
and `head` limits. It also suggests `list_dir` for `ls` on literal relative
directories, including `ls -la` for an inspection with hidden entries. The
native listing returns structured entry metadata. A `cat` suggestion offers
the first 200 lines and at most 4,096 characters per file. With
`batch_reads = true` under `[wairu.plugins.files]`, up to four pages share a
`read_file_ranges` call.
The suggestion uses only readers available in the current request. Large
pages can be continued with the native reader's revision and cursor.

The proposed shell call has no execution receipt. Repeating the command
uses ordinary approval. Required verifiers, unsupported shell syntax, and
the final ordinary round also use normal shell handling.

#### Keep large file reads out of later requests

New recorded Lite turns send verified native numbered reads as compact
JSON. Source lines, paths, revision IDs and continuation coordinates stay
the same. Set `compact_numbered_feedback = false` under
`[wairu.protocol]` to use indented JSON for new turns. A resumed turn
keeps the format it originally admitted.

New headless Lite turns using `--require-edit` can send excerpts from a
large read of the required file when the prompt names an identifier found
in that file. Wairu keeps up to four source locations, such as a function's
definition and call sites, and includes the selector for the full read.
Set `offload_file_feedback = false` to keep full results inline.
To use general head and tail excerpts on any eligible recorded Lite turn,
use this configuration.

```toml
[wairu.protocol]
offload_file_feedback = true
```

When the current catalog offers `read_saved_text`, Wairu can send head and
tail excerpts of a local `read_file` result of at least 4 KiB. The saved
selector opens ranges of the exact original feedback. On a new turn, pass
`match` with a case-sensitive name or fragment to start the page at its
first occurrence at or after `offset`. The result reports the match's
byte span, or an empty page at the end of the saved feedback if the text
is absent. Leave `match` out to read from a byte offset. Use the live
reader to check the working file's current contents. Recorded turns keep
their admitted reader and excerpts on resume.

When a recent read of the same file returned identical feedback, the
current live read can send a short confirmation with its own saved
selector and a reference to the matching result. A fresh read that
returns different feedback sends the ordinary excerpts.
`wairu turn usage TURN_ID` and `/usage turn TURN_ID` report the bytes saved
and any historical ranges read. Usage and turn traces also count the
unchanged rereads that used the shorter confirmation.

#### Run a shell command from chat

Type `!git status --short` or `/shell git status --short` in local Wairu.
The command runs through `/bin/sh` in the current workspace on POSIX and
inherits the terminal's environment. Wairu saves the command and its
retained output in a conversation-owned job. The shortcut works before
you choose a model and keeps shell activity out of the model conversation.

AVUI opens the live output. Use the left and right arrow keys to switch
between stdout and stderr. The footer shows the exit code when the
command finishes. Press Esc to return to chat while it runs, and use
`/jobs follow ID` to reopen it. In the classic terminal, use the printed
job ID with `/jobs read ID stdout` or `/jobs read ID stderr`. Use
`/jobs stop ID` in either terminal to stop the job.

Use `/shell` or `!` without a command to open a new interactive shell in
AVUI or Classic. Wairu launches `$SHELL` with `-i`, falling back to `/bin/sh`.
Press Ctrl+] to return to chat while the shell stays open. `/jobs attach ID`
returns to the same shell, with its working directory and variables intact.
Use `/jobs` to find the ID after reopening the conversation. Terminal output
and any input echoed by the shell are retained with the job.

#### Detach a running shell command

To make approved `run_command` calls detachable in recorded Lite turns, set both
options in your Wairu config.

```toml
[wairu.plugins.jobs]
enabled = true
foreground = true
```

Set `detach_after_seconds = 10` in that section to move a command into the
background after ten seconds and continue the turn. The command keeps its
original hard timeout. Choose a shorter wait than the command timeout.
The default `0` leaves detachment manual.

When AVUI shows a shell job ID, enter `/detach` to continue the conversation
while the command runs. From an attached terminal use `/jobs detach JOB_ID`,
or run `wairu jobs detach JOB_ID` in the same workspace. Use `/jobs follow
JOB_ID` to see both earlier and later output on the selected stream.

Cancelling a turn stops its foreground shell. After detachment, use
`/jobs stop JOB_ID` to stop the command itself.
The original shell step reports the job ID with a pending exit status after
detachment. The job's final exit and output are available independently.

If Wairu exits after admitting an approved foreground command, resume the turn
to recover that same job. When its supervisor never started the queued command,
resume launches the supervisor against the saved command and working directory.
With tool hooks disabled, Wairu saves the queued job before recording the
command's start. A restart between those writes can reuse the original job.
A command whose supervisor disappeared after it started stays uncertain.

Recorded headless JSONL emits `tool.shell_progress` during an approved local
`run_command`. Join `effect_at` to `tool.started.at`. `stdout_bytes` and
`stderr_bytes` count received pipe bytes for direct commands and retained bytes
for supervised jobs. `output_basis` identifies the measurement. The stream
reports the observation's elapsed time and shell state even during quiet
periods. The final `tool.settled` frame reports the actual result.

## Trace inspection and context

### Inspect a lite run offline

```sh
wairu -p "Fix the test and verify it" --engine lite --trace-file run.jsonl
wairu trace show run.jsonl
wairu trace show run.jsonl --tree
wairu trace timing run.jsonl --tree
```

`/trace timing FILE` and `wairu trace timing FILE --tree` break down an original
private capture into model requests, time to first streamed text, provider
adapter time, approval waits, and tool invocations. The wall time merges
overlapping windows, while combined time adds each measured duration. First
text timing in a private capture requires a closing observation for that
request. When a model returns a tool call, the timing report measures the
interval from the model return to the first observed tool proposal in the
same attempt. This window sits before the separate approval wait. OpenRouter
accounting timing shows the duration of individual lookups
and the interval from a pending dispatch lookup to a successful recovery lookup
in the same capture. Recovery that spans files has no single measured interval.
The report surfaces unmeasured windows and time
outside known categories. Omit `--tree` for JSON with the longest windows and
their capture-relative offsets.

Recorded Lite traces also show the saved completion check, preparation
of the model receipt and its publication. An individual journal append
separates the queue and executor wait, write acquisition, SQL, commit
and delivery after commit. A grouped append reports the total receipt
time for its model step. The timing view leaves the shared commit
unattributed to an individual step.

Use `/trace timing latest` for this conversation's latest saved capture. In
AVUI's private trace browser, press F6 for timing. When following an active
capture, the timing view updates as requests and tool calls settle. Enter on
a listed item returns to its details.

Use `/trace metrics --recent` after reopening a conversation to see latency
distributions, provider outcomes and coverage across its saved captures.
`/trace metrics FILE [FILE ...]` reads a selected set in either terminal.

```sh
wairu trace metrics first.jsonl second.jsonl --tree
wairu trace metrics --session SESSION --limit 8
```

The report gives p50, p95 and maximum durations for observed model requests,
first streamed text, provider adapter windows, approval waits and tool
invocations. It samples each measured interval across captures and shows
unmeasured windows separately. Route rows cover resolution through finish
and group attempts by configured instance, model and destination revision
when known. Route rows show provider-reported token counts and coverage.
Returned adapter attempts can still belong to a turn that later failed.

For registered private captures, the metrics include verified saved replies,
their native token counts and the settled amount by route and quoted effort.
An original capture and its resume count the same settled request once. A
resume can contribute a verified reply even when the original capture is
outside the selection. The report also shows the original provider outcomes
and counts accounting lookups by source and HTTP status. For initially
unconfirmed native observations, it shows how many have a verified saved
reply and how many still lack one in the selected evidence.

The report marks interrupted, replaced, missing and duplicate captures.
Shareable exports contribute their own outcome counts and keep their timings
and route identities private. Each report reads up to 16 captures and 64 MiB.

The recorder exclusively creates a private file. Numbered records correlate each
model call observed at the Wairu boundary with tool proposals, decisions and
outcomes. With llmcore's optional attempt observer, a step lists every resolved
route that reached the scheduler or adapter, including a failed route followed
by a response from its fallback. The trace shows configured and reported model
identities, message and tool counts, reported token and cache counts, and guarded
SDK entry and reservation IDs. These are metadata from named boundaries.
Prompts, tool arguments, file contents, provider response bodies, and HTTP
headers stay outside the trace.

The final record reports queue losses. An interrupted trace remains inspectable,
and an attempt without a terminal observation is shown as unconfirmed.
Older llmcore installations give an explicit unavailable observation.
In AVUI or the classic terminal, use `/trace FILE` to inspect a saved trace.

### Browse a trace in AVUI

Type `/trace` to inspect the current conversation's pending turn or its
newest recorded turn. The timeline shows journal evidence, including saved
provider outcomes, approvals, and tool results. Where both receipts are
available, it shows approval wait and elapsed time from invocation to result.
In AVUI it opens on the latest recorded failure, or the newest event when
no failure is recorded.
Press `r` to refresh the same turn while keeping the selected receipt.
The classic REPL prints the same timeline. A separate capture is optional.

Use `wairu turn watch TURN_ID` from another terminal in the same workspace to
follow committed model, approval, and tool activity. Add `--json` for JSON Lines
with one record per displayed journal sequence, or `--once` for the current
committed snapshot. `--after SEQ` continues after a saved cursor. The watch
stays open while a turn is idle, follows a resumed coordinator, and ends when
the turn closes, archives, or finishes cancelling. It shows receipt timings
and outcomes while keeping prompt text, tool arguments, and output private.

Recorded Darwin turns also show native decisions, approvals, model calls,
shell exits and required verifier results. A shell exit appears at its
original journal sequence with any saved compiler locations. A recovered
effect can appear later with the same effect identity. Add
`--recorded-captures` to match provider and HTTP observations to their
committed Darwin calls across terminal restarts.

For a reviewed Darwin file edit or local shell call, `review_at` identifies
the original review receipt. `model_call` and `attempt_at` identify its
validated native model decision when the journal has it. `effect_at`
identifies the invocation that actually started. If a restart reopens the
same review, the new capture refers to the original `review_at`.

While a model request is unsettled, the watch reports its age and the latest
observed provider phase, HTTP exchange, and first visible text timing. Its
`watch.model` samples use `attempt_at` to identify the request and `through_seq`
to identify the observed journal cursor. A saved checkpoint still appears
after an interruption, with the turn marked idle.

`watch.tools` shows pending tool calls, the journal receipt for each current
stage, and how long it has been there. When a shell call has a bound supervisor
job, the watcher also shows the job state and retained stdout and stderr byte
counts. A direct call reports its receipt stage and age. A settled result
removes the call from subsequent samples.

When retained shell output ends with a pytest summary, `turn watch` and
`/tools receipt` show the reported counts alongside the shell exit code.
An exit of 0 with failed or errored tests is flagged in the text and in
`pytest_output.shell_exit_conflict` in the JSON. Use the receipt's
`--output` option to inspect the saved output.

New recorded Lite turns also recognize CTest, Node TAP, Cargo libtest,
plain-text Go package summaries, Vitest and Python unittest in the
final 32 KiB of each native shell pipe. A short `output_tail_lines`
preview can omit the summary while Wairu keeps its counts and flags an
exit of 0 with failed tests. Vitest reports separate test and file
counts and records unhandled errors. Python unittest reports failures,
errors, skips, expected failures and unexpected successes separately.
The original verification verdict survives a restart or removal of
the output artifact.

To see provider preparation and HTTP activity beside those receipts, attach
the trace from the original run. Use `--recorded-captures` to follow private
captures saved by the turn, including captures that a resumed interactive or
headless owner opens after the watch starts. Pass `--capture` for an older
capture or any file you want to select explicitly.

```sh
wairu turn watch TURN_ID --capture native/trace.jsonl --json
wairu turn watch TURN_ID --recorded-captures
```

`watch.trace` includes the capture's `run_id`, native `trace_seq`, and observed
provider route, preparation counts, token estimates, and HTTP exchange.
It also shows native tool proposal, approval, invocation, and outcome events,
including catalog decisions, guard or hook timings, and observed approval and
invocation intervals. `link` is `verified` when `attempt_at` identifies the
committed model request. A tool that runs after resume can link to its original
request through the committed proposal cursor. `watch.trace_state` reports when
a capture closes, is interrupted, or becomes unavailable. The journal watch
continues independently. `--after` filters the journal receipts. Capture
observations stream from the beginning with their own cursors.

When HTTP body retention is enabled, a buffered request records a
`request_text_candidate` with an attempt selector, exchange, and expiry. Use
`wairu trace prompt FILE ATTEMPT EXCHANGE --tree` to read excerpts or
`wairu trace body FILE ATTEMPT EXCHANGE --direction request` to inspect bytes.
The watch itself carries metadata only. If the body is still being saved,
retry the inspection after the request settles.

Use `/trace capture on` to collect provider attempts and timings from upcoming
recorded Lite turns. `/trace capture http` also records supported redacted HTTP
exchange metadata. `/trace capture context` adds prepared-context measurements
and HTTP timings. Inspect the result with `/trace latest`, `/trace timing latest`,
or `/trace context latest`. `/trace capture off` leaves earlier captures available
and pauses capture for upcoming turns. `/trace capture default` restores the
launch flags or profile. With no `--trace-dir`, the first captured turn creates
a private `traces` directory beside the local session journal.

Set `trace_capture = "metadata"`, `trace_capture = "http"`, or
`trace_capture = "context"` in
`[wairu.interactive]` to start recording provider traces with each recorded
Lite terminal. The default is `"off"`. Runtime capture settings apply to the
open terminal conversation. Reopening a completed turn reads the earlier
capture. Private HTTP body retention and dedicated replay captures use the
explicit launch flags.

Enter `/trace browse "FILE"` to open the saved capture. Use ↑ and ↓ to move and
Enter to inspect the highlighted provider attempt, tool effect or denied approval. For a
context comparison, press Space on the first attempt, move to the second and
press Enter. Space on the pinned attempt clears it. Tab moves between the list
and the scrollable detail. Esc or **Return to chat** restores the composer and
any pending approval. Large captures have **Previous entries** and **Next entries**
at the ends of the list.

Press F5 to see context progression in a private trace. The latest 32 provider
attempts appear newest first, with prepared token estimates, message sources,
changes since the prior input, reported token usage, and observed HTTP request
sizes. Enter on a row returns to its details or comparison. F5 updates as a
live capture grows.

Use `/trace follow "FILE"` for a native trace that is still being written. The
same list updates as attempts finish and effect receipts arrive. The cursor and
pinned comparison keep their original identities as rows move. The title shows
whether the writer is active, closed, interrupted, or unavailable. Older files
with an open capture can show **writer status unknown**. Esc stops following
and returns to the current turn.

From another terminal, `wairu trace follow FILE` emits versioned JSONL as the
capture grows. The stream includes request and tool boundaries, prepared context
counts, provider phases, and observed HTTP statuses and byte counts. Join
provider and HTTP events by `provider_attempt`, and order capture records by
`trace_seq`. A `trace.state` frame reports a sealed close or interrupted
writer. Prompt text and wire bodies remain available through the original
private evidence tools when captured.

The browser opens both private and shareable traces. In a shareable report the
routes have anonymous numbers and prepared-context comparisons are unavailable.
A private effect link opens the exact receipt in the current workspace journal.
For a recorded tool invocation, the detail shows the model step, tool outcome
and linked proposal, approval and effect-start cursors where available. A shell
result can include its exit code and timeout status. A denied approval has its
own entry. Missing or mismatched receipts show as unavailable.

`wairu trace show FILE --tree` lists the journal sequence for each link. Open
one directly with `wairu trace effect FILE JOURNAL_SEQUENCE --tree`, or with
`/trace effect FILE JOURNAL_SEQUENCE` in either terminal. Omit `--tree` for JSON.

### Explain one tool call

List the observed calls in a capture, then use its call number to inspect the
proposal, catalog observation, policy decisions, and invocation.

```sh
wairu trace explain turn.jsonl --tree
wairu trace explain turn.jsonl 2 --tree
```

Use `/trace explain FILE [CALL]` in either composer. For a recorded call, the
original workspace journal supplies the verified proposal position, approval,
invocation start, and settled result. The same capture can show a pending
approval now and the result after the coordinator restarts. Shell exit codes
and recorded stalls are shown when the corresponding receipt is available.
Worker calls use the worker's verified swarm admission. Older captures with
effect links can recover a proposal position from those links. Shareable
captures show their recorded call phases with private evidence redacted.

In a private capture, `trace show --tree`, `trace explain FILE CALL`, and the
tool call rows in AVUI's `/trace browse` and `/trace follow` show approval
wait and invocation time separately. Invocation time spans the observed
start through the result, including host work inside that interval.
An open or interrupted call shows its latest observed phase. A missing or
ambiguous boundary leaves its duration unavailable.

### Investigate a turn across captures

From the original workspace, select the private captures for the same recorded
coding turn. A timeline follows their verified receipt links through the local
journal, including an interrupted invocation, its recovered result and a
later replay of the settled answer.

```sh
wairu trace timeline --turn TURN_ID --tree
wairu trace timeline interrupted.jsonl resumed.jsonl --capture replay.jsonl --tree
```

With `--turn`, Wairu reads the journal and up to 16 recent registered captures
in capture order. The journal is available even when a capture is missing or
has been replaced. Use `--capture FILE` to include a separately saved copy.
`/trace timeline --turn TURN_ID` supports recorded turns in the open conversation.

Omit `--tree` for JSON. Use `/trace timeline "interrupted.jsonl" "resumed.jsonl"`
in AVUI or the classic terminal. In AVUI use ↑ and ↓ to choose a capture or
journal entry, Enter to read it and Esc to return to the current turn. Capture
numbers follow the input order and journal entries follow receipt order. Older
captures can show provider routes without a verified journal start.
If a capture contains both an earlier completion link and a reconciliation
link for the same result, the timeline shows one reconciliation observation
after checking both links against the local journal.

For recorded Lite hooks, the timeline shows guard and observer starts and
outcomes beside their tool calls. A guard links to the invocation start and
an observer links to the saved result. Hook duration and exit code appear on
the hook outcome. An interrupted hook stays unconfirmed, and a saved tool
result remains visible. The same entries are available without trace capture.

Add `--trace-context` when recording a Lite turn to see which native tool
results reached each model route. Open the following **Model request started**
entry. It links the tool result and any saved feedback projection, then shows
what reached the adapter and where the matching call and result appeared.
For `search_code`, each sampled hit shows whether the model received its
excerpt or a revision-pinned reference. The local timeline uses the saved
receipt even if the working file has changed. It shows ordinals and ranges
without printing paths, queries or excerpts. This view works without HTTP
body retention.

### Watch a council from another terminal

Run a recorded council, find its ID with `wairu council list`, then watch it
from the same workspace in another terminal.

```sh
wairu council watch COUNCIL_ID
wairu council watch COUNCIL_ID --json
wairu council watch COUNCIL_ID --once --json
wairu council watch COUNCIL_ID --until-quorum
wairu council watch COUNCIL_ID --recorded-captures
```

The monitor shows the round, brief revision, owner boundary, and each roster
position's request state. When provider checkpoints are available, it shows
the serving route, provider phase, latest exchange, and HTTP status. A seat
with a start and no return is shown as in progress while a coordinator holds
the lease. If the coordinator disappears, the same seat becomes unconfirmed
and keeps its last observed transport state. An HTTP 200 can appear before a
vote returns. Late returns after a pause are marked separately.
For scheduled seats, `watch` shows the selected route and whether its
ticket is queued or granted. Use `--json` for queue and admission timestamps.
For a recorded return, `watch` shows the ballot outcome and any provider
failure, including a route queue deadline, a Council seat deadline or a
provider read timeout. A route queue deadline means the waiting ticket
closed before it was granted a slot.
`council timeline COUNCIL_ID --tree` shows whether failed streams returned
HTTP headers with no observed chunks or emitted reasoning before answer text.

When saved ballots reach quorum, `watch` reports the winning option's
number and the receipt that established it. Wairu uses the full roster,
required seats and recorded diversity minima. `--until-quorum` returns
at that checkpoint or when the observed round stops. The Council keeps
collecting votes and dissent for its final memo. The checkpoint covers
the current round and brief revision.

`--json` emits a line when the snapshot changes. The CLI keeps following during
an owner pause or coordinator exit and stops when the council closes or you
press Ctrl-C. `/council watch COUNCIL_ID` reads one snapshot in AVUI and the
classic REPL. The monitor uses ordinals for seats and options and omits the brief, option text,
evidence, seat names, and ballot contents. Use the private timeline below for
history across rounds or attempts.

Start a recorded council with `--trace-file PATH --trace-context --trace-http`
to watch provider attempts and retries, prepared message and tool counts, input
token estimates, HTTP status, response progress, and usage where available.
`--recorded-captures` also follows captures registered by traced workflows.
The JSON stream includes `watch.trace` events and `watch.trace_state` events.
A verified provider event identifies the round, brief revision, roster slot,
attempt, and exact request receipt. After a coordinator dies, the watcher
shows the last intact capture prefix as interrupted and keeps watching for a
new capture when the council resumes.

With `--trace-http-bodies MINUTES`, a buffered outbound request can include
a prompt selector in the watch stream. Use the capture path and selector
with `wairu trace prompt PATH ATTEMPT EXCHANGE` in the issuing workspace
while the retained text is available. The watch stream itself contains
metadata and selectors.

In AVUI, `/council watch COUNCIL_ID --recorded-captures` reads the current
capture prefixes. Open `/council timeline COUNCIL_ID --recorded-captures`
to browse the saved requests across attempts. On a capture or linked provider
request, press **F4** to open the bound trace. Press **F9** in the trace
browser to review a retained prompt. The same timeline is available from
`wairu council timeline COUNCIL_ID --recorded-captures`.

### Investigate a recorded council across captures

Use `/council timeline COUNCIL_ID` in AVUI to select a saved voter or
facilitator request or result by round. Their observed routes, HTTP statuses,
response endings, and timings appear in the local journal view. When a vote
is interrupted, select its request start to see the last saved checkpoint.
Use `wairu council timeline COUNCIL_ID --tree` for the same view in the shell.

To add private captures, create them with `--trace-file` when opening,
reviewing, or resuming the council. Either timeline command can use
`--capture FILE` more than once. You can also open captures directly:

```sh
wairu trace timeline opening.jsonl interrupted.jsonl recovered.jsonl --tree
```

Seat and facilitator attempts retain their round and brief revision. The
timeline shows the original request behind each authorized retry, any result
that arrived after a pause, and the receipts that match a round's seal.
Carried seats point to their source seal. Use `/trace timeline FILE [FILE ...]`
in AVUI to inspect the same entries while a turn waits for approval.

### Inspect context before sending

In the Lite REPL or AVUI, use `/context DRAFT` to see the opening request's selected route, context budget, message sources and active tools. `/context --text DRAFT` adds bounded excerpts. The preview uses local estimates and leaves the session and staged attachments in place. It reports cold MCP catalogs and any enabled features that need send-time work, such as memory recall or automatic compaction. Bare `/context` shows the last interaction's measurement. When a recorded Lite conversation reopens, `/context`, `/status` and `/usage session` can show the last saved context estimate for its current history. The saved estimate contains the serving route and aggregate token budgets.

Use `/context --route INSTANCE:MODEL DRAFT` to estimate the same draft and
history on a different configured route. For example,
`/context --route openrouter:thinkingmachines/inkling-2-mini --text Explain this draft.`
shows the local window and prepared excerpts while keeping the chat route
and staged attachments in place. This works offline with the adapter's local
model metadata. Guarded input limits and prices are evaluated at send time.
Use `--` before draft text that starts with a preview option.
Repeat `--route INSTANCE:MODEL` before the draft to compare up to eight routes
in one report. Each route shows its local window, message budget left and
whether context shortened. The first usable route is the reference for a
bounded comparison of prepared text and native tool exchanges. The report
shows additions, removals and changes by message source and role, and labels
messages outside the comparison. A route that cannot prepare the draft shows
the reason in its row.

Use `/context --recovery [TURN_ID]` to read saved context decisions from the
current conversation. It opens the pending turn or the most recent recovery
by default. The report distinguishes local no-send refusals from provider
rejections, and shows watermark estimates, any shortened tool feedback,
the prepared retry or stop reason, and the published handoff revision.
Receipt numbers lead back to `wairu turn show TURN_ID`. In AVUI the report is
available during a live turn. It works offline with the local journal and
shows counts and routes without including the saved prompt or tool contents.

In a recorded Darwin session, `/context` opens the latest Darwin turn.
`/context --recovery` can open either engine in a mixed conversation.
Darwin shows the last saved HTTP input estimate with its serving route,
phase, attempt and receipt. The estimate covers the serialized model
input and uses a character-based token estimate. It is separate from
provider-reported usage. `wairu turn show TURN_ID` exposes the same
measurement as `last_native_input`. Set
`[wairu.darwin].native_context_receipts = false` to disable these
measurements for new recorded turns.

For a recorded session with `--pool`, the preview assembles the draft for each
configured candidate using the quoted input limit for that route. It compares
which messages fit, which history was shortened and which routes cannot keep
required input. `--text` shows each candidate's prepared excerpts. The report
also includes the quoted output cap, reservation ceiling and current shared
balance, with no hold placed. Older llmcore versions show the adapter window
and label that estimate separately. The pool chooses the serving route at send
time.

For a recorded Lite session, use `/context --track DRAFT` and then send the
same draft. Wairu opens one private context trace for that turn. Use
`/trace context latest` to compare the preview with the opening adapter
inputs, including matched fallback routes, message and tool changes, and
estimated token differences. Sending a different prompt or changing the
saved history clears the pending comparison. `/trace capture off` clears it
too.

If automatic compaction is enabled, `/context DRAFT` also shows the estimated
launch pressure, the configured watermark and the smallest available message
budget. Above the watermark it reports how much settled history a literal
handoff would cover and the estimated size after replacement. With model
compaction it shows the literal fallback estimate. The draft excerpts show the
currently published history. After sending, `/trace context latest` can show
the recorded pressure decision sequence and the handoff observed in the provider
input when context capture is enabled.

### Compare prepared context

To compare the prepared inputs of two provider attempts, opt in when recording.
Use the attempt numbers from the trace tree or the attempt IDs from its JSON.

```sh
wairu -p "Fix the test and verify it" --engine lite --trace-file compare.jsonl --trace-context
wairu trace show compare.jsonl --tree
wairu trace diff compare.jsonl 1 2 --tree
```

`wairu trace diff` emits JSON by default. In either terminal composer, use
`/trace diff FILE LEFT RIGHT`. With one capture, the report compares ordered
message roles, native tool request/result links, tool declarations and estimated
context budgets.
Fingerprints are private to one file. Prompt and result bodies, schema text,
tool arguments and raw message or tool-call IDs stay outside the trace.

Use `wairu trace context FILE --tree` or `/trace context FILE` to scan a run's
observed provider attempts. In chat, `/trace context latest` opens the latest
capture saved for this conversation. The report places prepared context size and input
headroom beside provider-reported prompt, completion and cached tokens in JSON.
With `--trace-http` on the recording, it adds the size of each observed request
body, including retries. It shows preparation dispositions and bounded changes
in messages, sources and tool schemas. Measurements without evidence are
unavailable. A local preflight refusal appears with its required and available
tokens and leaves the prior input as the comparison baseline. The report
contains metadata only. Use `trace diff` to inspect a particular pair.
Only allowlisted built-in tool names appear. Incomplete capture is shown
explicitly, including unobserved positions and unavailable comparisons.

For a private trace registered in the current workspace, the context report
shows a managed OpenRouter reply as settled when Wairu has adopted it and
verified its original charge. It shows the provider's initial observation
alongside the confirmed token counts and fee. When a resumed turn adopts an
earlier reply, the successor capture links to that request. Use the original
capture to review its prepared context. The same details appear in AVUI
`/trace browse`.

With preparation provenance available, the private report shows message sources
and where history policy, context budgets, item limits or tool repairs changed
the input. A native assistant request and its contiguous results are counted as
separate messages in one budget unit.

Compare captures from different runs with `--against`. The left attempt is
selected from the first file and the right attempt from the second.

```sh
wairu trace diff before.jsonl 1 1 --against after.jsonl --tree
```

The cross-capture view shows routes, observed message roles and tool labels,
recorded request/result links, preparation sources, and estimated token budgets.
Each capture uses its own comparison key, so content and schema equality are
unavailable across captures. Both attempts need `--trace-context` evidence.

### Audit tool declarations across provider attempts

Use the same private `--trace-context` capture to inspect which declarations
were available at the normalized adapter boundary.

```sh
wairu trace tools compare.jsonl --tree
wairu trace tools compare.jsonl 2
```

The first command shows the tool history across captured attempts. Give an
attempt number or ID to inspect its full captured catalog and the changes
from the preceding attempt in the same scope. In either composer, use
`/trace tools FILE [ATTEMPT]`. The AVUI trace browser also lists the prepared
tools under each attempt.

Tool references and declaration revision numbers are local to one capture.
Only allowlisted built-in names appear, and private declarations with observed
identities use numbered references. A revised declaration can reflect a change
to its description or parameters. An omitted position or unavailable identity limits
what the audit can conclude about additions and removals. Council seats and
rounds have separate comparison histories. The audit reads private capture
metadata and omits raw schemas, extension names, and fingerprint values.

### Diagnose repeated tool work

Run `/trace loops` in AVUI or the classic terminal to inspect the pending or
most recent recorded turn in your conversation. Supply `--turn TURN_ID` or a
private capture to inspect a foreground turn or swarm worker in its
original workspace. Worker turn IDs appear in the swarm timeline.

```sh
wairu trace loops --turn TURN_ID --tree
wairu trace loops capture.jsonl
```

The report verifies the turn's journal receipts, so it covers recorded work
across restarts and works without a capture file. A saved stop lists the
model starts, proposals, and result receipts for the rounds that caused it.
It also lists earlier successful results and the exact closure, including
any model attempts recorded after the stop. The text view gives a
`turn receipt` or `swarm receipt` command to open a saved result.
These receipts also appear in `wairu turn watch TURN_ID --json` and recorded
headless JSONL. A recorded synthesis request points to the stop through
`tool_stall_at`. For advisory
patterns, it reports equal tool inputs and outcomes across at least three
model steps within 20 proposals. Steering and a missing tool result start a
new window. Completed shell commands compare by their outcome without local
job IDs or elapsed time. An equal outcome can be a valid recheck. Inspect the
cited steps and result sequences with `/trace timeline --turn TURN_ID`.

JSON is the shell default. Both forms show coverage and omit tool arguments,
result bodies, extension names and equality fingerprints. A recorded
headless text run prints the inspection command on stderr when it stops.

### Save private notes and reopen their trace checkpoint

Use a native capture in the workspace where you want to keep the notes.
An attempt number or provider attempt ID identifies the subject. Use
`--hypothesis` for an explanation you still want to test, and repeat
`--evidence ATTEMPT` to cite additional attempts in the same capture.

```sh
wairu trace note compare.jsonl 2 "A tighter context limit may explain the missing tool result." \
  --subject context --hypothesis --evidence 1 \
  --counterexample "The same omission on the larger route would weaken this explanation."
wairu trace notes compare.jsonl --tree
wairu trace checkpoint compare.jsonl NOTE_ID --tree
```

Use `--claim-file FILE` in place of the claim argument to keep the claim text
out of command history. In the REPL or AVUI, use `/trace note`, `/trace notes`,
and `/trace checkpoint` with the same arguments and omit `--tree`.

In the AVUI trace browser, select an attempt and press **F7**. Choose
**New observation** or **New hypothesis**, enter your note, and press Enter.
When you have a comparison open, the note cites the base attempt as evidence.
Select a saved note to reopen its checkpoint. Esc returns to the trace.

Notes live in the local workspace journal. Each note preserves the operator,
claim, optional counterexample, and verified byte boundary of every cited
attempt. `trace checkpoint` replays the original attempt up to the boundary
saved in the note, even when the trace later records a different outcome.
An exact copy of the capture can verify the notes in the same workspace.
If the capture prefix changes, the note list counts unverifiable evidence
and withholds the affected notes. Shareable trace exports omit notes.

### Search captures with reusable trace predicates

Pass native captures or shareable exports to `trace find`. Repeat `--where`
to require every condition. Built-in predicates include `failures`,
`rate-limits`, `http-rate-limits`, `fallbacks`, `unconfirmed`, and `context-refusals`.

```sh
wairu trace find first.jsonl second.jsonl --where rate-limits --tree
wairu trace find first.jsonl --where http-rate-limits --where outcome=returned --tree
wairu trace find first.jsonl --where 'estimated-headroom-tokens<1024' --tree
wairu trace find --where 'route>1' --where 'outcome=failed' --save failed-fallbacks
wairu trace find first.jsonl second.jsonl --where @failed-fallbacks --limit 20 --tree
wairu trace queries --tree
```

Use `/trace find` and `/trace queries` in either composer and omit `--tree`.
Use `/trace find --recent --where failures` to search the current
conversation’s recorded captures, newest first. The same form accepts
saved predicates and duration queries such as `--where 'duration-ms>5000'`.
In AVUI, select a match and press Enter to open the exact attempt from the
search snapshot. Esc returns to the results. Tab opens the coverage details,
including unavailable or replaced captures. The classic terminal lists the
capture IDs and commands to open them. Each `--recent` invocation selects
the latest captures again.

`http-rate-limits` finds exchanges with observed HTTP 429 headers, including
retries within a provider attempt that eventually succeeded. `rate-limits`
uses the adapter-level status. `exchange-status` and `request-bytes` accept
equality and ordered comparisons. When both appear, a single exchange must
satisfy both. Use the reported attempt and exchange numbers with
`wairu trace prompt FILE ATTEMPT EXCHANGE --tree` for retained request text.
In AVUI, F9 opens the first matching exchange for a search result when
private body retention applies, then cycles through the other exchanges.

With `--trace-context`, `estimated-input-tokens` and
`estimated-capacity-tokens` search the prepared-input and available-capacity
estimates recorded by llmcore. `estimated-headroom-tokens` subtracts the
first from the second and can be negative.

The `queries` command lists the supported fields and workspace presets.
Use `trace queries --forget NAME` to remove a preset. Each saved query keeps
the conditions it resolved when you saved it.

String fields use exact equality or inequality. Numeric fields also support
`<`, `<=`, `>`, and `>=`. `phase=PHASE` matches a recorded phase. Use
`FIELD=@observed`, `FIELD=@reconstructed`, `FIELD=@unavailable`, or
`FIELD=@redacted` to look for a particular kind of evidence. A comparison
against a missing or redacted value contributes to the undetermined count
when the other conditions match. Timing in milliseconds is derived from
recorded boundaries. An unconfirmed outcome is reconstructed when the final
observation is missing.

Each search reads up to 16 captures within a total 64 MiB input budget. It
reports skipped captures and capture gaps alongside the matches. Results are
ordered by input capture and attempt number. Use the reported `--offset` to
read the next page of the same captures. JSON and text use allowlisted
metadata. Source order and per-field coverage remain visible when a shareable
export has withheld route or usage fields.

### Inspect a saved history handoff in a trace

With `--trace-context` on a recorded interactive turn, use the attempt number
from `trace show --tree` or the provider attempt ID from JSON.

```sh
wairu trace ancestry turn.jsonl 1 --tree
```

In either composer use `/trace ancestry FILE ATTEMPT`. The private report
shows the exact zero-based saved-history interval and the one-based replacement
position in the normalized adapter input when both observations can be linked.
It identifies the source turn and retained handoff receipts, including the
earlier cut when a new handoff extends it. **Active-turn history** follows
rolling cuts and context retries within the current turn. When both ranges
are present, the report shows and verifies each one. A refused adapter
preflight, missing observation or unverified link has its own status. The
private trace contains the receipt links needed for offline inspection.
Shareable exports keep their existing metadata profile.

Recorded headless turns can capture the same check with `--trace-file FILE
--trace-context`. For a worker, supply `--trace-dir DIR` to `swarm run` or
`swarm resume` and inspect the selected worker's private trace. A headless
or worker replacement uses the normal adapter history slot. The report
links its local rolling cuts and rejections to the owning turn.

<a id="inspect-a-council-voters-prepared-inputs"></a>

### Inspect a council participant's prepared inputs

Add `--trace-file FILE --trace-context` to `wairu council run` or `wairu council
resume`. Choose a voting or facilitator attempt from `wairu trace show FILE --tree` or use its
provider attempt ID.

```sh
wairu trace inputs council.jsonl 1 --tree
```

Use `/trace inputs FILE ATTEMPT` from either composer. The private report links
the voting seat’s start receipt to the base or selected Grimoire role and its
ordered evidence grants. A matched system slot carries the full rendered system
text. A matched query slot carries the entire scoped brief, including its granted
passages. The report shows the one-based prepared message positions, each
sampled passage's source byte range, and any Semantiscan index ranks or
workspace code search receipt ranks. Each fallback route has its own result.
Add `--sources` in the original workspace to verify the ranks against the
saved Council admission. The journal can reopen that evidence after the
original portable search receipt is gone.

On a later voting round, the report links prior ballots to the preceding
recorded seal. It shows which roster entries carried a ballot, which were
withheld by source scope, and which returned no usable ballot. The adapter
and HTTP sections check those entries independently. With `--sources`,
the reader checks the recorded scope against the seal and voter grant.

The **Adapter passages** section checks each sampled grant within the prepared
query. It shows matched, changed, absent and ambiguous entries, with positions
for matches and changes. It also counts entries outside the complete admitted
set. The section is available with `--trace-context` alone on a compatible
llmcore. These observations describe the input at adapter entry. Use HTTP
capture to see what serialization ultimately sent.

For a trained Lite seat, **Adapter lessons** shows which selected private
lessons matched, changed, disappeared, or appeared more than once in the
prepared brief. Positions follow the adapter's lesson list. Add `--sources`
in the original workspace to map the sampled ordinals to the lesson IDs
and revisions pinned when the seat started. The report exposes these
references without opening the stored lesson text.

For a blind Swarm review, **Adapter · blind findings** shows the same four
outcomes for up to 24 admitted findings, in the order they were granted to
that voter or facilitator. Matches and changes show their one-based positions.
The section counts all entries with IDs outside the admission. With
`--trace-http`, compare it to the independent **HTTP request · blind findings**
section. Add `--sources` in the original workspace to resolve each finding
ordinal to its pinned worker generation and result receipt. The private trace
keeps only ordinals, positions, counts and outcomes for this comparison.

For a facilitator attempt, the report identifies its exact start and the
preceding round seal. It shows which prior ballots were included, withheld by
source scope or unavailable, and the byte ranges of passages granted to every
voter. The same report shows the dedicated facilitator role and the two
independent adapter-input checks. In the original workspace, `wairu trace
timeline FILE --tree` follows the facilitator's start back to that source seal.

The facilitator's **Previous ballots** observations compare each prior record
in the prepared brief and, with `--trace-http`, in each supported HTTP request.
They report matches, changes, missing or duplicated records, and positions
outside the admitted roster. An exact match on a withheld record means the
withheld placeholder arrived intact. The report samples up to 24 records,
using seat numbers in place of names.

Add `--trace-http` to the same recorded council to check individual passages
in supported Chat Completions, Claude Messages and OpenAI Responses requests.
The report labels each sampled grant
matched, changed, absent from the recognized passage list, or ambiguous due
to a repeated entry ID. A match or change includes its one-based position in
that request. It checks up to 24 grants per exchange and accepts buffered bodies
up to 1 MiB. Incomplete or unsupported bodies get an unavailable outcome.
The report also counts wire passages whose IDs are outside the complete set of
admitted grants and shows their first 24 wire positions. This can flag a
substitution even when the request has the expected passage count. The check
also runs when the participant has zero grants. A known ID with modified
content is still reported as a changed sampled passage.

In the original workspace, add `--sources` to `wairu trace inputs` or
`/trace inputs`. The report verifies the start and grant coordinates against
the original journal, then labels each sampled passage with its saved path
and revision. It uses the packet from that attempt, including after a source
refresh or checkout edit. For a facilitator it also checks the reported ballot
dispositions against the sealed round and applicable evidence grants. In the
AVUI trace browser, select an attempt and press **F4** for the same local view.
The trace file and shareable export omit these names.
The check records positions and labels without retaining the request body.
HTTP response status and provider outcomes remain separate observations.

The report opens from the trace alone. To recover exact role or source names,
use the indicated start sequence and its opening, revision or source seal in
the original council journal. Keep that journal in the original workspace. Shareable exports
omit the admission pointers and input observations.

<a id="inspect-http-exchanges-for-a-deepseek-attempt"></a>

### Inspect HTTP exchanges for a provider attempt

Add `--trace-http` to a headless lite run or a council with `--trace-file`, or
to a recorded interactive lite run with `--trace-dir`. Choose an attempt number
from `trace show --tree` or use its provider attempt ID.

```sh
wairu -p 'Review the current diff' --trace-file review.jsonl --trace-http
wairu trace http review.jsonl 1 --tree
```

Use `/trace http latest` for the last observed provider attempt in the
conversation's latest capture. Give an attempt number to choose an earlier
one, or use `/trace http FILE ATTEMPT` with an explicit capture. Each SDK retry has
its own HTTP exchange number under the same provider attempt. The report shows
the buffered request size before transport, the HTTP status, observed response
bytes and whether the HTTP reader reached end of body. It keeps a captured
prefix visible when an interrupted attempt has no terminal observation.

`trace show FILE --tree` and `swarm timeline BATCH --tree` show a known
connection or timeout diagnosis on the affected route, including one
followed by a successful retry. Use the HTTP exchange to see whether
response headers arrived and whether the body completed.

The OpenAI adapter records Chat Completions and Responses over the SDK and
direct HTTP transports. OpenRouter Chat Completions works with the
OpenAI-compatible SDK, direct HTTP and the native OpenRouter SDK. DeepSeek and
Kimi record native Chat Completions. Kimi parameter negotiation appears as
separate HTTP exchanges under the same provider attempt. Other paths still
provide semantic traces with their HTTP coverage marked unavailable or unsupported.

The private trace shows the endpoint family, byte counts, timings, keyed body
fingerprints, and a fixed response content coding category when observed. A new
run uses a new key, so fingerprint comparisons are confined to that recording.
Shareable reports keep anonymous exchange phases and outcomes.

Add `--trace-context` alongside `--trace-http` to compare the tools Wairu
gave llmcore with the tools in each observed coding request. The HTTP view
shows the offered and sent counts, function parameter changes, missing or
duplicated functions, and positions of additional declarations. A
tools-disabled summary can be checked for zero sent declarations. The trace
keeps built-in names and positions, with custom names hidden. This comparison
works without retaining the request body.

<a id="retain-private-deepseek-http-bodies"></a>

### Retain private HTTP bodies

Use `--trace-http-bodies MINUTES` with `--trace-file` on a headless lite run or
council, or with `--trace-dir` for the parent of a recorded interactive lite
run. Use `--trace-worker-http-bodies MINUTES` with `--trace-dir` on `run` or
`acp` for recorded swarm workers. Use the worker option with
`--worker-trace-dir` on `workflow run`, `workflow schedule worker`, or
`daemon start --workflow-schedules` for workflow reviewers. The selected
capture enables HTTP metadata and retains supported bodies for 1 to 1,440
minutes from its opening. Bodies can contain exact prompts and tool data.

```sh
wairu -p 'Review the diff' --trace-file review.jsonl --trace-http-bodies 30
wairu run --record-turns --trace-dir ./private-traces --trace-worker-http-bodies 30
wairu trace body review.jsonl 1 1 --direction request
wairu trace body review.jsonl 1 1 --direction response --offset 0 --limit 8192 --output response.part
wairu trace prune-bodies
```

The two numbers select a provider attempt and the exchange under that attempt.
Run the body command from the original workspace against the original private
trace. Without `--output`, it reports retention state and sizes. With `--output`,
it creates a new mode-0600 file for a verified range of at most 16 KiB. That
copy has its own lifetime. `/trace body FILE ATTEMPT EXCHANGE DIRECTION`
reports body status in either composer.

In AVUI, open `/trace browse FILE` or `/trace follow FILE`, highlight an attempt,
and press F9 to read text from its private retained request. F9 starts with the
latest observed exchange and cycles through earlier ones. Esc returns to the
attempt detail. The preview shows message roles and bounded text excerpts.
Tool arguments, schemas, and media payloads are excluded. The view clears on
expiry or when you leave it, and it keeps the active approval in place.

For a worker, use the capture file and provider-attempt number shown in the
swarm timeline. An adopted reply points to the original capture and its
expiration time. A new provider request during recovery has its own capture.

A `raw_stream` response range preserves bytes before content decoding. For
example, a complete gzip response can be reconstructed from consecutive ranges
and decompressed afterward. A `buffered` response reports the bytes the HTTP
client had already materialized. Its coding label describes the response
header observed alongside it.

Wairu seals a body after its observed terminal condition. An interrupted stream
can leave its earlier request retained and its response unsealed. A close,
failure or capture gap can produce a verified response prefix. Local seals use
lossless compression when it saves space. `trace body` still verifies and reads
the original bytes, including any provider content encoding. One capture can
store up to 8 MiB of encoded payload. One direction can retain up to 1 MiB of
original bytes, and the capture can seal up to 256 directions. Expiry blocks
new reads.
Body retention starts a local cleanup process for the private store. It can
outlive the capture host and reclaims expired bodies as soon as their writers
release the capture lease. `trace prune-bodies` also performs an immediate
sweep of the current workspace. Normal traces, portable reports, approvals,
tool results and spending records have their own lifetimes. After a system
restart, a body-enabled capture starts the helper again.

### Audit retention for a capture

```sh
wairu trace retention capture.jsonl --tree
wairu trace retention capture.jsonl 2 --tree
```

Run in the original workspace. Use `/trace retention FILE [ATTEMPT]` in
either composer. A single audit reads the observed exchanges, verifies the
store binding and checks each retained body's checksum. It reports complete,
prefix, unsealed, missing and corrupt directions, along with the body
writer's observed lease status. A direction may still be publishing when
the writer is active. Select an attempt to inspect beyond the first 128
directions.

The audit lists original byte counts and whether each sealed body agrees with
the transport's recorded length and terminal state. New captures report a
`run limit` gap when the capture fills its disk allowance and `pending limit`
when outstanding bodies fill the writer's memory allowance. Use `trace prompt`
for private request text or `trace body` for byte ranges.

### Compare two retained wire requests

Use the attempt and exchange numbers from `trace http` or `trace find`.
Run from the workspace that retained the requests.

```sh
wairu trace wire-diff capture.jsonl 2.1 3.1 --tree
wairu trace wire-diff before.jsonl 2.1 1.1 --against resumed.jsonl --tree
```

In either composer, use `/trace wire-diff` with the same selectors. The
report shows byte equality and component size changes, changed request field names,
ordered message and tool schema ranges, and continuity of native tool
declarations and results. It requires two complete retained requests.
Use `trace prompt FILE ATTEMPT EXCHANGE` to read a selected request's text.

### Measure the size of a retained wire request

```sh
wairu trace wire-size capture.jsonl 2.1 --tree
```

Use `/trace wire-size FILE ATTEMPT.EXCHANGE` from either composer. The
report breaks down the exact serialized request bytes by field and message
role. It measures tool schemas, native calls, tool results and reasoning
where those fields are present. JSON output is the CLI default. The request
must be complete and match the transport byte count. The output contains
sizes, counts and fixed labels.

### Inspect the tools in one retained request

Select a request with the attempt and exchange numbers from `trace http`,
`trace find`, or the watch. Run from the workspace that retained the request.

```sh
wairu trace wire-tools capture.jsonl 2.1 --tree
```

Use `/trace wire-tools FILE ATTEMPT.EXCHANGE` in either composer. The private
view lists the advertised tools in request order, including extension tool
names. It shows where each native call and its result occur in the wire
messages, keyed by the provider call ID. Duplicate IDs, missing counterparts,
and results before their calls get separate states. The view shows names,
IDs and positions. Use the private body inspector when you need payload bytes.
Request retention, expiry and workspace checks apply to every read.

### Inspect one retained provider response

```sh
wairu trace wire-response capture.jsonl 2.1 --tree
```

Use `/trace wire-response FILE ATTEMPT.EXCHANGE` in AVUI or the plain REPL.
For Chat Completions JSON and SSE, see the HTTP status, finish reasons,
visible and reasoning byte counts, usage frames and proposed tool calls.
Streamed calls show which frames carried their fragments and whether
the assembled arguments form a JSON object. An SSE finish reason and a
`[DONE]` marker are separate observations. The report describes the
provider's response.

For OpenAI Responses JSON and SSE, the same command shows the response
status, a reported incomplete reason, and output items. It counts text,
refusal and reasoning-summary bytes and checks function argument syntax.
A complete terminal snapshot supplies the final counts. An interrupted
stream shows the complete events and deltas present in its retained prefix.

For a private OpenRouter Chat Completions capture, check whether one HTTP
exchange has a verified generation ID before querying its accounting record.

```sh
wairu trace generation capture.jsonl 2.1 --tree
wairu --config PROFILE trace generation capture.jsonl 2.1 openrouter --tree
```

`/trace generation FILE ATTEMPT.EXCHANGE` is also available locally in AVUI
and the plain REPL. Adding the recorded provider instance in the shell runs
one explicit lookup at the official OpenRouter API with the selected
profile's credential. The report keeps the provider fee and native tokens
separate from the local attempt outcome. An unsealed or expired response, or
one with no complete frame carrying an ID, produces no accounting request.
A verified compressed prefix can supply the ID from its complete frames.

The response view counts leading JSON whitespace and SSE comment lines.
When the retained body matches cumulative HTTP observations, the view
brackets arrival relative to the HTTP request. Buffered replies show the
first JSON byte. SSE replies show the first complete data event, assistant
payload and text delta when present. Wider brackets reflect the spacing
between transport samples.

Add `--host` to link the selected route to its recorded model attempt in
the current workspace. The view includes a group rejection or the
admitted calls with their approval, effect and result receipts. It
identifies the selected route's outcome alongside the host attempt's
outcome. A host attempt can contain multiple HTTP exchanges, including
provider retries.

```sh
wairu trace wire-response capture.jsonl 2.1 --host --tree
```

Retained replies support identity, gzip and deflate encodings. A sealed
SSE prefix shows only complete observed events and is labeled as a prefix.
If the transport stopped before the gzip or deflate trailer arrived,
the view can still show the complete events that decoded before the cut.
The report shows known tool names and counts. Text, argument values,
private tool names and call IDs stay in the retained body.

### Export a shareable trace

```sh
wairu trace export run.jsonl --profile shareable --output portable.jsonl
wairu trace show portable.jsonl --tree
```

The export is a new local file. It retains event order, step and seat positions,
route order, observed outcomes and HTTP status, and capture gaps. It replaces
private request and attempt IDs with numbers scoped to the export. Provider and
tool names, paths, ledger and journal IDs, timestamps, token counts, context
fingerprints and payloads stay outside the shareable profile.

`wairu trace show` verifies the report checksum and opens it by itself. In
AVUI or the classic terminal, use `/trace portable.jsonl`. An interrupted
recording can be exported. A missing terminal event stays unconfirmed, and the
report labels request and response evidence at their observed boundaries.
Keep the private trace when you need `trace diff` or journal correlation.

### Run the AVUI terminal preview

Install the wheel built from the local AVUI checkout into the Python environment
that runs Wairu, then select the backend explicitly.

```sh
python -m pip install /av/repos/avui/python/dist/avui-0.0.0-py3-none-any.whl
wairu run --tui-backend avui --engine lite
```

Enter sends a message. The transcript displays streamed replies, tool activity
and approval details. Type the displayed `/allow ID` or `/deny ID` to decide the
pending request. In a recorded conversation the number stays with that exact
offer across restarts. A new preview gets a fresh number, and automatically
resolved offers can leave gaps. Native program reviews show the workflow's
approval ID. Alt+R opens the exact review for either kind of offer. Use
`/cancel` during a turn and `/quit` to leave.

In a recorded Lite conversation, `/quit` gives an already visible
tools-disabled reply up to two seconds to settle. A second `/quit`
exits immediately. Use `/quit --after-turn` to wait for the active
turn, including tool work. Set
`[wairu.interactive].quit_reply_grace_seconds` to change the short
wait, or set it to `0` for immediate `/quit`.

The preview uses the existing Wairu session, permissions and slash commands. The AVUI
checkout's wheel currently carries version 0.0.0. The tested consumer used Python 3.12.

In AVUI, the slash menu completes flags and locally available preset names for
`/swarm launch` and `/council run`. Complete a provider-qualified route in
`/swarm launch --model` or `/council run --seat reviewer=`, then type `?effort=`
to browse supported effort levels for that route. Tab inserts the selection and
preserves earlier arguments in the draft.

## Council decisions and evidence

### Consult a model council

Supply a question file, alternatives and named seats. Each seat is
`NAME=INSTANCE:MODEL`, optionally with `?effort=LEVEL`, or `NAME=pool:NAME`.
Replace the example routes with provider instances and exact model IDs
configured in your llmcore installation. Model IDs can contain slashes.

```sh
wairu council run --question-file migration.md --option expand-first --option cutover \
    --seat analyst=INSTANCE_A:MODEL_A --seat reviewer=INSTANCE_B:MODEL_B
```

Later examples use the older `INSTANCE/MODEL` seat spelling, which still works
for configured instances.

Each seat gets the same brief in an independent ephemeral conversation. The JSON
memo retains every seat, rationale, objection, verification proposal and available
token counts. A recommendation requires a majority of the whole roster and support
from at least two distinct routes and two distinct provider-qualified model identities.
When two aliases on one provider report the same model ID, both votes remain in the
memo and count as one model identity. The per-option support record lists seats
whose identity comes only from the resolved route. Ties remain unresolved.
The default requests one advisory round. `--max-rounds 2` or `3` gives every seat
the same sealed ballots from the preceding round. Provider charges apply per call.

For scripts, add `--require-recommendation` to `council run`. The command
prints its memo and exits 1 when the outcome is unresolved, incomplete,
or still awaiting an owner decision. A completed recommendation exits 0.
Roster previews also exit 0. Apply the same check to an existing Council
with `council show ID --require-recommendation`, which reads the saved result
offline. `resume`, `review` and `retry-ballots` accept the same option.
Set `require_recommendation = true` under `[wairu.council]` for these commands
to use the check by default. `--allow-unresolved` selects their standard
status for one invocation.

Concurrent rounds allow three voting requests in flight by default. Set
`max_parallel` under `[wairu.council]` in your profile, or pass
`--max-parallel N` for one run. Wairu binds that limit to the previewed
roster and saves it for resumed rounds. Fixed and facilitator-ordered
rounds send votes one at a time. The provider or a shared route quota can
apply a lower concurrency limit.

Each seat and facilitator gets an independent, scoped model request. The
default answer allowance is 15,000 tokens. Set `[wairu.council]`
`max_output_tokens`, `reasoning_tokens`, `count_reasoning_tokens`, and
`context_preflight` in your profile. Override them on a single run with
`--max-output-tokens`, `--reasoning-tokens`, `--count-reasoning-tokens` or
`--separate-reasoning-tokens`, and `--context-preflight` or
`--no-context-preflight`. The Python council API accepts the same values as
keyword arguments.

By default, an adapter with a native thinking limit receives a separate
4,096-token reasoning allowance. Adapters with a shared generation limit use
the answer allowance for both kinds of tokens. The roster preview shows the
mode and requested limits for each seat. A smaller model limit or remaining
context window reduces the separate reasoning allowance first. Set
`[wairu.council] output_budget_fit = "proportional"` or use
`--output-budget-fit proportional` to reduce both allowances by the same
ratio. The default `answer_first` is also available as a per-run override.
When the configured vLLM endpoint exposes its tokenizer, Wairu fits the limit
against the seat's measured prompt and sends the fitted thinking budget.
If measurement exceeds the provider instance's
`rendered_chat_tokenizer_timeout_ms` deadline, Wairu uses local estimates
when the full brief and instructions fit. The default is 5,000 ms.
Council also stops remote tokenizer measurement after the first quarter of
the seat's allotted time. Set `[wairu.council] tokenizer_seat_time_fraction`
to a number from zero up to one (exclusive). Zero skips serving measurement.
New recorded Councils keep the value on resume. The Python API accepts the
same setting. A tokenizer cutoff or skip appears in the private memo, watch,
timeline and `request_context.tokenizer_preflight` on the JSON seat receipt.
For direct seats without a spending guard, Wairu uses the fitted total as
llmcore's context reserve and keeps the complete persona instructions and
brief together. Set `reserve_output_context = false` under `[wairu.council]`
to use the ordinary llmcore reserve. The Python API accepts the same switch.

If the serving window shrinks after preflight, a direct seat can fit its
generation reserve again after llmcore confirms the request stayed local.
The seat keeps its original brief, role instructions, route, and ballot
schema. The private memo, watch, and timeline show the old and new
reserves. Set `[wairu.council] refit_output_on_context_refusal = false` to
disable the automatic adjustment for new Councils.

The workspace completion cap covers answer and reasoning tokens together. On
routes with a native thinking limit, Wairu reserves the answer allowance first
and gives reasoning the remaining room. Saved councils retain the admitted
generation policy when continued.

Each Council request shares 8,192 UTF-8 bytes of eligible ballot
explanations across its ballot rosters. In an ordered round with
`--knowledge latest`, the previous round's ballots and earlier votes
from the current round draw from the same allowance. The question,
evidence, choices and tallies keep their full space. Set
`--shared-ballot-budget-bytes N` for one run or set
`shared_ballot_budget_bytes = N` under `[wairu.council]`. Zero disables the
shared allowance. The per-explanation limits for prior, same-round
and facilitator excerpts still apply.

Excerpts report how many bytes were omitted. The saved memo keeps
the complete ballots.

Voters also receive the recorded count of choices and non-vote outcomes
in their visible prior ballots. Set `include_prior_ballot_tally = false`
under `[wairu.council]` to disable those counts for new Councils.

`--seat-timeout` bounds each Council seat per round. A provider transport
has its own timeout. For a vLLM route that needs more time, set `timeout`
under `[providers.INSTANCE]` in the selected profile as well as choosing
the seat deadline. A seat deadline can produce `timed_out`. An earlier
provider timeout can appear as a failed ballot with `transport_timeout`
in its provider diagnostics. The recorded memo keeps both outcomes.

Add `--hold-read-timeouts` to a standalone concurrent Lite Council without
a shared budget to keep the round open after a buffered provider read
timeout. Wairu records the Council and keeps any completed votes. Use
`wairu council show ID` to get `through_seq` and the affected request's
`started_seq`. Pass those values to the retry command.

```sh
wairu council resume ID --retry-unknown-at CURSOR --retry-request STARTED_SEQ
```

For a pinned route with per-request read-timeout support, add
`--retry-read-timeout SECONDS` to that command. Wairu records the override
before dispatch and sends one HTTP request with the original model,
prompt and output options. The seat deadline still applies. If the
process stops after authorization, `council show` displays the saved
command. The provider may charge for both attempts.

In AVUI, enter `/council resume ID` to open the pending requests.
Choose **Extend HTTP read timeout** for the affected seat. Enter the
seconds to prepare the command in chat, then press Enter to send it.
Esc returns to the request list. An already authorized retry shows its
saved timeout and offers the original command.

Set `hold_read_timeouts = true`
under `[wairu.council]` to enable it for eligible Councils in that profile.
Use `--seal-read-timeouts` to disable it for a new run.

For a closed unresolved first round, retry failed seats in a linked Council.
The original question, roles, options, evidence grants and quorum carry
forward. Completed votes stay on their original receipts. This command
applies to concurrent Lite Councils without a shared budget. For a Council
started in a recorded conversation, use `/council retry-ballots` in that
conversation. Classic and NEXT also accept the slash command for standalone
Councils in the current workspace.

```sh
wairu council retry-ballots ID --replace 'reviewer=openrouter:ORG/MODEL?effort=none' --preview
wairu council retry-ballots ID --replace 'reviewer=openrouter:ORG/MODEL?effort=none' --separate-reasoning-tokens
```

In either terminal, start with the preview. Substitute the reported child
ID for `CHILD_ID` before sending the second command.

```text
/council retry-ballots ID --replace 'reviewer=openrouter:ORG/MODEL?effort=none' --preview
/council retry-ballots ID --replace 'reviewer=openrouter:ORG/MODEL?effort=none' --expect-retry CHILD_ID
```

Repeat `--replace` to select multiple failed, timed-out or invalid seats.
`--seat-timeout`, `--max-output-tokens`, `--reasoning-tokens` and the
reasoning-count switch apply to the new requests. Preview makes no model
calls. `--expect-retry` refuses a different child plan before dispatch.
Repeating the same accepted command reopens its saved result. For an
interrupted retry, `/council resume CHILD_ID` reads the recorded state.
An unconfirmed model request still requires explicit resend approval.

The retry inherits the original Council's feedback settings. A replacement
can receive a correction for an output cutoff, budget overrun, ballot size
limit or rejected citation. The preview shows each diagnostic and its seat.
Use `--prior-output-feedback` or `--prior-citation-feedback` to enable a
setting for this retry. The corresponding `--no-` flags disable it. Run
`/council show CHILD_ID` in Classic or NEXT to see the original seal.
A command run before feedback support still reopens its saved child.
Pass a feedback flag explicitly to preview the corresponding new plan.

The default `[wairu.council] structured_ballots = "auto"` uses a JSON
Schema for each direct voting route that declares native support. A mixed
roster can also contain prompt-formatted seats, including pool routes and
managed provider quotes. `--preview-roster` reports the selected seats.
Set `true` or use `--structured-ballots` to require schema support on every
seat. Set `false` or use `--prompt-ballots` for prompt formatting throughout.
Wairu validates each ballot and source citation before counting it.
The facilitator keeps its separate reply format.

For a Council with source grants, `--line-citations` displays numbered
rows within each admitted passage. A seat cites the passage ID and row.
Wairu resolves the original UTF-8 bytes and records their range and digest. The option
works with either ballot format. Use `[wairu.council] line_citations = true`
for a profile default, or `--quote-citations` to select quotes for a run.
Structured numbered ballots constrain each citation to a nonblank row in the
named passage granted to that seat. Set `constrain_line_citations = false`
under `[wairu.council]` for a decoder that needs the general line schema.
When a native numbered ballot requires citations and every schema field is
required, Wairu requests strict decoding. Set `strict_numbered_ballots = false`
under `[wairu.council]` to use non-strict decoding on new Councils.

When another round is already scheduled, a seat whose citation was rejected
gets private correction guidance if its source grants still match. The
guidance identifies the issue without quoting the rejected response.
The previous ballot stays invalid. Set `include_prior_citation_feedback = false`
under `[wairu.council]` or use `--no-prior-citation-feedback` for a single run.

To let the primary assistant consult an existing preset during ordinary
chat, enter `/council tool on PRESET --budget ID`. In Darwin, enable
`repl_record_turns = true` under `[wairu.darwin]` before starting the
session. Wairu previews and pins the
roster before exposing `agent_council`. The assistant supplies a focused
decision question and alternatives. Its tool arguments cannot change the
preset, model destinations, or budget. Wairu asks before each consultation
unless the owner adds `--automatic` to that enable command. The tool belongs
to this conversation and does not appear in worker tool catalogs.

The `[wairu.coordination]` profile controls the grant's lifetime, number of
consultations, model requests per consultation, and seat timeout. Use
`/council tool` to see the remaining calls and `/council tool off` to revoke
the grant. It applies to ordinary execution turns in this live conversation.
The tool returns a bounded decision memo. Open the recorded details with
`/council show ID` or use the explicit Council commands directly.

If recorded Darwin stops after saving a Council launch, `/recovery` shows
the child ID. Use `/council resume ID` for an unfinished Council, then
`/resume-turn` to carry the sealed result into the original turn. If the memo
is already sealed, `/resume-turn` can recover its advice directly.

For open-ended advice, enable `/council tool on PRESET --budget ID --consultation`
in a recorded conversation. Set `[wairu.coordination] council_tool_mode =
"consultation"` in a profile to use that mode for both interactive and headless
grants. The tool accepts a question and named deliverables such as `failure
hypotheses` and `validation checks`. Each seat contributes a finding, an
uncertainty, an objection and a concrete verification step for each deliverable.
If the seat cites the brief, Wairu checks that its quote occurs in the original
question. The result identifies which seats returned valid findings. Subsequent
rounds see the previous round's bounded, attributed findings. Use an
independent or previous-round preset without a facilitator or quorum.

To give private seats exact committed excerpts, use `--cite` once per range.
Seat names must match the preset. An omitted `--source-ref` uses the
profile's `council_tool_source_ref`, initially `HEAD`.

```text
/council tool on release --budget ID --consultation --cite analyst=tests/test_recovery.py:145-151 --cite verifier=tests/test_recovery.py:137-140 --source-ref HEAD
```

For headless Lite, configure the same ranges in
`[wairu.coordination] council_tool_citations`. Set
`council_tool_source_bytes` to change the packet allowance. Wairu pins the
commit at admission and verifies the citations returned by each seat. A
seat can receive a prior finding when it has access to all source passages
granted to that finding's author. The private memo identifies the commit,
file, absolute line and verified UTF-8 byte range.

To give a private seat a result from a Swarm worker's keyword search, use
the batch, worker turn and result sequence shown by `wairu swarm timeline`.

```text
/council tool on release --budget ID --consultation --cite-receipt 'analyst=swarm:BATCH/TURN/RESULT#1'
```

Use `[wairu.coordination] council_tool_search_receipts` for the same selectors
in a headless profile. A selector can also name a portable search receipt
as `SEAT=PATH#RANK`. Choose a preset's seat names and a consistent source
scope for the grant. Wairu verifies the selected workspace revisions and
pins the ranked passages before the assistant calls Council. The result
reports each seat's granted ranks and the file revision for each cited range.

#### Grant a Swarm file read to a private Council seat

Open `/council reads BATCH` in the recorded conversation that launched
the Swarm. Use the confirmed read's ID or its `#SEQUENCE` to name the
passage in the private consultation grant.

```text
/council tool on release --budget ID --consultation --cite-read 'analyst=BATCH/#SEQUENCE'
```

The Council checks that the selected Git bytes match the worker's
displayed lines. Use `--source-ref REF` to select a revision, or
`--source-workspace` to match the current working file, including
uncommitted edits. Repeat `--cite-read` for each seat and receipt.
The approval shows the read's batch, worker, generation and ID.
The Council can cite the pinned bytes after the working file changes.

For headless private Councils, set `council_tool_read_receipts` in
`[wairu.coordination]` to selectors from an operator Swarm in the
workspace. Set `council_tool_source_workspace = true` for working-tree
verification.

#### Grant an archived research passage

To give a private seat an archived web passage or finding, open the result
from `wairu swarm timeline` with `wairu swarm receipt BATCH TURN RESULT`.
Use its Council selector and replace `SEAT` with the selected seat when
you enable the consultation.

```text
/council tool on release --budget ID --consultation --cite-receipt 'analyst=research:BATCH/TURN/RESULT' --cite 'verifier=tests/test_recovery.py:137-140'
```

For headless Lite, list the same `SEAT=research:BATCH/TURN/RESULT` selectors
in `[wairu.coordination] council_tool_research_receipts` and select the
consultation preset and budget for the turn. The web grants can accompany
committed ranges or ranked workspace receipts. Wairu verifies the archive at
admission and pins its exact bytes in the parent turn. The model can ask for
findings using the granted sources. The owner chooses the actual receipts.
Web citations refer to a numbered line and UTF-8 bytes within the admitted
passage. The memo identifies the original snapshot and extraction.

For a `research_read` or `research_read_claim` that the assistant ran
directly in the recorded Lite conversation, use
`/tools receipt RESULT --turn TURN` to copy the
conversation selector. Grant it within that conversation.

```text
/council tool on release --budget ID --consultation --cite-receipt 'analyst=research:session/TURN/RESULT'
```

Wairu checks that the tool result came from this workspace and conversation,
then verifies it in the conversation's archive. Approval and recovery use
the packet pinned when you enabled the tool. To use archive evidence in a
separate operator poll, select a new grant from an operator Swarm receipt.

If the assistant delegated research with `agent_swarm`, run
`/swarm research-findings BATCH` in that recorded Lite conversation.
Choose a checked result from the list and copy its private Council
selector. `--member N` filters by worker and `--json` returns the receipt
coordinates for scripts. Wairu verifies the original parent call and the
worker result before granting the complete finding to the selected seat.

```text
/council tool on release --budget ID --consultation --cite-receipt 'analyst=research:session/BATCH/TURN/RESULT'
```

The worker receipt remains scoped to the conversation that launched
the Swarm. The seat sees the admitted excerpts and their provenance.
Wairu keeps the private batch, turn and result coordinates in the journal.

To give a private Council seat a settled exchange from the same
conversation, use `/history find PHRASE` to locate it and `/history read
TURN` to copy its Council source selector.

```text
/council tool on release --budget ID --consultation --cite-dialogue 'analyst=TURN@CLOSING_SEQUENCE'
```

Repeat the flag for each seat and exchange. The selected seats see the
saved questions and answers as numbered evidence. A finding cites the
exact turn, closing sequence and excerpt line. The grant keeps those
bytes for Council recovery. A profile can set the same selectors under
`[wairu.coordination].council_tool_dialogue_receipts`.

For a long exchange, read only the lines you need and copy the selector
printed above them. The numbers include the `User` and `Assistant`
headings and the blank line between the two messages.

```text
/history read TURN --lines 5-12
/council tool on release --budget ID --consultation --cite-dialogue 'analyst=TURN@CLOSING_SEQUENCE:5-12'
```

Scripts can read the same range as JSON with
`wairu turn dialogue CONVERSATION --turn TURN --lines 5-12`. An excerpt
citation includes the original exchange line alongside its local line
and byte offsets.

Use `--cite-dialogue` with `--cite`, `--cite-receipt`, or `--cite-draft`
to compare a saved decision with another source in one Council. Repeat
the seat name to give that seat both sources. Each seat receives only
the evidence named for it.

```text
/council tool on release --budget ID --consultation --cite-dialogue 'analyst=TURN@CLOSING_SEQUENCE:5-12' --cite 'analyst=docs/migration.md:12-19'
```

A completed writer with a passing draft check can also supply the exact
patch to its conversation's private Council. Open `/swarm result BATCH MEMBER`
and copy the verified draft selector from the first page.

```text
/council tool on release --budget ID --consultation --cite-draft 'analyst=BATCH/MEMBER@GENERATION#RESULT'
```

Repeat `--cite-draft` with another seat name to grant that seat the same
patch. The selected seats receive the saved patch and verifier result.
Their citations use the patch's numbered lines. The patch is read from
the retained Git snapshot at grant time. The recorded grant keeps the
same evidence through Council recovery, even after later checkout edits.
The source byte allowance applies. Use a dedicated grant for the patch
and use `--require-source-citations` when every seat receives it.

Repeat `--draft-path SEAT=PATH` to grant specific changed file patches
to that seat. Each named seat needs its own `--cite-draft` for the
same result. Add `--repair-only` to compare from the verified failed
snapshot to the passing draft. For saved profiles, use
`council_tool_draft_paths` and `council_tool_draft_repair_only` under
`[wairu.coordination]`. Council's approval and private memo identify
each seat's patch. Later rounds respect the same source grants when
sharing findings across seats.

Add `--cite SEAT=PATH:FIRST-LAST` to include supporting file lines from
the passing draft. A seat can receive just a supporting passage. Patch
citations use patch-local line numbers, and file citations also show
the original file line. The passing draft supplies the revision for
the entire grant.

Add `--require-source-citations` to `/council tool on` to require one
verified line citation per finding. In a headless or interactive profile, set
`[wairu.coordination] council_tool_require_source_citations = true`.
Each seat needs at least one citable line in its granted evidence.
Ask for deliverables those passages can support. Wairu
rejects a seat's reply if any requested finding lacks a valid citation, and
the other seats can still deliver. Recovery keeps the original policy.
By default, a consultation can also return uncited hypotheses.

For seats that use prompt-only replies, set
`[wairu.coordination] council_tool_prompt_finding_words = 20` to add an
exact JSON example and ask for short finding fields. This applies when
citations are required. The word count guides the model, and the existing
host validation still applies. With this guidance enabled, Wairu can
remove one redundant closing brace from an otherwise valid reply. The
saved seat record keeps the original reply and records the correction.
Set the word count to `0` to use the standard prompt.

Add `--parent-evidence-bytes 4096` to `/council tool on` to return
source excerpts with cited findings. The headless and interactive
profile equivalent is `[wairu.coordination] council_tool_parent_evidence_bytes`.
The default is `0`. Each excerpt stays inside its admitted seat range.
Set `council_tool_parent_evidence_context_lines` to control the
surrounding lines on each side. The default is one. The cap counts
UTF-8 excerpt text, and Wairu reuses an excerpt when multiple findings
cite the same line. The cited line alone may fit when its surrounding
context does not. The result reports omitted excerpts.

The assistant receives each seat's final outcome and the ranges it was
granted. A timeout and a returned answer with an invalid citation have
different outcomes. When the final round has no verified citation for
a seat and deliverable, Wairu can include that seat's most recent cited
finding, labeled with its original round. The existing
`council_tool_max_findings` limit applies to the combined result.
New grants fill that allowance with verified citations to distinct
ranges first, then other cited findings, then uncited findings. The
parent result counts citations, ranges and uncited findings that fit or
were omitted. Set `council_tool_source_projection = "source-coverage-v1"`
to select seat order first for a new grant. A resumed turn uses the
projection and limit saved with its original grant.

Later rounds can also receive the latest verified finding for each seat
and deliverable from an earlier sealed round. A seat sees only findings
whose author's source grants it can read. Each carried finding keeps its
original round. Set `council_tool_retain_verified_findings = false` under
`[wairu.coordination]` to use only the immediately preceding round for a
new grant.

Use `wairu council timeline ID --tree` to follow each selected earlier
finding to its source seat result and round seal. `wairu council watch
ID --once --json` shows the same links for the current round. These
receipts describe the prepared brief. Use the request outcome to check
whether the seat returned. Set `council_tool_record_prior_findings =
false` to disable these receipts for a new grant.

`wairu council memo ID` exports the private findings by round. The existing
admission limits control deliverable count, field size and how many findings
reach the parent. `structured_ballots = true` under `[wairu.council]` requests
the corresponding JSON schema from a compatible provider.

In recorded Lite turns without tool hooks, `wairu run --resume-turn TURN_ID`
restores a pending Council approval with its original question, budget, and
roster. Approve it to start that Council, or deny it to return the denial to
the parent. Recovery also delivers a memo that the Council sealed before
Wairu exited, using its original Council ID and recorded model attempts.

For a Council that started and still needs work, Wairu reports the child ID
and waits. Use `/council show ID` to see the saved
seat receipts. In the original conversation, `/council resume ID` finishes the
admitted brief using the same roster and budget. Seats with saved results are
reused. Retrying a seat with an unconfirmed outcome requires authorization at
its observed journal cursor. When the memo is ready, `/resume-turn` delivers
it to the original tool call.

If Wairu exited after recording the approved call and before opening its
Council, `/council resume ID` uses the saved preset, token settings and seat
timeout. It checks the original budget for prior attempts before opening the
child. The conversation needs an explicit resume command for this case.

If the approval committed before the effect receipt, resume the parent first.
Wairu restores the child ID from that approval and shows the continuation
command. This step makes zero Council requests. Run the displayed command to
start the original child, then resume the parent again for the result.

For a headless Lite turn, select the Council and its workspace budget on the command line.

```sh
wairu --print 'Consult the release Council about this decision.' \
  --council-preset release --council-budget "$budget" --allowed-tools agent_council
```

`--council-preset` enables recording for this turn. The usual headless tool
approval rules apply. Use `--budget` to share the parent's budget on a supported
parent route, or set `--council-budget` to meter the Council separately. The
opening context preview shows the eligible tool without sending a model request.
If the child has sealed its memo, `--resume-turn TURN_ID` with the original
approval settings feeds that memo into the waiting headless turn. New recorded
Lite turns can use the consultations left in the original grant before its
recorded expiry. The preset, budget, and `council_tool_calls` limit stay bound
to the turn. A consultation that started already uses one slot.

Use `--engine darwin` with the same preset and a dedicated
`--council-budget` to consult from a recorded Darwin turn. Add `--swarm`
and allow both tools with `--allowed-tools agent_swarm,agent_council`
when the assistant needs independent review before consulting.
After an interruption, run `wairu turn recovery TURN_ID` from the
original workspace. Its command resumes an unfinished Council under
its original budget and brief. When the Council is sealed, run
`wairu --resume-turn TURN_ID` to deliver its memo to the original call.
Use the recorded journal cursor to review any unconfirmed seat request.

Add `--trace-file review.jsonl --trace-council` to capture each private
Council started by the turn. Wairu writes one private file per child in
`review.jsonl.councils/`. The child capture follows the parent flags for
context comparison and HTTP metadata. HTTP body retention applies only to
the parent when set on this launch. Inspect the indexed child capture with
`wairu council timeline COUNCIL_ID --recorded-captures`. Use
`--swarm --trace-workers` on the same launch to capture any Swarm work
separately. Set the parent Council trace flags on a Lite or Darwin resume to
capture a Council subsequently launched by that resumed turn.

For consultations with committed source passages, use the following profile
options on a route that supports native JSON Schema:

```toml
[wairu.council]
structured_ballots = true
constrain_finding_lines = true
constrain_question_quotes = true
```

Each finding may cite one exact nonblank row from the passage supplied to
its seat. The model uses the passage-local row number Wairu displays. Wairu
verifies the citation and resolves it to the original file line. A seat may
also return an uncited finding when its sources do not support a citation.
With `constrain_question_quotes`, the separate question quote can be empty,
the literal question if it fits, or one of its sentences or lines that fits
the configured finding field limit. Source excerpts use the citation field.

For an unfinished headless child, use the Council ID and parent turn ID from
the recovery message. Run both commands from the original workspace with
the original configuration profile.

```sh
wairu council resume COUNCIL_ID --parent-turn TURN_ID
wairu --resume-turn TURN_ID --allowed-tools agent_council
```

The Council command resumes the already approved effect, including a child
whose journal had yet to open. It keeps the brief, roster and budget and
reuses settled votes. For an unconfirmed seat request, inspect
`wairu council show COUNCIL_ID` and explicitly authorize a retry at the
reported cursor with `--retry-unknown-at`. Reuse the parent turn's original
route and approval options for the second command.

To ask one model to facilitate the discussion, add a second round and give the
facilitator an exact route. This also works from a running classic or AVUI session.

```text
/council run --question "Which migration should we ship?" --option expand-first --option cutover --seat analyst=providerA/modelA --seat reviewer=providerB/modelB --max-rounds 2 --facilitator providerC/modelC --record
```

The facilitator reads the sealed ballots and can address one question to each
seat. The recipient gets the question and the original ballot passage. Every
seat votes independently and the memo preserves earlier votes. Two seats and
two rounds use up to five model calls, including the facilitator. A failed
facilitator leaves its outcome in the memo and the next round uses the shared
ballots. Pass `--budget ID` to charge supported routes to one workspace limit.

In AVUI, `/council list` and `/council show COUNCIL_ID` can inspect a recorded
council while the models are responding. The list shows the question, sealed
rounds, and any final recommendation. Use `--session SESSION` to look up the
councils belonging to one Wairu conversation. `/cancel` interrupts the running turn.
A started request with no recorded reply has an unconfirmed outcome. Opening
that record again makes zero model calls. The next chat message uses the
existing parent session.

For a council you consult often, choose **Save roster as preset** from the
custom roster in AVUI. The preset is available in the picker, `/council presets`,
and `wairu council run --preset NAME` under the same configuration profile.
It keeps the ordered seats, roles, routes, effort, round count, facilitator, and
voting settings. Each run asks for its own question, options, evidence, and
budget. Use `/council presets --forget NAME` to remove a locally saved preset.
Recorded councils retain their original preset.
The preset listing and roster preview show the winning configuration
layer for each supplied setting, including individual seat-role
assignments. Council status and `council usage ID` show the layers
recorded when the Council opened. A fresh run uses the current layers.

You can also configure rosters in `~/.config/wairu/config.toml` or the file
given to `wairu --config`. A TOML entry takes precedence over a local preset
with the same name.

```toml
[wairu.council.presets.migration]
revision = 1
seats = ["analyst=providerA/modelA", "reviewer=providerB/modelB"]
max_rounds = 2
facilitator = "providerC/modelC"

[wairu.council.presets.migration.quorum]
minimum_votes = 2
required_seats = ["reviewer"]
minimum_serving_routes = 2
minimum_model_identities = 2
```

```sh
wairu council presets migration
wairu council run --preset migration --question-file migration.md --option expand-first --option cutover --record
```

Use `/council presets migration` in the composer for the same preview.
`--preset NAME@SHA256` requires the exact roster you inspected. The digest covers
the revision, ordered seats, routes, round limit, facilitator and quorum. Wairu resolves
each configured instance before the first vote. With a shared budget it checks
each route’s tariff as well. A recorded memo keeps its preset after you edit or
remove the TOML entry. The preset count covers one invocation per scheduled participant. Owner-authorized
retries can add calls. The spending ledger tracks transport attempts and charges.

A quorum can raise `minimum_votes` above the full roster's majority and require
support from specific voting seats. When omitted, `minimum_votes` defaults to
that majority. Every required seat must cast a valid vote for the same option.
An abstention, dissent or failed request from a required seat leaves the option
unresolved. By default, supporting votes must represent two distinct resolved
routes and two distinct model identities. The two thresholds can be set independently.
For ad hoc councils set `minimum_serving_routes` and `minimum_model_identities`
under `[wairu.council]`. Named presets use their own quorum table.
For an explicit `--seat` roster, use `--min-votes N` to raise the threshold and
repeat `--require-seat NAME` for each reviewer who must agree. Use
`--min-serving-routes N` and `--min-model-identities N` to override the profile
for one run. Each diversity minimum ranges from one to the number of voting
seats. Councils with explicit diversity settings are recorded, and their
opening roster pins the settings across later rounds and restarts.
`--preview-roster` includes the effective quorum in the roster digest.

### Choose a council in AVUI

Press **F3** in the composer to use the current chat draft as a council
question. If this conversation has a closed council, **Reuse last roster**
offers its voters and voting settings. Add options and preview the council
before starting the vote. The draft and its staged attachments stay in chat.

In a custom roster, open **Quorum** to set the vote and diversity thresholds
and mark required seats. **Use this roster** applies the rules to the current decision. **Save
roster as preset** keeps the rules with the named roster.

To ask a council about a swarm finding, open its completed reviewer in
`/tasks` and press `v`. The council picker starts with that exact finding
selected. Choose a roster, enter the question and options, and preview the
council before starting a vote. To include more findings from the same
batch, open **Blind swarm findings** in the brief. If the selected finding
changes before preview, open it again to review the updated result.

Press `v` on an open saved result to use that exact generation, including
older findings reached through `/tasks reviews` or the generation keys.
Cancelling the picker returns you to the same result page. A later retry
can finish while you prepare the council. The picker keeps the result you
opened and carries over the source swarm's budget when it has one.

Start `wairu run --tui-backend avui` and enter `/council` or `/council pick`.
Choose a saved preset or **Build a custom roster**. For each voting seat, choose
a configured provider, choose a text-capable model, choose an effort if
offered, and name the seat. The provider list shows which credentials are
ready. Selecting a provider that needs a key opens hidden entry. Type to
jump to a provider or model by name. Choose **Refresh from provider** to list
live model IDs, or **Enter a model ID** for an exact deployment.
For official OpenRouter routes, **Refresh from provider** also makes newly
listed reasoning levels selectable. The roster preview records a choice that
requires the live listing. Starting the vote checks that level again and asks
for a new selection if the provider has withdrawn it.
Choose **Saved routes** to use a provider, model, and supported effort saved
with `/model save NAME` for a voter or facilitator. The saved provider binding
is checked when you select it and again when you preview the roster.
Custom seats also work when the chat's default provider could not start.
Selecting a seat leaves the chat route in place. A custom roster needs at least
two distinct seat names. For a council with two or more rounds, you can
select a facilitator and pause after each nonfinal round for an owner decision.

To open the custom roster with a round limit and owner pauses already set, use
`/council ask --question "Which rollout?" --option Stage --option Switch --max-rounds 10 --review-between-rounds`.
Add `--finding BATCH:MEMBER@GENERATION#RECEIPT` to carry an exact Swarm result.
The roster still needs preview and confirmation. The profile's
`[wairu.council] max_rounds` setting limits the number of rounds and defaults
to 50. A preset or reused roster supplies its own round limit and must fit
within the active profile's ceiling.

On the command line, use a seat such as
`--seat 'reviewer=deepseek:deepseek-v4-pro?effort=max'`, or a facilitator such as
`--facilitator 'deepseek:deepseek-v4-pro?effort=high'`. Presets use the same
route suffix. The preview and saved council pin each effort. Different effort
settings on the same model do not count as different models in the tally.
New roster previews pin provider destinations on adapters that report a
destination revision. If a pinned instance changes its endpoint, preview
the roster again before starting the council.
Wairu checks the configuration before and after each unbudgeted ballot.
Budgeted ballots check the destination at dispatch through llmcore.

For a deliberative seat, open its **Engine** menu and choose **Darwin**, or
use `--seat 'verifier=lan-qwen4:qwen4?engine=darwin'`. Lite remains the
default and sends one ballot request. A Darwin seat prepares advice from
its own role and evidence, then submits a ballot through the same Council
validator. Structured ballots apply to that final request. The roster
preview shows the maximum provider calls before you launch.

Darwin seats use a pinned direct destination, a recorded Council, and a
workspace budget. A CLI run supplies `--record --budget ID`. Configure the
profile defaults under `[wairu.council]` with `darwin_max_iterations`,
`darwin_max_model_attempts`, and `darwin_planning_mode`. A seat or preset can
override them with `?engine=darwin&iterations=2&attempts=3&planning=first`.
The attempt ceiling across the complete seat includes one additional slot
for the final ballot. The seat timeout covers all phases together. Council
records each phase's route, outcome, and usage. On supported direct routes,
`wairu council resume ID` reuses verified phase replies and continues from
the first unsent phase. If the last phase reached the provider and its
reply could not be verified, inspect `wairu council show ID` and use the
current journal cursor with `--retry-unknown-at CURSOR --retry-request
PHASE_START`. Settled siblings retain their votes. The terminal timeline
links reused phases to their original starts. Set
`[wairu.council].verified_reply_max_bytes` to control reply retention.

If a direct Darwin seat's advice is too long for its ballot, Wairu keeps a
shorter excerpt alongside the complete question, role instructions, evidence
and ballot schema. Use `wairu council timeline ID --tree` to see how many
advice bytes reached the ballot. Set `fit_darwin_advice = false` in
`[wairu.council]` to require the full advice in new Councils.

Set **Voting order** to **fixed** to send requests one at a time. Select a seat
and use **Move seat earlier** or **Move seat later** to change its position.
The CLI equivalent is `--order fixed`, where the order of `--seat` flags is the
voting order. A TOML preset can set `order = "fixed"` and uses its `seats` array
as written. Concurrent voting is the default. In either order, voters see
sealed ballots from the previous round.

With fixed order, set **Ballot visibility** to **earlier voters in this round**
to let later voters respond to eligible ballots as they arrive. The CLI setting
is `--knowledge latest` and the preset field is `knowledge = "latest"`. A later
voter can read another ballot only when it has access to all passages granted
to that ballot's author. The private council timeline links the included or
withheld outcome to the original return receipt.

With two to eight rounds and a configured facilitator, choose **Voting order →
facilitator** to let it order each follow-up. The CLI setting is `--order
facilitator` and a preset uses `order = "facilitator"`. The first round uses the
roster order. Later rounds use the facilitator's complete seat sequence or fall
back to the roster order when it cannot provide one. The memo shows which
sequence ran and why. **Ballot visibility** can also show earlier voters in that
sequence.

Enter the question and at least two distinct alternatives. To share a spending
limit, enter a workspace budget ID from `wairu budget create`. **Preview council**
lists each seat’s configured instance, underlying adapter, model and price per
attempt. A budgeted brief also offers a **Transport** toggle for guarded text
streaming. The three counts distinguish voting seats, configured routes and
configured model IDs. Council checks the serving identity when sealing the
ballots. For vLLM, aliases with the same endpoint catalog root and parent
count as one identity. When the catalog cannot confirm the selected and
reported model, the ballot remains visible and contributes no model identity
to the diversity requirement.

Use Tab to focus the scrollable brief. **Edit brief** returns to the question and
alternatives. **Start recorded vote** submits the displayed roster. **Edit run
command in chat** places the command in the composer, where you can attach
`--cite-read` evidence or a `--trace-file` before sending it. **Return to chat**
closes the picker. Opening, previewing and closing it creates no council and
sends no ballot.

For the same preview in a script, use the same run arguments in both steps.

```sh
wairu council run --preset migration --question-file migration.md \
    --option expand-first --option cutover --preview-roster > preview.json
wairu council run --preset migration --question-file migration.md \
    --option expand-first --option cutover --record \
    --expect-roster "$(jq -r '.roster_preview.sha256' preview.json)"
```

The digest covers ordered participants, instance and adapter identities, model
IDs, tariffs, round count, output limit, budget ID, fixed voting order and guarded
stream selection when enabled. The AVUI also pins the
revision and content of a selected preset. Admission checks the roster again
before the first vote. When it changes, reopen the preview. The picker preserves
your question, options and budget. You can read the admitted roster in the saved memo.

Run `wairu council show ID` to inspect an interrupted recorded council. Resume
with `wairu council resume ID`. Completed voters keep their ballots. If one
request has an unconfirmed outcome, the display provides the journal cursor for
`--retry-unknown-at`. Later seats await that decision in a fixed-order council.

The displayed USD total assumes full priced input and one transport attempt per
scheduled call. An unknown card price is shown as unknown. Actual charges depend
on usage, retries and the provider’s receipts. A shared budget checks capacity
at each enrolled send. Its displayed available balance can change after preview.

### Choose a decision method

Use `--method single`, `self-critique`, `paired` or `facilitated` to select a
recorded advisory workflow. `paired` collects two independent drafts and
asks the first seat to synthesize them. `facilitated` adds a facilitator
between two rounds of independent voting.

In AVUI, open `/council`, select **Build a custom roster**, and choose
**Decision method**. Assign the required seats and fill in the brief. For
`paired`, move the synthesizer to the first seat. The preview shows the
stages, call count, and spending estimate before you start the vote.

```sh
wairu council run --method paired \
  --seat primary=deepseek/deepseek-flash --seat critic=deepseek/deepseek-v4-pro \
  --question "Which migration preserves writes during backfill?" \
  --option snapshot-only --option replay-writes --budget BUDGET
```

Use `--preview-roster` to inspect the method's planned calls and pricing.
Use the same flags with `/council run` in AVUI. [Decision methods](docs/COUNCIL_DECISION_METHODS.md)

### Rank first-round council ballots without route labels

Run `wairu council rank ID` or `/council rank ID` in AVUI. The preview shows
each valid independent first-round ballot under a letter, including its
objection and proposed check. It counts missing and invalid ballots and
indicates when the scoped evidence grants differed. Ballot text is retained
as written, so an answer can still identify itself.

Submit all displayed letters in order with `--order B,A,C` and the preview's
`--expect DIGEST`. Use `--note TEXT` to record what drove your ranking.
Submit from the owning conversation, or add `--session SESSION` at the CLI
for a conversation-owned council. Standalone councils use the CLI directly.
The first accepted ranking reveals the seats and observed routes. Repeating
it reads the same record. The ranking is separate from the vote tally,
recommendation and approval of any plan. Both commands accept `--json`
and use only saved local records.

### Export a closed council memo

```sh
wairu council memo ID
wairu council memo ID --format json --shareable
```

Use `/council memo ID` in a terminal session or ACP editor. The private
report includes the decision question, each sealed round, dissenting
ballots, proposed checks, and the journal coordinates for reopening the
decision. The shareable profile uses numbered choices, seats, claims and
passages. It preserves the tally, dissenting stances and carried-ballot
links. Memos and round comparisons explain unresolved votes, including
missing required seats and ballots that served too few distinct models.
The shareable memo identifies required seats by number. The report checksum
covers the exported data and lets you compare copies of the same projection.
The CLI writes either format to standard
output.

Add `--retain-artifacts` to save that projection as Markdown and JSON in
the workspace catalog for 24 hours, subject to the artifact quota. The CLI
prints the catalog ID to stderr. The slash command returns the reopen command.
Use `/artifacts decision` to find retained memos in AVUI, or open a known
catalog with `wairu artifact list decision CATALOG_ID --tui`. Both files can
also be read or exported by a read-only companion host for the workspace.

### Inspect individual council ballots

Open a closed decision from `/council history` in AVUI and select **Inspect
sealed ballots**. Pick a seat to read its rationale, objection, and proposed
check alongside the round's tally and seal. Use `[` and `]` to move between
sealed rounds, keeping the chosen seat when present. **Inspect round sources**
opens the recorded passages when the round has citations. Esc returns to the memo.

Use `/council ballots ID [SEAT] [--round N]` or `wairu council ballots ID`
to inspect a sealed round before choosing pass, redirect, or end, or to
reopen it after the council closes. The latest sealed round is the default.
`SEAT` is a name or number. Add `--json` for the seal hash, exact seat fields,
and verified return or carry receipt. A return can link to its request and
attempt. A carry links to its earlier seal. Late replies and votes in an
unsealed round stay in the live council view.

When an ordinary vote produces a recommendation, the private ballot view and
memo show the smallest number of supporting seats whose absence could invalidate
that recommendation. They identify seats and groups served by the same recorded model
whose absence would change the outcome. The calculation keeps the remaining
votes and original quorum fixed. JSON lists each scenario, the remaining
counts, and the checks that fail.

### Audit a sealed council ballot

Use a fresh reviewer to check whether a seat's selection and rationale
follow from its cited passages.

```sh
wairu council audit COUNCIL_ID SEAT --round 3 --reviewer INSTANCE:MODEL --preview
wairu council audit COUNCIL_ID SEAT --round 3 --reviewer INSTANCE:MODEL
```

The preview lists the exact source grant and opens no model request.
Omit `--round` to use the latest seal. In AVUI or the classic terminal,
run the same subcommand as `/council audit` from the owning session.

The audit creates a separate one-seat Council memo. Its verdict is
`supported`, `contradicted` or `insufficient` and requires its own
verified rationale citation. The original recommendation and tally
stay in the original seal. Rerunning the same audit opens its saved
result. If interrupted, use the returned audit Council ID with
`council show` or `council resume`.

Use `wairu council audits COUNCIL_ID [--round N] [--seat NAME] [--json]`
or `/council audits` to find saved verdicts and unfinished audits. Open a
closed result with `wairu council memo AUDIT_ID`. In AVUI, open the original
decision via `/council history --workspace`, then select the audit from the
memo or the inspected ballot. Use **Open audited ballot** in the audit memo
to return to the exact sealed round and seat.

Use `--budget ID --guarded-stream` for a supported, budgeted route.
`--max-output-tokens`, `--seat-timeout`, `--structured-ballots` and
`--trace-file` use the usual Council settings.

### Bring a council decision into chat

Use `/council discuss` to draft a question about the latest sealed decision in
the current conversation. Use `/council discuss ID --focus "Which check should
I run first?"` to select the decision and supply your own question. The draft
includes the recommendation, tally, dissent, earlier objections, proposed
checks, and the exact memo and seal references. An unresolved decision
keeps its unresolved outcome.

In AVUI, press `F4` with a chat draft open to append the latest decision
while keeping your question. Press `F5` to choose an earlier decision. You can
also open `/council history` for this conversation or
`/council history --workspace` for the checkout. Select a decision to read the
sealed memo, including dissent and observed spend, then choose **Add decision
to draft**. The classic terminal lists the IDs for `/council discuss ID`.
In either terminal, edit the draft and press
Enter when ready to send. ACP returns the prepared text for the editor.
To print the same draft from the shell, use
`wairu council discuss latest --session SESSION`.

Choose **Reuse roster for a new question** in an AVUI memo to open a fresh
brief with the recorded seats, routes, pinned Grimoire roles, and voting
settings. Enter a new question, options, and any budget. The new brief starts
without evidence from the old vote. **Preview council** checks today's routes
and shows them for review before you start a recorded vote.

Use `/council ask --question "Which rollout should we use?" --option staged
--option immediate --roster-from ID` to go straight to the preview. Use
`latest` for the last closed decision in your current conversation. If a
recorded destination changed, the preview names the seat and labels the start
action so you can decide whether to use the new destination.

### Turn a council memo into a session plan

In recorded Lite with AVUI, open a memo from `/council history` and choose
**Preview as session plan**. Review the recommended option or select another
from the sealed brief. An unresolved memo opens the option list first.
**Stage for plan review** publishes the previewed option in the current
conversation. You can then accept that revision or return to chat to revise
it. If another terminal changes the plan before you stage it, reopen the
preview to see the current destination.

In a recorded Lite terminal or an ACP editor, use `/council plan ID` to
preview a closed council's recommendation, objections and proposed checks as a
plan. `/council plan latest` selects the most recently closed decision owned
by the current conversation. If the council was unresolved, supply
`--option OPTION` to choose from the sealed brief. The preview gives you the
exact council ID and command to stage the reviewed
memo, including the destination plan cursor when the session already has a
plan.

```sh
wairu council plan latest --session SESSION
wairu council plan ID --session SESSION --at MEMO_SEQUENCE
```

Pass `--plan-at CURSOR` when deliberately replacing a plan already in review
or accepted. The staged revision retains the memo and final seal addresses.
Use the usual `/plan show`, `/plan revise`, and `/plan accept` commands. The
handoff adds no model calls, and later implementation requests use the
ordinary tool approvals.

### Inspect a council's spend

```sh
wairu council usage ID
wairu council usage ID --round 2 --attempts
```

Use `/council usage ID` in AVUI or the classic REPL. The report shows this
council's settled charges, holds and known tokens by route, with the same
breakdown for each voting seat or facilitator. A held quote identifies the
reserved route. Add `--attempts` to see the states of individual requests.
Council memos show the serving route for replies with a recorded identity.
Provider reasoning counts appear as a subset of output tokens. The report
also shows provider cache reads and the sample coverage of each count.
On a metered council, Wairu matches those details to the original charge.
An explicitly reported zero is a measured sample.
[Spending contract](docs/COUNCIL_USAGE.md)

`/usage session` totals the councils recorded by the open conversation. It
shows tokens and their sources by serving route, known provider cache reads
and reasoning counts, and settled and held ledger amounts for budgeted seats
and facilitators.
A recorded request without a matching
return appears as unresolved, even after a retry returns. Recorded Lite
profiles save the council automatically. Use `--record` on an individual run
to save it from another profile. `/council usage ID` opens the individual
receipts.

### Open a named follow-up poll

Use a closed council as the parent. A poll freezes one question, the options,
and the selected voting seats in their original roster order.

```sh
wairu council poll PARENT verify-first --question "Which check should run first?" \
  --option integration --option unit --voter reviewer --voter verifier --preview
```

Remove `--preview` to open the poll. Add `--expect-plan SHA256` to require
the previewed plan. Include `--reuse-evidence` in both commands to carry each
selected seat's original passage grants. The poll uses the parent's budget when available.
Use `--budget ID` to choose a different budget.

`wairu council polls PARENT` lists the child IDs. For an interrupted poll,
reopen it with `wairu council show CHILD`, then use `wairu council resume CHILD`
under its original owner context. The memo includes the parent and its sealed
round. The same commands are available as `/council poll`, `/council polls`,
and `/council resume` in AVUI and the classic REPL. [Poll design](docs/COUNCIL_POLLS.md)

### Appoint a workgroup for future polls

Keep selected voters from a sealed council and appoint new voters by route.
Use the workgroup name when previewing or opening a poll.

```sh
wairu council workgroup PARENT audit --member reviewer \
  --invite verifier=deepseek/deepseek-v4-pro --budget BUDGET
wairu council poll PARENT verify --workgroup audit \
  --question "Which verification is stronger?" --option first --option second --preview
```

`wairu council workgroups PARENT` shows the current revisions. To replace the
electorate, give `workgroup` the complete new member and invite list with
`--expect-revision N`. Earlier polls retain their admitted electorate. Use
`--revision N` on `workgroups PARENT NAME` to inspect an earlier appointment.
The same verbs are available under `/council` in AVUI and the classic REPL.
[Workgroup design](docs/COUNCIL_WORKGROUPS.md)

### Answer a council evidence request

Add `--evidence-requests` to a council run to let voters ask for specific
sources or verification. Named polls already enable requests. List the
requests from sealed rounds with `wairu council requests PARENT` or
`/council requests PARENT`.

After the parent closes, select passages for the voter who made the request.
Use the voter name shown in the request list.

```sh
wairu council poll PARENT verify-result --answer-request REQUEST \
  --cite reviewer=checks.md:1-4 --question "Does this report establish the result?" \
  --option established --option needs-more-evidence --preview
```

Review the grants and remove `--preview` to run it. The request list links
back to each answer poll and shows whether Wairu delivered the packet and
how the requesting voter assessed it. [Evidence request design](docs/COUNCIL_EVIDENCE_REQUESTS.md)

### Preview what evidence a council will receive

When `--preview-roster` includes `--swarm-evidence`, `--cite`, `--cite-json`,
`--cite-read`, `--cite-index` or `--cite-search`, it also returns `evidence_preview`. Check the
swarm batch, members and journal cursor under `swarm`. Check `sources.seats` for
each voter's passage IDs and `sources.entries` for the corresponding paths,
revisions and byte ranges. The preview shows receipt and ranking references
without displaying passage text or worker summaries.

Pass `evidence_preview.sha256` back as `--expect-evidence SHA256` alongside
`--expect-roster SHA256` when you are ready to vote. Keep the evidence flags from
the preview. A changed selection, changed source packet or revoked search grant
stops admission before any vote. Use a full commit ID with `--source-ref` to
keep a Git citation stable across branch changes.

In AVUI, `/council run … --preview-roster` shows the roster, generation
allowances, ballot mode, context preflight setting, and any evidence by
voter. It fills the composer with an editable run command pinned to the
inspected roster and any selected evidence. Press Enter when ready to
vote. The draft keeps explicit overrides such as `--prompt-ballots` and
`--separate-reasoning-tokens`, the inspected text of a `--question-file`,
and the exact revision of a selected preset. Managed worktree reviews use
exact `--base` and `--head` object IDs.

### Cite a swarm read from the AVUI council picker

Open `/council`, choose a roster, then open **Worker reads** to pick a recent
swarm. Select a receipt to see the delivered lines. Use **Grant to** for each
voter you want to receive the passage. Return to the brief and choose
**Preview council** to check the Git revision and byte ranges before voting.

Use `/council pick BATCH` to open a known batch. To use a historical read, add
`--source-ref COMMIT` to `/council pick`, with or without a batch ID.

From **Blind swarm findings**, open a completed finding and choose
**Browse confirmed reads** to see passages confirmed in that worker
generation. A read confirmed during recovery appears with the generation
that confirmed it. Open a receipt and grant the passage to individual voters.

### Cite uncommitted workspace files

Add `--source-workspace` to `wairu council run` with `--cite`, `--cite-json`
or `--cite-read`.
In AVUI, switch **Source** to **current workspace** under **Worker reads**, or
start with `/council pick --source-workspace`. A confirmed worker read requires
the same full-file digest and display rows as the original read. Preview
shows the byte ranges and binds the full-file revisions when you send the
pinned draft.

Use `--allow-source PATH` to inspect or compare a workspace-only council. When
workspace and indexed sources share a council, use
`--allow-source workspace:PATH` or `--allow-source index:PATH`. Comparisons read current files.
`council inspect --recorded` reads the admitted passages from the journal.
Files must be regular UTF-8 files, up to 8 MiB by default. Trusted config can
set `wairu.council.workspace_source_max_mib` to an integer from 1 to 64.

### Stream budgeted council ballots

In the AVUI council brief, select **Budget** to browse this workspace's
balances and output caps. A council drawn from a budgeted swarm uses that
swarm's budget.

Add `--guarded-stream` to a council with an existing `--budget ID`. Use it on
both the preview and the run when passing `--expect-roster`. Every voter and
facilitator needs a configured Kimi or DeepSeek Chat Completions route with a
usable USD tariff and a build of llmcore that supports scheduled guarded streams.

The council collects each streamed reply privately and evaluates the ballot
after the provider usage report settles. Streams share the workspace route queue
with swarm requests. Waiting for a route uses the seat's timeout. A pause can
stop a queued seat before it sends, while a request that already has a slot can
finish under its original reservation. A lost or missing report leaves the
attempt held and the contribution out of the vote. Every streamed run is
recorded. In an owner-reviewed run, use `council show ID` to find an interrupted
round's journal cursor and `wairu budget show ID --attempts` to inspect its spend.
The council's `budget_owner` identifies the corresponding ledger row. Use the
budget ID for the ledger command and the council ID for the council command.

An explicit `council resume COUNCIL_ID --retry-unknown-at CURSOR` may commit a
second charge for a ballot whose earlier result was lost. It retains both
attempts and uses the admitted transport. [Review a council between rounds](#review-a-council-between-rounds)

#### Give a council seat or facilitator a provider pool

Choose a configured pool with `--seat NAME=pool:NAME`. Use
`--facilitator pool:NAME` for a nonvoting pool in a council with at least two
rounds. Presets accept the same route syntax. In AVUI, select **Pool** in the
route picker, then choose a workspace budget.

```sh
wairu council run --question "Which migration should we ship?" \
  --option expand --option cutover --seat reader=pool:review \
  --seat skeptic=deepseek/deepseek-chat --budget BUDGET_ID --guarded-stream --preview-roster
```

The preview lists the candidate prices and models shared by multiple seats.
The Council CLI and the AVUI Council picker can use explicit pools when the
default provider is unavailable. AVUI reads the pool names from the profile
and opens a separate Council client for preview and voting if chat has no
active model. Choose a chat model through `/model` when you want to chat.
Pass the inspected digest to `--expect-roster` on the run. Recommendation
diversity uses the models that actually replied. Two seats can both vote for
an option after falling back to one model, and that majority can still leave
the recommendation unresolved.

Pooled councils are recorded, including single-round councils. After an
interruption, `council show COUNCIL_ID` reports charges for the pending
round. `council resume COUNCIL_ID` can seal a round whose ballots are already
committed. A lost ballot requires explicit retry authorization at the
reported cursor. Each retry keeps the reviewed pool and uses a new budget
owner.

### Give council voters different roles

Use `wairu council roles` to list eligible roles from your effective Grimoire
packs. The bundled choices include **Skeptic**, **Verifier**, **Maintainer**
and **Failure Attribution**.
Each supplements the common independent ballot instructions. You can put two
different roles on the same model. They still count as one model identity when
Wairu assesses agreement.

Use `--seat-role reviewer=wairu/council/roles/failure_attribution` when
the question asks whether a recorded action or handoff failed. Give the
seat the relevant tool, verification or decision receipts. The role asks
for separate citations for the action and its consequence and for an
insufficient-evidence verdict when a required receipt is missing. Add an
explicit `--option insufficient` if you want that verdict counted.

```sh
wairu council roles wairu/council/roles/verifier
wairu council run --question-file migration.md --option expand-first --option cutover \
    --seat reader=providerA/modelA --seat critic=providerB/modelB \
    --seat-role reader=wairu/council/roles/verifier \
    --seat-role critic=wairu/council/roles/skeptic --record
```

Replace the example routes with your configured instances. In AVUI, enter
`/council`, build a custom roster, open a named voting seat and choose
**Voting role**. Inspect its instructions, then select **Assign**. The final
preview includes the role ID, version, winning pack layer and full common ballot
instructions. Leaving a seat on **Independent review** uses the common prompt alone.
The CLI and classic REPL also accept `--preview-roster` and `--expect-roster`.

A saved preset can carry the assignments alongside the existing `seats` entry.

```toml
[wairu.council.presets.migration.roles]
analyst = "wairu/council/roles/maintainer"
reviewer = "wairu/council/roles/skeptic"
```

The keys must match voting seat names in the preset. To require an exact role
across new councils, append `@SHA256` to the role ID using the `sha256` from
`council roles ID`. The roster digest additionally binds the complete system
text for each assigned voter. On resume after a pack update or removal, the
existing council reuses its recorded instructions. `council show ID` exposes
the role and system digests for each seat beside its votes.

To publish your own role, put a spell under `spells/` in the pack configured
with `[wairu.grimoire] user_repo_path`. For example, save the following as
`spells/release/migration.spell.md`. A fresh Wairu invocation lists the role.

```markdown
---
id: release/migration
name: Migration reviewer
version: 1.0.0
attributes:
  grimoire_role:
    schema: grimoire.role.v1
    output: wairu.council.ballot.v1
    effects: []
---

# SYSTEM
Check whether an older client can read a record written during migration.
Identify one observable failure that would change the release decision.
```

Council voters receive the host’s ballot schema and zero tools. Wairu checks
the declared output, effects and rune requests before dispatch. A new host can
reopen an admitted role-bearing council using the private journal, even when
the current Grimoire pack no longer provides that role.

To reuse a named persona, publish a draft in the same Grimoire user
repository. For example, `persona.json` can refer to `release/migration`.

```json
{
  "display_name": "Migration reviewer",
  "modes": [{
    "purpose": "council_vote",
    "role_id": "release/migration",
    "output": "wairu.council.ballot.v1"
  }]
}
```

```sh
wairu persona preview persona.json
wairu persona publish persona.json
wairu council roles --personas
```

Copy the listed `persona:ID@SHA256` selector into `--seat-role SEAT=SELECTOR`
or the named seat's preset role. The Council records the exact persona
revision and role instructions alongside the explicitly chosen route.
`/council roles --personas` lists the same choices in chat. A published
edit or retirement blocks new admissions pinned to the earlier revision.

## Personas and conversation participants

### Manage the persona catalog

`wairu persona list` shows the effective built-in and user roles alongside
versioned persona records. Use `wairu persona show ROLE_ID` to read a role's
instructions and contract. The profile's `[wairu.grimoire].user_repo_path`
selects the writable overlay and its Grimoire persona catalog. An explicit
`--config` selects the profile for all these commands. Role spells under
that overlay can add roles or override the instructions of a built-in ID.

```sh
wairu persona show PERSONA_ID
wairu persona show PERSONA_ID --revision 1
wairu persona publish revised.json --id PERSONA_ID --expect CURRENT_SHA256
wairu persona retire PERSONA_ID --expect CURRENT_SHA256
wairu persona list --include-retired
```

Edit the `draft` from `show` to prepare a revision. Keep its mode pins to
require the same role and prompt dependencies, or remove those pins to
bind the current role after inspecting a fresh preview. Set
`--operation ID` on a write to retry the same publication safely. The
catalog stores role bindings and route suggestions. Council and Swarm
still admit their own model routes, tools and workspaces.

### Invite a persona into the conversation

Publish a Grimoire persona with a `conversation` mode. Its role uses the
`wairu.participant.advice.v1` output contract, literal SYSTEM instructions,
and an empty effect list. Use the same configured user pack as your Council
or Swarm personas. A persona can bind a different role for each purpose.

```text
/participants personas
/participants invite auditor persona:ID@SHA256 --route INSTANCE:MODEL --budget ID
@auditor Which part of this migration needs a rollback test?
/participants history @auditor
/participants suspend @auditor
/participants list
/participants resume @auditor
/participants leave @auditor
```

An invitation binds a persona revision, a direct model route and a
workspace budget. Its requests carry the question you send and the pinned
role instructions. Wairu keeps attributed replies and usage in the
conversation journal. Use `@reviewer --reply-to REPLY_ID QUESTION` to ask
one persona to respond to another's saved advice. The reply must come from
this conversation. Use `/participants list` to check who can answer
and how many requests remain. The `[wairu.coordination.participants]`
settings control membership lifetime, request count, deadlines and the
limits for the question, reply and context preflight.

Use `/participants suspend @NAME` to pause an invitation, including
during an active consultation or discussion. Paused participants still
occupy their roster slots and appear as suspended in `/participants list`.
`/participants resume @NAME` restores the invitation for new work with
the same role, engine, route, expiry, budget and remaining calls. The
original topic or request stays closed. Use `/participants leave @NAME`
to remove a suspended invitation altogether.

Add `--engine darwin` to run a participant's advice through Darwin. A
discussion can mix Darwin and Lite invitations. Each Darwin phase uses
the invitation's pinned model route and budget. The participant receives
the admitted brief, with workspace tools and ambient memory disabled.
`/participants list` shows each invitation's engine. Under
`[wairu.coordination.participants]`, set `engine` for the default and
`darwin_planning_mode`, `darwin_max_iterations` and
`darwin_max_model_attempts` for Darwin's bounds.

#### Ask a persona about an earlier exchange

In Classic or NEXT, find a settled turn with `/history find PHRASE`.
Use `/history read TURN --lines FIRST-LAST` to inspect the exact excerpt
and copy its `TURN@SEQ:FIRST-LAST` address. Then ask the persona.

```text
@auditor --cite-dialogue TURN@SEQ:5-7 What did this decision assume about rollback?
```

Repeat `--cite-dialogue` to grant more excerpts from the same conversation.
Omit the line range to grant the full exchange. You can also use
`--reply-to` for a saved persona reply. For a live review put `--deliver`
first to send the resulting advice to the active turn. The reply history
shows the granted addresses. `guidance_max_replies` and
`guidance_max_bytes` bound the number and size of the dialogue excerpts.

To bring saved advice into a recorded Lite or Darwin terminal turn, select
one or more reply IDs from `/participants history`. Recorded Auto uses Lite
for participant advice. Select `/engine darwin` in a recorded conversation
to use Darwin for the review.

```text
/participants use REPLY_ID,ANOTHER_REPLY_ID Compare the two recommendations and verify the risky assumption.
/participants use --with-sources REPLY_ID,ANOTHER_REPLY_ID Check the recommendations against their recorded evidence.
```

The assistant receives the replies with their persona attribution and can
verify claims using built-in workspace readers. Wairu records the selected
receipts with that turn and supplies their text only while preparing its
model requests. Enter a separate ordinary request when you want the assistant
to make changes. Use `guidance_max_replies` and `guidance_max_bytes` under
`[wairu.coordination.participants]` to adjust selection size.

A Darwin review pins its available workspace readers and keeps the same
evidence and tool scope through `/resume-turn`. Use recorded Lite for live
advice and assistant-initiated consultations.

Use `--with-sources` when the selected advice cites earlier dialogue or
came from a discussion with committed excerpts. Wairu attaches each
original source packet once and links its replies to it. The excerpts
and replies share the byte allowance. `wairu turn show TURN_ID` lists
the exact dialogue addresses or Git commits and line ranges.

For advice that arrives while the assistant is working, start a live read-only
turn. In AVUI, send a saved reply or ask a persona to contribute while that
turn is active.

```text
/participants use --live Check whether we can roll this migration back.
/participants use --live --with-sources Check the rollback advice against its recorded sources.
/participants deliver REPLY_ID
@auditor --deliver --cite-dialogue TURN@SEQ:5-7 What compatibility check should the assistant run?
/participants discuss --deliver @maintainer,@verifier 1 --cite tests/test_recovery.py:80-110 -- What should the assistant check?
```

Wairu includes queued replies at the next model request boundary. A fresh
persona reply that finishes after the review closes remains in
`/participants history`. The receipt limit also bounds the number of
additional model requests for advice arriving near the end of the review.
Open the live review with `--with-sources` to receive the original
committed excerpts when a delivered reply cites them. Multiple replies
can share one packet, and the excerpts count against the review's byte
allowance. Turn status shows the exact commit and reply links.

#### Review a patch with saved participant advice

```text
/participants use --edit 'src/old reader.py' --edit tests/test_reader.py REPLY_ID Preserve compatibility while migrating the reader.
```

Repeat `--edit` for each file the assistant may propose changing. You can
also use `--with-sources` before the reply IDs to attach source excerpts.
This works in recorded Lite and in explicit recorded Darwin with grouped
patches enabled. Recorded Auto uses Lite for participant advice.
Wairu shows the native patch diff and asks for your approval. A standing
`/permission workspace-edits` grant does not approve it. Readers still
operate inside the workspace. Use the built-in patch tool for file changes.
Use `/resume-turn` in the same conversation from either Classic or NEXT
to reopen the exact approval. If a file has changed, Wairu invalidates
the old offer and reports the stale patch to the assistant.

To accept live advice while editing, use recorded Lite and select the
files before starting the turn.

```text
/participants use --edit 'src/old reader.py' --live --with-sources Update the reader while preserving compatibility.
/participants deliver REPLY_ID
```

AVUI can queue replies during a model request or while a patch waits for
approval. The next model request receives the new advice. An outstanding
diff stays exactly as proposed, and you can allow or deny it separately.
The selected paths, delivered replies and queued replies survive a restart.

When a single scoped Lite patch awaits approval in AVUI, you can ask a reviewer
to assess its exact diff.

```text
/participants review @verifier
/participants review @verifier --veto
```

The optional `--veto` flag lets the reviewer decline that one proposal.
The owner's approval still applies if it reaches the journal first. The
review uses the invitation's route, engine and budget. A saved review can
be reused after a restart while the original approval is pending.

#### Let the assistant ask an invited persona

```text
/participants use --consult @reader --consult @verifier --live Design a compatibility smoke test.
```

Select current conversation-visible invitations with repeated `--consult`
flags. The assistant chooses when to ask an admitted persona during that
turn. Each participant uses its invitation's route, engine, budget and
remaining calls. `[wairu.coordination.participants].guidance_max_consults`
sets the additional per-turn limit. Only the focused question goes to the
participant. Its reply appears in `/participants history` and the current
model's tool feedback. You can combine this with `--edit` to review scoped
patches. A saved reply can be recovered from the journal after a restart.

With two or more selected invitees, the assistant can also ask a subset
to discuss a topic. The existing discussion limits govern rounds,
concurrency and context. The tool returns attributed excerpts from the
latest round with usable replies. `/participants discussions` and
`/participants discussion ID` show the full discussion.

#### Run a discussion between invited personas

```text
/participants discuss @maintainer,@verifier 2 What should the rollback fixture verify?
/participants discuss @maintainer,@verifier 2 --cite tests/test_recovery.py:80-110 --source-ref HEAD -- Does the rebuild preserve the original receipt?
/participants discussions
/participants discussion DISCUSSION_ID
/participants resume-discussion DISCUSSION_ID
/participants stop-discussion DISCUSSION_ID
```

Give the ordered list of active, conversation-visible invitations, the round
count, and your question. Each round uses each invitation's route and budget.
Active speakers can work in parallel within a round. The first round answers
independently. In later rounds each speaker sees the same bounded set of
attributed replies from the preceding round, in roster order.

AVUI runs the discussion alongside the main composer. Use the same commands
to inspect or stop it. On resume, Wairu continues the unstarted speakers in
the interrupted round and keeps all recorded outcomes. `/participants discussion ID`
shows each unconfirmed request ID. A later round needs the prior round to
settle. If a request cannot be recovered, use
`/participants skip-discussion-slot ID REQUEST_ID` after the old coordinator
exits, then resume. Wairu records an owner skip and keeps that request's
spending receipt. Later speakers receive only the substantive replies that
returned from the prior round. You can stop a discussion from the AVUI
conversation or another terminal in the same workspace and session. Wairu
records the stop, interrupts its active requests, and preserves their spending
records. A provider may still finish work it already received. Configure
`discussion_max_rounds`, `discussion_timeout_seconds`, `discussion_stop_poll_ms`,
and `guidance_max_bytes` in `[wairu.coordination.participants]`.
`/participants leave @NAME` and `/participants suspend @NAME` interrupt
requests that rely on that invitation. An active discussion closes when
a member of its recorded roster leaves or is suspended. Already published
replies remain available.
Set `discussion_max_parallel` there to choose the maximum number of active
speakers per round. The default is four. Set it to one for sequential
delivery. Wairu records the effective limit when a discussion opens.

Repeat `--cite PATH:FIRST-LAST` after the round count to give all speakers
the same committed source passages. The line range is inclusive. Quote
paths with spaces. Use `--source-ref REF` to choose a commit or branch, or
omit it to use the current commit. `--` marks where the question starts.
The source excerpts are retained with the discussion, and they share
`guidance_max_bytes` with the preceding round's replies. Use
`/participants discussion ID` to see the admitted commit and ranges.

Use `/participants use` to give selected reply IDs to the read-only main
assistant. Add `--deliver` immediately after `discuss` to queue returned replies
for an active `/participants use --live` review. The review uses its own inbox
limits. Saved replies also appear in `/participants history`.

#### Teach a persona across sessions

Create a memory space for a published persona. Copy the space
ID from the create command and the lesson ID from teach or list.

```text
/participants memory create persona:ID
/participants memory teach SPACE_ID The migration rollback uses the archived schema.
/participants memory list SPACE_ID
/participants invite auditor persona:ID --route INSTANCE:MODEL --budget ID --memory SPACE_ID
/participants memory preview @auditor Which schema does the migration rollback use?
@auditor Which schema does the migration rollback use?
/participants memory correct SPACE_ID LESSON_ID@1 The migration rollback uses the staging schema.
/participants memory withdraw SPACE_ID LESSON_ID@2
```

The same local owner can reopen the space from a new session in the same
workspace. Publishing a new revision of the same persona preserves its
identity. Add `--memory` on each invitation that should recall lessons.
Wairu sends relevant lessons to that invitation's configured model and
keeps its replies private to the owner. Use `/participants list` to check
which invitations have a memory space. Private replies are excluded from
`--deliver`, `/participants use`, and other participants' reply chains.

Corrections require the current lesson revision. Withdrawal removes the
lesson from future requests and keeps the local audit record. Add
`--op ID` with a 32-digit lowercase hexadecimal ID before the text (or
at the end of `withdraw`) to retry a write under the same identity. Set
`memory_top_k`, `memory_max_bytes`, and `memory_lesson_max_bytes` in
`[wairu.coordination.participants]` to tune recall and lesson limits.
Persona memory requires a Semantiscan build with persona support.

To remove the saved text and provenance of an exact lesson, run
`/participants memory erase SPACE_ID LESSON_ID@REV`. Use the latest revision
from `/participants memory list SPACE_ID`, including a withdrawal's revision.
Add `--include-derived` to erase known lessons derived from it in the same
space. With the default command, those derivatives stay in the store and
are excluded from recall. Add `--op ID` before `--include-derived` to be able
to replay the same erasure receipt.

Erasure makes zero model requests. It replaces saved revisions with
text-free tombstones and reports the storage it cleared. Prior prompts,
session history and exports keep their original retention. SQLite pages,
backups and provider copies are unverified.

The preview ranks lessons locally using the invitation's result and
text-byte allowances. It shows the selected revision IDs, text-byte
total, and reasons for omissions. Use the memory list to inspect lesson
text. Preview makes zero provider requests and leaves the lesson space,
conversation, and spending ledger unchanged. Wairu checks the current
revisions again when you ask the persona.

To review a lesson suggested by the persona, choose a saved reply from
that persona in the current conversation. For a private reply, use
the same memory space that the original invitation used.
You can stage the whole saved reply or select a one-based line range.
Use `/participants history` to find the reply ID. Review the proposal
with `/participants memory list` and use its exact revision to decide.

```text
/participants memory propose SPACE_ID REPLY_ID --lines 2:3
/participants memory list SPACE_ID
/participants memory approve SPACE_ID LESSON_ID@1
```

Approval makes the next revision eligible for private recall. Use
`decline SPACE_ID LESSON_ID@1` to keep a declined review in the local
record. The proposal and each decision accept a final `--op ID`
for retry. An owner can decide a pending proposal in a later session
within the same workspace.

You can also stage exact lines from a tracked project file at a full Git
commit ID. Quote paths that contain spaces. The proposal reads the
committed UTF-8 bytes and records the path, commit, blob and line range
for local review. The working copy can change while the proposal waits.

```text
/participants memory propose-git SPACE_ID "docs/Run Book.md" --commit COMMIT_ID --lines 2:3
/participants memory list SPACE_ID
/participants memory approve SPACE_ID LESSON_ID@1
```

Only the approved lesson text and its source type enter persona
context. The file coordinates stay local. The proposal and the
decision make zero model requests. Use `--op ID` to retry the same
proposal while its selected commit is available.

Use `extract-git` to ask a privately invited persona to draft a lesson
from the selected lines.

```text
/participants memory extract-git SPACE_ID @reviewer "docs/Run Book.md" --commit COMMIT_ID --lines 2:3 --op OPERATION_ID
```

The invitation must use `--memory SPACE_ID`. The call spends from that
invitation's request and model budget. Wairu sends the selected excerpt
and extraction instructions to its route. The model can abstain or
return a proposed lesson with a supporting quote. Only proposals with
a quote that occurs exactly once in the excerpt are saved. Use the
memory list to review the candidate and its source, then approve or
decline the exact revision. A matching operation ID in the same
conversation reopens the recorded outcome without a fresh model call.
When its status is unconfirmed, inspect the original request under
`/participants history`.

To use OpenRouter for a participant, configure an exact
`guarded_endpoint` on the provider instance and invite with
`--route INSTANCE:MODEL`. The invitation pins the endpoint quote and
the output allowance from its budget. Wairu publishes a reply or
candidate only after matching its original managed charge. If a reply
waits for accounting or the terminal closes before publication, run
`/participants recover REQUEST_ID` in the original conversation.
This checks the saved completion and charge without sending another
inference request. The history view shows request IDs.

Use `--engine darwin` on the invitation to request Darwin advice. Wairu
uses the invitation's Darwin phase limit and confirms each phase's
charge independently. A recovery can inspect accounting and replay
saved phases. When it reports `phase ready`, add `--continue` to
authorize the next untouched phase under the original cap. If a phase
already has a charge but its reply is unconfirmed, the original charge
stays visible and recovery leaves the phase unresolved.

Lessons derived from replies informed by persona memory retain the exact source revisions
admitted to the reply, including inherited sources. Correcting, expiring,
or withdrawing any source prevents future recall of the derived lesson.
The owner can still inspect the original proposal and its decision.

#### Share specific lessons with a conversation

Review the exact lesson text using `/participants memory list SPACE_ID`.
When you invite the persona, name each revision you want to release to
the conversation. Other lessons in the space stay private.

```text
/participants invite auditor persona:ID --route INSTANCE:MODEL --budget ID --memory SPACE_ID --share-lesson LESSON_ID@REV
/participants memory preview @auditor What should the compatibility test verify?
```

Repeat `--share-lesson LESSON_ID@REV` to add another approved revision.
The invitation uses `memory_top_k` and `memory_max_bytes` to bound the
selection. Use the invitation directly, in a discussion or in a consultation
you grant to the main assistant. An already published reply can be quoted in
this conversation. Correcting or withdrawing a shared revision closes its
use in new requests and withholds a pending reply. Review the new revision
and make a new invitation to share it.

#### Recall lessons in a private Council

Teach the persona from the workspace where you will consult it. The
persona needs a `council_vote` mode for its Council seat. Put its selector
and memory space in your Council preset.

```toml
[wairu.council.presets.release]
revision = 1
max_rounds = 2
seats = ["analyst=INSTANCE:MODEL", "observer=INSTANCE:MODEL"]

[wairu.council.presets.release.roles]
analyst = "persona:ID@SHA256"

[wairu.council.presets.release.seat_memory]
top_k = 3
max_bytes = 4096

[wairu.council.presets.release.seat_memory.spaces]
analyst = "SPACE_ID"
```

Run `wairu council preview-memory release 'Which checks gate the release?'`
from the workspace, or use `/council preview-memory` with the same arguments.
The report shows each trained seat's selected lesson revisions, text bytes,
and omission counts. Add `--details N` to see up to N omitted revisions per seat.

Enable it in a recorded Lite session with
`/council tool on release --budget ID --consultation`. Headless sessions use
`--council-preset release --council-budget ID` with
`[wairu.coordination] council_tool_mode = "consultation"`.
The main assistant receives the Council ID and `owner_review` status.
Inspect the owner report with `/council show ID` or `wairu council memo ID`.
Each memory-enabled seat sees its own relevant lessons. Other seats can
discuss ordinary earlier findings. The report shows which revisions each
memory-enabled seat used.

To verify what the trained seat's Lite adapter received, capture the
Council with context tracing. For a headless consultation, use
`--trace-file FILE --trace-council --trace-context`. Run
`wairu trace inputs CHILD_CAPTURE ATTEMPT --sources --tree` in the
original workspace. The report shows the selected count and disposition
of each sampled lesson at adapter entry. `--sources` resolves the
original lesson revisions from the recorded seat admission.

#### Recall lessons in a Swarm worker

Teach a persona with a published `swarm_worker` mode. In the same
workspace, choose its memory space in a named worker profile.

```toml
[wairu.swarm.presets.release.workers.trained]
route = "INSTANCE:MODEL"
role = "persona:ID@SHA256"

[wairu.swarm.presets.release.workers.trained.memory]
space = "SPACE_ID"
top_k = 3
max_bytes = 4096
```

Run `wairu swarm preview-memory release 'Review the release gate in api.md.' --worker trained`,
or use `/swarm preview-memory` with the same arguments. Supply the full
assignment after expanding any prompt template. Omit `--worker` to use the
preset's default. Add `--details N` to include up to N omitted revisions.
Both previews read the current local lesson revisions without contacting
the model or reserving a budget. Actual dispatch checks the selected revisions.

Use `/swarm on --preset release --budget ID` in a recorded Lite session.
Ask the agent to assign fresh reviews to the `trained` profile. The model
route must support guarded native streaming. A preset can also include
ordinary review profiles. The owner reads the results with
`wairu swarm result BATCH N`. The main assistant receives an
`owner_review` receipt for a batch containing a memory-enabled worker.
AVUI labels those workers' reports **Owner-only finding**. Open the
report to inspect it locally. To draft a follow-up for the assistant,
select ordinary findings from the same batch. A mixed comparison stays
available for inspection and the draft action refuses the selection.
Independent workers and background result tools cannot retrieve private
findings. Readers stay inside the workspace, with the private
journal and worker session store outside it. The run disables peer
messaging, delegation, and steering. Launch a fresh review when a change to a pinned lesson
blocks recovery.

In a batch using persona memory, Wairu tells each worker when no
owner-taught lesson was supplied for its assignment. This includes
ordinary profiles and an empty selection for a trained profile. Set
`[wairu.subagents] memory_absence_notice = false` to omit the notice in
new batches. Recovery keeps the admitted setting.

To verify delivery, start the recorded session with `--trace-workers
--trace-context --trace-dir DIRECTORY`, placing the directory outside the
workspace. Open `wairu swarm timeline BATCH --member N --tree` in that
workspace or use `/swarm timeline BATCH --member N` in either REPL.
Select a model request to see the lesson count and each sampled lesson's
delivery at adapter entry. Lesson numbers follow the order in the
worker's original selection. A changed query can still show matched,
changed, missing, or repeated lessons when the request guidance remains
recognizable. The protected capture stores these outcomes and positions
as metadata.

## Council recovery and source audits

### Resume a recorded council

Start an automatic multi-round Council with `--record --max-rounds N`.
Use `--stop-after-stable-rounds 3` to stop after three consecutive sealed
rounds with the same votes and evidence. The option records the Council
and keeps `--max-rounds` as the ceiling. The result preserves dissent and
an unresolved split. Set `stop_after_stable_rounds` under `[wairu.council]`
for automatic standalone runs, or pass `--stop-after-stable-rounds 0`
to keep the usual round behavior for one run.

After an interruption, run `wairu council list` in the same workspace,
then `wairu council resume ID`. Wairu keeps sealed rounds and settled
ballots, finishes the interrupted round, and follows the admitted
round limit and stopping rules. Ballots still use the originally admitted routes.

When an automatic Council has independent voters with pinned direct
routes, resume can collect available ballots while another provider is
unavailable. The JSON lists the affected seats in `deferred_voters` and
exits with code 1. The round stays open. Restore the listed providers and
resume the same ID to collect the outstanding ballots. AVUI shows the
deferred seats in the incomplete memo.

For a budgeted recorded Lite Council, pinned OpenAI, Kimi and DeepSeek
Responses SDK routes can retain a verified ballot in the local workspace
journal. Use `--preview-roster` and admit the reported revision with
`--expect-roster`. Buffered requests are the default. To use scheduled
streams, include `--guarded-stream` in both commands. If the process stops
after saving the reply, run
`council resume ID` with either launcher. Wairu validates the saved ballot
and settles or confirms its original charge. The original provider can be
unavailable during this recovery. The setting
`[wairu.council] verified_reply_max_bytes` controls how much text can be
saved per reply.

For a standalone recorded Lite Council on official OpenAI Responses SDK
routes, set `recover_openai_stored_responses = true` under `[wairu.protocol]`
before opening it. This opts eligible requests into provider-side storage.
If `wairu council show ID` says OpenAI accepted a request, use plain
`wairu council resume ID` to retrieve the original ballot or facilitator
reply. A paused Council also requires its `--pause-seq`. Resume saves
available original replies even when a peer's outcome stays unknown or
another accepted reply is unavailable. In AVUI, `/council resume ID`
checks those original replies before offering any explicit retries.

For a request whose outcome remains unknown, use its `started_seq` and the
report's `through_seq` to authorize a fresh attempt for that request.

```sh
wairu council resume ID --retry-unknown-at THROUGH_SEQ --retry-request STARTED_SEQ
```

Use `wairu council resume ID` again to continue automatic rounds after a
selected retry. Opening a Council's completed result uses its saved memo.

### Review a council between rounds

Add `--review-between-rounds` to a council with at least two rounds. Wairu records
the question, voter and facilitator prompts, roster, evidence and responses in
the private workspace journal. When a nonfinal round seals, the command returns
`awaiting_owner`. You can read the dissent and spend before deciding whether
to fund another round. No further seat or facilitator runs while it waits.

For the two-round migration preset above, this example changes the question
after the first vote. The shell variables come from the first command’s JSON.

```sh
first=$(wairu council run --preset migration --question-file migration.md \
  --option expand-first --option cutover --review-between-rounds)
id=$(printf '%s\n' "$first" | jq -r '.council_id')
seal=$(printf '%s\n' "$first" | jq -r '.boundary.seal_seq')
rev=$(printf '%s\n' "$first" | jq -r '.boundary.brief_revision')
wairu council review "$id" redirect --seal "$seal" --revision "$rev" \
  --question "Which migration can we roll back in ten minutes?" \
  --reason "The release window changed." --operation rollback-review
```

Choose `pass` with the displayed seal and revision to ask the original question
again, or `end` to publish the current memo offline. A redirect keeps the
earlier votes and objections under their original question. Only the new round
counts toward the revised recommendation. Repeating an identical review
operation returns its original result. The classic REPL and AVUI accept the
same arguments after `/council`. An interactive council belongs to its
originating session. For a standalone council, run the commands under the same
local account in the same workspace.

Compare the latest two sealed rounds with `wairu council diff "$id"`
or `/council diff ID` in AVUI or the classic terminal. The report shows each
round's question, tally and recommendation, the owner's actions between them,
and each seat's vote, dissent, and evidence changes. A carried ballot is labeled
with its original round. Add `1 3` to compare specific rounds and `--json` to
include exact seal and evidence IDs. The report reads the saved journal while
the council awaits your decision or after it closes.

To compare independent runs, use `wairu council compare ID ID [MORE...]` or
`/council compare` with two to four IDs. Append `@ROUND` to inspect an earlier
seal. The comparison shows whether the questions, options and admitted evidence
matched, then shows each method's recommendation, dissent, earlier objections,
verification proposals, recorded requests, time from opening to seal and sealed spending.
In AVUI, open `/council history`, mark decisions with **Space** and press **d**.
Add `--json` to the compare command for the exact seal coordinates and all
earlier objections.

If the process stops, use `wairu council show "$id"` to inspect it. Use
`wairu council resume "$id"` to finish the admitted round, including an
interrupted opening round. `--record` saves recovery state even for a single
round. The command seals a finished single round or stops at the next review
boundary when the run uses `--review-between-rounds`.
When a submitted request has no recorded outcome, `show` lists each affected
seat or facilitator and the current `through_seq`. To pay for another attempt
for **all of those requests**, run `wairu council resume "$id"
--retry-unknown-at CURSOR` with that value. A later interruption needs a fresh
cursor. Completed contributions are reused. Any unknown charge on a shared
budget remains reserved, and each authorized retry gets its own spend record.

To retry just one request, add `--retry-request STARTED_SEQ`. Use the
`started_seq` from `council show` or the request number beside the seat or
facilitator in `/council show`. Wairu verifies both sequences against the
admitted round. It checks the selected provider route, sends the request and
records its result. Other seats can stay offline while the retry runs. If other
requests still need to run, the command returns an `incomplete` report with
the updated cursor and exits with status 1. If Wairu stopped after recording
the authorization and before starting the request, repeat the same command
shown by `/council show`. A retry that already started and lost its outcome
requires consent at the new cursor. The `--pause-seq` option continues to
resolve a live pause using the existing pause authorization.

In AVUI, enter `/council resume ID` to pick an interrupted request. The list
shows the participant, request number, and next attempt. Selecting a row
puts its exact retry command in the composer. Press Enter there to send it.
If an authorization was saved before dispatch, the picker can continue that
same authorization.

Use a fresh `--trace-file` on each command you want to observe.

The private council report and saved memo show a known provider failure and
its HTTP status when available, such as a rejected key or provider rate limit.
Shareable memos retain the seat's outcome with the other vote states.

For timings and outcomes, pass `--trace-file council.jsonl` and read it with
`wairu trace show council.jsonl`. The trace identifies seats by roster position.
Inspection shows each observed round and seat, facilitator outcomes, durations
when both observations survived, and capture gaps. Provider observations keep
the round, seat position and attempt number with each route and reservation.
The trace omits the question, seat names, ballots and worker findings. Adding
`--record` saves that private material separately and links host observations
to the matching journal sequence.
Add `--trace-context` alongside `--trace-file` on `council run`,
`council resume` or `council review` to compare prepared inputs for the seats
and facilitator attempts observed in that capture.

To have the council consider an existing swarm, add `--swarm-evidence BATCH_ID`.
Use `--member 1 --member 3` to send only those members' summaries and states
to the selected routes. The memo identifies the receipt sequence and packet
digest. Worker findings retain their status as unverified source claims.

Add `--blind-swarm` to review selected completed findings under anonymous
IDs. Each voter and the facilitator receive the finding text in a separate,
reproducible order. Wairu sends the summaries verbatim and keeps the worker
IDs, assignments, routes, and roles in the private record. The recorded
request can replay the same order after a restart. The private preview and
memo associate each finding with its worker, generation, and exact result
sequence. `council memo --shareable` omits that
mapping. Use `--preview-roster` and `--expect-evidence` to pin the reviewed
selection before dispatch. The receipt cursor identifies the last result
among the selected findings. Other workers can finish without changing the
reviewed packet. The same flags work with `/council run` in AVUI.

Combine `--blind-swarm` with `--cite-read SEAT=BATCH/READ_ID` to link a
finding to a confirmed passage from the worker generation that produced it.
The named voter sees the anonymous finding ID and its granted passage ID.
`council inspect` shows the link alongside the passage comparison. When an
approved refresh replaces or withdraws that passage, the affected voter
sees which finding lost its source. Other eligible ballots carry forward.

A linked council shares ballot text only with voters or a facilitator
whose brief covers the author's passage grants and finding associations.
An unavailable ballot appears as withheld and still counts in the result.

<a id="grant-the-checked-pages-behind-a-swarm-finding"></a>

#### Grant the checked ranges behind a swarm finding

Use `--cite-required-reads SEAT=BATCH:MEMBER@GENERATION[#RECEIPT]` with a
selected blind finding. Wairu grants that voter only the portions of the
confirmed numbered reads inside the operator's required line ranges. A
range can span pages confirmed before and after recovery. The preview
shows the exact byte spans for each voter. Use `--cite-read` to grant a
complete page explicitly.

Recorded Lite reviewers can use a single `read_file_ranges` call for up to
four pinned ranges. Enable `batch_reads` in `[wairu.plugins.files]` and add
`read_file_ranges` to `[wairu.subagents] allow_tools` alongside
`read_file_lines`. Each confirmed page has its own receipt for council grants.

```sh
finding="$batch:1@2"
wairu council run --preview-roster --blind-swarm --finding "$finding" \
  --question 'Does the evidence support the finding?' \
  --option supported --option needs-verification \
  --seat "reader=$READER_ROUTE" --seat "skeptic=$SKEPTIC_ROUTE" \
  --source-workspace --cite-required-reads "reader=$finding"
```

Use `--expect-evidence` with the preview digest when submitting the run.
`--source-workspace` checks the current workspace bytes. Use `--source-ref`
to select a commit. The AVUI finding's **Browse confirmed reads** view also
shows required pages from earlier confirmations. When you open a worker
read from a council claim, the evidence view shows that council's excerpt.

Add `--swarm-passages-only` when a voter should receive the confirmed
excerpts and checked values without the complete worker reports. Use it
with `--cite-required-reads` or `--cite-finding`. Each voter receives its
own granted passages, and the anonymous finding IDs still link to the
original results in the operator's memo. Preview the evidence with this
option before approval. The saved brief keeps the same scope on resume
or when a named poll reuses its evidence.

In the AVUI Council brief, select **Swarm report delivery** to switch to
**checked excerpts only**, or start the draft with
`/council ask --finding BATCH:MEMBER@GENERATION --swarm-passages-only`.
Use **Browse checked quotations** on a selected finding to grant its
excerpt to a voter. The picker requires a quotation grant before it
previews that delivery mode.

A blind council from a budgeted swarm uses that swarm's spending limit.
The AVUI brief and CLI roster preview show the inherited budget. You can
omit `--budget` or pass the source budget explicitly. Council seats and the
facilitator reserve against the balance left by the workers, including any
unconfirmed holds. A source swarm without a budget lets you choose a council
budget as usual.

To go from a swarm to a vote preview in one command, use a preset or
`--roster-from latest` with your question, options and evidence.

```text
/council ask --question "Which rollout should we use?" --option staged --option immediate --roster-from latest --swarm-evidence BATCH --member 1 --member 3
```

Omit `--member` to select all completed findings visible when the draft opens.
Use `--member N@GENERATION` for a historical result, or repeat
`--finding BATCH:N@GENERATION` to select results across swarms.
Add `#RECEIPT` to an exact `--finding` selector to require that result receipt.
The draft pins the selected result receipts. A later worker retry leaves those
selections intact. The preview shows the pinned receipts and inherited budget
before you start the vote. Choose **Inspect selected findings** to read the
saved summaries.

In `/swarm watch`, press Space to mark completed findings and `v` to send
that selection to a council. When the parent turn is still running, `v`
stages a `/council ask` draft addressed to those exact worker generations.
After the current turn settles, send the draft to write the question and
review the voters. Unmarked, unfinished workers stay out of the draft.

In `wairu swarm attach`, press Space to mark completed findings and `v` to copy
a receipt-pinned `/council ask` draft. Press `v` inside a saved result to copy
the draft for that result alone. Paste it into the Wairu conversation that
can read the source swarm. **Reuse last roster** is available if that conversation
has a completed council.

In the AVUI `/council` picker, select **Blind swarm findings** in the brief.
Choose a batch, open a worker's completed summary, and select **Add finding**.
Repeat for the findings the voters should see. The final preview shows their
anonymous IDs, worker ordinals, and original generations alongside the voter
routes and price. If a selected finding changes, reopen it and choose
**Select updated finding** to review that generation. **Worker reads** can
still grant exact file passages to individual seats in the same council.

Press **v** in a saved swarm comparison to open a council with both completed
reports selected, including a continued worker's predecessor. From the CLI,
repeat `--finding BATCH:MEMBER@GENERATION` with `--blind-swarm` to combine
reports across batches. Each finding keeps its exact batch and result receipt
in the private memo. Voters see anonymous finding IDs and summaries. If the
selected swarms have a spending budget, the council inherits it. Findings
bound to different budgets require separate councils.

Add `--record` to retain the brief, seat responses, round cutoffs and final memo
in the private local journal. From the same working directory, `wairu council list`
finds prior requests and `wairu council show COUNCIL_ID` reopens a memo or shows
the partial seat receipts if the process stopped.

### Pause a live council

For an owner-reviewed council, run `wairu council list` in a second terminal
to find the active ID. `wairu council show "$id"` reports the active round,
brief revision and preceding seal. Use those values to pause. The first round
has seal zero.

```sh
wairu council pause "$id" --round 1 --revision 1 --seal 0
wairu council show "$id"
wairu council resume "$id" --pause-seq "$pause"
```

Pause stops new starts and sealing. In-flight requests can finish. Their late
outcomes and spend stay visible in the journal and trace. A continuation
reuses the ballots settled before the fence. A slot that returned late gets
a fresh attempt if it is needed again. If `show` lists an unconfirmed request,
include its current `--retry-unknown-at` cursor to authorize a fresh attempt.
Wait for the original coordinator to finish its in-flight work or exit
before starting a continuation.

To keep valid ballots that finished during the observed pause, add
`--reuse-late-ballots` to that resume command. Wairu keeps their original
request and return receipts and sends fresh requests only for remaining
seats. The option applies to the unchanged brief with independent or
previous-round voting. A failed late return still needs a new attempt.
Unconfirmed requests still require their own retry authorization. Repeat
the same command after an interruption to recover the saved decision.

To change the decision, use `wairu council review "$id" redirect --pause-seq
"$pause" --question 'New question?' --reason 'What changed'`. To close at the
pause, use `wairu council review "$id" end --pause-seq "$pause"`. The memo keeps
earlier sealed rounds and reports the interrupted round. If you pause a
continued round again, include its `active.resume_seq` as `--after`. Repeat the
same pause arguments to reopen its receipt.

For an interactive council, enter the corresponding `/council` commands in
the originating session. In AVUI, `/council show` and `/council pause` work while
the council is busy.

### Cite a registered Semantiscan index in a council

Install the `index-evidence` extra with the Semantiscan build that provides
`read_exact_chunks`. Start from an exact generation published into an existing
local persistent Chroma store. Each selected chunk needs metadata keys
`source` (a relative path) and `source_revision` (the publisher's revision).
Give a chunk a stable ID if you want to compare it across generations.

At publication, save the metadata-only manifest and custody receipt. With
`generation` and `receipt` returned from your Semantiscan publishing workflow:

```python
from dataclasses import asdict
import json
from pathlib import Path

Path("generation.json").write_text(
    json.dumps({"receipt": asdict(receipt), "manifest": generation.manifest}),
    encoding="utf-8",
)
```

Register the export from the workspace where the council will run. The command
returns an `index_id`. It records the store and generation locally.

```sh
wairu council index-register generation.json --store /path/to/chroma
wairu council run --question 'Can we ship the migration?' \
  --option ship --option defer --max-rounds 2 --review-between-rounds \
  --seat analyst=PROVIDER/MODEL --seat verifier=PROVIDER/MODEL \
  --cite-index "analyst=$index/migration" --cite-index "verifier=$index/rollback"
```

Use one registered generation per council. Include a separate
`--cite-index` for each seat and chunk you want that seat to see. Wairu checks
the stored UTF-8 text and metadata against the receipt before opening the council.
Coordinates refer to bytes within each chunk. Git-based grants use their
existing commands.

After registering a successor generation, open it for comparison. Add
`--replace ENTRY_ID=FIRST-LAST` to choose replacement lines inside the matching
chunk. The view's refresh draft pins the selected generation. An accepted
refresh keeps the exact packet even if that generation is later retired.

```sh
wairu council inspect "$council" --against "index:$next_index" \
  --allow-source migration.md --allow-source rollback.md
wairu council inspect "$council" --recorded --allow-source migration.md
```

Use `--recorded` to reopen the originally delivered bytes with current path
grants, including after the store has disappeared. This view has no refresh
command. Index receipts describe observations under Semantiscan's API custody.

From a decision memo in `/council history`, select **Inspect round N sources**
to open the cited round's archived passages and return to the same memo. Use
`wairu council inspect ID --sealed-sources --round N --json` to read the same
evidence from the shell. This uses the round's recorded grants. Add
`--allow-source` to narrow what you display.

### Cite a ranked search hit

Search a registered generation with one or more exact workspace-relative
source paths. Use a JSON file containing one query vector from the generation's
embedder for a local search.

```sh
wairu council index-search "$index" --allow-source migration.md \
  --allow-source rollback.md --vector-file query-vector.json --top-k 6
```

For a text query, use `--query 'Where are rollback checks described?'` and
`--embedding-model PROVIDER:MODEL` in place of `--vector-file`. The embedding
model must match the generation manifest's `embedding_model` field. The selected
embedding provider receives the query. The local receipt records its vector
digest, the allowed paths, and the ranked chunk identities. Search prints a
short preview and a `search_id`.

Use the returned rank and ID to grant a hit to a seat. Combine ranked hits
with `--cite-index` for the same generation or with `--cite` for Git evidence.

```sh
wairu council run --question 'Can we ship the migration?' \
  --option ship --option defer --max-rounds 2 --review-between-rounds \
  --seat analyst=PROVIDER/MODEL --seat verifier=PROVIDER/MODEL \
  --cite-search "analyst=$search/1" --cite-index "verifier=$index/rollback"
wairu council index-search-revoke "$search"
```

Wairu rereads the chosen chunk before granting it to the seat. Revocation
blocks future council admissions. A previously admitted council keeps its frozen
passage, and the evidence view shows the rank and original search receipt.
The search, consultation, revocation and inspection commands also work with
`/council` inside Wairu.

### Compare Git and indexed evidence in one council

Combine `--cite`, `--cite-json` or `--cite-read` with `--cite-index` on the same council.
`--source-ref` selects the Git commit. Each `--cite-index` names a chunk
from the registered generation. A seat can receive either kind of evidence
or both. Each source retains its own byte coordinates and revision.

```sh
wairu council run --question 'Do these migration checks agree?' \
  --option ship --option defer --max-rounds 2 --review-between-rounds \
  --seat analyst=PROVIDER/MODEL --seat verifier=PROVIDER/MODEL \
  --cite 'analyst=migration.md:1-12' --cite 'verifier=rollback.md:1-8' \
  --cite-index "analyst=$index/migration"
```

For a mixed council, qualify each comparison grant with `git:` or `index:`.
You can grant either occurrence of a path independently when its name appears
in both stores. Use `--against` for Git and `--against-index` for the registered
successor. Omitting them selects HEAD and the original index registration.

```sh
wairu council inspect "$council" --against HEAD --against-index "$next_index" \
  --allow-source git:migration.md --allow-source git:rollback.md \
  --allow-source index:migration.md
```

The comparison shows the source kind for every entry. If its bytes changed,
`--replace ENTRY_ID=FIRST-LAST` selects replacement lines in that entry's
own Git file or index chunk. **Draft source refresh** pins both resolved
revisions and preserves the typed grants. Withdraw a grant by omitting it
from the next accepted comparison. Add `--recorded` and omit the revision
options to inspect the sealed original after a store has retired.

### Require verified rationale citations in a council

`--require-citations` counts a vote only when its rationale includes a
literal quote Wairu verifies against that voter's admitted source passage.
Supply at least one passage for each voter. Use the same flag from
`/council run` in the terminal.

Wairu can recover a wrong byte offset when the exact quote occurs once
in the granted passage. The private memo records the submitted and
verified offsets. Repeated quotes require the correct offset. A quote
that fails source verification makes the ballot ineligible.

```sh
wairu council run --method single --question 'Does the API create a game with HTTP 201?' \
  --option 'HTTP 200' --option 'HTTP 201' --seat reviewer=PROVIDER/MODEL \
  --source-workspace --cite reviewer=chess_web/api.py:55-55 --require-citations
```

In the AVUI council brief, set **Rationale citations** to **required**.
Add one `SEAT=PATH:FIRST-LAST` per line under **File passages**, or grant
verified **Worker reads**. The picker uses Git `HEAD` by default. You can
also draft the council with `/council ask --question TEXT --option A --option B
--preset NAME --cite SEAT=PATH:FIRST-LAST --require-citations`. Repeat `--cite`
for the other seats. Reusing a closed council's roster keeps its citation
requirement. Choose fresh passages for the new decision.

The roster preview binds the requirement to the digest used by
`--expect-roster`. The journal keeps that requirement through resume or
source refresh. An abstention can omit citations. An uncited choice
shows `citation_required` and contributes zero votes. Its verified
provider charge remains in the budget.

Use `--require-cite` for passages every ballot from a particular seat
must cite. Each flag grants and requires one exact passage.

```sh
wairu council run --method single --question 'Was the verified draft collected?' \
  --option yes --option no --seat reviewer=INSTANCE:MODEL --source-workspace \
  --require-cite reviewer=receipts.txt:2-2 --require-cite reviewer=receipts.txt:4-4
```

To require an existing grant from a worker read, search result, or other
source, use `--require-cite SEAT=ENTRY_ID` with the ID from the evidence
preview. In AVUI, prefix a line under **File passages** with `!` to mark
it required. A vote needs a verified rationale citation to each marked
passage. A quote in the objection or verification field does not fulfill
this requirement. Other voters still need one verified rationale citation.
If a required passage disappears during a refresh, choose its replacement
explicitly before applying the refresh.

### Review the votes affected by a changed source

A native swarm worker can supply the exact file fragment behind a vote. From the swarm’s workspace, run `wairu council reads BATCH --member 1` to inspect the worker’s numbered reads. Each row gives the source path, file revision, first and last row, character columns and a receipt ID. A non-null `confirmation` identifies the assistant response and service whose prepared context contained the paired tool result. The list supports `--generation`, `--after` and `--limit`. In a lite or AVUI session, `/council reads BATCH` displays the same addresses.

A saved code search receipt can also supply a passage. With `wairu council run`,
`/council run`, or a follow-up poll, use `--cite-receipt 'reader=search.json#1'`
to give `reader` the first hit. Wairu checks the current file revision and
selected columns before sending only those source bytes to that seat. Use
`--preview-roster` and `--expect-evidence SHA256` to pin a council run to the
reviewed evidence. With other file citations, add `--source-workspace` to use
the same working-copy scope. The sealed sources view retains the receipt digest
and rank after the input receipt file is removed.

To cite the exact search a Swarm worker ran, open `wairu swarm timeline BATCH`
and copy the worker turn ID and sequence from its successful
`search_review_index` result. Use the one-based rank in that result.

```sh
wairu council run --question 'Which recovery path needs a regression test?' \
  --option 'Writer' --option 'Recovery' \
  --seat reader=INSTANCE:MODEL --seat maintainer=INSTANCE:MODEL \
  --cite-receipt 'reader=swarm:BATCH/TURN/RESULT#1' --preview-roster
```

From the original workspace, use
`wairu swarm receipt BATCH TURN RESULT --export-search search.json` to create
the equivalent private portable receipt. The direct grant uses the saved
ranking and verifies the current source bytes.

### Cite an archived web passage or finding from a Swarm

In AVUI, open `/council`, choose a roster, and select **Research
findings** in the brief. Browse operator swarms, open a finding's
receipt, and review the verified excerpts. **Choose voting seats**
grants the whole finding to each selected seat. Return to the brief
and preview the Council before starting the vote. The archive and
exact evidence are checked again before dispatch.

Run `wairu swarm research-findings BATCH` from the original workspace to
list the findings recorded by an operator Swarm. Use `--member N` to filter
by the original member ordinal or `--json` to get structured references.
Repeated observations of the same job and finding appear together, with
their worker and receipt coordinates newest first. The listed status comes
from each saved result. Supported and contested receipts show a Council
selector.

Open `wairu swarm receipt BATCH TURN RESULT --output` to read the saved
content. For an individual web passage, start from `wairu swarm timeline
BATCH --member N` and open its result receipt. Findings can come from
`research_read_claim` or a durably recorded `research_claim` submission,
including a recovered submission. For an older claim without a durable
submission receipt, reopen it with `research_read_claim` first.

```sh
wairu council run --question 'What does the retained guide support?' \
  --option 'Adopt the procedure' --option 'Request more evidence' \
  --seat reader=INSTANCE:MODEL --seat reviewer=INSTANCE:MODEL \
  --cite-receipt 'reader=research:BATCH/TURN/RESULT' --preview-roster
```

Preview shows the source IDs, hashes and seat grants. For the run, replace
`--preview-roster` with `--expect-evidence SHA256`, using
`evidence_preview.sha256`. Add a grant for every voter if you use
`--require-citations`. For a named follow-up vote, use the same receipt
selector with `wairu council poll` and its `--preview` and `--expect-plan` flags.

The original `wairu.research.host_store_dir` must be available during
admission. Wairu uses llmcore to verify the snapshot and extraction locally.
A finding must still have checked evidence when the Council freezes it.
The selected seat receives the whole finding, including both supporting
and contradicting passages for a contested claim. Frozen citations
identify the original claim and each passage's stance.
The sealed Council keeps the granted text and uses passage-relative UTF-8 bytes
for ballot citations. Research grants use an operator Swarm. Add a repository
grant such as `--cite 'reviewer=docs/migration.md:1-20' --source-ref HEAD`
to review both sources in one Council. Workspace files, registered index chunks
and code search receipts can also accompany the web grant.

Use `wairu council inspect ID --sealed-sources --json` to inspect the
binding later. When reviewing a repository change, keep the archived passage
with `--allow-source research:SNAPSHOT_ID`, using `source` from the evidence
preview. Use `git:PATH`, `workspace:PATH` or `index:PATH` for the other
grants in the same comparison. Preview the change with `wairu council sources`
and submit the approved digest with `wairu council review ID refresh`. Voters
whose evidence changed receive new requests. An unmodified archive grant
retains its sealed bytes and citation coordinates. Open a new Council with
a new receipt to review fresher web evidence.

### Inspect recorded workspace reads

To capture reads from Darwin Swarm worktrees, set
`observe_source_reads = true` under `[wairu.swarm_darwin]` before launching the
batch. With a supported scheduled or budgeted route, confirmed single reads
and individual pages from `read_file_ranges` can be selected in a Council.

To reopen the historical rows, run `wairu swarm reads BATCH --member 1`,
then `wairu swarm read BATCH READ_ID --member 1`. In `wairu swarm attach BATCH`,
select a worker and press `l` to open its reads. In council evidence, select
a claim and use its **Open worker read** action. Confirmed reads show the
saved rows even after the working file changes. A sealed council passage
can also verify an older receipt whose native feedback was unavailable.

Grant an individual read to a named seat with the following command. Substitute your batch ID and the `#` number from the read listing. You can also use the full receipt ID after the slash.

```sh
wairu council run --question "Which migration should we ship?" \
  --option incremental --option atomic --preset migration \
  --cite-read "analyst=$batch/#7" --source-ref HEAD
```

Wairu checks the worker’s entire file revision against the selected Git blob and reconstructs precisely the displayed rows, including partial Unicode lines. A worker may have read an uncommitted file. Choose a commit containing those exact bytes to use that receipt. Each voter receives only its assigned passages. The saved memo links its delivery to the worker, generation and original read. A replacement selected in a later round has its own Git evidence. The worker’s original read remains inspectable on the earlier round. The read listing contains coordinates and digests. Worker-written summaries can contain source text. This path needs llmcore’s paired tool-result observations and Semantiscan’s source display windows.

Committed swarm reads already identify their Git commits. Omit `--source-ref`
and grant both receipts to compare the base and head in the same council.
Each seat sees only the granted pages and their commits. `--preview-roster`
lists the scoped commit for each page. `wairu council inspect ID --sealed-sources --json`
reopens the original pages from the sealed round.

After a crash, the AVUI read listing and council evidence view can show a saved reply confirmed in a later generation. The original read and request retain their generation. A confirmation recovered from the saved reply can grant the same source passage without executing the read again.

Use `--cite SEAT=PATH:FIRST-LAST` to send selected lines of a committed Git file to a seat. Lines are one-based and inclusive. Paths are relative to the current workspace. The source defaults to `HEAD`; use `--source-ref REF` to select a branch, tag or commit. Wairu resolves that name once for the whole packet and records the exact UTF-8 bytes in its private journal. This feature uses the Semantiscan source-passage API. The example assumes the migration preset above and two committed Markdown files.

Git sources default to 8 MiB each, with a 64 KiB encoded evidence packet. Set `git_source_max_mib` in trusted user config or in a profile passed with `--config`. It accepts integers from 1 through 64. Sources above 8 MiB require Semantiscan's streaming passage API.

```toml
[wairu.council]
git_source_max_mib = 64
```

The setting applies to new citations and live comparisons in the CLI, REPL, and AVUI. Accepted refreshes resume from the frozen packet. The streaming path verifies each granted blob in blocks and checks quotes and replacement lines in the same scan.

Use `--cite-json 'analyst=config.json#/database/timeout'` with `council run`,
`council poll`, or their `/council` equivalents to grant one exact JSON value.
Git `HEAD` is the default. Select another commit with `--source-ref`, or use
`--source-workspace` for the current working copy. Repeat `--cite-json` to
grant additional values. `--preview-roster` shows the recorded pointer and byte
range before a run. Pointer syntax follows RFC 6901. Use `~1` for `/`, `~0` for
`~`, and `0` for the first array element. An empty pointer after `#` selects
the root value. Use a relative source path without `#`.

Wairu parses up to 8 MiB of UTF-8 JSON per file, with up to 128 levels of
nesting and 2,048 UTF-8 bytes per pointer. Duplicate keys and invalid JSON
fail admission. The evidence preserves original spelling and whitespace
inside the selected value. The 64 KiB packet limit still applies. Comparisons
re-resolve the pointer in the granted revision. Identical bytes at a new offset
are reanchored. A changed or missing value requires review even if its old
text appears under another key. Claims from a JSON citation are checked within
the value at the original pointer, so a quote can still match after other
parts of that value change.

To approve an updated value at the same pointer or select a different field
in the same granted file, add `--replace 'ENTRY_ID=#/database/timeout'` to
`council sources` or `council inspect`. The AVUI refresh draft includes the
same selector, or you can pass it to `council review ID refresh` with the
comparison digest. Use `--replace 'ENTRY_ID=#'` for the root value or
`--replace ENTRY_ID=FIRST-LAST` for a line range. The comparison must resolve
the replacement before Wairu can approve it.

In a running AVUI session, select a changed JSON citation and choose **Preview
changed JSON value**. Wairu opens the comparison with the current value at
the recorded pointer. From there, **Draft source refresh** puts the pinned
approval in the composer for you to submit.

```sh
first=$(wairu council run --preset migration --question "Which migration should we ship?" \
  --option expand-first --option cutover --review-between-rounds \
  --cite analyst=migration.md:1-3 --cite reviewer=rollback.md:1-2)
id=$(printf '%s\n' "$first" | jq -r '.council_id')
```

After committing a source change, preview what it means for the sealed votes. Repeat `--allow-source` for every recorded path you still authorize. An omitted path appears as withdrawn. The preview reads only the granted paths and makes zero model calls.

```sh
changes=$(wairu council sources "$id" --against HEAD \
  --allow-source migration.md --allow-source rollback.md)
printf '%s\n' "$changes" | jq '{entries, seats, review_seats}'
```

Each seat lists the passages in its vote’s evidence basis and any literal quotes it cited. The host checks a quote’s wording, field and position against the passage the seat received. You can see when a larger passage changed but a quoted sentence still matches. Voting eligibility after a refresh considers every passage that reached the seat, including passages the model did not cite.

Add `--show-passages` to inspect the exact original and proposed text before you approve. The CLI returns a `passages` object keyed by the entry IDs in the comparison. The REPL and AVUI show each pair with its byte offsets. Missing, withdrawn and unreadable files contribute no text. The same comparison digest applies with either display.

For a keyboard-operated comparison, open the same seal in AVUI. The standalone
command is `wairu council inspect`. Inside a running AVUI session, use
`/council inspect` with the same options.

```sh
wairu council inspect "$id" --allow-source migration.md --allow-source rollback.md
```

Use the arrow keys to select a claim and Enter to open it. The original and
proposed panes mark the cited bytes with ⟦brackets⟧. Tab moves between the claim
details and the passages. Narrow terminals stack the panes. Add `--round N`
for a historical seal or `--json` for the same comparison as structured output.
On a live owner boundary, press End in the claim list to reach the actions.
In the running session, **Draft source refresh** returns the pinned command
to the composer. Review it there and submit when ready.

To compare two citations, press Space on the first claim to pin it. Move to
another claim and press Enter to see both seats' stances, quotes and source
revisions. Tab moves between the independently scrollable panes. Enter on
the pinned row opens its original and proposed passages. Space on that row
clears the pin.

For a script, read the `claim_id` fields in `council inspect --json` for the
same seal. Supply two different IDs in display order. Existing source grants
still apply. A pair can include a withdrawn row, which shows its outcome.

```sh
wairu council inspect "$id" --round "$round" --recorded --json \
  --allow-source migration.md --allow-source rollback.md \
  --claim "$left" --claim "$right"
```

Omit `--json` to open the selected pair directly in AVUI. `--recorded` reads
the sealed passages after a source store is retired.

A unique moved passage gets new coordinates. A changed, missing or ambiguous passage drops out of the proposed packet unless you select a replacement. Add `--replace ENTRY_ID=FIRST-LAST` or `--replace 'ENTRY_ID=#POINTER'` to **both** the preview and the approval. An unreadable file type must be resolved or its grant withdrawn before the refresh. Review the preview, then approve the exact comparison at the owner boundary.

```sh
seal=$(printf '%s\n' "$changes" | jq -r '.seal_seq')
rev=$(printf '%s\n' "$changes" | jq -r '.brief_revision')
digest=$(printf '%s\n' "$changes" | jq -r '.comparison_sha256')
commit=$(printf '%s\n' "$changes" | jq -r '.compared_commit')
wairu council review "$id" refresh --seal "$seal" --revision "$rev" \
  --comparison "$digest" --against "$commit" \
  --allow-source migration.md --allow-source rollback.md
```

A refresh consumes one review round. It carries forward unaffected stances with a link to their prior seal. Only voters whose evidence changed receive a fresh request. They see the current authorized passages and the original question. A fully unchanged round can seal offline. Ordinary `pass` or `redirect` uses the currently admitted packet. A preview changes that packet only when you approve its refresh. Classic REPL and AVUI support `/council sources` and show the approval command for the active boundary. Add `--round N` to inspect an earlier sealed round.

## Global Options

These apply to the top-level `wairu` invocation (before any subcommand):

| Option | Description |
|--------|-------------|
| `--version`, `-v` | Print version and exit |
| `--config`, `-c PATH` | Config file (also `$WAIRU_CONFIG`) |
| `--verbose`, `-V` | INFO-level console logging |
| `--debug` | DEBUG-level console logging |
| `--print`, `-p PROMPT` | [Headless mode](#headless--scripting-mode): one turn, then exit |
| `--output-format text\|json` | Headless output format (default `text`) |
| `--allowed-tools NAMES` | Headless: comma-separated tools to auto-approve |
| `--permission-mode MODE` | Headless approval policy (see below) |
| `--image PATH` | Headless: attach a local image (needs a vision model) |
| `--provider NAME` | Headless: LLM provider |
| `--model NAME` | Headless: model |

> Note the position-dependent short flags: at the top level `-p` means
> `--print`. Inside `run` / `fly` / `research`, `-p` means `--provider` and
> `-m` means `--model`. The global `--provider` / `--model` (used with
> `--print`) have **no** short form.

The CLI writes `wairu/logs/wairu.log` under the absolute `XDG_DATA_HOME`, which
defaults to `~/.local/share`. The journal uses the same data home. Use
`--verbose` or `--debug` to mirror logs to the console.

## Commands

### run — interactive REPL

```bash
wairu run [--provider/-p NAME] [--model/-m NAME] [--session/-s ID]
          [--tui/--no-tui] [--record-turns/--no-record-turns] [--persona NAME]
```

Starts a streaming conversational session with native tool calling and
interactive approval. This is also the default command (`wairu` with no
subcommand runs it).

```bash
wairu run                                        # defaults from config
wairu run -p deepseek -m deepseek-chat
wairu run -s headless-1a2b3c4d                   # resume a session by id
wairu run --continue                             # reopen the newest recorded conversation
wairu run --no-tui                               # plain-text mode
wairu run --persona reviewer                     # start under a persona (F7)
```

`--model auto` enables the [smart router](#smart-model-router) for the session.
In Lite, `--provider INSTANCE --model MODEL` pins that configured instance and
model even when an automatic pool is configured. The same selection works
with `--model INSTANCE:MODEL` and in headless Lite runs.

#### Save an interactive profile

Use `wairu run --record-turns` for recoverable Lite turns. Add
`--continue` to reopen the latest recorded conversation or `--no-tui`
for the classic terminal. `--no-record-turns` disables recording for one
session. The following profile enables these interactive defaults.

```toml
[wairu.interactive]
tui = true
tui_backend = "avui"
record_turns = true
```

Start with `/av/venvs/wairu/bin/wairu`, adding `--config PATH` when you choose
a separate profile. Recording retains prompts, approvals, and tool results in
the local journal. It requires the Lite engine and works with the classic REPL
too. `wairu run --no-record-turns` overrides the profile for one session. Use
the same override to launch Darwin from a recording-enabled profile.
`wairu run --resume-turn ID` reopens the saved turn with recording enabled.
Headless `wairu -p` uses its own `--record-turn` option.

#### Require verification in the terminal

```sh
wairu run --record-turns --require-check 'python -m pytest -q'
```

This starts recorded Lite and asks the model to propose that exact local
command after its other tool work. Review and approve the verifier as you
would any other shell call. Wairu shows the recorded exit beside the answer.
If the check fails or lacks a confirmed passing exit, the turn stays
unverified and queued follow-ups pause. Read the outcome again with
`/usage last` or inspect the command and its output with `/tools checks`.
In AVUI, `/tools checks pick` opens the recorded checks. Select one to see
its exit and choose **Open verified stdout or stderr** to page through that
check's retained output. Supply a turn ID to browse an earlier turn in the
same conversation.

The flag applies to new coding turns in this launch. Planning turns use their
read-only catalog. Use `wairu run --resume-turn ID` to reopen an interrupted
turn with its saved verifier and approval. A recorded shell exit is reused on
recovery. The command is sent to the model and stored in the private journal.

In a recorded Lite terminal, `/verify` shows the current command and
`/verify python -m pytest -q` changes it for new turns. Use `/verify reserve`
to keep the final tool round for that command, or `/verify unreserve` to
restore the ordinary tool budget. For example, `/tools limit 4` with the
reservation allows three ordinary rounds and one for verification. Normal
tool approvals apply. Select the same policy at launch with this command.

```sh
wairu run --record-turns --require-check 'python -m pytest -q' --reserve-check-round --max-tool-rounds 4
```

Use `/verify save` to save the command and reservation for this checkout's
recorded Lite sessions, including ACP. `--require-check` supplies the command
and `--reserve-check-round` opts into the reservation for this launch.
When `--require-edit` and a required check apply to the same turn, Wairu
reserves the final round automatically if at least two rounds are available.
Use `/verify unreserve` to override that default for the current selection.
Use `/verify --tail-lines 8` to bind an eight-line preview per output stream
to the selected command, or `/verify --tail-lines 0` for the default preview.
The workspace default stores the preview with the command. At launch,
`--check-tail-lines N` sets it alongside `--require-check`.
Use `/verify default` to reload it, or `/verify off` to disable the check for
this terminal. Saving while it is off clears the default. A resumed turn
keeps its admitted command and round limit.
`/status` shows the selection for new turns. `/status` and `/usage last`
also show the latest recorded verifier outcome during
a turn, including a failed check while the model is working on a repair.
A passing check becomes superseded if a later tool may change the workspace.
An ordinary built-in `read_file` preserves the recorded verdict once its
read-only result settles. This applies to passing and failing checks.

#### Generate workspace instructions

Run `/init` after selecting a model. Wairu inspects the project and proposes
an `AGENTS.md` at the nearest checkout root, or in the current directory
outside Git. It reads existing instructions before proposing an update. File
changes use the session's normal edit permissions and approvals.
With scoped instructions enabled, a new recorded turn reads the saved guidance.

#### Choose providers and models in the terminal

Use `wairu run --tui-backend avui` for the AVUI
pickers. If the startup route is unavailable, use `/model INSTANCE:MODEL`
to select a route with an exported key, or `/provider` to set up a key.
`/status providers INSTANCE` shows the local configuration and key source.
Use `wairu --config PROFILE config validate` to check a profile offline.
It checks startup provider names against the same inventory as `/provider`.
Unreadable files, syntax errors and known type mismatches return exit status 1.
Copy a route such as `openrouter:google/gemini-3.5-flash` from `/status` or
`/usage` into `/model` to use it again.
Use `/provider check INSTANCE[:MODEL]` to test reachability and see whether
the exact model appears in the endpoint's text catalog. Without an argument,
it checks the current direct route. The check reports missing credentials,
rejected authentication, rate limits, and endpoint failures when observed.
It leaves the selected route and saved catalog untouched. A public listing
can answer even when a key is unusable for chat. Use `/provider refresh`
when you want to update the picker from the listing. Refresh reports added
and removed model IDs and changes to advertised limits, capabilities or
reasoning effort. It flags changes that affect the selected route. Use
`/provider changes INSTANCE` to reopen the last successful comparison in
this run without another provider request.
The report identifies which settings it used. Add `--profile` to check saved
edits before reloading. That probe uses the profile's default model unless
you provide an exact `INSTANCE:MODEL` and keeps the active conversation route.
When you want to verify actual generation, use
`/provider check INSTANCE:MODEL --chat` or
`wairu status --check-provider INSTANCE:MODEL --check-chat --json`.
The chat probe sends a fixed prompt without tools or conversation history.
It requests at most 64 output tokens and can incur a provider charge.
The report shows whether assistant text arrived, elapsed time, and any
provider-reported token counts. Conversations using a spending budget or a model
pool use regular chat for a metered test.
To test a specific reasoning combination, add `--effort LEVEL` to the slash
command or `--check-effort LEVEL` to `wairu status --check-chat`. Wairu checks
known levels and consults the official OpenRouter catalog for that endpoint
before sending. A probe leaves the conversation route in place.

Use `/provider check INSTANCE:MODEL --tools` or
`wairu status --check-provider INSTANCE:MODEL --check-tools --json` to verify
buffered native tool calling before using a model for coding. Wairu offers a
single diagnostic tool and checks that the model can call it with valid
arguments, accept the matching tool result, and return the value from that
result. The probe uses no workspace tools, files or conversation history.
It runs up to two inference rounds, requests a 256-token output limit on each,
and can incur provider charges. The report shows the stage reached and the token counts
the provider supplied. Choose a lower supported `--effort` or
`--check-effort` if the model reaches the probe's output limit.

When present, the CLI uses the tokenizer files in the virtual environment’s
`share/tiktoken` directory. `TIKTOKEN_CACHE_DIR` can select another location.

Type `/provider` to choose a configured provider and switch to its default
route. Ready entries appear first. Choose an entry marked as missing to
enter a key or choose **From file** to import a named dotenv entry. Choose
**Session** to keep the key in memory for this run or **Keyring** to save it
when the system keyring is available. Enter the file path and exact variable
name in the two hidden prompts. Paths can contain spaces. In AVUI, type to filter by
provider name or key status, such as `openr`, `environment`, or `missing`.
Use the arrow keys and Enter to choose a match. Type `/provider list` to
inspect the same entries, or `/provider openai` to select one directly.
Choose **Manage provider keys** inside `/provider`, or open
`/provider credentials INSTANCE` directly. The menu shows the key source and
destination. For a Wairu-managed key, use it for this session, save it to the
system keyring, replace it, import a named dotenv entry, or remove it. Removal
asks you to confirm the destination. The menu keeps the conversation on its
current route.

Add an OpenAI-compatible endpoint to the active TOML profile with
`/provider add NAME BASE_URL MODEL`. Supply an HTTPS address or an HTTP
loopback address and the provider's exact model ID. Guided setup offers
**OpenAI Chat Completions** (the default) and **OpenAI Responses**. With a
typed command, use `--protocol openai-responses` for a Responses gateway.
Pass the API base such as `https://relay.example/v1`, leaving the operation
path to llmcore. `/status providers NAME` shows the configured protocol.
Select the new provider to open hidden key setup, or use `/auth add NAME`
to save its key separately.
Add `--key-env VARIABLE` to designate an exported key, or `--no-key` for an
endpoint that accepts unauthenticated requests. Use `--context TOKENS` when
the endpoint does not report its model's context window.

```text
/provider add research-gateway https://relay.example/v1 team/chat-model
/provider research-gateway
/provider add response-gateway https://relay.example/v1 team/reasoning-model --protocol openai-responses
/provider response-gateway
```

Use `/provider edit NAME` with `--model MODEL`, `--url BASE_URL`,
`--protocol openai-chat|openai-responses`, or `--context TOKENS` to update
a gateway created with `/provider add`. Use `--clear-context` to restore the
default window. Add `--apply` to save the change and reopen the current
conversation in the same terminal. Wairu checks that the conversation can
reload before saving. When changing an address that uses an environment key,
choose the new destination's key source with `--key-env VARIABLE`,
`--prompt-key` for hidden key entry, or `--no-key`. Use `/reload` between turns
to apply edits saved without `--apply`. The provider picker marks pending
changes, and `/status` and `/status providers INSTANCE` list affected
settings for the loaded gateway. New selections of that gateway wait for
the reload. Use `/provider check --profile` to test the saved configuration
explicitly.
A saved key belongs to its original destination.

To remove a gateway created by `/provider add`, switch away from it if it is
active and run `/provider remove NAME --apply`. This updates the active TOML
profile and reopens the conversation. Omit `--apply` to save the removal for
the next launch or `/reload`. To clear its stored or session key, run
`/auth remove NAME` before removing the gateway.

Type `/model` to choose a provider, a chat model and its supported reasoning
effort. If AVUI has no usable model client, Enter opens the picker and keeps
your prompt in the composer. After selecting a route, press Enter to send it.
Press **F6** in the AVUI composer to open the same picker with your draft in
place. Choose a model, then use **Preview draft context** on the effort screen
to estimate how much room the draft and current history leave on that route.
In the effort menu, **Test chat** sends one short request and **Test native
tools** checks a synthetic tool round trip with up to two requests. When the
model offers multiple efforts, choose which one to test. The result shows the
requested effort, and a successful result offers **Use tested route** to apply
that exact provider, model, and effort. The picker keeps your draft and active
route while running the test. `/status providers INSTANCE` shows the last
probe's requested effort. If the provider rejects authentication, use
**Manage provider keys** from the result.
Esc returns to the draft. Enter `/model INSTANCE:` to open that provider's
model list. Use `/model pick INSTANCE QUERY` to open it with a filter, for
example `/model pick openrouter gemini has:tools`. The model list puts your saved
`/provider default INSTANCE MODEL` preference first, even for a custom ID,
and marks the current and configured
default models. In AVUI, type to filter the list, use the arrow keys to move, and press Enter
to choose. The effort screen shows token limits, capabilities and base rates from
the model card when available. It also shows context, output and capability
details from the last provider listing, where llmcore supplied them. In the
classic picker, type `?MODEL` to see the same details before choosing. Previews
use local metadata. Search matches every typed word anywhere in the model ID.
Use `:next` and `:prev` to browse later pages without changing your filter.
At the classic provider list, type `:add` to configure an OpenAI-compatible
endpoint. In AVUI, filter for **Add OpenAI-compatible endpoint**.
Enter `=MODEL` to choose an exact ID that the picker hasn't listed. On an
eligible OpenRouter route, **Fetch provider efforts** loads the supported
levels for that ID before you switch. The classic effort prompt offers the
same action as `:refresh`.
Use `/model find [QUERY]` or choose
**Find models across providers** in the AVUI picker to search all configured
providers at once. For example, `/model find openrouter inkling` matches the
provider and model together. The search uses local catalogs and cards, puts
ready providers first, and opens key setup only if you choose a route that
needs it. Confirm the model and effort to switch.

Use `/model find has:vision has:tools` to require both capabilities. The
same filters work after choosing a provider in the picker and in
`/provider list INSTANCE [QUERY]`. Use `has:schemas` for structured output
and `has:reasoning` for reasoning. Combine these terms with model names.
A model card supplies the capability filters when available. For a model without
a card, the filters use tools, vision and reasoning flags from its listing.
The `has:schemas` filter and the dedicated picker for a staged image use model cards.
Listing details are suggestions for choosing a model. Request validation and
runtime context preparation still use the adapter and model configuration.

A typed route uses `INSTANCE:MODEL`, so slashes in model IDs are
preserved. The older `INSTANCE/MODEL` spelling also works for configured
instances.

Use `/model back` to switch to the last different route in this conversation.
Use `/model recent` or **Recent routes** in the AVUI model picker to choose
from up to eight distinct earlier provider, model and effort combinations.
The first switch keeps the working launch route in this list. Reopening the
conversation keeps the list within the same workspace and configuration
profile. Wairu checks the saved provider destination again before switching.

Tab completes configured instances, model IDs and supported effort levels
from the local catalog. In a draft such as `/model openrouter:thinking`, Tab
uses the model name within that provider. `/provider`, `/provider refresh`,
`/login`, `/logout` and the instance field of `/auth` also accept Tab completion.
Tab works at the end of an earlier argument too. For example, place the caret
after a partial model ID to complete it and keep the `--effort` that follows.
With `/provider check --chat` or `--tools`, Tab after `--effort` lists the
levels Wairu knows for the loaded route.
In AVUI, typing `/` opens the command list with descriptions from the same
registry as `/help`. Keep typing to filter. After moving the selection with
the arrows or Page Up and Page Down, Enter inserts that choice. Press Enter
again to submit the draft. Tab completes the common prefix or the selected
choice. Escape closes the list and keeps your draft.

Use `/provider default INSTANCE MODEL [--effort LEVEL]` to remember a preferred
route for a provider. For example, `/provider default deepseek deepseek-v4-flash
--effort max` saves both selections. Keep the full model ID for a provider such
as OpenRouter, as in `/provider default openrouter thinkingmachines/inkling-2-mini`.
The preference applies to `/provider INSTANCE`, the provider picker, and direct
`--provider INSTANCE` launches without a model, including headless Lite. It is
scoped to the current configuration profile and provider destination.

On launch, `--effort LEVEL` overrides the saved effort and `--effort default`
uses adapter defaults. An explicit model also uses adapter defaults unless you
supply `--effort`. Console completion offers the effort levels Wairu knows for
the model. For a model whose levels come from OpenRouter, fetch or refresh the
provider's catalog before saving an effort. Wairu checks that effort against
the catalog before sending a request in a new run.

`/provider default [INSTANCE]` shows the preference or configured model. Save
only the model to clear its preferred effort. Use `/provider default INSTANCE
--clear` to restore the configured model. Saving applies to future route
selections. A recorded turn uses the route admitted when it began.

Use `/provider list INSTANCE [QUERY]` to search the local inventory without
making a provider request. Each model shows its sources, including a saved
preference, the current route, the provider default, a saved or live listing,
and model cards. Search terms can appear anywhere in the model ID.

Use `/provider refresh INSTANCE` to fetch that configured provider's model
list. Omit the instance to refresh ready providers that support live listing.
Inside `/model`, submit `:refresh` in the model search or choose **Refresh from
provider** in AVUI. Use `=MODEL` to enter an exact ID outside the listing. The
picker keeps the current and configured defaults first,
then shows provider-listed IDs and bundled models. Successful refreshes save
model IDs and bounded capability and token-limit details for the current profile
and gateway in the private local journal.
The picker labels a restored list and shows when it was fetched. You can also
see that date with `/status providers INSTANCE`. If a refresh fails, the last
matching listing remains available. Listings fetched with a session-only key
last until you exit Wairu. A credential change clears the previous listing and
discards any outstanding refresh under that credential. When refreshes overlap,
the most recent request can update the inventory.
The picker and refresh use the loaded provider settings. To enter a key for an
edited destination through the picker, apply the profile with `/reload` first.

For the official OpenRouter catalog, `/provider list` and the model preview
show any advertised input, output, and cache token rates in USD per million
tokens. A saved listing keeps those rates and its fetch time. Use
`/provider changes INSTANCE` to see rate changes from the latest refresh.
Budget estimates and provider-reported charges retain their own sources.

For an exact OpenRouter model, compare the upstream endpoint tags, token
limits, supported parameters and prices through the public catalog.

```sh
wairu model endpoints z-ai/glm-5.3-flash
wairu model endpoints z-ai/glm-5.3-flash --endpoint relace/fp4 --json
```

Use `/model endpoints AUTHOR/MODEL [--endpoint TAG]` in AVUI or the classic
terminal. The lookup uses no API key. The text view shows standard token
rates per million. JSON preserves every published price field as an exact
decimal string. `full_window_prompt_usd` is the listed context length
multiplied by the input token rate. It measures only that prompt component.
An exact tag filter requires one matching catalog row.

Save an upstream as a named OpenRouter provider when you want to use it
for a conversation or a swarm. Choose a tag from the model's endpoint
listing. In AVUI, choose **Create an OpenRouter endpoint profile** from
the model's effort menu to compare rates and give the profile a name.

```sh
wairu model endpoint-profile chess-pareto z-ai/glm-5.3-flash \
  --endpoint pareto-inference/nvfp4
wairu swarm run --task "Review the chess move tests." \
  --model 'chess-pareto:z-ai/glm-5.3-flash?effort=low'
```

The profile command also works as `/model endpoint-profile`. Select the
instance with `/provider chess-pareto` or
`/model chess-pareto:z-ai/glm-5.3-flash --effort low`. The saved profile
contains the name of the key variable. It defaults to
`OPENROUTER_API_KEY`, and `--key-env VARIABLE` selects another.
`/auth add chess-pareto` can store a key for the named instance.
The upstream restriction travels with the requests. The saved swarm
policy must still match when retrying or following up with a worker.

For a loaded vLLM gateway, including one being selected in `/model`, refresh
also gives llmcore the context window reported for each served model. Use
`/context DRAFT` to see the window Wairu will use in its local preview. These
limits belong to the individual gateway client and last until it closes.
If you fetched a listing before opening the gateway, refresh it again after
selecting it to load its context windows.

When the native OpenRouter catalog declares effort levels, `/model` and
`/effort` use those levels for the listed model, including models without a
bundled card. A restored listing offers model IDs for selection. Refresh the
provider to get its current reasoning controls. If a refresh removes your
current effort, choose another level with `/effort` before sending the next prompt.
When you reopen a recorded conversation that used a catalog-listed effort,
your first new prompt rechecks the provider listing if needed. If the model
or level is unavailable, Wairu stops before sending the prompt. Replaying a
saved turn uses the effort from its original admission.

```text
/model openai:gpt-6-luna
/model openrouter:thinkingmachines/inkling-2-mini
/model show
/effort
/effort default
```

You can select the same route before opening the terminal:

```bash
wairu --model deepseek:deepseek-v4-flash --effort max
wairu run --model openrouter:thinkingmachines/inkling-2-mini
wairu --record-turn -p 'Review the current changes' --model deepseek:deepseek-v4-flash --effort max
```

`--model INSTANCE:MODEL` leaves slashes in the model ID intact. Without
`--provider`, the legacy `--model INSTANCE/MODEL` spelling also works for
configured instances. Use `--provider INSTANCE --model MODEL` to pass a raw
slash-containing model ID to that provider. An explicit
`--effort` applies to a new direct Lite conversation or headless turn. For native OpenRouter
models whose bundled metadata doesn't cover the selected effort, startup
checks the provider's model listing before accepting the route. If validation
fails, the terminal explains why and lets you choose another route. A headless
recorded Lite run saves the exact provider, model and effort before sending when
you choose a direct route, including with `--provider INSTANCE --model MODEL`.
Resume with `wairu --resume-turn ID` and the original approval options. If the
provider destination changed, Wairu stops before resending. Use `wairu turn
show ID` to see the saved selection.

These switches apply to the current conversation. `/model ... --effort LEVEL`
selects an explicit supported effort in Lite. When the requested OpenRouter
level needs live metadata, Wairu checks the model listing before changing routes.
Wairu remembers explicit route
choices and the `/model auto` setting for that conversation in the same
workspace and config profile. Reopen with `wairu run --session ID`, `--resume`,
`--continue` or `/sessions` to use that preference for new prompts. Explicit
launch flags apply to that launch. Interrupted turns and `--resume-turn` use
their saved admission. Budgeted and pooled reopens use their recorded routes.

Wairu validates the saved provider's adapter and destination on reopen. If
the binding changes or the route becomes unavailable, choose a route with
`/model` before sending another prompt. A first new request can recheck effort
levels that came from a provider catalog.

Use `/model save fast` to name the active provider, model and effort. Reuse it
with `/model use fast`, or select it from **Saved routes** in the AVUI
`/model` picker. `/model saved` opens that list directly. The classic REPL
prints the list. Saving an existing name updates it. `/model forget fast` removes
the name. Named routes stay available across workspaces using the same
config profile. They keep a fingerprint of the provider configuration so
selecting one after an endpoint change asks you to choose and save it again.

Launch in Lite with a named route using `wairu --route deep` or
`wairu run --route deep`. For one headless turn, use
`wairu --route deep -p 'Review this change'`. The name supplies the provider,
model and effort together. A recorded turn saves the resolved route, so resume
by turn ID alone even if you have since removed or updated the name.

Use `/model default save` to use the selected provider, model and effort in
future interactive launches of this config profile. `/model default` shows
the saved choice. `/model default clear` restores configuration-based startup.
Wairu stores the preference in its local journal. Explicit provider or model
flags, `--model auto`, and resumed conversations take precedence. If the
saved provider's adapter or address changes, or the selected engine cannot use the
saved effort, startup uses the configured route and explains why.
Startup validates preferences offline, including routes chosen from an
OpenRouter listing. Before its first new request, Wairu refreshes the listing
and asks you to choose again if the saved effort is unavailable.

From a shell, use the same `--config` profile you use to launch Wairu.
The `auth` commands run without initializing a provider or opening a conversation.

```sh
wairu --config profile.toml auth list openrouter --json
wairu --config profile.toml auth add openrouter
wairu --config profile.toml auth add openrouter --env-file /path/to/private.env --env-var OPENROUTER_API_KEY_NEW
wairu --config profile.toml auth remove openrouter
```

`auth list` shows the effective source, destination origin and environment
variable name when available. `auth add` accepts the key through a masked
terminal prompt. `auth remove` deletes the saved entry for the current
provider instance, adapter and endpoint. Environment and configured keys
keep precedence. A running conversation can refresh its existing client
with `/login` or `/logout`.

An OpenAI-compatible gateway uses its own credential. For an instance
named `work`, use `WORK_API_KEY`, configure `api_key_env_var`, or save
the key with `wairu auth add work`. The `openai` instance can use
`OPENAI_API_KEY` with its configured OpenAI proxy. An instance declared
with `type = "groq"` uses Groq's default endpoint unless the profile
sets a different URL.

Use `--env-file` with `--env-var` to import or replace a saved key from one
exact dotenv entry. The importer decodes that entry literally and saves its
value in the system keyring for the selected provider and destination. It
resolves the profile from configuration and the inherited environment, with
implicit dotenv discovery disabled during import. An explicit file variable
takes effect when the next client uses the saved key as its credential source.

`/auth` lists credential sources. `/login openai` or `/auth add openai`
opens hidden key input. Wairu uses Secret Service on Linux and Windows
Credential Manager on Windows. Windows saves the key for the current user
on the current computer and accepts keys up to 2,560 bytes. When the picker
needs a key and the vault is unavailable or the saved
key is locked, it offers hidden input for this interactive session. Use
`/auth session openai` to choose that option directly. The key stays in memory
until this Wairu launch exits, including across `/new` and `/resume`. It is
bound to the configured provider and destination. Exported or configured keys
take precedence. Wairu passes the in-memory key directly to the provider client.
Use `/auth save openai` to save the current session key in the system vault
without re-entering it. Wairu verifies the saved key before releasing the
in-memory copy. If a different key is already saved for the route, use
`/auth add openai` to replace it through the hidden prompt.

`/login` rotates the key in the system vault. `/auth session` can replace the
active key for this launch. Wairu refreshes the affected client at the same
destination and keeps the selected model and conversation. A new vault key
supersedes a session key for that destination. If the provider cannot open
with the new credential, the previous client stays released.

`/logout openai` and `/auth remove openai` forget the launch's session key
and remove the vault entry for the current destination. Wairu releases the
affected client, including the launch's default provider. Use `/login` to
restore access in the same conversation or switch with `/provider`.
If you submit a prompt while the explicitly selected provider still needs a
key, the terminal keeps the draft and opens model setup.
Environment and configuration keys retain their precedence. Wairu reports
an unconfirmed vault deletion separately from releasing the active client.
If a matching entry exists in another keyring collection, Wairu asks you to
resolve the conflict or enter a session key. Removal targets the default collection.

`/usage [session|run|last]` separates saved conversation usage, process
usage and the latest observed turn. It labels estimates and incomplete
coverage. The run and turn views break down counts by the serving route and
show coverage when some calls have no route or token counts. The run includes
merged workers. Estimates use the serving instance's model card when available,
or the recorded adapter's card when the instance has no card. Provider-reported
fees are shown separately from estimates. OpenRouter's reported fee is the
gateway charge in USD-denominated credits. `/usage run`, `/usage last` during
an active turn, and `/status` show fees for replies settled in this run and
provider-backed tools, including calls without token counts. Live reports also
show cache reads, cache writes and reasoning counts from verified replies and
provider tools that supply those fields. Each count includes its call coverage.
The cache-read percentage uses input from the calls with known cache reads.
Reasoning counts appear within output. In the
saved views, each model route shows its token sources, estimate and reported fee coverage.
For a recorded Lite request, the live tally uses provider-reported counts
when they are verified against the saved reply. `/usage run` and `/status`
label the source of the counted calls. Estimated and unverified samples can
appear in the same run, with their own coverage. Provider context estimates
still describe preparation and context-window occupancy.
`/usage recorded` also breaks down settled model steps by serving route and
the reasoning effort pinned when the turn was admitted. It labels steps
without a pinned effort as unrecorded and shows how many steps have a setting.
These rows describe the requested setting. Provider-reported reasoning tokens
are a separate measurement.
An unknown token count is labeled separately from a recorded zero. `/status` shows
the selected and last saved routes, engine, workspace, context and session
state. The last provider attempt shows the instance and model llmcore resolved,
the outcome, elapsed time when observed, and any reported HTTP status. It
tracks the latest foreground Lite attempt in this session, including a failure
after a successful chat. A recorded conversation can also show its latest saved
provider outcome after restart. Use `/status providers INSTANCE` to inspect a provider
and see the observation when that instance served the latest attempt. Status
reads local metadata. Authentication failures give route-specific recovery
guidance, and the native tool loop keeps control of its own retry policy.

During a Lite request, `/status` shows the resolved instance and model, the
latest adapter or stream phase, and elapsed time. A recorded turn waiting
for a slot shows its time in the queue, route cooldown when present, and
the active and queued counts under each applicable Wairu limit. When a turn
is interrupted, `/status` instead shows whether resume can proceed directly
or whether `/recovery` can review an unconfirmed reply.

`/help` lists commands alphabetically and `/help model` shows the complete
model command syntax.

With an active workspace budget, `/status` and `/usage run` show available,
held and settled USD. Held amounts distinguish reservations before dispatch,
dispatched attempts awaiting a receipt, and attempts whose outcome was marked
unknown. A dispatched hold can survive a process exit. Settled USD is
calculated from the admitted rates and the saved usage receipt.

`/usage budget` shows how the active budget is split among coding turns,
swarm workers, councils, compaction, side questions, and other work. Each
workload shows settled USD, holds by state, and the number of recorded attempts.
Use `/usage budget list` to find other budgets, and `/usage budget BUDGET_ID` to
inspect one after a restart or from another conversation in the same checkout.
Tab completes workspace budget IDs in `/usage budget`,
`/swarm launch --budget` and `/council run --budget`.
`wairu budget show BUDGET_ID --by-workload` returns the same breakdown in nanoUSD
as JSON. These figures come from the local budget ledger.

The budget view also shows settled spend, open holds and measured tokens by
the provider instance and model on each saved quote. A fallback is attributed
to its own route. Older quotes without an instance appear under the adapter
and model. Use `wairu budget show BUDGET_ID --by-route` for every route as JSON.
The route totals describe the local ledger. Provider invoices can differ.

`/usage session` also shows the conversation's recorded guarded coding spend
across the budgets pinned when its turns opened. Each budget row shows that
conversation's settled and held amounts. To inspect individual holds in the
workspace ledger, use `wairu budget show BUDGET_ID --attempts`.

Lite run and turn totals include the separate vision and native web search
requests made by tools. Direct media requests without comparable token counts
appear as unmetered. `/usage` and `/status` list the provider tools involved.
Saved conversation usage follows the saved chat messages.

Use `/usage recorded` to count model usage and request outcomes from the
current workspace conversation's journal. It includes Lite model steps and
Darwin provider attempts, with a count of turns by engine when Darwin was
used. Input, output and total counts have independent coverage. Local
preflight refusals appear in request outcomes. Their attempts contribute
no model tokens or fees. Provider tools and workers have separate usage.
`/usage session` uses journal totals for recorded Darwin conversations and
as a fallback when saved model usage is unavailable. The journal view works
offline and keeps model-card estimates and provider fees distinct.
`wairu session usage SESSION_ID` returns the same journaled model totals
and serving-route breakdown as JSON.
From another terminal in the same workspace, use `wairu session usage
ANCHOR_TURN_ID --socket PATH` with a Lite or Darwin anchor. In
`wairu turn attach --conversation`, enter
`/usage` to inspect the latest journal snapshot while the owner keeps working.
The attached terminal and `wairu session usage` JSON include the same provider
tool coverage when available.

Conversation usage includes its native swarm workers and verified goal rounds.
JSON reports these under `swarm` with token coverage, provider-reported fees
and ledger totals. Each entry in `swarm.goal_rounds` identifies the goal's
round, admission revision and worker batch. Use `wairu swarm usage BATCH
--attempts` for each request and `wairu swarm timeline BATCH --tree` to follow
the worker's tool calls and available captures.

Use `/usage workspace` or `wairu session usage --workspace` to inspect journaled
model requests, tokens and cost coverage in the current checkout. The report
shows coding turns, provider tools, swarm batches, councils and interactive
Darwin attempts separately. Tool usage follows the same date filter and turn
limit as coding. `--since YYYY-MM-DD` (inclusive) and `--before YYYY-MM-DD`
(exclusive) use UTC opening dates. For Darwin, the date is the first saved
attempt in the turn. The report shows the newest 50 matching records per
workload and the total number that matched. Use `--limit N` to change the cap
up to 200. Older turns may have incomplete usage. Darwin costs are estimates.
Swarm and council sections show recorded model usage and applicable ledger
spend. `/usage budget` shows the full budget ledger.

`/usage session` reports recorded provider-tool calls alongside chat and swarm
usage. Vision and native search show input and output when the adapter supplies
them. Media calls with provider-specific units count as observations with no
token pair. Each tool and serving-route row shows the observed token counts,
estimate and reported fees, with coverage for each. The same breakdown is
available for the newest recorded turn in `/usage last`.
Usage is saved with the tool result, so a reopened turn reuses the same record.

`/usage session` also shows saved swarm usage from batches admitted by the
conversation, including nested reviews, linked reviewer wakes, and its
admitted background launch and follow-up jobs. It shows
observed tokens by serving route, the number of receipts with token counts,
and settled or held amounts for guarded workers. The token sources distinguish
provider-reported counts, spending receipts, and stored counts without provider
provenance. Swarm usage has its own rows
alongside chat-message usage. Copied chat history in a fork carries its chat
usage, and new worker batches are attributed to the conversation that admits
them.

`/usage account [INSTANCE]` explicitly queries provider-reported usage or
balances. Omit the instance on a direct route to use the selected provider.
OpenRouter shows this API key's reported spend, cap, effective budget, and
remaining daily free-model requests when those fields are available. DeepSeek,
Moonshot API, and Poe show provider-reported currency amounts or points.
Use `wairu status --account INSTANCE --json` from scripts. Ordinary `/usage`
and `/status` read local state. Kimi Code plan quotas need their own sign-in
integration. [OpenRouter current-key API](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key) ·
[DeepSeek balance](https://api-docs.deepseek.com/api/get-user-balance/) ·
[Moonshot balance](https://platform.kimi.ai/docs/api/balance) ·
[Poe points](https://creator.poe.com/api-reference/getCurrentBalance)

In AVUI, you can run `/status` or `/usage` while a response streams or a
tool waits for approval. Use `/status attempts [INSTANCE] [--limit N]` to
inspect the latest route outcomes, including failures and fallbacks. The list
shows up to 12 outcomes by default and accepts a limit from 1 to 50. Recorded
Lite outcomes survive a restart in the current conversation, with their
step, request number and full turn ID for `wairu turn recovery TURN`. Each
recorded request retains its eight latest outcomes. Unrecorded observations
are available in the original terminal process. The view uses local metadata
such as model, status code and elapsed time. It makes no provider request.

Use `/status latency [INSTANCE] [--limit N]` for outcome counts and p50/p95
timing by provider instance and model. It reads up to 50 recent retained
outcomes and shows how many returns had a timing sample. Percentiles use
observed time from route resolution to finish for returned attempts. Current
process observations and journaled conversation observations have their own rows.
For recorded requests with one observed returning route, the report also
shows p50 and p95 for the first nonblank streamed text measured from Wairu's
dispatch. It shows how many returns supplied that measurement. Use `/status
attempts` to see the timing on an individual request.

In a Darwin conversation, `/status attempts` and `/status latency` read the
saved Darwin observations across turns. Use `--darwin` to select those records
from Lite or Auto. Darwin latency measures the provider call and reports timing
coverage for completed attempts. Use `/usage darwin TURN_ID` for one turn.

Use `/status tools [TOOL] [--limit N] [--before TURN_ID]` to see which
local tools ran, how they ended, and where they spent time across up to 20
closed Lite and Darwin turns in the current conversation. Choose an exact tool name to
filter the report. The timings show p50, p95, and totals for recorded approval
waits and effect-to-result intervals, with sample counts and a command to
inspect the slowest call. Approval rows show counts and summed wait by
recorded source, including remembered shell grants and workspace edits.
Unattributed decisions come from receipts with no source label. The view
also shows requests without a decision and decisions without a request
receipt. Totals include overlapping intervals. Darwin counts retained source
reads and recorded effect outcomes. The timing sample counts distinguish live
effect intervals from results recovered later. Open the original result with
`wairu turn receipt TURN_ID SEQUENCE` or the displayed `/tools receipt` command.
Darwin result receipts expose metadata, with the original approval and effect
coordinates when available. `--output` pages through retained Lite results.
For JSON, use
`wairu session tool-profile SESSION_ID [--tool TOOL] [--limit N] [--before TURN_ID]`.

`/status routes` shows the current llmcore client's lanes, pools and per-route
health. Filter by `pool:NAME`, `lane:NAME` or the exact displayed target. The
view includes cooldown time, completed and failed requests, and smoothed
latency when observed. The model picker also shows an observed cooldown or
disabled route in its model details. Use `/model reset-health TARGET` after fixing a provider
to clear that target's client-local health. Journaled attempts and workspace
scheduler cooldowns retain their own history and limits.

For one recorded turn, use `/status attempts --turn TURN_ID` in that
conversation or for a headless turn in the current checkout. The shell
equivalent is `wairu turn attempts TURN_ID [--json]`. This shows requests
refused before sending and requests still unconfirmed, alongside any saved
route and HTTP observations. Completed
request boundaries show the wall-clock time from request start to receipt.
The provider phases show each observed boundary and its elapsed time from
route resolution. For an interrupted request, the last saved phase shows
how far observation got. Transport evidence and recovery status remain
separate and a phase alone is insufficient to establish delivery.
Open a request's tool receipts to see the approval wait and effect-to-result
intervals where both timestamps are available. These intervals can include
time spent offline during recovery. Provider transport timing appears separately.
Each page starts with the newest request. Use `--before RECEIPT` with the displayed
older-requests cursor to continue and `--limit N` to set the page size.
To inspect the same history from a companion terminal, add `--socket PATH`
to `wairu turn attempts`, or run `/status attempts` in `wairu turn attach`.
The attached view starts at the turn ID supplied to `attach`. With
`--conversation`, add `--turn TURN_ID` to inspect a different turn from that
conversation. Use `]` for older requests, `[` to return to a newer page, `r`
to refresh the current page and Escape to return to the transcript. These
reads work with a read-only host.
In either AVUI browser, select a request with the arrow keys and press Enter
to see its prepared tools, approvals, effects, and results. Escape returns
to the selected request, then to the conversation.

`/usage last` shows the active recorded turn's settled model steps, provider-tool
calls and spending holds, including receipts from before a restart. While idle
it shows the newest recorded turn, including an interrupted one. Older turns
use identifiable saved replies when available and mark gaps in token coverage.
Use `/usage turn TURN_ID` for a specific recorded turn in this conversation or
for a headless turn listed by `/status workspace`. Tab completes IDs for
`/usage turn` and `/status attempts --turn` from the local journal.
From the shell, `wairu turn usage TURN_ID [--json]` reads that turn's journal
in the current workspace, including headless turns, without initializing a
provider client. The shell report marks legacy usage as incomplete when its
token counts only exist in llmcore history.
The final headless JSON uses `tokens_used_source="settled_requests"` when
all recorded model requests have counts. For older or incomplete receipts,
the ordinary completion can fall back to the saved session total, labeled
`saved_session`.
These views show the route admitted for the saved turn, including explicit
reasoning effort. Pending-turn `/status` and `/recovery` show the same route.
`/usage last` and pending-turn `/status` also count the model requests Wairu
recorded. The count distinguishes settled replies, known pre-send stops,
rate limits and unconfirmed replies. An unanswered request stays visible
after a successful resend. Token and fee totals use the available usage evidence.

The turn report also shows p50 and p95 for dispatch, adapter and HTTP
intervals, with measured counts and the request, route and exchange behind
each longest sample. The JSON view keeps the nanosecond values under
`provider_latency`. The clocks overlap. Use the journal wall-time rows for
the elapsed time of the whole turn. These measurements come from the
recorded journal, so they remain available without trace capture files.
Recorded turn usage also shows approval counts and summed wait by receipt
source. The JSON report keeps that breakdown under `tool_activity.approvals`.

Use `/usage last --attempts`, `/usage turn TURN_ID --attempts`, or
`wairu turn usage TURN_ID --attempts [--json]` for a request-by-request view.
It shows the receipt and observed provider routes for each request, the saved
token counts and their source, any provider-reported fee, and the verified
workspace budget settlement. When the same request has a native Chat
Completions estimate and confirmed provider counts, it displays both.
OpenRouter's reported serving provider appears when the usage reply
includes it. For streamed answers it also shows the elapsed
time from host dispatch to the first nonblank assistant text. Buffered replies,
suppressed text, and older requests without a measurement show this timing
as unavailable. Requests without a matching usage receipt show
usage as unavailable. This also applies to an older request superseded by a
resend. Use `--limit N` to set the page size (1–50, default 12) and
`--before RECEIPT` to read older requests. Use the displayed turn ID when
paging a completed turn while other turns are running.

`wairu swarm usage BATCH --text` and `/usage swarm BATCH` also summarize
paired input counts and the recorded input tokens and fees by serving
provider. Add `--attempts` to see the individual request evidence.

After a Darwin turn, `/usage last --attempts` shows each observed provider
attempt, including retries, the phase, elapsed time, and available tokens and
cost. Each observed result is saved in the private workspace journal. Reopen
it with `/usage darwin` or pass the displayed turn ID and `--before ATTEMPT`
to page through that turn. A request interrupted before Wairu observes its
result can remain absent from this view. `/usage session` reads saved Darwin
token and cost totals.

For a recorded Darwin turn, use `wairu turn usage TURN_ID` or
`/usage turn TURN_ID`. The report includes exact saved model attempts,
token coverage, local cost estimates, provider fees, and any spending holds
for that turn. Add `--attempts` to see phase and route per attempt, including
a request whose outcome is still unknown. `--before ATTEMPT` uses the Darwin
attempt number shown in the report. Find these IDs in `wairu turn list` or
with Tab completion after `/usage turn`. These inspections read the saved
journal offline and preserve the interrupted turn for explicit recovery.
Input, output, and total each have their own coverage. A reply that supplied
only input shows output as unavailable. An explicit zero is a measured value.
The cost estimate uses a complete measured pair and the configured model card.

With Darwin tracing enabled, `/trace latest` opens **Darwin iterations** in
AVUI. A headless capture opened with `wairu trace show FILE --tree` includes
the same timeline. Each update shows reported progress, the measured time
until the update, and the model-call and tool-call numbers observed during
that interval. The terminal update shows Darwin's stop reason when available.
When the headless host enforces a deadline or model attempt cap, a separate
**Host stop** row shows the reason and the activity since the last observed
update. Shareable trace exports include the same row and call numbers.

When native decision streaming is enabled, `/usage turn TURN_ID` reports
when the first nonblank response text or tool fragment reached Darwin's
stream reader. The timer starts at host dispatch and includes any route
wait. Only confirmed decisions contribute samples. An opened stream that
ends unconfirmed contributes to coverage with timing unavailable. The
per-attempt view keeps the timing tied to the original receipt after a
restart. `/usage compare` compares the first native payload separately
from Lite's first visible streamed text. Darwin buffers native decisions
until verification and displays the final answer after the turn settles.

Recorded turn usage also counts local tool outcomes by tool name and shows
the turn's journal span. Request, approval, and effect timings show coverage,
summed durations, and the longest measured interval. The wall-time breakdown
counts overlapping windows once, shows time shared by different categories,
and identifies windows without an end receipt or usable pair. Time outside
the measured windows includes unrecorded work and waits. Journal timings
use the recorded UTC clock and may span a restart. When streaming samples
exist, the report also shows p50 and p95 for first assistant text from
dispatch, with the number of measured requests. JSON exposes the wall
breakdown in microseconds and first-text percentiles in nanoseconds.

The same view measures when each stage hands off to the next. It shows the
time from turn opening to the first request, from a model receipt to the
first tool boundary, from the last tool receipt to the next request, and from
the final receipt to turn close. Darwin also shows required verifier admission,
verdict, and the handoffs around them. Each measured group lists its longest
pair of journal receipts. An unsettled tool leaves the corresponding handoff
unmeasured. Time spent in an explicitly recorded pause is included in its
containing interval and shown separately. An open pause stays open until its
resume receipt is recorded.

If llmcore saved the exact reply before a restart, `/status` and `/recovery`
show that it is available for `/resume-turn`. `/usage last` shows its token
counts and any reported fee. For a guarded request, these views verify the
original spending receipt before reporting a saved reply.
If you submit a new draft while a turn is pending, AVUI opens recovery and
the classic terminal prints the recovery report. When you resume the same
conversation, the terminal restores the draft for you to edit or send.
The same view shows worker usage for review trees and background review jobs
admitted by that turn. It keeps worker spending and unresolved holds separate
from the parent model's totals. A background job stays attributed to its
launching turn as workers finish, and `/usage session` includes manual swarm
launches and councils for the conversation.
Unrecorded turns use the terminal process's counters. `/usage run` shows the
current process's activity and the available, held and settled amounts for the
workspace budget. `/usage probes` breaks out chat and native-tool tests from
the model picker and `/provider check`. It shows each route's reported token
counts and coverage. `/status providers` shows the most recent probe outcome
from this run. `/status` also shows the pending turn's own spending and holds
under its original budget, with a separate subtotal for its workers. During
streaming, the report appears in a scrollable pane. Press Escape to hide it and
keep reading the live response.

#### Compare two recorded turns

`/usage history` pages through completed Lite and Darwin turns in the current
conversation, newest completion first. Use `--limit N` and `--before TURN_ID`
to browse older turns. The shell provides the same journal view through
`wairu session usage-history SESSION_ID`.

`/usage compare` compares the two most recently completed turns in this
conversation. Use `/usage compare LEFT_TURN RIGHT_TURN` to select a pair,
including a turn with work still pending. Tab completes both arguments and
the history cursor. From the shell, `wairu turn compare LEFT_TURN RIGHT_TURN
--json` supports Lite, Darwin, and mixed comparisons across conversations
and headless runs in the same workspace.

The report reads both turns at one journal snapshot and shows their receipt
cursors. It includes admitted and serving routes, model request and tool
outcomes, required checks, wall time, provider token counts, and spending
as the journals recorded them. Both engines measure journaled approval and
effect windows. Time covered by overlapping windows counts once. Darwin
reports recovered effects as settled with unavailable execution time. Lite
also shows time to first streamed text. Provider fees and local ledger
values have separate rows. Token totals and peak input use provider-reported samples.
Coverage shows the number of measured and possible observations. Wairu
computes right-minus-left changes when both turns completed and the metric
has full coverage on each side. Journal timing can include time spent offline
during recovery. The comparison reads the local journal without connecting to
a model provider.

#### Ask a side question

`/btw [QUESTION]`, also spelled `/side`, opens a temporary conversation from
a snapshot of the main chat's recent completed messages. In AVUI, it works
during a running turn or a pending approval. Press Escape to return to the
main chat while a side request keeps running. A bare `/btw` reopens the pane,
and Alt+B switches between it and the main chat while preserving both drafts.
Use `/cancel` in the pane to stop its request or `/close` to discard the pane.
Enter `/btw QUESTION` in the main chat to start from a fresh snapshot.
The classic terminal takes one question inline or follow-ups after a bare `/btw`.
Submit a blank line to return to the main prompt.

Side questions can search and read files in the current workspace when the
session permits those tools. They use the selected model route and report
their usage in the pane. `/usage run` and `/status` include settled side
requests and show their subtotal, even after you close the pane. `/usage last`
reports the main conversation's turn. A budgeted run charges side requests to
the same workspace budget. The pane belongs to the open conversation and keeps
its messages in memory for the lifetime of the terminal view.

To change the side request deadline or use a text-only side conversation,
set these values in your Wairu profile. The deadline covers route and tool
preparation through completion. Set `max_tool_rounds` above zero to allow
that many rounds of scoped read-only tools.

```toml
[wairu.side_chat]
timeout_seconds = 90
max_tool_rounds = 0
```

#### Start, name, and export conversations

- `/new` opens an empty conversation in the same terminal. It keeps the
  current provider, model, effort, engine and persona. The previous
  conversation and any parked turn can still be reopened. Send or clear
  staged images and resolve any unrecorded `/queue` entries before switching.
  Recorded follow-ups stay with their original conversation.
- `/rewind [TURN] [--name NAME]` opens a new branch immediately after a settled
  reply in the current recorded conversation. In AVUI, run `/rewind`, highlight
  a turn to preview its prompt and reply, then press Enter. The classic terminal
  offers a numbered list. The original conversation stays in `/sessions`. Files
  and other tool effects stay as they are. Use `/undo` to review a file reversal.
- `/title [TEXT]` shows or sets the workspace-local title. `/rename TEXT`
  also sets it. Recorded session browsing and search use the current title.
  Use `wairu session rename SESSION "New title"` from a second terminal.
- `/copy` copies the latest completed assistant reply with its Markdown and
  line breaks. It uses an available desktop clipboard helper or sends a copy
  request through the terminal. Wairu labels terminal delivery unverified.
- `/export-md [PATH]` writes the visible conversation to a new private
  Markdown file. Quote a path containing spaces. With no path, Wairu uses
  `wairu-SESSION.md` in the workspace. `/export` is an alias, and
  `/session export PATH` writes a portable conversation archive.

#### Compact a long Lite conversation

Run `/compact` to replace older messages with a verified extract on future
model requests. The transcript and saved tool exchanges stay available,
including after closing and reopening Wairu. The extract keeps covered user
messages verbatim.

- While AVUI is answering a message, `/compact` queues one request for when
  the turn settles. If compaction already ran during the turn, Wairu skips
  the queued request. Use `/compact cancel` to remove it, or `/cancel` to
  cancel both the turn and the request. Run `/compact --commit` when the
  terminal is idle to apply a reviewed extract.
- `/compact --keep-recent N` keeps at least `N` recent messages. The default
  is eight, and the cut preserves complete native tool exchanges.
- `/compact --preview --keep-recent N` shows the extract and the local
  token estimate without applying it. Run the printed commit command
  to apply that exact proposal. Changed history requires a new preview.
- `/compact --summarize` offers a reviewed model draft for a recorded Lite
  conversation using `wairu.compaction.summary_route`. A recorded session
  can also use `--offload-images` to retain recoverable references to older
  inline images.
- `/compact Preserve the migration decision and the failing check` asks that
  model to prioritize the named details. Use `--focus 'TEXT'` with flags such
  as `--keep-recent 12`. The draft still cites saved excerpts and preserves
  covered user messages verbatim. Review it and run the printed commit command
  to use it. The equivalent CLI option is `wairu turn handoff --focus 'TEXT'`.
- `/compact history` lists committed handoffs for the open conversation.
  `/compact show [SEQUENCE]` opens the exact saved extract and its source
  receipt. Both commands read the journal and work while a turn is running.
- `/compact audit [SEQUENCE]` verifies the cut against the original saved
  transcript and shows full text, excerpts, summary citations, and image
  references by message position. Use `--against SEQUENCE` for changes from
  another revision, including messages released by a restore. `--text` adds
  bounded excerpts from the original messages. Use `--from N` and
  `--limit N` to page through longer cuts.
- `/compact restore SEQUENCE` verifies an earlier extract against the saved
  conversation and publishes it as the latest revision. Run it with the turn
  idle. Earlier receipts remain available in history, and future model requests
  use the restored extract with the normal context limits.

### fly — autonomous mode

```bash
wairu fly "<goal>" [--provider/-p NAME] [--model/-m NAME] [--engine ENGINE]
                   [--resume] [--warm-up/--no-warm-up]
                   [--max-iterations/-n N] [--max-hours H] [--max-cost USD]
                   [--dry-run] [--persona NAME]
```

Pursues a goal autonomously, taking tool actions until it completes or hits a
constraint.

| Option | Default | Description |
|--------|---------|-------------|
| `--max-iterations` / `-n` | 10 | Max cognitive-cycle iterations |
| `--max-cost` | 10.0 | Max spend in USD (best-effort estimate) |
| `--max-hours` | 24.0 | Max wall-clock runtime |
| `--engine` | config | `lite`, `darwin`, or `auto` (see [engines](#execution-engines-lite-vs-darwin)) |
| `--resume` | false | Resume from the previous autonomous checkpoint |
| `--warm-up` | config | Eagerly warm providers/embeddings before first use |
| `--dry-run` | false | Plan only, do not execute |
| `--persona` | config | Activate a persona for the run (F7) |

```bash
wairu fly "Write unit tests for src/wairu/config.py" -n 15 --max-cost 2.0
wairu fly "Refactor the CLI help text" --dry-run
wairu fly "Continue the migration" --resume
```

Transcripts are exported after the run per `[wairu.transcript]`. When the agent
needs a human decision it escalates (`[wairu.autonomous] escalation_mode`);
under the interactive prompt you answer, `skip`, or `abort`.

If a Lite round completes some tools and others await approval, Fly
preserves the completed results in a summary request with tools disabled.
It then presents the exact pending calls for review. If every call
awaits approval, Fly returns to you without a summary request.

### research — deep research

```bash
wairu research "<topic>" [--provider/-p NAME] [--model/-m NAME] [--engine E]
                         [--depth shallow|medium|deep] [--output/-o PATH]
                         [--evidence-output PATH] [--retain-artifacts]
                         [--max-iterations/-n N] [--max-cost USD] [--max-hours H]
```

A specialization of `fly` tuned for open-ended research: a research goal
framing, a deduped citation ledger, and guidance to use `web_search` /
`web_fetch` and cite sources. Depth presets set the iteration/cost ceilings
(override with `-n` / `--max-cost`):

| `--depth` | iterations | max cost |
|-----------|-----------|----------|
| `shallow` | 8 | $2 |
| `medium` (default) | 20 | $6 |
| `deep` | 40 | $15 |

```bash
wairu research "Latest advances in RLHF"
wairu research "Compare DPO vs PPO" --depth shallow
wairu research "Survey graph RAG" --depth deep --max-cost 8 --output rag.md
```

`--output PATH` writes a structured, cited Markdown report (title, synthesis,
and a numbered sources section built from the citation ledger). Opt-in per-run
document ingestion and grounded retrieval are controlled by `[wairu.research]`
(see [config](#configuration-reference)). See
[deep research below](#deep-research-details) for the research tools.

`--retain-artifacts` keeps the cited Markdown report and its research evidence
receipt in the private workspace catalog for 24 hours, subject to the shared
artifact quota. Wairu prints the catalog ID when both snapshots are committed.
When you also request `--output` or `--evidence-output`, those files receive
the same bytes as the corresponding retained snapshots.

From the same workspace, use the printed catalog ID to reopen the outputs.

```bash
wairu artifact list research CATALOG_ID
wairu artifact list research CATALOG_ID --tui
wairu artifact open research CATALOG_ID ARTIFACT_ID --expected SHA256 --offset 0 --limit 4096
wairu artifact export research CATALOG_ID ARTIFACT_ID --expected SHA256 --output recovered.md
```

`artifact open` returns a verified byte range as base64 in JSON. Use
`next_offset` to request the following range. `artifact export` verifies and
recovers the whole retained byte stream to a new owner-only file. It accepts
decision, media, research, workflow, and recorded turn artifacts. Give `--expected` the
digest from your reviewed catalog row to pin that revision. The list, open,
and export commands accept `--socket PATH` for a companion host in the same
workspace. Whole-file export requires a host that supports artifact transfers.

AVUI opens a formatted preview for retained Markdown reports up to 128 KiB.
Select **View verified bytes** to inspect the source or find literal text.
Larger reports open directly in the paged byte view.

In the AVUI browser, open a retained PNG, JPEG, GIF, or WebP to see a verified
still image. Previews use the first frame of an animation and fit the terminal.
The preview accepts up to 20 MiB, with at most 24 million pixels and 8,192 pixels
per side. **View verified bytes** opens the digest and byte ranges for the same
artifact. Image previews use Pillow from the `tui` extra.

#### Host-native research tools

Configure a private state directory to use llmcore's host-native fetch
broker in Wairu. Each session has its own namespace, so its research jobs
remain available when the session is reopened. Add an explicit discovery
provider if the session needs search.

```toml
[wairu.research]
host_store_dir = "/path/to/private/research-state"

[research]
search_provider = "local_search"
search_result_limit = 8
task_limit = 16

[search_providers.local_search]
type = "searxng"
endpoint = "http://127.0.0.1:8080/search"
```

Enable JSON output on the SearXNG instance. To use Serper, configure the
named provider and an `api_key_env_var`, set `max_retries = 1`,
`trust_env = false`, and a finite `max_response_bytes`. Set
`research.search_max_metered_attempts` to admit provider calls per job.
Set `research.store_metered_limit` to cap the total across jobs in the
same session store. Wairu follows the chosen route and records the
outbound disclosure and metered attempts.

Set `[research].parallelism` for the number of tasks a job can run at
once. `[research.fetch].global_concurrency` also caps active operations
within the client. A slot becomes available after its task settles,
including when a search adds new source URLs.

Concurrent public fetches with the same URL and byte limit can share
one active transfer in a research client. Each job keeps its own
archive receipt and deadline. Set `coalesce_fetches = false` under
`[research]` to give each fetch its own transfer.

| Tool | Result |
| --- | --- |
| `web_search(query, count)` | Discovery leads and a durable job ID. |
| `web_fetch(url, max_chars)` | Bounded source text, the final URL, and snapshot and extraction IDs. |
| `research_collect(queries, seeds)` | A bounded collection job and private draft with sources, leads, failures, disclosures and usage. |
| `research_report(job_id)` | The current draft for a job owned by this session. |
| `research_report_page(job_id, section, start, revision, max_items)` | A page from `sources`, `leads`, `claims`, `failures`, or `disclosures` in a retained draft. |
| `research_quote(snapshot_id, extraction_id, text)` | Verified exact quotations and offsets from a retained source. |
| `research_read(snapshot_id, extraction_id, start, max_chars)` | A verified page from the retained extraction, with citation offsets and `next_start` for the next page. |
| `research_claim(job_id, entity_id, feature_key, statement, ...)` | A checked finding with explicit evidence stances in the job's private report. |
| `research_read_claim(job_id, claim_id)` | One saved finding with its current evidence status and available citations. |

Fetched text and search snippets are external data. Quote receipts identify
the stored source and the exact match. Keep them with any feature claim
that uses the source.

To submit a finding, copy `snapshot_id`, `extraction_id`, `text_start`,
`text_end` and `quote_sha256` from each `research_quote` result.
Add `stance` to each item in `evidence` using `supports`,
`contradicts` or `context`. The `entity_anchors` use the same five
fields and quote the named entity in each cited source. Supply
`entity_aliases` if sources use an alternate name. A checked
contradiction and a supporting quote yield `contested`. A source
with invalid or stale cited evidence yields `unverified`.
For `not_observed`, supply `examined_source_ids` to record the
scope of the observation. Reopen a finding with the job and claim IDs
returned by `research_claim`. Use the report's `claims` section to
browse findings. Evidence relationships are asserted by the submitter, and
the tool verifies archived passages, provenance and scope.

Repeating an identical `research_claim` submission returns its original
receipt. A recorded Swarm can also recover that receipt when a worker stops
between saving the finding and recording the tool result. Use
`research_read_claim` to see the finding's current verification status.

Swarm workers granted `research_read_claim` can retain compact finding
references across context cuts with a positive
`[wairu.swarm_compaction].research_reference_bytes` setting.
Reopening uses the current archived
evidence checks. `research_report_page_bytes` limits the full finding
returned to the model.

Use `research_read` when the initial fetch exposes only the beginning of a
source. Start at zero or a known offset in the retained text. Continue with
`next_start` until it is null. Offsets count Unicode code points.
`source_truncated` reports when the original fetch ended early.
An HTML citation can include several `byte_spans` from the retained
body when literal text crosses inline tags. A quote affected by
whitespace collapse, entity decoding or normalization can still
verify using its extracted text offsets.
Set `research_page_max_chars` under `[wairu.plugins.web]` to limit each
page. llmcore also applies the profile's `[research]` passage limit.

If a draft lists omitted items, use `research_report_page` with the same
job ID and the section you need. Start at zero, then pass the returned
`next_start` and `revision` for that section until `next_start` is null.
When the job, evidence freshness, or verification settings change,
Wairu asks you to reopen the section at zero. Set `max_source_age_s`
and `max_quote_chars` under `[research]` to configure those checks.
A job that failed or was cancelled can still have useful pages.
Set `research_max_report_items` and `research_report_page_bytes` under
`[wairu.plugins.web]` to bound the count and UTF-8 size. Pages keep items
whole. If one is too large, the reply says how many bytes it needs.

To keep a checked copy of a completed job, use llmcore's operator CLI.
Set `STORE` to the job's private session directory under
`wairu.research.host_store_dir`. Wairu names that directory with the
SHA-256 of the full session ID. Set `CONFIG` to the TOML with the
research profile used for the job.

```bash
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" report "$JOB"
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" validate-report "$JOB" --draft-sha256 "$DIGEST"
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" read-validated-report "$JOB" "$DIGEST"
```

Review the draft and copy its `report_sha256` into `DIGEST`.
Validation checks the archived evidence and saves that exact draft with
a receipt. If the draft changed, review the fresh report and use its
digest. Reopening the saved copy checks its hash and works offline.
Claims marked `unverified` keep their label, and `not_observed` claims
retain the list of examined sources.

After reviewing the validation receipt, approve its exact digest
explicitly. This records an operator name and emits the approved report
as JSON. Redirect the output to a file to keep an export.

```bash
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" publish-report "$JOB" --approve-sha256 "$DIGEST" --approved-by "$OPERATOR" > report.json
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" read-published-report "$JOB" "$DIGEST"
```

If the draft or its source freshness changed before approval, review
and validate the latest draft first. Once approved, the same report
and approval can be reopened offline after further research. The JSON
contains source references and capped quote excerpts. The archived
source bodies stay in the private store.

Use `report --format md` to review the draft in Markdown and
`read-published-report --format md` to export an approved copy.

```bash
/av/venvs/wairu/bin/python -m llmcore.research --store "$STORE" --config "$CONFIG" read-published-report "$JOB" "$DIGEST" --format md > report.md
```

The Markdown shows the finding status, both sides of a disputed
claim, quote references, source links, usage and disclosures. The
SHA-256 in either format identifies the same canonical JSON report.

Grant the host tools explicitly to Swarm reviewers through
`[wairu.subagents]`. When `allow_tools` is set, it must include the
research tools you grant. A recorded batch pins the web policy with its
tool scope.

```toml
[wairu.subagents]
research_tools = ["web_search", "web_fetch", "research_collect", "research_report", "research_quote", "research_read", "research_report_page", "research_claim", "research_read_claim"]
```

### goal

```bash
wairu goal [list|set|progress|clear] [GOAL_TEXT]
```

```bash
wairu goal list
wairu goal set "Complete the API documentation"
wairu goal progress
wairu goal clear
```

### status

```bash
wairu status [--verbose/-V]
wairu status --workspace [--json]
wairu status --providers
wairu status --provider openai --json
wairu status --check-provider openrouter:team/chat-model --json
```

The full report includes configuration, providers, storage and sessions.
Use `wairu status --workspace` or `/status workspace` in the terminal for the
current checkout's recorded conversations and headless turns. The headless
view shows the latest turn and up to five unfinished turns, with their saved
phase, route and verifier status when available. Follow a turn with a live
coordinator using `wairu turn watch ID`. For an interrupted or finished turn,
`wairu turn recovery ID` shows the exact saved boundary. The view reads the
local journal and makes no provider calls.
`--providers` shows just the provider inventory, `--provider INSTANCE` filters
it, and `--json` emits that inventory as JSON. Use
`/status providers [INSTANCE]` in the terminal to include the selected session
route and see which clients are loaded. In ACP, the same command reports the
launch configuration and returns structured metadata under `wairu.dev/providers`.

The inventory separates configured instances, registered llmcore adapters,
credential sources and locally known model cards. A key from the environment
or the system keyring reports its source. Wairu reads keyring metadata for this
report. The default inventory leaves backend reachability and authentication
untested. `--check-provider INSTANCE[:MODEL]` contacts only the configured
model catalog and exits with status 1 when the check fails or is unavailable.
No chat request is sent.

### config

Use `/settings` inside a running chat to inspect its loaded TOML settings.
AVUI opens a key list. Press Tab to reach the filter, type part of a key,
then press Enter to apply it. Filter with `*` to restore the full list.
Enter on a key shows its loaded value and file contributions. Press Esc to
return to chat. The classic REPL lists the files and sections. In either
interface, `/settings wairu.project.max_chars` opens that value. Quote key
components that contain a
literal dot, as in `/settings providers."team.gateway".default_model`.

After editing a profile, `/settings --disk [KEY]` inspects the files as
they are now. The default view shows the values captured at startup or
the last successful `/config reload`. The file overview also shows the
current session route and what selected its provider, model and effort.
Launch configuration, saved routes and selections made in chat appear
alongside the loaded file layers. Sensitive settings and credential URLs
appear masked. Other endpoint URLs show their origin without the path.
Use `/mcp` for the live MCP inventory.

Use `/settings --diff [KEY]` to compare the running session with the current
files and inherited environment. For example, `/settings --diff wairu.project`
shows changed workspace preferences. `/settings --diff llmcore-runtime.providers`
shows changes in llmcore's effective provider configuration under the
same launch overrides as the active client. File changes appear separately
even when a launch option takes precedence. The preview
shows which reload path applies and flags a changed session store before
reopening the conversation. Secret values stay masked, and URLs show their
origin when it can be displayed safely. Inspection uses local configuration
and keeps the session as it is.

Use `/reload` between turns to apply profile edits in the current terminal.
Wairu prepares the model client and any changed MCP servers before reopening
the same conversation. A rejected reload keeps the current conversation and
its runtime tally active. A successful reload starts a new runtime tally and
keeps the existing session store. `/config reload` applies MCP server edits
in place.

```bash
wairu config [show|edit|validate|path]
wairu config explain wairu.protocol.tool_loop
wairu --config profile.toml config explain wairu.mcp.servers.search.transport --scope mcp
```

| Action | Description |
|--------|-------------|
| `show` | Effective configuration with source annotations |
| `explain KEY` | Effective value and its file contributions |
| `edit` | Open the user config in `$EDITOR` |
| `validate` | Check config syntax and values |
| `path` | Print the config-file locations wairu reads |

`show` and `explain` mask credential fields. The default `cli` scope shows
the CLI's layered TOML settings. Use `--scope runtime` for REPL and fly
session settings, or `--scope mcp` for the MCP client catalog. In those two
scopes an explicit profile takes the place of the user file.

### plugin

```bash
wairu plugin [list|info|enable|disable] [PLUGIN_NAME]
```

```bash
wairu plugin list
wairu plugin info shell
wairu plugin disable shell
```

### mcp

```bash
wairu mcp [list|add|remove|enable|disable|test|resources|templates|prompts|serve] [NAME] [ARGS...]
```

Manage Model Context Protocol servers (client) and expose wairu's own tools
(server). See [MCP: Client & Server](#mcp-client--server). Requires the mcp SDK
(`pip install "wairu[mcp]"`).

### daemon

```bash
wairu daemon [start|stop|pause|resume|status|logs|systemd]
             [--goal/-g TEXT] [--worktree-handoffs] [--provider/-p N] [--model/-m N] [--engine E]
             [--warm-up/--no-warm-up] [--max-iterations N] [--max-cost USD]
             [--lines/-n N] [--output/-o PATH]
```

Serves an autonomous session, the current repository's [worktree handoff queue](#queue-verification-and-council-review),
or both over a Unix-domain socket (`[wairu.daemon]`).

```bash
wairu daemon start --goal "Monitor and fix failing tests"
wairu daemon start --worktree-handoffs
wairu daemon status
wairu daemon logs --lines 100
wairu daemon stop
wairu daemon systemd --goal "Monitor codebase" --output wairu.service
```

### workflow

Use a Grimoire ritual in the configured overlay to define a reusable graph
of file operations, model calls, review swarms and local deliverables.
This recipe updates one line
after reading its current revision.

```yaml
id: team/update-note
steps:
  - id: inspect
    wairu:
      tool: files.read_file_lines
      arguments: {path: note.txt}
      exports: [path, revision, text]
  - id: update
    wairu:
      tool: files.patch_file
      arguments:
        path: {step: inspect, output: path}
        expected_revision: {step: inspect, output: revision}
        old_string: Draft
        new_string: {input: replacement}
      exports: [revision]
      when:
        value: {step: inspect, output: text}
        contains: Draft
```

Save it as `update-note.ritual.yaml` in an overlay ritual path. Use a JSON
file such as `{"replacement":"Reviewed"}` for scalar input bindings.

```sh
wairu workflow plan team/update-note --inputs inputs.json
wairu workflow open team/update-note --inputs inputs.json --expect "$plan_sha256"
wairu workflow run "$run"
wairu workflow show "$run"
wairu workflow decide "$run" "$approval" approve
wairu workflow run "$run"
```

`plan` validates the graph, and `open` saves the exact inputs, rule and
tool policy before running anything. Review the patch diff and revision in
`show` before copying its approval digest to `decide`. Pass `deny` to stop
that branch. `workflow run` advances ready steps, reuses settled results and
returns a nonzero status for failed, partial or cancelled runs.

Steps can declare dependencies with `needs`. References to an exported
output also create a dependency. `when` accepts a boolean or a comparison
using `value` with `contains` or `equals`. The next reader can bind an
exported file revision as `expected_revision`. A refused step leaves
independent results available and skips dependent work. Use `workflow
list`, `show` or `cancel` from the original workspace. After interruption,
use `workflow run` with the same ID. A started patch without a matching
approved post-image is reported as unconfirmed.

#### Run independent steps in parallel

Pass the same `--jobs` value to `workflow plan` and `workflow open` to pin
up to four active graph steps. The default is one. On each run, Wairu
can start a newly ready read or model-facing step as soon as a slot
opens and its dependencies have settled.

```sh
wairu workflow plan team/review --jobs 3 --model-route "$instance/$model" --budget "$budget"
wairu workflow open team/review --jobs 3 --model-route "$instance/$model" \
  --budget "$budget" --expect "$plan_sha256"
```

Patches and deliverable snapshots retain their order and run alone within
the workflow. File reads, discovery and swarm steps that could invoke configured
tool hooks also run alone. The graph limit counts a swarm or council as
one step. Its native workers still use their own concurrency controls
and the shared workspace route scheduler and budget. Each step keeps
its own approval and recovery receipts.

#### Add a model step

Add `model.ask` to have one configured model work from saved evidence.
Declare the instruction in the ritual or bind it to a scalar input. Use
`evidence` for information from an upstream step.

```yaml
- id: summarize
  wairu:
    tool: model.ask
    arguments:
      instruction: Summarize the note in one sentence.
      evidence: {step: inspect, output: text}
    exports: [text, model, completion_tokens]
```

```sh
wairu budget create --usd 1 --max-output-tokens 400
wairu workflow plan team/update-note --inputs inputs.json \
  --model-route "$instance/$model" --budget "$budget"
wairu workflow open team/update-note --inputs inputs.json --expect "$plan_sha256" \
  --model-route "$instance/$model" --budget "$budget"
```

Use an exact configured route that supports saved guarded streams and
persistent llmcore session storage. `--model-tokens` limits the output of
each step within the budget's token cap. On `workflow run`, inspect the
pending model approval before sending the evidence. Use `workflow decide`
with its digest, then run again. A later patch based on the response still
requires its own diff approval.

A model step whose instance belongs to a shared capacity group waits for a
slot before it sends the request or reserves spend. This applies to the
default single-job workflow and to parallel runs. If a process exits while
waiting, the next run retires its old ticket and uses the same approval.

A resumed run verifies the saved response against its original provider
destination and spending receipt. An admitted attempt with no matching
reply parks the step and keeps its hold or charge. A request interrupted
before spending admission can resume with the original approval.
When the pending step shows a retry number, use it to authorize a resend.

```sh
wairu workflow run "$run" --retry-model summarize:1
```

The resend keeps the original instruction, evidence, route, output cap,
and workspace or item budget. It creates a separate completion and
spending entry. If the process stops after authorizing the resend and
before recording a budget refusal or admitting the request, use the same
command to continue it. A saved verified reply takes precedence.

When the shared budget refuses an initial request or an authorized
resend before admission, the model step keeps its approval and waits
for funds if the request fits any remaining item cap. Watch and AVUI
show the required reservation, available funds, holds, settled spend
and limit. Run the workflow again once funds are available. For
scheduled workflows, a budget increase through
`wairu budget extend BUDGET --usd NEW_TOTAL` or released funds can wake
the worker. It resumes the exact waiting attempt.

If the approved destination changes during a budget wait, Watch and
AVUI show the destination block and the previous refusal. Restore the
approved route and run `wairu workflow run "$run"` to resume with the
same approval. This also applies to workflow Council and Swarm steps.

Use `wairu workflow watch "$run" --step summarize` to see the approved
model request's route, prepared message and tool counts, estimated input
budget, and observed HTTP exchange. Use your actual step ID. In
`wairu workflow attach "$run"`, select the model step for the same detail.
Settled token usage appears when the workflow verifies the saved reply.
For a mapped model step, the parent filter shows each admitted item
with its own request and approval coordinates.

To inspect what a model step actually sent, enable private capture when
running the workflow. Choose an existing directory and a retention window.

```sh
wairu workflow run "$run" --model-trace-dir ./private-traces \
  --trace-context --trace-model-http-bodies 10
wairu workflow watch "$run" --step summarize --recorded-captures
wairu workflow traces "$run" summarize
wairu trace prompt "$capture" "$attempt" "$exchange" --tree
```

The watch shows a request selector when the adapter observed the buffered
request. `workflow traces` lists the registered paths and request start
sequences for the original send and authorized resends.
In local AVUI, press **l** on the model step to open its latest available
trace, then **F9** for retained request text. Read the request from the
original workspace while the retention window is open. The same capture
flags apply to `workflow schedule worker` and
`daemon start --workflow-schedules`.

#### Delegate a review swarm

Use `swarm.review` to send a fixed roster of independent file reviews
through Wairu's native swarm. Each worker reads one distinct workspace
file at the revision shown in the approval.

```yaml
- id: review
  wairu:
    tool: swarm.review
    arguments:
      description: Review the parser and its tests.
      prompt_template: Inspect {{item}} and summarize the highest-priority finding.
      items: [src/parser.py, tests/test_parser.py]
    exports: [batch, count, text]
```

Use the same `--model-route` and `--budget` options as a model step.
`--model-tokens` caps output per worker request within the shared budget.
Run the workflow to inspect the offered files and revisions, then use
`workflow decide` to approve the batch. The roster accepts two to sixteen
files. The result's `text` export is a JSON array in roster order, with
each finding and its confirmed read receipts. Use a reference such as
`{step: review, output: text}` to feed the result into a later step.

Inspect the batch with `wairu swarm status "$batch"` using the workflow
step's `call_id` or exported `batch`. After interruption, use
`wairu workflow run "$run"` to recover under the original approval.
An incomplete batch retains its member receipts for inspection. Dependent
steps require a complete batch with a confirmed read of every assigned
revision. A proposed edit still has its own diff approval.

#### Assign specialist roles to workflow reviewers

Add `role` to apply one Grimoire role to every file. Use `member_roles`
for a positional assignment, with `null` for a standard reviewer.
For a discovered roster, `role` works with any number of matches.
A positional list must match the final roster count and order.

```yaml
arguments:
  description: Review the parser and its tests.
  prompt_template: Inspect {{item}} and summarize the highest-priority finding.
  items: [src/parser.py, tests/test_parser.py]
  member_roles: [wairu/subagents/roles/explore, wairu/subagents/roles/regression]
```

Choose a qualified role from `wairu swarm roles`, a published persona
with a `swarm_worker` mode, or a pinned selector such as
`persona:ID@SHA256`. Each selector can come from the ritual or a string
input supplied when opening the workflow. Wairu saves the exact role
instructions at open. Approval shows who reviews each file, and the
export identifies each specialist and its revision. Every reviewer has
only the numbered reader for its assigned revision. Roles that require
another tool or a managed worktree are rejected during planning.

#### Choose model routes for workflow reviewers

Use a common `route` for the review step or a `member_routes` list for
individual files. A `null` entry uses `--model-route`. Each explicit
route accepts the same `INSTANCE:MODEL?effort=LEVEL` syntax as
`--model-route`, including slash-qualified model names.

```yaml
arguments:
  description: Review the parser and its tests.
  prompt_template: Inspect {{item}} and cite the strongest finding.
  items: [src/parser.py, tests/test_parser.py]
  member_routes: [null, "openrouter:thinkingmachines/inkling-2-mini"]
```

Grant each additional route when you preview, open, or schedule the
workflow. Use model IDs and configured instances that support guarded
tool calls in your profile.

```sh
wairu workflow open team/review \
  --model-route 'deepseek:deepseek-chat?effort=none' \
  --review-route 'openrouter:thinkingmachines/inkling-2-mini' \
  --budget "$budget"
```

The offer shows the route for each file. All reviewers draw from the same
budget and follow the Swarm's capacity limits. A changed destination
blocks a fresh batch. A settled report can be reopened offline with its
original route assignments.

#### Choose Lite or Darwin for workflow reviewers

Use `engine: darwin` for the whole review or add `member_engines` to
choose one engine per file. A `null` entry selects Lite. Engine, role,
and route selections can appear together in the same step.

```yaml
arguments:
  description: Review the parser and its tests.
  prompt_template: Inspect {{item}} and cite the strongest finding.
  items: [src/parser.py, tests/test_parser.py]
  member_engines: [lite, darwin]
```

Wairu pins Darwin's hosted phase policy from `[wairu.swarm_darwin]`
when opening the workflow. The approval shows the engines, and the
report records the engine for each file. Darwin can use only the
numbered reader for its assigned revision. The timeline shows its
model phases and tool receipts. If the provider reply was saved before
an interruption, Wairu can resume that phase under the original
approval.

If the numbered reader finds that its approved file has changed, Wairu
stops that reviewer and keeps the confirmed findings from its siblings.
The failed step identifies each affected reviewer. Open a new workflow
and approve the updated source to review the new revision.

#### Review an approved Git commit with a Swarm

Export `files` from `git.changed_files` and choose `source: git-head`
on its review step. This works with Lite, Darwin, or a mixed roster.

```yaml
steps:
  - id: changed
    wairu:
      tool: git.changed_files
      arguments: {base: {input: base}, head: {input: head}}
      exports: [files]
  - id: review
    wairu:
      tool: swarm.review
      arguments:
        description: Review the committed changes.
        prompt_template: Inspect {{item}} and cite its strongest finding.
        items: {step: changed, output: files}
        source: git-head
      exports: [batch, count, text]
```

Use full commit IDs for `base` and `head`. The approval shows the
selected head. Each finding and numbered-read receipt identifies the
commit and blob it used. The review keeps using the approved inputs
after local edits or file removals. The Git objects must
remain available for new reads. Omitting `source` selects the
working-tree review.

#### Recover an interrupted workflow reviewer

When a review shows **Recovery pending**, run `wairu workflow run RUN`
again to recover saved model replies and continue requests that can
safely resume. Confirmed sibling findings stay in the original Swarm.
Wairu publishes finished reviewers whose results were saved before the
coordinator exited. If all reviewers are accounted for, the workflow
finishes the review without starting a model client. If dispatch is paused,
clear the hold with `wairu swarm continue BATCH --generation G` and run the
workflow again.

If the provider outcome is still unknown, inspect the affected member
with `wairu swarm timeline BATCH --member 2`. To allow a resend for
reviewer 2 of the step named `review`, run:

```bash
wairu workflow run RUN --retry-review review:2
```

The original attempt can still incur a charge. Wairu keeps its budget
reservation while checking for the saved reply, and a resend requires
its own reservation.

If Wairu exits after authorizing a resend, run the workflow again.
Wairu resumes the exact reviewer in the recorded generation while
its deadline is current and the replacement has never reserved funds.
If shared funds are short, the worker waits with its recorded file
feedback. A scheduled occurrence wakes when enough funds return.
Watch and AVUI identify the authorized reviewer and the budget wait.

Set `stream_idle_seconds` under `[wairu.protocol]` before opening the
workflow to pin the model-progress deadline for Lite and Darwin.
Set it to `0` to disable the watchdog. Once llmcore confirms the provider
stream has drained, local reply storage and spending reconciliation run
under the workflow generation deadline.

#### Trace a workflow review and its recovery

Pass an existing directory as `--worker-trace-dir` when running or resuming
a workflow. Add `--trace-http` for native exchange metadata or
`--trace-context` for prepared input evidence. The
same options apply to `wairu workflow schedule worker` and
`wairu daemon start --workflow-schedules`. Each process opts in separately.

```sh
wairu workflow run "$run" --worker-trace-dir ./private-traces --trace-http
wairu workflow watch "$run" --recorded-captures
wairu workflow watch "$run" --step review --once --json
wairu workflow timeline "$run" review --tree
wairu workflow attach "$run"
```

Run the watch from a second terminal in the original workspace. It shows
step states, outstanding approvals and coordinator liveness. A review or
council appears once its native child is admitted. Add `--recorded-captures`
to see available model, tool, context and HTTP events as the child runs.
Use `--step` to focus on a step and its admitted children. JSON Lines include
the workflow step and the child's original request coordinates. Start the
workflow with the capture flags for the child evidence you want to inspect.

Use `wairu swarm watch BATCH_ID --member N` to see the provider drain while
a worker is still recording its reply. The verified drain and the end of
the provider route observation remain available in `wairu swarm timeline`.
`wairu swarm usage BATCH_ID --text` includes measured drain intervals and
their coverage by route.

Use the actual step ID in `workflow timeline`. The local timeline discovers
its registered worker captures and verifies the approval and step start. In
AVUI, select the review step and press **l** for the timeline and **F4** to open
a registered capture or linked request. **Esc** returns to the timeline and
then to the workflow graph. Use `--trace-worker-http-bodies MINUTES` while
capturing if you want **F9** to open retained request text. Repeat `--capture
FILE` to select specific private captures, including earlier unregistered files.

#### Discover a review roster at runtime

Use `files.glob` to find matching workspace files and export the sorted
roster to `swarm.review`. This example creates one reviewer for each
matching Python file under `src/parsers`.

```yaml
id: team/review-parsers
steps:
  - id: discover
    wairu:
      tool: files.glob
      arguments: {path: src/parsers, pattern: '**/*.py'}
      exports: [files, count]
  - id: review
    wairu:
      tool: swarm.review
      arguments:
        description: Review parser changes.
        prompt_template: Read {{item}} and report the highest-priority finding.
        items: {step: discover, output: files}
      exports: [batch, count, text]
```

Open this ritual with `--model-route` and `--budget`, then run it to see
the discovered files and the exact revisions offered for approval. The
pattern is case-sensitive and relative to `path`, which defaults to `.`.
Use `/` between components, `*` and `?` within a component, and `**` for
zero or more directories. Discovery skips hidden entries and symbolic
links beneath the search directory. If there are no matches, the review
skips. A single match creates one reviewer. Discovery uses the profile's
`workflow_max_members` limit, 16 by default, and honors a lower
`max_glob_results` setting. A roster above either limit or the scan bounds
fails without publishing a partial list.

The workflow reuses a recorded roster after a restart. Open a new run
to include files added since discovery. If any offered file changes
before swarm admission, the approval cannot start that batch.

To review up to 60 files with eight concurrent workers, set the capacity
in your Wairu profile before opening the workflow.

```toml
[wairu.subagents]
max_parallel = 8
workflow_max_members = 60
workflow_max_iterations_per_child = 4
workflow_timeout_seconds = 300
workflow_report_bytes = 24000
```

Set the exact workspace route ceiling to eight as well, using the route
you pass to `workflow open`. The default route ceiling is three.

```bash
wairu swarm capacity set-route INSTANCE:MODEL --limit 8
```

The plan retains its settings across approval and restart. Active route
capacity, file grants and the workspace budget govern dispatch. Each
reviewer can read only its pinned file. The `text` export keeps one row
per reviewer and can shorten findings to fit. The native child identified
by `batch` retains the full findings and read receipts. When passing
`text` to a model or Council step, leave room in that step's input for its
own instructions and JSON encoding.

Guarded Swarms wait when active sibling requests can free enough funds
for a new reservation. The generation deadline and operator controls
apply during the wait. Set `wait_for_peer_reservations = false` in
`[wairu.subagents]` for immediate budget denials, or use
`workflow_wait_for_peer_reservations` to choose separately for new
workflow runs. The approved plan records the setting and the result
reports observed wait time.

#### Map native file operations over a discovered roster

Use `for_each` to apply the same native operation to each file in a
settled `files.glob` export. Bind `path` with `{item: true}`. In this
example, each file gets its own bounded text page and receipt.

```yaml
steps:
  - id: discover
    wairu:
      tool: files.glob
      arguments: {path: docs, pattern: "**/*.md"}
      exports: [files]
  - id: pages
    wairu:
      tool: files.read_file_lines
      for_each: {step: discover, output: files}
      arguments: {path: {item: true}, max_chars: 1200}
      exports: [text, revision, truncated]
      collect: [count, items]
```

`exports` selects the fields saved for each child. `collect` exposes the
mapped step's `count`, structured `items`, or `text` as compact JSON for a
later text argument. A map over an empty roster returns zero items. An
unavailable, changed, denied or unconfirmed file leaves its own outcome
visible and stops the aggregate from reaching dependent steps. Other
files in the roster can still finish.

The same syntax works with `files.patch_file` and `artifacts.present`.
The workflow pins each file's revision when it expands the map and
offers each patch or artifact separately. Review the child by its ID,
such as `edits:2`, in the AVUI graph or with `workflow approval`.
File edits and deliverables keep their native recovery rules. A resumed
run keeps the same child IDs and continues from the saved receipts.
Mapped reads share the `--jobs` limit, and mapped writes run in order.
The planner reports the maximum mapped calls. A run admits up to 16
files per map and reserves at most 128 mapped calls across the graph.

#### Ask a model or convene a council for each file

Use the same `for_each` roster with `evidence: {item: true}`. The
workflow reads each pinned file through its native reader. Each approval
then shows the exact quoted text, file revision, selected route or
council roster, and the item's spending ceiling in nanoUSD.

```yaml
  - id: summaries
    wairu:
      tool: model.ask
      for_each: {step: discover, output: files}
      item_budget_nusd: 400000000
      arguments:
        instruction: Summarize this file and identify one unresolved question.
        evidence: {item: true}
      exports: [text, model]
      collect: [count, items]
```

Open the ritual with `--model-route INSTANCE:MODEL --budget ID`. Append
`?effort=LEVEL` to pin a supported reasoning setting for model and swarm
steps. The older `INSTANCE/MODEL` form remains valid. For
`council.review`, supply `question` and `options` alongside `evidence`
and enroll with `--council-preset NAME --budget ID`. Use
`workflow approval "$run" summaries:1 "$approval" --review` or select the child
in AVUI to review the offer. Run again after deciding the offers.

The item ceiling is a positive integer. The example is $0.40 per
file. Choose a cap that can cover the pinned route's conservative quote
or the council's planned seats, rounds and facilitator. Each admitted
attempt consumes room in both the item ceiling and the shared budget.
Both limits include open or uncertain reservations. The shared budget
still governs the entire run.

An incomplete or oversized native read fails the item before an offer.
A file changed before start fails the item before dispatch. Models and
councils receive the approved text as data and have no tools. A resumed
workflow can adopt a saved completion or council memo and shows its
original receipt under the same child ID.

#### Use changed files from an exact Git comparison

Use `git.changed_files` when a workflow should process the regular
files that changed between two commits. Select the commit IDs before
opening the run.

```sh
base=$(git merge-base main HEAD)
head=$(git rev-parse --verify 'HEAD^{commit}')
printf '{"base":"%s","head":"%s"}\n' "$base" "$head" > revisions.json
wairu workflow open team/review --inputs revisions.json
```

```yaml
steps:
  - id: changes
    wairu:
      tool: git.changed_files
      arguments: {base: {input: base}, head: {input: head}, path: src}
      exports: [files, count, omitted]
  - id: pages
    wairu:
      tool: files.read_file_lines
      for_each: {step: changes, output: files}
      arguments: {path: {item: true}, max_chars: 1200}
      exports: [text, revision]
      collect: [count, items]
```

`git.changed_files` takes the net difference of the selected trees.
The optional `path` selects a literal directory within the workspace
and defaults to the workspace itself. Deleted paths, links, Git
submodules and names outside UTF-8 are counted in `omitted`. The
saved workflow report includes the comparison and each surviving blob
digest. AVUI shows the comparison on the discovery step.

Use the `files` export as the roster for `for_each` or
`swarm.review.items`. Wairu checks the working files against the
selected head commit before offering reviews or applying a map. A
different working version fails that mapped item or prevents a swarm
offer. Resume the run with the original commit IDs even if the branch
has advanced.

#### Use a ranked Semantiscan search as a file roster

Use the `search_id` from [a ranked search](#cite-a-ranked-search-hit).
For workflow file selection, publish each chunk's workspace-relative
`source` and a `source_revision` of `sha256:<full-file-byte-digest>`.
The workflow rereads selected chunks from the registered generation
before recording the roster.

```yaml
steps:
  - id: ranked
    wairu:
      tool: index.ranked_files
      arguments: {search_id: {input: search}, path: docs, limit: 6}
      exports: [files, count, omitted, ranking_sha256]
  - id: pages
    wairu:
      tool: files.read_file_lines
      for_each: {step: ranked, output: files}
      arguments: {path: {item: true}, max_chars: 1200}
      exports: [text, revision]
      collect: [count, items]
```

Supply the ID as the `search` input. The roster keeps the first
eligible hit for each file in search order. The local workflow report
records the original ranks and counts omitted hits. The same roster
can feed a native `swarm.review` via its `items` argument. Mapped
operations verify the saved revision against the current file.

Once the roster is saved, resume uses its recorded order and byte
digests even after the vector store is retired. Use
`wairu council index-search-revoke SEARCH_ID` to stop new work from
that search. Previously admitted children can settle and keep their
receipts.

#### Run an isolated program inside a ritual

Use `program.run` when a workflow needs to calculate tool arguments
from structured results. The source is a Python function body with
`inputs` and `tools`. Declare the directory, allowed native bindings,
and the maximum number of calls in the ritual.

```yaml
id: team/report
steps:
  - id: compose
    wairu:
      tool: program.run
      arguments:
        path: reports
        tools: [files.read_file_lines, files.patch_file]
        max_calls: 3
        timeout_seconds: 10
        inputs: {separator: {input: separator}}
        source: |
          first = tools.read_file_lines(path="first.txt")
          second = tools.read_file_lines(path="second.txt")
          summary = inputs["separator"].join([first["text"], second["text"]])
          patch = tools.patch_file(path="summary.txt", old_string="Pending", new_string=summary)
          return {"summary": summary, "revision": patch["revision"]}
      exports: [result, text, count]
```

Open the ritual with `--inputs` pointing to a JSON file such as
`{"separator":" / "}`. The program first needs approval covering the exact
source, inputs, directory, available bindings and runtime. The patch then
needs a separate approval of its native diff at `compose:3`. Use
`workflow approval "$run" compose:3 "$approval" --review` or the workflow
attachment in AVUI. After deciding an approval, run the workflow again.

The program executes in a fresh local Linux Bubblewrap process with
distribution CPython and a private scratch directory. The workspace and
host environment are unavailable inside the process. Use tool calls to
access eligible files. Each binding takes named arguments with literal
paths relative to the approved directory. The worker supports up to 16
calls, bounded JSON values, and up to 30 seconds of elapsed program
execution excluding time spent in native tools. The program's return
value is available as `result.value` or as serialized JSON in `text`.

When a native call pauses for approval or the coordinator exits, the
next worker starts the same source over and consumes the original
structured tool results in order. Changes to the sequence or arguments
stop replay. An interrupted edit can settle from its observed approved
post-image. Keep decisions that govern later calls deterministic across
restarts. The planner reports the worker as unavailable if it cannot
establish the isolation profile.

#### Let a recorded coding turn propose a program

Enable program tools in the active configuration.

```toml
[wairu.protocol]
program_tools = true
```

```sh
wairu run --engine lite --record-turns --tui-backend avui
```

On a host that passes the isolation probe, the coding model can propose
`run_program` with a Python function body and a directory relative to
the workspace. Its available bindings come from the active persona
and native file tools. Review the exact program first. A proposed
patch then opens the ordinary path and diff approval.

`wairu turn show TURN_ID` lists the linked workflow as
`calls[].program_workflow`. Open it with `wairu workflow attach WORKFLOW_ID`
to inspect its children or decide a pending offer in another terminal.
Resume an interrupted program from its owning turn.

```sh
wairu run --engine lite --resume-turn TURN_ID --tui-backend avui
```

The resumed turn reuses the saved model proposal, program result and
native effect receipts where available. A cancelled or archived turn
withdraws its remaining program offers.

#### Review a coding program in the editor

Enable `program_tools` in the same profile and launch `wairu acp` from an
editor with ACP file-read support. The editor shows one approval for the
program and another for each patch. Wairu compares the editor buffer and
workspace file with the approved input revision before applying a patch.

With `wairu acp --edit-handoff` and pre-tool and post-tool hooks disabled,
apply and save each approved patch in the editor, then choose **Verify saved
edit**. Wairu checks the exact reviewed output in the buffer and on disk.
After disconnecting, load the original session and send `resume` to reopen
the same pending edit. The recorded turn keeps its original edit mode.

#### Review headless program proposals

With the same `program_tools` setting, a recorded headless lite turn can
also propose `run_program`.

```sh
wairu -p "Use a program to combine the evidence in reports" \
  --engine lite --record-turn --output-format jsonl
```

The process exits with code 5 when an exact offer is ready. The JSONL
result frame has `status: "approval_required"`, the `turn_id`, and an
`approval` object with `workflow_id`, `step`, `digest` and `tool`.
The JSON format returns the same identifiers. Review with the workflow
CLI or attach AVUI, then record a decision.

```sh
wairu workflow approval "$workflow" "$step" "$digest" --review
wairu workflow decide "$workflow" "$digest" approve
wairu --resume-turn "$turn" --engine lite --output-format jsonl
```

On resume, pass the original route, configuration and permission
options. A second offer may request approval of an exact patch diff.
Program offers require explicit decisions even under `approve-all`.
Unrecorded runs and `deny-all` omit the program tool. If the sandbox is
unavailable, the ordinary recorded turn can continue with its native
tools. `wairu turn show "$turn"` reports the program capability.

#### Schedule a typed ritual

Preview the ritual, then enroll its exact plan with a one-shot `--at`,
`--at` and `--every SECONDS`, an IANA local-time rule, or a cron or RRULE
expression. Add `--weekday` to a local-time rule to make it weekly.

```sh
wairu workflow plan team/review-parsers --model-route "$instance/$model" --budget "$budget"
wairu workflow schedule preview --local-time 09:00 --timezone America/Sao_Paulo --weekday mon
wairu workflow schedule create team/review-parsers --local-time 09:00 \
  --timezone America/Sao_Paulo --weekday mon --expect "$plan_sha256" \
  --model-route "$instance/$model" --budget "$budget"
wairu daemon start --workflow-schedules
```

Use `wairu workflow schedule worker --once` to process one batch instead.
`workflow schedule show` lists the next times and the latest run ID.
Inspect that ID with `workflow show` or `workflow attach`, then answer
its exact approvals. The worker resumes after a decision and expires
unanswered offers after 24 hours by default. Set `--approval-ttl SECONDS`
when creating the schedule to choose a different lifetime. A pending
occurrence holds its place and later due times are recorded as skipped.

Use `workflow schedule pause`, `resume`, `edit` or `delete` with the current
`--revision` from `schedule show`. `edit --from-run RUN` can enroll another
previously opened plan in this workspace. An unclaimed occurrence is
cancelled when its schedule is edited, paused or deleted. A claimed run
keeps its original approvals and plan. Use `workflow cancel RUN` to stop
that run separately. If the worker reports a configuration block, restore
the enrolled runtime policy and use `workflow run RUN` to resume it.

#### Send a scheduled result to a webhook

Put your webhook URL in an environment variable available to both the command
that enrolls the schedule and its daemon or worker. Enrollment pins that
destination. The private journal stores the variable name and a digest of the
URL. Use HTTPS, or HTTP with a literal loopback IP for a local receiver.

```sh
wairu workflow schedule create team/check-files --every 3600 --webhook-env CHECKS_WEBHOOK
wairu workflow schedule notifications "$schedule"
wairu workflow schedule notify "$schedule" --revision "$revision" --webhook-env NEW_CHECKS_WEBHOOK
wairu workflow schedule notify "$schedule" --revision "$revision" --clear
```

The worker POSTs one terminal outcome per enrolled occurrence. Its JSON contains
the schema, run ID, schedule ID, UTC due time and outcome. Receivers can
deduplicate retries using the `Idempotency-Key` header, which is the run ID.
Network errors, HTTP 408 and 429, and 5xx responses retry with backoff.
The history reports delivery, failure, and the next retry time. If the URL
disappears or changes, delivery waits for the enrolled destination to return.
Replacing or clearing the webhook revokes outstanding deliveries and applies
to future occurrences. A request already in flight may reach the receiver.
Run the same Wairu version for enrollment and scheduled delivery.

Add `--notify-approvals` when creating or updating the webhook to also receive an
alert for each pending approval. The approval alert has its own stable
`Idempotency-Key` and includes the expiry time. Use its run ID with
`wairu workflow show RUN` to review the request locally. A retry is skipped if
the approval has expired, been decided, or its run has been cancelled. The
terminal outcome uses its own notification and key.

#### Preview cron and RRULE schedules

Both `workflow schedule` and `worktree handoff schedule` accept these
timing options on `preview`, `create`, and `edit`.

```sh
wairu workflow schedule preview --cron '0 9 * * MON-FRI' --timezone America/Sao_Paulo
wairu worktree handoff schedule preview --rrule 'DTSTART;TZID=Europe/Lisbon:20270129T090000
RRULE:FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1;COUNT=6' --from 2027-01-01T00:00:00Z
```

Cron uses minute, hour, day of month, month, and weekday. A two-line RRULE
declares its own UTC or IANA-zone start. Use `--from` to inspect a specific
window. The three preview instants are UTC. A spring-forward gap consumes no
RRULE count. A repeated wall time fires once at its earlier instant.

Enrolling a calendar expression starts at the first occurrence at or after
enrollment. When an extensive calendar catch-up suspends with
`recurrence_catchup_limit`, its history retains the previous delivered cursor
and omission count. Editing the schedule establishes a new future cursor.

#### Inspect and control schedules in the terminal

Use `/schedule` from the owner or an attached terminal. The list includes
scheduled workflows in the workspace and handoffs in its Git repository.
The current definition revision and the last occurrence receipt are shown
by `show`.

```text
/schedule list workflow
/schedule show workflow SCHEDULE_ID
/schedule history workflow SCHEDULE_ID
/schedule pause workflow SCHEDULE_ID REVISION
/schedule edit workflow SCHEDULE_ID REVISION --cron '0 9 * * MON-FRI' --timezone America/Sao_Paulo
/schedule resume workflow SCHEDULE_ID REVISION
/schedule notifications SCHEDULE_ID
```

Use `worktree` in place of `workflow` for handoffs. Use the latest revision
for each change. Pause cancels an unclaimed occurrence. A claimed occurrence
keeps its existing workflow and approval state. Timing edits preserve the
enrolled target. Schedule enrollment and replacement targets are available
through `wairu workflow schedule` and `wairu worktree handoff schedule`.

#### Convene a model council

Use `council.review` to give several model seats the same decision brief.
Choose the roster with `--council-preset` and attach a shared workspace
budget with `--budget`. Inspect named presets with `wairu council presets`.

```yaml
- id: review
  wairu:
    tool: council.review
    arguments:
      question: Is this candidate ready for integration?
      options: [accept, revise]
      evidence: {step: inspect, output: text}
    exports: [council, status, rounds, recommendation, text]
```

```sh
wairu workflow plan team/review --council-preset release --budget "$budget"
wairu workflow open team/review --council-preset release --budget "$budget" \
  --expect "$plan_sha256"
wairu workflow run "$run"
wairu workflow decide "$run" "$approval" approve
wairu workflow run "$run"
wairu council show "$council"
```

The approval binds the question, choices, evidence and exact roster.
The preset controls the round count, roles and optional facilitator.
Workflow Council steps use `[wairu.council]` for the answer allowance and
reasoning accounting. Pass `--council-tokens N` to `workflow plan`, `open`
or `schedule create` to override the requested answer allowance. The
workspace budget and model ceilings still apply. Approved runs keep
their limits after a profile change.

`[wairu.council] workflow_max_seats` defaults to 20 voters.
`workflow_seat_seconds` defaults to 90 seconds per voter or facilitator.
Concurrent rounds use `max_parallel`, which defaults to three. The
approved roster and seat deadline stay fixed through recovery.

When active seats temporarily hold the funds another seat needs, the
waiting seat uses its existing deadline and retries budget admission as
peers finish. The workflow report shows the accumulated wait. A shortfall
that these live requests cannot cover fails with `council_budget_denied`.
Set `[wairu.council] workflow_wait_for_peer_reservations = false` to
decline immediately instead. Each approval records its budget wait policy.

Each vote spends from the same ledger. Use `workflow run` to recover
the original council. Recovery reuses verified replies and restarts
requests with proof that they reached no provider. If an unconfirmed
request is still blocking the Council, the step shows `recovery_pending`
and keeps dependent steps waiting. Use `workflow watch` or
`workflow attach` to find the request sequence. A direct Darwin seat
with a verified prefix shows the specific unconfirmed phase and its
start sequence. Pass the displayed sequence to the retry command.

```sh
wairu workflow run "$run" --retry-council review:14
```

The retry uses the same brief, roster, route and budget. A phase retry
also keeps the verified replies from earlier phases. The original
spending entry stays in the ledger. If the selected phase has to wait
for workspace funds, the scheduled worker can continue that same
authorization when funds return. The native memo keeps every round, including
minority opinions. A completed split exports `status: unresolved` and an
empty recommendation. Add `require_recommendation: true` under the
step's `arguments` to fail that step and skip dependent steps when the
council seals without a recommendation. Use a `when` condition on
`status` when the workflow should keep an unresolved advisory result.
A later edit still needs its own approval.

`[wairu.council] verified_reply_max_bytes` controls the private recovery
record for supported direct routes and pools with pinned destinations.
The default is 262,144 bytes. Set it to `0` to disable retention for new
approvals. A recovered pool ballot keeps the member that served it and
its original charge. The Council removes the temporary reply record
when it commits the ballot.

#### Trace a council launched by a workflow

Give the process that executes or recovers the approved step an existing
private directory. The same option works on `workflow run`,
`workflow schedule worker` and `daemon start --workflow-schedules`.
Add `--trace-context` for prepared input checks and `--trace-http` for
exchange metadata. `--trace-council-http-bodies MINUTES` retains supported
request and response bodies in a private workspace store and enables exchange
metadata. Each invocation chooses its own capture and retention settings.

```sh
wairu workflow run "$run" --council-trace-dir ./private-traces \
  --trace-context --trace-council-http-bodies 30
wairu workflow timeline "$run" vote --tree
wairu trace inputs ORIGINAL.jsonl ATTEMPT --tree
wairu workflow attach "$run"
```

In AVUI, select the council step and press **l**. The local timeline verifies
the workflow approval and step start and discovers registered captures from
earlier and resumed processes. Press **F4** on a capture or linked request to
open its private trace and **F9** to read a retained request. The CLI timeline
shows each capture's expiry and each route's HTTP exchanges. Use `wairu trace
body FILE ATTEMPT EXCHANGE --direction request|response` for the retained
bytes. The CLI accepts the actual step ID and optionally repeatable `--capture
FILE` to inspect selected files. The prepared-input inspector also works
offline on a private capture.

#### Present a deliverable

Use `artifacts.present` to retain a local file under an immutable artifact
ID. The approval shows its source, exact revision, byte count, label and
media type. An earlier step can pin its output revision.

```yaml
- id: deliver
  wairu:
    tool: artifacts.present
    arguments:
      path: {step: update, output: path}
      expected_revision: {step: update, output: revision}
      label: Updated note
    exports: [artifact, bytes, revision, media_type]
```

```sh
wairu workflow run "$run"
wairu workflow decide "$run" "$artifact_approval" approve
wairu workflow run "$run"
wairu workflow artifacts "$run"
wairu workflow output "$run" "$artifact" --offset 0 --limit 16384
```

`workflow output` returns base64 and byte offsets after verifying the
entire retained file against its receipt. Read additional pages from the
reported `end` until it equals `retained_bytes`. The original workspace
scope applies on every read. Editing the source after publication leaves
the retained bytes intact. The snapshot expires after 24 hours, counts
toward the existing workspace output quota, and can be reclaimed by
`wairu turn clean-output`. Use a regular source file up to 16 MiB on a
filesystem that supports no-follow opens.

From a second terminal in the same workspace, open the settled artifact
catalog on a companion host. These commands also work with a read-only
listener.

```sh
wairu workflow artifacts "$run" --socket "$socket" --tui
wairu workflow output "$run" "$artifact" --socket "$socket" --offset 0 --limit 4096
```

Use Enter to open an entry or load the next byte range. AVUI displays text or
hex and shows the retained digest. Esc closes the browser. For a JSON catalog,
omit `--tui`. When it returns a `next_after` value, pass it as `--after` and
reuse the original `through_seq` as `--through`. Entries stay in publication
order for that prefix. Availability is checked each time a page opens.

#### Attach a second terminal

```sh
wairu workflow attach "$run"
wairu workflow attach "$run" --socket "$socket"
```

Use the socket form from the same workspace as a running `wairu host`.
The graph follows receipts as the original workflow coordinator advances.
Press `a` to read the selected step's exact request and `l` to open its
verified deliverable, review swarm or council timeline. On a read-only
listener, approval review offers only **Back**. A writable listener also
offers **Approve once** and **Deny**. The original coordinator executes
approved steps. The terminal keeps its current graph when the listener
disconnects and resumes from the shared journal when it returns.

The CLI and AVUI use the same approval receipt.

```sh
wairu workflow show "$run" --socket "$socket"
wairu workflow approval "$run" "$step" "$digest" --socket "$socket" --review
wairu workflow decide "$run" "$digest" approve --step "$step" --socket "$socket"
```

After a lost reply, use `workflow approval` to read the outcome and its
original `decision_seq`. Omit `--review` when you only need the status.
A repeat of the same decision returns the original sequence. A conflicting
decision is refused. The socket timeline uses journal evidence. For private
capture files, continue to use the local form with `--capture`.

With AVUI installed, attach from the original workspace to follow the run
and its step dependencies. Use the arrow keys to select a step and Enter
to focus its details. Press Escape to return to the graph. A running swarm
shows the native roster. A settled swarm shows findings and confirmed read
counts.

Press `a` on a pending step to review the saved request. Page Up and
Page Down scroll the review. Use Tab to select **Approve once** or **Deny**
and Enter to activate the focused button. The default **Back** and Escape
close the review without a decision. Decisions use the same workflow
journal as the CLI. Use `wairu workflow run "$run"` to advance the run.

Press `l` on a settled deliverable for a verified preview. The terminal
shows the first 4 KiB of text or up to 64 bytes in hex for other files.
Use `workflow output` for the remaining bytes. Press Ctrl+Q to detach.

### init

```bash
wairu init [--force/-f]
```

Writes `~/.config/wairu/config.toml` (fully commented) and, when the current
directory looks like a project (git repo or a build manifest), also generates a
`WAIRU.md` project-context file (see [Project Intelligence](#project-intelligence--hooks)).
An existing `WAIRU.md` is never overwritten, even with `--force`.

### worktree — isolated Git assignments

Use `wairu worktree` from a Git checkout or any linked worktree of the same
repository. It uses local Git and the Wairu session journal. The commands
return JSON and run without a model. The Git executable on `PATH` must
support `git worktree list --porcelain -z` so Wairu can identify exact paths.

```sh
wairu worktree create ../fix-parser --target main --owns src/parser
wairu worktree list
wairu worktree show "$assignment"
```

Choose an unused path with an existing parent outside the repository's
registered worktrees. The assignment starts from the target branch's commit.
The owner can keep staged, unstaged and untracked files in the original
checkout. Work in the new path and commit the changes there. Repeat `--owns`
to cover additional Git paths. Review checks the final diff and paths touched
in the retained commits against this list.
Omit the flag to cover the entire repository.

If creation stops halfway, `list` shows the reserved assignment.
`wairu worktree retry "$assignment"` can finish the original reservation.
After successful provisioning, a manually removed assignment remains visible
as missing.

Inspect the exact diff, run the relevant tests and record the verdict. Read
`target_head` and `head` from `show` for the two commit IDs. The optional
`--check` values record the reviewer's reported evidence.

```sh
git diff "$base" "$head"
wairu worktree review "$assignment" --base "$base" --head "$head" \
  --reviewer maintainer --decision approve --check 'parser regression tests passed'
```

Use the `seq` returned by `review`. From the target checkout, use
`wairu worktree land "$assignment" "$review_seq"` to preview integration.
Use `prepare` when you also want a named local branch at that reviewed commit.
Repeat it with `--apply DIGEST` from the preview to fast-forward the reviewed
paths and branch. If the target has advanced, preview `wairu worktree rebase
"$assignment"` and use `--apply DIGEST` to replay its committed changes.
Review the new base and head before retrying integration.
A `changes-requested` review supersedes the previous verdict. The journal
retains earlier reviews and publication receipts for inspection.

#### Review a candidate in the terminal

Use `/worktree` to find the assignment and `/worktree show ID` for its
current base, head and saved checks. Once the writer's checkout is clean
and committed, `/worktree diff ID` opens the exact Git diff. In AVUI, use
**Tab** to scroll the patch, the arrow keys to turn pages, and **Esc** to
return to chat. Add `--path PATH` to narrow a large diff.

```text
/worktree verify ID BASE HEAD -- python -m pytest -q
/worktree review ID BASE HEAD approve --verification CHECK_SEQUENCE
```

Use `/worktree verify-profile ID BASE HEAD` if the assignment has pinned
checks. A review of that candidate automatically uses the complete passing
round when you omit `--verification`. Use `/worktree verification ID RUN`
to read check output.

For a model review, press **v** in the AVUI worktree diff or enter
`/council ask --worktree ID [--verification SEQ]`. Select a roster or use the
assignment's pinned reviewers. The council reviews the whole committed candidate.
The preview gives the exact commit pair, files, and verifier receipt numbers.
It includes finished results from the latest
check invocations on that pair. Repeat `--verification` to choose the checks
explicitly. A changed commit or superseded receipt requires a fresh preview.
Once the council closes, add `--council COUNCIL_ID` to `/worktree review` with
the same check receipts to cite its advice.

Finish from the checked-out target branch with `/worktree land ID REVIEW_SEQUENCE`.
In AVUI, you can also open `/worktree diff ID` for the approved candidate and
press **l** to preview integration, then **a** to apply it. The preview covers
the entire reviewed commit, including when the diff view filters by path.
The preview shows the exact target, commit, and affected files. Use the displayed
`--apply DIGEST` command to integrate. Wairu preserves unrelated local changes
and refuses to overwrite a staged, unstaged, or untracked change in the affected
paths. `/worktree show ID` shows any pending integration and its resume command.
Use `--abort DIGEST` to abandon a pending integration. For a Tower assignment,
use `/tower land`.

#### Refresh a worktree after another writer lands

Commit the assignment and run `/worktree rebase ID`. The preview gives the
assignment's current commit and the exact target commit to replay onto. Use
`/worktree rebase ID --apply DIGEST` from the preview. Wairu retains the old
commit and opens a new candidate for `/worktree diff`, verification, and review.
If Git reports conflicts, Wairu lists the paths before changing the assignment.

After an interruption, `/worktree rebase ID` reopens the same proposal. Use the
saved digest to resume or pass `--abort DIGEST` to abandon it. An abort can
restore the original checkout before publication when its files still match
the saved operation. Use `/tower rebase` for an enrolled Tower assignment.

#### Require passing verification before handoff

Create the assignment with `--require-verification`. After committing the
candidate, take the exact target and assignment commit IDs from
`wairu worktree show` and run your checks.

```sh
wairu worktree verify "$assignment" --base "$base" --head "$head" -- python -m pytest -q
wairu worktree review "$assignment" --base "$base" --head "$head" \
  --reviewer maintainer --decision approve --verification "$verify_seq"
```

Use the verifier's returned `seq` and repeat `--verification` for multiple
checks. The check runs with your environment in a detached scratch checkout
of the candidate. A passing receipt needs exit zero and unchanged tracked
files. `wairu worktree verification "$assignment" "$run_id"` shows bounded
output, exact arguments and the recorded outcome.

Approval and preparation recheck the cited receipts. A new run of the same
command against the same commit pair supersedes the earlier run when admitted,
even if the earlier command finishes later. A changed commit pair needs new
checks. Use `--run-id` to reopen one exact invocation after an interruption.
An unconfirmed run stays inspectable. Start a new run to obtain a new result.

#### Pin the verifier for an assignment

To run the same checks on each candidate, create the assignment with
`--verifier-profile checks.toml`. Use your project's absolute executable
paths. The assignment keeps a copy of the ordered commands and timeouts.

```toml
version = 1

[[checks]]
name = "unit"
argv = ["/usr/bin/python3", "-m", "pytest", "-q"]
timeout_seconds = 120
diagnostic_bytes = 4096
diagnostic_head_bytes = 1024

[[checks]]
name = "build"
argv = ["/usr/bin/make", "build"]
timeout_seconds = 180
```

Wairu keeps the start and end of long verifier output so the model can
see both the first error and the final summary. Set `diagnostic_bytes`
on a named check to choose the per-stream allowance, between 128 and
8,192 UTF-8 bytes. The default is 2,048. `diagnostic_head_bytes`
defaults to half that allowance and can reserve a specific number of
bytes for the opening. Use `0` to retain only the end of the stream.
With a nonzero opening allowance, leave room for the omission marker
and at least one tail byte. The profile pins these settings for draft
checks, goal feedback and later review of recorded failures.

Wairu reads test summaries from a bounded tail of each process stream
before shortening the display. A recognized failing summary and a zero
exit produce an `inconsistent` check that blocks approval. Inspect the
verifier receipt for the runner and retained counts. Set
`test_summaries = false` on a check whose executable defines its verdict
entirely by its exit code.

A verifier wrapper can reserve an exit code for an infrastructure
failure, such as a missing sandbox interpreter. Set
`unavailable_exit_codes = [125]` on that named check if the executable
uses 125 for that outcome. Wairu retains the actual exit and classifies
the check as `unavailable`. A time limit still reports `timed_out`.
Approval requires a passing check. Once the launcher is available,
use `worktree verify-profile --round-id ID` to check the same commit
again under the pinned profile.

For a Swarm writer, new verifier profiles allow up to `1024` UTF-8
bytes of checked source around a reported failure. Set
`diagnostic_source_bytes` on a named check to change that allowance,
up to `8192` bytes. Use `0` to disable excerpts. Set `diagnostic_context_lines` to
choose how many surrounding lines to include on each side, from `0`
to `20`. It defaults to `2`. Wairu reads only files successfully
edited in the round and matches the excerpt to the checked revision.
The writer receives the source alongside the failure, and the Swarm
timeline shows how many excerpts were attached.

```sh
wairu worktree create "$checkout" --target main --owns src --verifier-profile checks.toml
wairu worktree verify-profile "$assignment" --base "$base" --head "$head"
wairu worktree review "$assignment" --base "$base" --head "$head" \
  --reviewer maintainer --decision approve
```

Commit the candidate first and use the exact revision pair from
`worktree show`. Approval selects all passing receipts from the latest round.
The worktree council also selects the full latest round when you omit
`--verification`. The council receives the check names and outcomes.

Reissuing `verify-profile` with the same inputs reopens the default round
and starts any checks that have yet to be admitted. A check interrupted
without a result remains unconfirmed. Supply a fresh 32-digit lowercase
hexadecimal `--round-id` to authorize a new round. Admission of that round
supersedes the earlier evidence for the same revision pair. Use its ID
again when reopening it. `worktree show` and the AVUI swarm inspector
display check state and receipt sequences.

The commands run from separate detached checkouts of the candidate under
your account. A configured build or test command can execute the
candidate's code with your environment and OS permissions. Use a profile
whose executables and candidate code you trust.

Set `report = "counters-v1"` on a check whose verifier can record measured
counts. Wairu supplies a temporary path in `WAIRU_VERIFIER_REPORT`. Have the
verifier write a UTF-8 JSON object such as
`{"version":1,"counters":{"tests_passed":25,"faults_rejected":9}}` to that
path. An exit-zero check needs a valid report before it can pass. A failed
check can include counts with its diagnostics. `worktree verify-profile`
returns the counts in each check's JSON object.

#### Verify a writer's draft as it edits

Choose a named check from the profile supplied when you created the worktree.

```sh
wairu swarm run --task "Fix the failing regression." --model "$route" \
  --worktree "1=$assignment" --draft-check "1=regressions"
```

AVUI accepts the same arguments with `/swarm run`. A swarm manifest can
set `"member_draft_checks": ["regressions", null]` alongside its
`member_worktrees` list, with one entry per fresh assignment. Wairu runs the
selected check on a detached snapshot after a successful edit round and
returns bounded diagnostics to the writer. The writer needs a passing check
for its current draft before it can finish. If it runs out of iterations
with a saved failure, use the follow-up below. Run the full pinned profile
on the committed candidate when you want independent verification.

Add `--check-base` to run each selected check on its starting commit
before the worker's first model request. The first request includes the
base check's outcome and bounded diagnostics. Use `"check_base": true`
in a manifest. The worker keeps getting checks after edits, and
`swarm timeline` shows the base and draft results at their respective
turn and edit receipts.

With `--draft-check "1=@all"`, the worker gets the outcomes of the
full pinned profile and named output from the nonpassing checks.
The profile shares its largest `diagnostic_bytes` allowance across
those checks for each stream. Numbered excerpts from the exact checked
edit share the profile's largest `diagnostic_source_bytes` allowance.
Use the edit's saved receipt or
`swarm recover-draft BATCH MEMBER --output` to inspect the diagnostics.

`wairu swarm result BATCH MEMBER` and the AVUI result view show the passing
check, verified draft, and any measured counts above the worker's summary.
`wairu swarm status` includes this evidence as `result.verified_draft`.

When a settled check times out, Wairu can use a remaining worker iteration
if the checker identified a source line in the edited revision. The worker
receives the original task, the verified excerpt and the pinned timeout.
The host checks the repaired draft with the same command and timeout. Set
`repair_timed_out_draft = false` under `[wairu.protocol]` to turn off this
handoff for new turns. Use `wairu swarm recover-draft BATCH MEMBER --output`
to inspect a retained timeout and choose how to continue.

#### Send a failed check back to its writer

After committing a swarm writer's candidate and running its pinned verifier,
copy the failed or timed-out check's `run` ID from `worktree verify-profile`.

```sh
wairu swarm follow "$worker" "Repair the regression reported by the check." \
  --verification "$run"
```

Wairu checks that the receipt belongs to the latest verification round for
the exact committed worktree and that the checkout matches the writer's
settled result. The model receives the check name, outcome, and bounded
diagnostics. The default preview retains up to 2 KiB per output stream.
A timeout includes the original deadline. Wairu redacts recognized secrets.
The roster and `swarm timeline` show the check name, checked commit and
receipt coordinates. Open the recorded output with `wairu worktree
verification ASSIGNMENT RUN`. Use the same `--request-id` to reopen the
original submission.

Add `--recheck` to run the selected check after a successful edit round.
The verifier runs under your account in a detached copy of the edited
files. Use a pinned command and candidate code you trust. Its bounded
diagnostics go into the edit's feedback. If the writer reports completion
after a new draft check fails, Wairu can use a remaining worker iteration to
send that saved failure back. The writer can settle as completed when the
latest draft check passes for its current files. After committing, run
`worktree verify-profile` for the exact commit you intend to review.

To select a different named check from a settled writer's original
worktree profile, use
`wairu swarm follow WORKER "INSTRUCTION" --draft-check NAME` or the
matching `/swarm follow` command. Wairu records the selection before
dispatch and runs it after edits. A manifest for one continued writer
can specify `"resume_draft_check": "NAME"`. Use `--verification` for
follow-ups based on a specific failed check receipt.

In AVUI, open `/swarm watch BATCH`, select the writer, and press `o` for its
result. Press `F` for **Failed checks**. Choose a check, preview the output,
and write the repair instruction. Press `F4` in the preview to toggle the
selected local check after edits. Enter queues the follow-up on the original
worker. The typed equivalent is `/swarm follow WORKER "INSTRUCTION"
--verification RUN_ID --recheck`. Omit `--recheck` to send the original
diagnostics alone.

If a writer stops with a sealed failed draft, use the draft run from
`swarm status` in `--verification RUN_ID --recheck`. AVUI offers it under
**Failed checks** on the failed writer's result. The successor receives the
saved diagnostic and keeps the same checkout. Its draft check must pass
before Wairu can mark it complete and offer to commit it.
If the follow-up stops before making an edit, its original failed run can
be used again while the checked files and draft ref still match. For a
settled required-edit failure, `wairu swarm recovery BATCH_ID` prints the
follow-up command with the saved `--verification RUN_ID --recheck` flags.

#### Repair several writers and start fresh reviewers together

In AVUI, open `/swarm launch --draft` and press `F4` for saved workers.
Highlight a writer and press `F5` to choose a failed check. Preview the
diagnostics, write its follow-up, and press `Enter` to add the writer and
check to the roster. `F4` in the preview toggles the detached recheck for
a committed failure. A sealed failed draft requires a recheck.

Repeat for other writers. The list shows their selected checks and recheck
settings. Press `Enter` on a staged writer to edit its instruction or
`Delete` to remove it. Press `Esc` to return to the draft, where you can add
fresh assignments and press `Enter` to launch the combined roster.

Use `wairu swarm run --manifest repair.json` or `/swarm launch --manifest
repair.json`. Replace the placeholders with stable `agent_id` values and
failed check `run` IDs from the corresponding writer worktrees.

```json
{
  "description": "Repair the engine and API in parallel",
  "resume_agent_ids": {
    "ENGINE_WRITER_ID": "Repair the failing promotion check.",
    "API_WRITER_ID": "Repair the failing persisted-move check."
  },
  "resume_verifications": {
    "ENGINE_WRITER_ID": {"run": "ENGINE_FAILED_RUN_ID", "recheck": true},
    "API_WRITER_ID": {"run": "API_FAILED_RUN_ID", "recheck": true}
  },
  "prompt_template": "{{item}}",
  "items": ["Review the browser tests for missing keyboard coverage."],
  "model": "openrouter:z-ai/glm-5.3-flash"
}
```

Each writer keeps its checkout and receives its own failed check. The fresh
reviewer receives its listed assignment. A stale or mismatched check
rejects the entire launch before any worker starts. Omit `recheck` to
attach committed diagnostics alone. A sealed failed draft requires
`recheck: true` with its own draft run ID. `swarm status` and
`swarm timeline --member N` show the selected check for each writer.

#### Ask a model council to review a worktree

Send the exact verified candidate to independent model seats. A worktree
council saves its memo and uses the choices `approve` and
`changes-requested`.

```sh
wairu council run --worktree "$assignment" --base "$base" --head "$head" \
  --verification "$verify_seq" --seat maintainer=PROVIDER_A/MODEL_A \
  --seat verifier=PROVIDER_B/MODEL_B
wairu council show "$council"
wairu worktree review "$assignment" --base "$base" --head "$head" \
  --verification "$verify_seq" --reviewer maintainer --decision approve --council "$council"
```

Use the same verifier sequences in the council and the worktree review.
The seats see the complete textual patch and the selected verifier outcomes.
Add `review_purpose = "Check response-only and opt-in importer modes."` to a
check in the verifier profile to share its intended coverage. The review
includes its recorded exit status and any approved `counters-v1` measurements.
Keep the purpose suitable for sharing with every reviewing provider.

New assignments use 12 lines of Git context around each change. To cover a
declaration farther from the edit, set `context_lines` under
`[wairu.worktree_review]` or pass `--review-context-lines 40` to `worktree create`.
The supported range is 3 to 100. Set `max_diff_bytes` and `max_packet_bytes`
in the same section or pass `--review-diff-bytes` and `--review-packet-bytes`.
The defaults are 48 KiB for the UTF-8 diff and 64 KiB for the serialized
packet. If the wider context exceeds either limit, the council uses the full
patch with three lines of context. These settings pin at assignment creation.

Choose a model with room for the complete patch and review instructions.
Use local review for binary and submodule changes. Add `--council-seat NAME`
to cite a specific recorded vote,
including when the council is split. The cited choice must match the
operator's explicit decision. Preparation keeps the link to the closed
memo and the serving model identities.

For focused advice on a large patch, repeat
`--worktree-focus verifier=path/to/file.py` for the named seat. Its brief
includes the exact selected file patches, the omitted path names and
the verifier receipts. Other seats can still review the complete patch.
Use `--preview-roster` to check the selection and `--expect-evidence` to
bind it when starting. Use a complete review when citing a council for
integration.

#### Pin a reviewer council to an assignment

Choose a configured council preset and an existing guarded workspace
budget when you create a worktree with a pinned verifier profile.
`--reviewer-preset` accepts the same `NAME@SHA256` selector as
`wairu council run --preset`. Create the assignment from the directory
that owns the budget. Wairu previews the roster without making a model
request. The enrollment authorizes sending the verified patch to those
configured reviewers under that budget.

```sh
wairu worktree create "$checkout" --target main --owns src \
  --verifier-profile checks.toml --reviewer-preset release --review-budget "$budget"
wairu worktree verify-profile "$assignment" --base "$base" --head "$head"
wairu council run --worktree "$assignment" --base "$base" --head "$head"
wairu worktree review "$assignment" --base "$base" --head "$head" \
  --reviewer maintainer --decision approve --council "$council"
```

The saved preset supplies the seats, roles, rounds and optional facilitator.
Each new council checks that the configured routes, quotes and instructions
still match the profile. New reviewer profiles require llmcore destination
preview for each seat and pool member. Native Kimi and DeepSeek review
requests check the approved endpoint and base path before reserving spend.
Repeating the council command reopens the same
review for that exact patch and verifier round. When an attempt stopped
with an unknown outcome, use `council show` and the existing
`council resume --retry-unknown-at` option from the enrolled directory.
A new verifier round requires its own council. An approving verdict must
cite the current closed memo.

#### Queue verification and council review

Use an assignment with a destination-bound reviewer profile. Commit the
candidate and enqueue its exact base and head. Omit `--at` to make it
eligible immediately.

```sh
wairu worktree handoff enqueue "$assignment" --base "$base" --head "$head" \
  --at 2027-01-15T19:00:00Z
wairu daemon start --worktree-handoffs
wairu worktree handoff show "$handoff"
```

Start the daemon in that Git repository under the account that owns the
workspace budget. The queue continues running if an optional `--goal`
finishes. `wairu daemon status` shows the repository and the last handoff
observed by this process. Set `handoff_poll_seconds` under `[wairu.daemon]`
to choose the interval from 1 to 300 seconds. `wairu daemon pause` and
`wairu daemon stop` prevent new claims and let the current handoff settle.
`wairu daemon resume` makes due handoffs eligible again.

You can also run `wairu worktree handoff worker` directly. Add `--once`
to process up to 20 due handoffs, or use `handoff run ID` for one job.
Repeating the same enqueue returns the original job. Both workers reuse
the saved verifier round and council after restart.

`handoff show` reports the verifier receipts and the closed council ID.
A failed or unconfirmed check ends that occurrence. A blocked council
includes its expected ID. Resolve the configuration or the council's
recorded retry decision, then use `handoff retry ID` to requeue that stage.
`handoff cancel ID` cancels a job while no worker owns it. The recorded
recommendation feeds the same explicit `worktree review` and
`worktree prepare` commands.

#### Create and manage a recurring handoff schedule

Preview the next three UTC instants before enrolling a candidate. For a
weekly schedule, add `--weekday mon` through `--weekday sun`.

```sh
wairu worktree handoff schedule preview --local-time 09:00 --timezone Europe/Lisbon
wairu worktree handoff schedule create "$assignment" --base "$base" --head "$head" \
  --local-time 09:00 --timezone Europe/Lisbon --weekday mon
wairu daemon start --worktree-handoffs
```

Use `--at 2027-01-15T19:00:00Z --every 3600` for a fixed hourly interval.
Omit `--every` for a single managed occurrence. Calendar schedules skip a
nonexistent local time and use the first occurrence of a repeated time.
For missed due times, the worker delivers the latest due occurrence and
counts the earlier ones. It skips a new occurrence while the previous
handoff is queued, running, or blocked at council review.
The [cron and RRULE options](#preview-cron-and-rrule-schedules) also apply here.

```sh
wairu worktree handoff schedule list
wairu worktree handoff schedule show "$schedule"
wairu worktree handoff schedule history "$schedule"
wairu worktree handoff schedule pause "$schedule" --revision 1
wairu worktree handoff schedule resume "$schedule" --revision 2
```

Use the current revision from `show` for each change. `edit` takes a
replacement rule and can bind a new candidate with `--assignment`,
`--base`, and `--head`. When Git has moved beyond the pinned candidate,
the next scheduled tick suspends the schedule after observing the stale
attempt. Edit it to enroll the new committed candidate. An edit, pause,
or delete cancels an unclaimed occurrence and lets a claimed one settle.
Resume starts at the next due time on the original rule. Delete retains
the schedule history. The daemon and standalone handoff worker read the
same schedules and share the occurrence receipts.

#### Give a swarm worker a writable worktree

In AVUI, run `/swarm launch` and enter the assignments. Press **F2**, select
the worker, then press **F4** to choose a clean unassigned managed checkout.
The picker shows the checkout and its owned paths. Choose **Create checkout…**
to provision and assign one from the picker. Enter a new directory followed by
the repository-relative paths the worker can edit, such as
`../writer src/parser.py`. Quote paths with spaces. Use `.` to allow the full
checkout. The target defaults to the current local branch. Add `--target BRANCH`
to use another local branch or when HEAD is detached. Enter creates the checkout
immediately. It stays available if you close the draft without launching.

Choose **Read-only** to remove the worktree grant. With the checkout selected,
press **F3** to choose **Worktree coder**. Press **Esc** to return to the draft
and **Enter** to launch. Wairu checks the checkout again before queueing the job.

To launch writers directly, create managed assignments with `wairu worktree
create`, then put their IDs in `member_worktrees` in the JSON manifest. Use
one entry per fresh item. For example, `"member_worktrees": [null, "ASSIGNMENT_ID"]`
keeps the first worker read-only in the origin and gives the second its own
checkout. The Files plugin's configured roots must cover that checkout. A
matching `"member_roles": [null, "wairu/subagents/roles/worktree-coder"]`
selects the coder for the second worker. For a typed launch, pair
`--member-role 2=wairu/subagents/roles/worktree-coder` with
`--worktree 2=ASSIGNMENT_ID`.

Use `--opening-symbol '2=src/formatter.py#Formatter.render'` to give a
fresh managed writer the declaration from its assigned Git base.
Repeat the option for additional declarations. In a manifest, put the
same strings in `member_opening_symbols`. Wairu shows the admitted
declaration and numbered lines in `swarm assignment BATCH 2`. Use a
qualified name or the exact overload selector when a short name
matches several declarations. Lookup uses the installed Semantiscan
parser for the file type and shares the configured opening-source limits.

Choose `--member-engine 2=darwin` to run that managed writer through the
Darwin engine. Its saved report and native tool results become a reviewable
worker transcript. Preview the exact checkout with `wairu swarm commit BATCH 2`.
Add `--draft-check 2=CHECK` to require the assignment's named verifier before
delivery. Use `--check-base` to include a check of the starting revision.

Use `--require-edit 2` when the second worker must make a native file edit.
For a scoped Lite assignment with source evidence already in the brief,
set `required_edit_opening_read_rounds = 0` under `[wairu.protocol]` to
start with editors. A focused writer that replies without editing gets
one reminder within the same turn when a tool round remains. An explicit
blocker is preserved. `worker_focused_edit_reminder = false` disables
the reminder for new turns. Use `swarm timeline` to inspect it after a
restart.

When a Darwin writer needs another turn, it keeps the original assignment
and reuses bounded evidence from the last three settled turns by default.
That evidence can include numbered reads, tool results and attributed
steering. A useful read can survive an intervening plan or report. In
`[wairu.swarm_darwin]`, set `turn_history_turns` to change the number of
turns or set `turn_history_bytes` to change the shared 16 KiB allowance.
A byte allowance of `0` disables the projection. A resumed worker keeps
the settings it started with.

Before a new Darwin worker decision, Wairu checks previously delivered
numbered reads against the admitted worktree. Changed files get
revision-checked reread cursors, and removed files get missing markers.
An explicit resend rebuilds the input from its recorded source revisions.
After checking for a saved reply, Wairu rechecks those same files before
another provider request. If a sampled file changed, disappeared or
became unavailable, `wairu swarm recovery BATCH` names the path. Restore
the recorded revision and use the displayed resume command. The worker
keeps its existing resend permission and settled tool receipts. Set
`verify_retry_source_revisions = false` in `[wairu.swarm_darwin]` to use
the earlier behavior for new workers.

In `[wairu.swarm_darwin]`,
`source_live_max_bytes` and `source_live_max_paths` bound each check.
Either value can be zero to disable live checks on new workers.
Darwin checks files the worktree assignment allows it to edit first.
Set `source_live_prefer_owned_paths = false` to use recency order for new
workers. A resumed worker uses the order it started with.

Lite writers with the worktree's literal history policy also recheck
numbered reads in the next request, in earlier tool results and in a
rolling handoff. When a completed read-only round resumes with a changed
file, the worker can continue with a revision-bound reread instruction
and keep the unaffected reads from that round. Removed files get a
missing marker. Set `worktree_live_staged_sources = false` in
`[wairu.swarm_compaction]` to use the earlier next-request behavior for
new workers. Set `worktree_live_max_bytes` and `worktree_live_max_paths`
under `[wairu.swarm_compaction]` to bound each check. Either value can be
zero. `wairu swarm timeline` reports the Lite read receipts that were
superseded and the file counts for Darwin's fresh and reused checks.

For Lite workers, an exact resend checks the saved sample of worktree
reads and reread cursors before it sends another request. Recovery names
the first affected file, and restoring its recorded revision lets the
same authorization continue. `swarm timeline --tree` reports the sample
and the replacement attempt's recheck. Set
`[wairu.swarm_compaction].worktree_verify_retry_source_revisions = false`
for the earlier behavior on new workers.

Lite and Darwin also recheck the saved sample after acquiring provider
capacity. If it changed while queued, `swarm usage BATCH --attempts`
shows the request as unsent. Restore the sampled source and use the
command from `swarm recovery BATCH` to queue the same input with its
existing authorization. The same engine setting governs this check and
the exact resend check.

Darwin includes numbered pages and reread cursors that the opening
inherits from settled rounds or a followed assignment. A fresh opening
checks the displayed evidence before it records the request. If the
opening is reserved for an edit, it keeps the admitted page and checks
its revision at dispatch.

Lite includes verified reads inherited by `swarm follow` and from
earlier rounds in the same check. This covers native tool history and
literal handoffs, including a current revision carried in a reread
instruction. `[wairu.swarm_compaction].worktree_prior_live_max_turns`
bounds how many earlier turns the worker examines. Classic and NEXT
both show the affected file in `/swarm recovery BATCH`.

Both engines also recheck files in previously delivered built-in
`grep` results. When a matched file changes or disappears, its old
matches and the page's continuation are removed. The worker can keep
using verified sibling matches, reopen a result at its current revision
or repeat the search for a new page. Set
`[wairu.swarm_compaction].worktree_live_grep` or
`[wairu.swarm_darwin].retire_grep_sources` to `false` to disable the
grep checks for new workers.

Darwin also rechecks grep pages carried into a later turn or a
`swarm follow --engine darwin` session. A changed match becomes a
reread cursor for the new revision. A missing or unchecked match is
marked with its state, and the worker can repeat the search for a new
continuation. Set `[wairu.swarm_darwin].retire_archived_grep_sources`
to `false` to disable this archive projection for new workers.

When Darwin confirms an inner limit, Wairu can continue unfinished work
within the remaining Swarm turns. A report that needs an operator decision
still stops the worker. If the original checkout is unchanged and the
worker retained owned numbered source, the first decision after the limit
offers the admitted editors. The timeline shows the hosted finalization
reason and the selected tools. Set `scope_limit_continuation = false` to
keep the regular tool catalog for reports that identify the limit, or
`continue_after_limit = false` to disable this continuation policy for
new workers. Both settings are under `[wairu.swarm_darwin]`.

After an interruption, `wairu swarm recovery BATCH_ID` identifies a
settled Lite or Darwin turn, including when the member deadline expired
after Wairu saved the reply and its tool results. Use the displayed ordinary
resume command to start the next eligible turn or publish an already completed
result from the journal. An unconfirmed provider request still requires
reconciliation or explicit retry authorization.

A managed Darwin writer can share `--budget BUDGET_ID` with Lite workers on
supported direct routes, including configured managed OpenRouter endpoints.
To give that writer a guarded provider pool, set its model to
`pool:NAME` in the roster. Wairu pins each member's configured destination
and tariff. The usage report shows which route served a phase and any
separate holds left by earlier attempts.

On a recorded native stream, set `[wairu.swarm_darwin]`
`retry_history_iterations = 1` to enable one shorter-history retry per
phase after the provider confirms a context-length rejection. The
retry keeps the latest complete iteration and rerenders the same task,
instructions, tool catalog, and current evidence. The timeline links
its smaller prompt to the original rejection. The default is zero.

Wairu reserves and settles each hosted model phase before running its proposed
tools. For a saved OpenRouter reply awaiting accounting,
`wairu swarm recovery BATCH` shows the resume command for checking the original
charge. If the budget is exhausted,
raise it with `wairu budget extend BUDGET_ID --usd NEW_TOTAL` and use
`wairu swarm recovery BATCH` to see the saved resume command.
`wairu swarm usage BATCH --attempts` links each charge to its Darwin phase and
shows which retired requests were never sent or still have an unconfirmed hold.
Set `[wairu.swarm_darwin] show_spend_availability = false` to omit the available
balance from future workers' model prompts.

Add `--require-edit 2` to `wairu swarm run` or `/swarm launch` when
member 2 must edit its managed worktree. Repeat the flag for each required
writer, or set `"member_required_edits": [2]` in a JSON manifest. Wairu
requires a successful native edit and a changed checkout. A report with
the original contents becomes an incomplete delivery, with the saved
checkout available for `swarm follow`. Pair the flag with
`--draft-check 2=CHECK` when delivery also depends on a passing verifier.

For a Swarm the assistant launches during chat, start recorded Lite and
grant the worktree and the required edit together.

```text
/swarm on --worktree ASSIGNMENT_ID --require-edit ASSIGNMENT_ID
```

Repeat the pair for additional required writers. The requirement follows
that worktree when the assistant continues its writer under the same
grant. Reviewers can still complete without changes. Wairu records the
starting checkout and the edit requirement in the approved batch and
reuses them after a restart.

#### Mix Lite and Darwin workers in a recorded conversation

Grant Darwin alongside a managed worktree in recorded Lite or Darwin.

```text
/swarm on --worker-engine darwin --worktree ASSIGNMENT_ID --require-edit ASSIGNMENT_ID
```

Then ask Wairu to use Darwin for the worktree edit and Lite for an
independent review. The approval shows each selected engine alongside
the worktree and route. The `agent_swarm` tool uses one `member_engines`
entry per fresh item, with `lite` or `null` for a standard Lite worker.
Each Darwin entry needs a matching granted worktree. Guarded Swarms can
use the same option with their existing route and budget grants.

Wairu saves the Darwin policy from `[wairu.swarm_darwin]` with the grant.
Model or editor activity in the checkout follows the approved worker
scope. After a process loss, reopen the turn. If a batch is pending,
use `/swarm recover BATCH --generation G --member N` for the interrupted
writer. A completed sibling's finding remains available to the parent.

To check the draft after edits, add a named check from the worktree's
pinned verifier profile to the chat grant.

```text
/swarm on --worktree ASSIGNMENT_ID --require-edit ASSIGNMENT_ID --draft-check ASSIGNMENT_ID=CHECK
```

The approval shows the selected check. The writer gets its diagnostic
output after an edit. Delivery requires the passing verdict for the
current edited checkout. When continuing a checked writer, keep a
draft-check grant for that worktree. The check can also use `@all` to
run every entry in the pinned profile.

If a recorded chat stops after the verifier saves its verdict, reopen
the original turn and use `/swarm recover BATCH --generation N --member N`.
When status shows `draft feedback pending`, recovery delivers the saved
verdict without running the verifier again or requiring `--retry-unknown`.

By default, a Lite writer that finishes two tool-using iterations
without a required edit receives a focused retry. Set
`required_edit_read_limit_turns` in `[wairu.subagents]` to change that
threshold or use `0` to disable it. Set
`required_edit_count_uncapped_turns = false` to count only iterations
that exhaust their tool rounds. The roster saves this policy for resume.

For CLI assignments with `--require-edit-path`, the same threshold
applies while named files still lack settled edits. A focused retry
names those files. Swarm calculates progress from native edit receipts
and checks the live file contents before accepting delivery.
Darwin writers with named files use the same admitted retry allowance,
with their hosted tool catalog and recorded history.

If native writes restore the admitted checkout, Wairu detects the
unchanged bytes when the iteration closes. A progress-only reply can
trigger the same focused retry. If the writer uses up that allowance
and restores the baseline again, Wairu keeps the checkpoint and reports
the missing edit.

On an edit-focused Lite retry, Wairu offers native editors and the exact
file reader for the configured opening read rounds. The rest of the turn
offers only editors. In `[wairu.subagents]`, set
`required_edit_focus_read_rounds` to change the default of one round.
Use `0` for editors only or `false` to keep the usual tools. Wairu always
leaves at least one round for an edit.

Lite Swarm writers can use `patch_files` with `line_edits` for repeated
text. Use the revision and inclusive row numbers from the numbered read.
One grouped patch can combine line ranges and literal replacements in
different files. Set `revisioned_line_patches = false` under
`[wairu.subagents]` to use literal-only syntax for new worktree catalogs.
An existing assignment resumes with its saved syntax.

If a focused `patch_files` call supplies a stale or unusable revision,
Wairu can offer a single numbered read of the rejected source when there
is room for both the read and a corrected edit. An omitted revision uses
the same path. The patch still requires a fresh, complete proposal with
the exact revision for each source. Set `focused_revision_read_retry = false`
under `[wairu.protocol]` to disable this recovery for new turns.

With the native batch reader enabled, Wairu can refresh two to four rejected
patch sources in one `read_file_ranges` call. The call must read exactly one
range per rejected source. The corrected patch still goes through ordinary
approval and applies as a batch. Set `focused_batch_revision_read_retry = false`
under `[wairu.protocol]` to keep single-source recovery for new turns.

After a focused reread for a grouped patch, the next Lite worker
proposal uses the refreshed revisions and keeps every file in the
original group. The other entries
keep their original edits and revisions. Set `focused_patch_repair_scope = false`
under `[wairu.protocol]` to use the ordinary correction catalog on new turns.

If a Lite Swarm writer stops during or just after a native `patch_files`
write, inspect `swarm recovery` and use `swarm resume` for that worker.
Wairu compares the affected files against the original approved states.
The next reply uses the recorded or observed result. An incomplete
installation reports which files changed, and the remaining edits need a
fresh proposal. If a file has changed since a successful receipt, resume
stops before contacting the provider.

The same resume path covers `patch_file` and `edit_file` once the group
has an approved write receipt for every call. Wairu verifies the saved
postimages or recovers the last result from the exact approved file.
If the expected image is absent, the worker stops with the existing
outcome report.

If a named draft check fails and the writer ends its turn with work
remaining, Wairu carries that exact failure into the next focused repair
turn. A repair that makes no new edit leaves the failed draft available
for a checked follow-up. The original iteration and time limits still
apply.

An output-limited Lite reply can also hand off an exact failed check.
The next admitted iteration uses the saved diagnostics to repair that
same checkout. The capped reply stays visible in `swarm timeline`.
On pinned budgeted Kimi and DeepSeek Responses routes, a verified cutoff
can include a clipped patch proposal. Wairu retains the original usage
and charge, discards the proposal, and continues from the saved check.
Set `repair_failed_draft_after_cutoff = false` in `[wairu.protocol]`
to disable this for newly opened worker turns.

Run `wairu swarm run --manifest reviews.json` or `/swarm launch --manifest
reviews.json` in the owner terminal. Use `wairu swarm resume BATCH --generation
N --member M` to recover the writer's original assignment. After it settles
with a saved checkout, `wairu swarm follow AGENT_ID "INSTRUCTION"` continues
the same worker there. In AVUI, the saved-reviewer picker can select a writer
from a background batch launched by that conversation.

Add `--engine darwin` to retain a settled Darwin writer's original engine
policy. The CLI and typed `/swarm follow` keep its verified checkout and
give the new assignment bounded evidence from its prior public transcript.
Set `wairu.swarm_darwin.follow_history_bytes` to control the excerpt size.
Follow-ups without an engine selection use Lite.

Add `--require-edit` to `wairu swarm follow` or `/swarm follow` when the
follow-up must change a file. Wairu requires a recorded native edit and
a changed checkout. If the worker returns a report with the original
contents, the result shows an incomplete delivery and retains the
unchanged checkout for another follow-up. A named draft check still
needs to pass for a changed draft.

When Lite stops after rejecting a tool proposal, a recorded worker can
retain the host's diagnostic and its earlier tool results. If the
writer's checkout is unchanged and its transcript was saved, use
`swarm follow AGENT_ID "INSTRUCTION" --require-edit` to retry the
assignment with the original tool grant. The rejected result stays
failed and cannot be committed. For an older failed result whose
transcript is missing, resume the original recorded batch first.

For a managed Darwin writer, `swarm resume` can settle a saved
argument rejection and use any already admitted turn to correct it.
If the turn allowance is exhausted, resume publishes the failed result.
An unchanged checkout remains available for `swarm follow` with the
same stable agent ID. Add `--engine darwin` and `--draft-check CHECK`
to retain Darwin and run the original named check in the follow-up.
To disable this recovery for new writers, set
`wairu.swarm_darwin.continue_after_argument_rejection = false`.

When the named edits and draft check are sufficient to accept the task,
set `wairu.swarm_darwin.finish_after_verified_draft = true`. Give the
Darwin assignment explicit `--require-edit-path` values and a
`--draft-check`. Wairu can finish from the passing check without asking
the model to summarize it. The timeline links the result to the original
verifier and edit receipts.

Create a clean managed worktree for each writer and grant its ID in the lite
REPL or AVUI session.

```text
/swarm on --worktree ASSIGNMENT_A --worktree ASSIGNMENT_B
```

Add `--role wairu/subagents/roles/worktree-coder` to let the parent select the
coder for a writable position. The coding role supplies instructions.
The approved checkout, owned paths, built-in edit tools, and recovery
receipts govern its access. Retries and follow-ups retain the admitted
instructions and assignment. Custom Grimoire coding roles use
`output: wairu.swarm.worktree.v1` with `write_fs` and optional `read_fs`.

Ask the parent to use one grant per fresh item. The native `agent_swarm`
proposal uses `member_worktrees` in fresh-item order. A `null` entry keeps that
member read-only. Review and approve the proposal before it launches. The
checkout and allowed paths bind to the original worker for recovery.

The worker can read lines in its own checkout and apply revision-checked
edits within the owned paths. Enable `batch_reads` in `[wairu.plugins.files]`
to let a writer read up to four source ranges per call. Include
`read_file_ranges` alongside `read_file_lines` when the worker or persona
uses a tool allowlist. Each returned page retains its own path, revision
and error status across recovery. With `edit_file` and `patch_files` permitted,
it can also group edits, creations, deletions and moves in one patch. Both
ends of a move must belong to that worker. Configured Files roots and tool
allowlists still apply. Writers leave changes in their worktrees for review.
Inspect the retained changes, run tests and commit them before recording a
verdict. Each assignment belongs to one logical worker across retry
generations and follow-up batches. Resume the original batch to recover an
interrupted patch. Recovery reports each observed file state. The worker can
make a new revision-bound proposal for remaining edits. A batch started with
the earlier single-file catalog keeps that catalog during recovery and
continuation.

In AVUI `/tasks`, open the swarm, select a writer, and press **p** to see its
recorded edits. You can also press **p** inside a saved result after choosing
its generation. The view shows each operation's reviewed diff, execution
outcome and receipt. Later checkout edits do not change this view. The same
shortcut works in `wairu swarm attach`, including over a read-only shared host
that supports worker diff review.

```sh
wairu swarm diff BATCH_ID MEMBER --generation N --operation 1
```

Use `--receipt SEQ` to select the exact worker result and `--page N` for a
long diff. `/swarm diff` takes the same arguments in chat.

Press **v** on a saved edit in the AVUI `/tasks` diff viewer to ask a council
about that operation. The preview includes the saved patch, recorded outcome,
and selected seats. The private memo links back to the exact result and edit.
For the CLI, use `wairu council run --swarm-edit BATCH/MEMBER@GENERATION:OPERATION`
with the question, options, and roster. The council inherits any budget
recorded on the source swarm.

To review the full checked draft, use
`wairu council run --swarm-draft 'BATCH/MEMBER@GENERATION#RESULT'`
with at least two `--seat NAME=PROVIDER:MODEL` options. The selector
binds the writer's passing check and the exact saved Git patch. Use
`--preview-roster` to inspect the receipt and evidence digest before
voting. The private Council memo identifies the draft and check.

Add `--repair-only` to review the change from the failed checked draft
to the passing draft. This works for a continuation bound to a failed
check and for a writer that fixed a failed check in the same attempt.
The preview and memo identify both checks. Use the full draft review
for a verdict on the entire assignment.

In AVUI, open the first page of a checked writer's result and press
**Shift+V**. Choose a roster, then use **Draft scope** in the brief to
switch between the full patch and changes since the failed check. The
preview displays the patch and its check receipts before you start
the vote. `/council ask --swarm-draft 'BATCH/MEMBER@GENERATION#RESULT'`
opens the same picker. Add `--repair-only` to start in repair scope.

Use **Draft files** to select exact changed files from either scope.
On the command line, `wairu council draft-files SELECTOR` lists the
available files without preparing the diff or contacting a model.
Repeat `--draft-path PATH` on `council run --swarm-draft SELECTOR`
to review several files. The preview and memo show which changed files
were included and omitted. Add numbered file passages for context
from other files or from a patch that is too large to send in full.

Press **c** in the local `/tasks` diff viewer to preview a commit of all
settled changes from a successful writer. Press **a** to commit the listed
files to its assignment branch. If the files or index changed after the
worker finished, restore the settled checkout before committing. In the
CLI, `wairu swarm commit BATCH_ID MEMBER --generation N --receipt SEQ`
prints the same preview and the command to confirm it. `/swarm commit`
takes the same arguments in chat.

`wairu swarm status BATCH` and `wairu swarm attach BATCH` show the worktree and
latest recorded review. The operator can then use the existing `worktree`
commands to review and prepare a fast-forward branch.

#### Continue a writable swarm worker

In the original parent conversation, grant the same worktree ID and use the
worker's stable `agent_id` in `resume_agent_ids`. An approved follow-up can
also include fresh items. Restore any original route and budget grants. A
budgeted writer keeps its original budget and transport.

```json
{
  "description": "Revisit the isolated parser fix",
  "resume_agent_ids": {
    "0123456789abcdef0123456789abcdef/1": "Handle the remaining parser case in your assignment."
  }
}
```

The source needs a settled checkout recorded in `wairu swarm status`. You can
leave the prior edit unstaged or commit the same bytes on the assignment
branch. Wairu checks the checkout contents and permits only descendant
commits within the assignment's owned paths. Staged changes or a different
file tree prevent the follow-up. The source roster links to the successor.
For a crash after transfer, recover the new batch from the recorded parent.

#### Coordinate managed worktrees with Tower

`/tower` shows the current base, assignments, review and verification state,
and recent batches. Open batches appear first, including surveys without
worktrees. A batch with an open journal and an unclaimed coordinator lease
appears as interrupted. Each row shows the current generation, member states,
inbox counts, and the shared budget's available, held, and settled amounts.
In AVUI you can inspect it while the current turn runs or waits for approval.

```text
/tower on
/tower base release
/tower batches
/tower assign "../release docs" --owns docs --require-verification
/tower enroll ASSIGNMENT
/tower teardown
/tower teardown --apply DIGEST
/tower off
```

The first `/tower on` uses the current local branch. Later activations use the
saved base. `/tower base BRANCH` or `/tower BRANCH` selects an existing local
branch. The base and assignment list are shared across terminals in the same
repository. Mode and base changes leave the checked-out branch and local edits
in place. `/tower off` keeps assignments and running workers available.

`/tower batches` finds earlier batches across all bases from any checkout of
the same repository. In AVUI, choose a batch and press Enter for its roster,
launch directory, and commands for that generation. Press `T` for its receipt
timeline, `R` to refresh, or choose **Older batches** or **Newer batches** to
move between pages. In the classic terminal use `/tower batches --before BATCH`
as shown at the bottom of the page. Use the original launch directory for
worker recovery. The dashboard reads existing records and performs no provider
requests.

`/tower assign` creates a managed checkout from the base's committed tree.
Pass `--verifier-profile FILE` to pin a verifier profile, or enroll an existing
managed assignment that targets the current base. Use the assignment ID with
`/swarm on --worktree ASSIGNMENT` or the `wairu worktree` review commands.

To dispatch a set of missions together, create a workspace budget with
`wairu budget create --usd 1 --max-output-tokens 2048`. Give each mission a
fresh Tower assignment at the current base. Save the roster as JSON.

```json
{
  "budget": "BUDGET_ID",
  "missions": [
    {
      "id": "parser",
      "assignment": "PARSER_ASSIGNMENT_ID",
      "objective": "Fix the quoted-token handling in the parser.",
      "route": "deepseek:deepseek-flash"
    },
    {
      "id": "guide",
      "assignment": "DOCS_ASSIGNMENT_ID",
      "objective": "Document quoted tokens in the reference guide.",
      "route": "deepseek-docs:deepseek-flash"
    }
  ]
}
```

```text
/tower launch missions.json
/tower launch missions.json --apply DIGEST
/tower batch BATCH
/tower commit BATCH MEMBER
/tower stop BATCH MEMBER GENERATION
/tower resume BATCH --generation G --member N
```

Specify routes as `INSTANCE:MODEL` using configured instances that support
guarded native streaming. A `/` within the model ID stays part of that ID.
The preview shows each objective, writable path scope, route and assignment.
Running it makes no model calls. The apply command checks the reviewed digest
again before the swarm can claim the worktrees. The recorded batch pins the
resolved provider destinations and runs with the workspace budget. Repeating
the same apply command opens the original batch status. AVUI keeps the main
conversation available while the missions run.

`/tower batch` lists member ordinals, results and checkout locations. Stop
one member against the displayed generation, or resume unfinished work from
the original directory after interruption. Add `--retry-unknown` if you accept
another provider request for an unconfirmed attempt. `wairu swarm status BATCH`
and `wairu swarm resume BATCH --generation G` also work from that directory.

#### Commit a Tower worker's settled files

Use `/tower commit BATCH MEMBER` for a finished build or artifact writer. Tower
checks the writer's recorded file seal and literal owned paths before committing
to its assignment branch. The commit uses your Git identity and has the subject
`Tower: MISSION`. It is unsigned and runs no commit hooks. The main checkout
keeps its current files and branch. You can continue to commit manually when
you need signing, hooks, a custom message, or additional edits.

The assignment must still have the writer's recorded files and an unstaged
index. Tower surfaces out-of-scope changes and newly ignored files for inspection.
If a commit is interrupted, repeat the same command to finish publishing it.
Its timeline shows admission and publication against the original worker result.
Review, verification and artifact acceptance use the resulting commit as usual.

Add `"auto_commit": true` to a writable mission in a `/tower launch` or
`/tower plan` JSON file to make that step part of the reviewed launch. Use
`/tower draft --auto-commit` to select it for writable missions in a draft.
The preview shows the choice. Tower commits each worker's sealed files as
soon as its result is recorded, even while siblings are running. Artifact
revisions inherit the approved setting. The resulting commit goes through the
same review, verification and acceptance as a manual commit.

`/tower batch` and `/tower graph` show the commit or the reason it is blocked.
If the coordinator exits after a worker finishes, `/tower batch` identifies
the result awaiting publication.
After a restart, repeating the original launch or plan run, or using
`/tower resume BATCH --generation G --member N`, can finish publication from
the saved result. The selected finished member keeps its original result,
generation and usage. Publishing that result and its approved commit takes
no new model requests. A queued sibling needs its own continuation, and any
model-based review uses its separately approved route and budget. If dispatch
is paused, clear the hold with `/swarm continue BATCH --generation G` before
recovering the saved result. Correct an index or checkout conflict before retrying.

#### Follow a Tower mission timeline

Open `/tower timeline BATCH` for the roster or `/tower timeline BATCH MEMBER`
for one member. AVUI opens the keyboard-navigable timeline. The classic
terminal prints the timeline as text. The command works from another
checkout in the same repository, even while a sibling mission is running.

The timeline puts mission receipts alongside the worker's model and tool
activity. It links survey reports, findings, rebases, verifier outcomes,
council reviews, owner decisions, and landings to their recorded commits and
journal positions. It leaves prompts, file contents, ballots, and approval
notes in their original private records.

From the launch directory, `wairu swarm timeline BATCH --member MEMBER` emits
the same data as JSON. Add `--tree` for text or `--capture FILE` to attach a
private worker capture.

#### Send an instruction to running Tower missions

Use the batch, mission name and generation shown by `/tower batch`. In AVUI,
you can send an instruction while the workers are running.

```text
/tower send BATCH parser GENERATION -- Check whether escaping affects the result.
/tower broadcast BATCH GENERATION -- Include reproducible examples in your report.
/tower messages BATCH parser
/tower messages BATCH --broadcast ID
```

An accepted instruction enters the worker's existing inbox. The worker receives
queued instructions in order, one per model request, after any in-flight tool
call finishes. The mission keeps its existing scope, provider route and budget.
The receipts show queued,
delivered, parked, unconfirmed or budget-denied messages. A broadcast also
lists skipped missions, such as workers that have already finished.
Reuse `--id ID` with the same address, generation and instruction to retry
submission safely. `/tower messages BATCH --id ID` looks up a particular
message. Receipt views omit the instruction text.

#### Let Tower missions share observations

Set `"peer_messages": true` at the top level of a Tower launch or plan JSON
file, or add `--peer-messages` to `/tower draft`. The preview shows the grant
before you apply it. In a multi-member wave, each worker gets a roster of the
mission names and member numbers. A worker can call `send_peer_message` with
the peer's member number, the current generation, and the observation text.
The sender and recipient must both be active in that generation.

The recipient receives the text as attributed evidence through its own model
route. Its ordinary tool permissions and budget govern the next request.
`/tower messages` shows the sender and the delivery state.

```text
/tower messages BATCH MISSION
/tower revoke-peers BATCH GENERATION
```

Revocation closes new peer sends for the batch, including resumed generations.
Accepted observations stay available for delivery. Each subsequent plan wave
gets its own grant under the approved plan settings.

#### Run a Tower mission graph

For dependent missions, start with one JSON plan. Give each mission a worktree
destination and its owned paths. Resolve relative paths from the checkout
where you review and run the plan.

```json
{
  "budget": "BUDGET_ID",
  "missions": [
    {
      "id": "parser",
      "objective": "Fix handling of quoted tokens.",
      "route": "deepseek:deepseek-flash",
      "path": "../parser-mission",
      "owns": ["src/parser"]
    },
    {
      "id": "guide",
      "objective": "Document the new quoted-token behavior.",
      "route": "deepseek:deepseek-flash",
      "path": "../guide-mission",
      "owns": ["docs"],
      "depends": ["parser"]
    }
  ]
}
```

```text
/tower plan missions.json
/tower plan missions.json --apply DIGEST
/tower graph PLAN
/tower run PLAN --watch
```

Plan approval stores the graph, routes, workspace budget, and checkout scope
in the journal. A mission can include `verifier_profile` with a TOML file path
or `review_profile_from` with an assignment ID that already pins its checks
and council. Tower keeps those profiles with the reviewed plan.

Set `"auto_rebase": true` on a build or artifact mission to keep its committed
checkout current as other missions land. Drafts take `/tower draft --auto-rebase`
with the usual route, budget, and objective. Add `"auto_commit": true` to commit
the worker's settled changes automatically as well.

`/tower run PLAN` starts the ready missions as one parallel batch. With
`--watch`, the operator can keep working in AVUI and Tower starts each next
batch when its prerequisites have landed. A dependent checkout starts from
the target commit that includes those landings. Use the existing review and
landing commands on the assignments shown by `/tower graph PLAN`.
Tower uses `[wairu.subagents] max_parallel` for active missions in each batch.
Queued missions start as slots free up. Any configured per-route provider
limits still apply to the requests each mission makes.

Running an opted-in plan also rebases eligible finished missions. A watcher
picks them up as the target advances, even while siblings are still working.
Each successful rebase requires fresh review or artifact acceptance. Conflicts
leave the checkout at its original commit and appear in `/tower graph PLAN`.
An interrupted automatic rebase can resume when the same plan runs again. Use
`/tower rebase ASSIGNMENT` to inspect or abort the pending replay.

After restarting Wairu, run the same plan to continue. An interrupted worker
uses `/tower resume` with its original batch ID. `/tower pause PLAN` holds
new batches for that plan while its admitted workers can finish. Run the plan
again to resume scheduling. `/tower off` disarms watchers at the next
scheduling boundary. Plan receipts stay accessible through `/tower graph`.

#### Run a read-only Tower survey

Use a survey for repository research that ends with a report. A survey has an
explicit `scope` of Git paths. It reads Git objects from the commit at which
its wave starts and uses no worktree. The worker sees the approved scope
through `tower_survey_list` and `tower_survey_read`.

```json
{
  "budget": "WORKSPACE_BUDGET_ID",
  "missions": [
    {
      "id": "inspect-parser",
      "kind": "survey",
      "scope": ["src/parser"],
      "objective": "Identify where quoted tokens lose their delimiters. Cite the file and line.",
      "route": "deepseek:deepseek-flash"
    },
    {
      "id": "fix-parser",
      "path": "../parser-fix",
      "owns": ["src/parser"],
      "objective": "Use the survey to fix handling of quoted tokens.",
      "route": "deepseek:deepseek-flash",
      "depends": ["inspect-parser"]
    }
  ]
}
```

Preview and apply the file with `/tower plan`, then use `/tower run PLAN --watch`.
A survey closes and unlocks its dependents after a successful read and a settled
report. Dependent workers can retrieve only their direct
survey prerequisites using `tower_survey_reports`. Each report carries the
surveyed commit and a digest. If the target advances, the report still describes
its original revision.

Use `/tower batch BATCH` to find a survey's member number, then
`/tower survey BATCH MEMBER` to read the settled report. You can also include a
survey in a standalone `/tower launch` manifest with `id`, `kind`, `scope`,
`objective`, and `route`.

#### Accept a Tower artifact mission

Use `kind: "artifact"` for deliverables you want to inspect and accept
yourself. The mission uses a managed worktree, the same writable `owns` scopes
as a build mission, and an optional list of key files in `deliverables`.
For example, add this mission to a Tower plan:

```json
{
  "id": "release-report",
  "kind": "artifact",
  "objective": "Write the release summary and update the accompanying metrics.",
  "route": "deepseek:deepseek-flash",
  "path": "../release-report",
  "owns": ["reports/"],
  "deliverables": ["reports/release.md"]
}
```

When the worker finishes, use `/tower commit BATCH MEMBER` or commit the
deliverables in its assignment yourself. Tower
previews the selected files, the number of changed paths, and the exact base,
commit and digest. Use the digest to inspect the complete manifest and preview
individual small text files from Git.

```text
/tower artifact BATCH MEMBER
/tower artifact BATCH MEMBER --manifest DIGEST
/tower artifact BATCH MEMBER --show DIGEST reports/release.md
/tower artifact BATCH MEMBER --changes-requested DIGEST --reason "Clarify the metrics"
/tower artifact BATCH MEMBER --revise DIGEST
/tower artifact BATCH MEMBER --accept DIGEST
```

Acceptance covers the entire commit and fast-forwards the selected Tower
target. A new commit or rebase requires a new preview. When the rejected
commit matches the worker's sealed files, `--revise` continues that worker
with your recorded feedback in the same checkout and under its original route,
file scope, and budget. Any linked survey reports and findings remain available
to the worker. Repeating `--revise` opens the same continuation batch.
If interrupted, use `/tower resume` with the revision batch ID and generation.

Use `/tower commit` with the revision batch and member to commit the revised
files. Preview them with the original artifact address.
If the assignment pins verifiers, run them against the exact base and new
candidate before acceptance. The previous decision stays attached to its
original commit. You can also update and commit the revision yourself.

The accepted report is available through its digest after integration. Repeat
the same accept command after an interruption to finish that exact operation.
Use `--abort DIGEST` to release a pending integration. The mission unlocks its
dependents once integration settles.

#### Draft a Tower plan from an objective

Give Tower an objective and a budgeted planner route. The text after `--` is
the objective, including any apostrophes or punctuation.

```text
/tower draft --route deepseek:deepseek-flash --budget ID --reads src/parser --owns src/parser --owns docs -- Inspect quoted tokens, fix the parser, and produce a migration guide for acceptance
/tower draft show DRAFT
/tower draft apply DRAFT DIGEST
/tower run PLAN --watch
```

The planner gets a bounded inventory of paths at the selected Git commit.
Use `--evidence PATH` to include committed reference files. Repeat `--owns PATH`
to bound the writable missions and `--reads PATH` to bound survey scopes.
Survey scopes default to the selected write scope. Repeat `--kind` to allow
specific mission kinds from `build`, `survey`, and `artifact`. The preview
shows each survey's read scope, the writable missions' checkout paths, and
any key artifact files the planner proposed. Drafting uses one metered request
with tools disabled. Apply publishes the exact proposal for you to run.
If the planner waits for shared capacity, it rechecks the target commit and
selected findings when its slot opens, before sending or reserving spend.

Use `--worker-route INSTANCE:MODEL` to give the workers a different route.
`--survey-route INSTANCE:MODEL` overrides the worker route for surveys.
`--root DIR` selects the parent directory for planned checkouts. The default
is the parent of the current checkout. `--verifier-profile FILE` pins checks
for writable missions. `--review-profile-from ASSIGNMENT` pins the existing
checks and council for builds. With that option the planner may draft builds
and surveys by default. Include `--kind artifact` explicitly to allow owner
acceptance missions using those checks. Include the other desired kinds
alongside it.

Use `/tower draft list` to find recorded drafts. After an interruption,
`/tower draft resume DRAFT` can adopt a saved provider response without
sending it again. A change to the target commit calls for a new draft before
approval.

##### Draft a follow-up for a finding

Select an open or routed finding on the active Tower target with `--finding`.
Repeat the flag for up to three distinct findings. The planner receives the
original report, its Git evidence and the file's status at the draft base.
Use `--reads` and `--owns` to set the follow-up's permissions explicitly.

```text
/tower findings show FINDING
/tower draft --route deepseek:deepseek-flash --budget ID --finding FINDING --reads src/parser --owns src/parser -- Verify the reported ordering issue and fix it if it still occurs
/tower draft apply DRAFT DIGEST
/tower graph PLAN
```

The preview identifies the finding revisions and their linked missions. A
triage change before approval calls for a fresh draft. Once approved, linked
workers can read the pinned revision with `tower_plan_findings`. Open the
finding to see which published plans refer to it and which revision they use.

##### Resolve a finding from a landed follow-up

After the finding's linked missions finish, preview their evidence and record
your decision with a reason.

```text
/tower findings resolve FINDING --plan PLAN
/tower findings resolve FINDING --plan PLAN --at REV --apply DIGEST --reason "Verified stable ordering after landing"
```

Each linked build or artifact must have an integrated Tower landing. Linked
surveys must have a completed report from a commit still on the original
target. At least one linked build or artifact is required. Missions linked to
other findings can still be in progress. The preview identifies the selected
finding revision, each linked result, and the latest linked landing commit.
If the target tip or evidence changes before applying, request a fresh preview.
The finding keeps the plan and result receipts with the recorded decision.
You can also resolve with a specific integrated commit, as shown below.

#### Track findings across Tower missions

A Tower worker can file a finding with `tower_finding` while working in its
assigned checkout. The report links the native tool call, worker generation,
mission and exact base commit. With a file path the report also records the
Git blob and whether the path falls within the writer's assignment. An optional
line records a fingerprint of the original line. The worker can report a file
owned by a different mission while its existing write boundaries still apply.

```text
/tower findings
/tower findings list --batch BATCH --state open
/tower findings show FINDING
/tower findings route FINDING ASSIGNMENT --at 1 --reason "Review original item order"
/tower findings list --assignment ASSIGNMENT
/tower findings resolve FINDING COMMIT --at 2 --reason "Order fix integrated"
/tower findings dismiss FINDING --at 1 --reason "Duplicate finding"
```

Use the displayed revision for each triage decision. A route selects an enrolled,
active assignment on the finding's original target branch. If the report names a
file, that assignment must own its path. A Tower worker for the selected
assignment can read routed findings with `tower_findings_inbox`. Routing takes
effect when the worker reads its inbox. Launch the assignment through the usual
Tower commands.

Resolving records your reason and the exact commit already integrated into the
original target. Dismissing records your reason and closes the finding. Both keep
the original evidence. Findings stay available after worker restart and checkout
retirement. Use the displayed next command to page through a long list.

##### Ask a council to assess a disputed finding

Choose an open or routed finding on the current Tower target and a council
preset with independent first-round ballots. Tower previews the finding
revision, original Git evidence, current comparison commit, routes and
budget. The finding's original budget is the default. Use `--budget ID` to
choose another budget in that workspace.

```text
/tower findings council FINDING --preset PRESET
/tower findings council FINDING --preset PRESET --apply DIGEST
/council show COUNCIL
```

Short committed lines use Semantiscan's Git passage support for native
citations. Longer lines are shown as bounded excerpts. Seats receive the
same-position comparison line when available. The ballots state whether
the evidence supports the finding, contradicts it, or needs more evidence.
The memo keeps individual rationales, objections and citation receipts.
Tower links it from the finding. Use the usual finding triage command to
record your decision. The finding view flags a newer finding revision or
a change to the file the council compared.

Repeat the apply command to reopen the same review. If a provider outcome
is unconfirmed, inspect the council and use `--retry-unknown-at CURSOR` with
the same apply command to authorize a retry.

#### Review a finished Tower mission

To enroll a mission for verification and independent council review, pin
checks and a configured council preset when you create its assignment.

```text
/tower assign ../parser --owns src/parser --verifier-profile checks.toml --reviewer-preset release --review-budget BUDGET_ID
```

Commit the finished worker's edits in its assigned checkout. `/tower review`
checks that the committed files still match the worker's sealed result. Its
preview shows the exact base, candidate commit, changed paths, verifier names
and reviewer preset. The apply command queues and runs those checks and the
council review.

```text
/tower review BATCH MEMBER
/tower review BATCH MEMBER --apply DIGEST
```

AVUI can review a finished member while its siblings continue working. Repeat
the apply command after restarting Wairu to recover the same handoff. Settled
checks and council results are reused. `/tower batch BATCH` displays the
handoff state. A reviewed handoff retains the verifier receipts and council
recommendation for `wairu worktree review` and `wairu worktree prepare`.

Add `"auto_review": true` to a build mission to enroll its first committed
candidate in the pinned checks and council. For a plan, use
`"review_profile_from": "ASSIGNMENT"` to copy both profiles. Drafts accept
`/tower draft --auto-review --review-profile-from ASSIGNMENT` with the usual
route, budget and objective. The launch preview records the opt-in and pins
both profiles.

With `"auto_commit": true`, verification begins as soon as the worker's
assignment commit is published, even while siblings are running. With a
manual commit of the exact submitted files, `--watch` picks it up, or you can
repeat the plan run or resume that member. The grant covers one candidate
on the reviewed base. A rebase uses the ordinary fresh review preview.

If Wairu exits during an automatic review, repeat the launch or plan run, or
use `/tower resume BATCH --generation G --member N` for the finished writer.
Recovery reopens the same handoff and reuses settled checks and ballots. The
batch, graph and timeline link the outcome to its exact commit. Owner approval
and landing follow the existing commands.

#### Integrate a reviewed Tower mission

From the checkout on the selected Tower base branch, preview a build with a
completed Tower handoff and an approving council recommendation.

In AVUI, open `/worktree diff ASSIGNMENT`, press **l** to review the exact
landing, and press **a** to apply it. For an explicit worktree approval,
prepare that review first. For a completed Tower handoff, the preview shows
the exact passing checks and council recommendation.

```text
/tower land ASSIGNMENT
/tower land ASSIGNMENT --apply DIGEST
```

The preview shows the worker, exact commit and changed paths, passing check
receipts, and the council memo. Applying it records your explicit approval
in the Tower integration receipt and fast-forwards the base. Open the memo
through the displayed `/council show` command. A later verdict requesting
changes, stale checks, or a different candidate requires a new review before
landing. The timeline links the approval and publication to the original
handoff.

For a build with a separate approved and prepared worktree review, use its
review sequence.

```text
/tower land ASSIGNMENT REVIEW
/tower land ASSIGNMENT REVIEW --apply DIGEST
```

The preview shows the exact target checkout, base, commit, and affected paths.
Applying it fast-forwards the target to that commit. Unrelated staged,
unstaged, and untracked work stays in place. A local edit or file that would
get overwritten blocks integration, including an ignored file at a reviewed
destination. When the base advances, rebase the assignment and obtain a fresh
review against the new base.

If interrupted, `/tower status` shows the pending operation. Reuse its apply
command to finish the exact update, or use `--abort DIGEST` to restore the
original reviewed paths if the branch has yet to advance and those files
still match the recorded checkout state. If the branch or affected files
have changed, abort releases the pending operation and reports the checkout
for inspection. Tower keeps the applied commit in its receipts and reports a
later assignment tip separately.

In AVUI, `/worktree diff ASSIGNMENT` opens the saved candidate while a Tower
or standalone integration is pending. Press **l** to reopen the landing.
If Git already published the commit, **a** records completion and preserves
any edits made after publication.

#### Rebase a Tower assignment after the target advances

Commit the assignment's files after its worker finishes. Sibling missions can
keep running. Preview the assignment commit and the exact target commit, then
apply the digest.

```text
/tower rebase ASSIGNMENT
/tower rebase ASSIGNMENT --apply DIGEST
/tower review BATCH MEMBER
```

Tower replays linear assignment commits in an isolated Git checkout. A conflict
reports the affected paths and leaves the original assignment ready to inspect.
A successful replay updates only the assignment, retains its pre-rebase commit,
and links a build's exact worker submission to the new commit. Run a fresh
review or artifact acceptance against the rebased result.

If interrupted, `/tower rebase ASSIGNMENT` shows the pending digest. Reuse it
to finish the original update. Use `--abort DIGEST` to restore the original
tracked contents when the rebased commit has yet to publish.

#### Clean up Tower checkouts

`/tower teardown` previews the eligible enrolled checkouts for the selected
base. Run its printed apply command to retire those exact revisions. Active
workers, pending handoffs, active schedules, and dirty checkouts can block
retirement. Tower keeps a plan's checkout until its exact landed commit is
verified on the target. This also covers reserved waves and paused plans.
The preview names the mission that still needs the checkout. Branches,
committed changes, and receipts stay available. In AVUI,
`/cancel` stops teardown between checkouts. Retry the same digest after an
interruption to finish the approved set.

#### Retire a managed worktree

From another checkout in the same repository, inspect the assignment. Use
its current `through_seq` as `--at` and its full `head` as `--head`.

```bash
wairu worktree show ASSIGNMENT
wairu worktree retire ASSIGNMENT --at OBSERVED_SEQUENCE --head EXACT_COMMIT
```

Retirement releases the checkout directory and retains the commit at the
reported `retirement.ref`. The assignment branch, prepared branches, reviews
and verifier receipts stay available. Swarm status and AVUI show the same
retirement on the original assignment and any successor.

Finish the writer and any pending handoff, pause active schedules for the
assignment, and stop external editors, background programs and Git commands
that still use the checkout. Wairu compares the index, files and symbolic links
against the exact commit. Ignored files, untracked entries, local byte changes,
submodules and staged changes block removal. Preserve any local data before
retrying.

If `worktree show` reports `retire_pending`, repeat the original command with
the same sequence and commit. You can also cancel while the original
registered checkout still exists. Use `retirement.request_seq` for cancellation.
If a pin already exists, cancellation keeps it. If Git still lists a missing
checkout, inspect that registration and restore the original directory before
retrying.

```bash
wairu worktree cancel-retirement ASSIGNMENT --at REQUEST_SEQUENCE
```

## REPL Slash Commands

Inside `wairu run`, lines beginning with `/` are commands. Everything else is a
message to the agent.

| Command | Aliases | Description |
|---------|---------|-------------|
| `/help` | `/h`, `/?` | List available commands |
| `/quit` | `/exit`, `/q` | Exit wairu |
| `/goal [OBJECTIVE]` | `/g` | Start or inspect a recorded conversation goal |
| `/status [providers [INSTANCE]]` | `/s` | Session status and offline provider diagnostics |
| `/clear` | `/cls` | Clear the screen |
| `/history` | | Show conversation history |
| `/copy` | | Copy the latest completed assistant reply |
| `/permission [ask\|workspace-edits\|shell …]` | | Inspect approval mode, allow scoped edits, or manage exact shell grants |
| `/notices` | | Open recent activity notifications in the AVUI terminal |
| `/session` | | Show session info |
| `/save` | | Save the current session |
| `/model [name\|auto]` | | Show / change model; `auto` toggles the [router](#smart-model-router) |
| `/image <path> [msg]` | `/img` | Attach a local image to your next turn (vision models) |
| `/persona [...]` | | Manage the active [persona](#personas--skills) |
| `/sessions [SEARCH]` | | Browse or search recorded workspace conversations |
| `/resume [ID]` | | Browse or reopen a recorded conversation. The unrecorded classic REPL also accepts legacy session indexes. |
| `/recovery` | `[pick]` | Inspect unfinished work, recovery receipts, and spending holds, or open recovery actions in AVUI |
| `/retry-provider CURSOR [--resume]` | | Authorize one resend from the current recovery review and optionally reopen the turn |
| `/resume-turn` | | Reopen the pending recorded turn in the same terminal |
| `/archive-review` | | Inspect the pre-turn prefix and any unconfirmed effects |
| `/archive CURSOR` | | Continue from the reviewed pre-turn prefix |
| `/tools` | `all`, `checks [TURN [CALL_NUMBER]]`, `explain TOOL`, `search TERMS`, `sources [SOURCE]`, `saved [TURN [SEQUENCE]]` | Inspect shell results, tool inventories, and integration readiness |
| `/queue [list\|manage\|add TEXT\|pause\|resume\|remove ID\|move ID POSITION\|edit ID [TEXT]]` | | Manage next-turn prompts in AVUI or recorded Lite |
| `/cancel` | | Stop the active AVUI turn and pause waiting follow-ups |
| `/editor [COMMAND\|auto]` | | Show or choose the external editor for this AVUI terminal |
| `/attach PATH [PATH ...]` | | Stage image files and add workspace references to an AVUI draft |
| `/quote PATH FIRST [LAST]` | | Stage a numbered file excerpt in the owning AVUI terminal |
| `/search QUERY [--path PATH] [--strategy STRATEGY] [--collection NAME] [--generation ID] [--top N]` | | Search verified workspace code and stage excerpts in AVUI |
| `/steer TEXT` | | Guide the next eligible request of an active recorded turn |
| `/undo` | | Revert the most recent file mutation |
| `/cost` | | Token usage and estimated cost for the session |
| `/memory [...]` | | Inspect [long-term memory](#long-term-memory) (F6) |
| `/skills [...]` | | List/inspect/run [Grimoire skills & recipes](#personas--skills) (F8) |

### Permit routine workspace edits

In an AVUI or classic recorded Lite conversation, `/permission workspace-edits`
lets native file tools create or replace files in the current checkout when
Wairu can bind the edit to exact before and after revisions. The journal
records the permission on each decision and `/diff` shows it with the edit.
Deletions, moves, tools with hooks, and edits to protected `.git` or
`.wairu` paths follow their normal review. Shell approval has its own
scope described below.

`/permission` and `/status` show the current edit mode. Reopened terminals
start in `ask` for edits. Pending approvals and workers keep their original
authority.

### Attach a read-only reference directory

In Lite or recorded Auto, run `/add-dir ../another checkout` in either
launcher. Use `/add-dir list` to see the saved paths and
`/add-dir remove ../another checkout` to revoke one. The grant follows this
conversation in the current workspace across terminal restarts. Settle any
pending turn with `/recovery` before changing the list.

Lite can list, search and read the attached directory. File edits and shell
commands keep their existing permissions. In Auto, `/context --text DRAFT`
shows the directory guidance for a Lite draft. A Darwin forecast reports
that the reference scope is available to Lite turns. Auto still selects an
engine per prompt. Use `/engine lite` when a task needs to read the reference
directory.

### Remember an exact shell command

When a recorded Lite turn asks for an eligible local shell approval,
use `/allow ID --remember` in AVUI or press Alt+M in its Alt+R review.
In the classic terminal, enter `r` at the approval prompt. The command
runs with your approval, and the same command can run again in this
conversation for one hour. You can also authorize an exact command in
advance with `/permission shell remember make test`.

Wairu binds the grant to the exact arguments, checkout, conversation and
current shell profile. The grant can be used again after a restart in that
scope. Commands with different arguments, including a supplied timeout,
go through ordinary review.

`/status` counts remembered shell grants. `/permission shell` shows their
IDs and expiry times. Use
`/permission shell revoke ID` to revoke one grant or `/permission ask`
to revoke all shell grants in this conversation and restore per-edit review.
Wairu checks the grant at approval and when admitting the shell effect.
Shell execution uses the current workspace files and the usual process
environment. A running command follows the existing cancellation and
recovery controls.

### Choose a transcription endpoint

Set the exact provider instance and speech model in the Wairu profile when
your chat model and speech recognizer use different endpoints.

```toml
[wairu.plugins.media]
transcription_route = "speech:whisper-large-v3-turbo"
```

Ask the agent to transcribe a local audio file with `transcribe`. The tool
uses the configured speech route, or the active provider's speech default
when the setting is absent. Routes can use a provider's transcription method
or llmcore's media router. For a Gemini Developer API instance named
`speech`, use `transcription_route = "speech:gemini-3.5-transcribe"`.
Results include recognized text and any timing, speaker and confidence data
the provider returns. Recorded usage attributes the call and the available
token counts to the speech instance. Budgeted turns require separate
admission for media calls.

<a id="turn-a-recording-into-an-avui-draft"></a>

### Turn a recording into a draft

With an explicit `[wairu.plugins.media].transcription_route` configured,
use `/dictate "meeting note.wav"` in the owning Classic or NEXT terminal. Choose a
WAV, MP3, FLAC, Ogg, or M4A recording in the current workspace. The
configured speech model must accept the format.

To keep accompanying text, put it on the lines below the command before
submitting. Wairu appends the transcript to that text and returns it to
the prompt. Review or edit it, then press Enter to send. NEXT's Escape
cancels an in-progress transcription and keeps the command draft. In
Classic, a transcription error returns the command for editing. A draft
starting with `/`, `!` or `@` receives a `Transcript` heading so the
terminal treats it as chat text.

Use `/usage recorded` to see speech requests for the current conversation,
including after reopening it. Wairu shows the speech route, how many attempts
completed, and how many returned each billing unit. Speech units have their
own rows. A request with no billing report contributes to coverage only.
Usage receipts contain the route and measurement fields. Audio, file names
and transcript text stay out of those receipts.

### Attach images in AVUI

In the owning terminal, use `/image "screen detail.png"` to stage a local
image. Wairu shows the staged count above the composer. Use `/image` to see
the list, `/image remove 2` to remove one, or `/image clear` to clear the
draft's images. Wairu accepts PNG, JPEG, WebP and GIF, up to 20 MiB per file
and eight images or 64 MiB of local image data per prompt.

On Linux, press `Ctrl+V` in the main composer to paste desktop clipboard
images, file lists or text.
Use `/image paste` when you want the image explicitly or your terminal handles
the paste shortcut itself. Desktop image paste uses `wl-paste` on Wayland or
`xclip` on X11 when the appropriate helper is available. Pasted content stays
in the draft until you submit it.

Press Enter on your prompt to submit its text and the staged images together.
If the active model cannot send images, AVUI opens the vision model picker
and keeps both the text and attachments in the draft. Choose a route and
press Enter to submit.
`/image PATH MESSAGE` stages the image and submits the given message in one
command. `/queue` lists waiting prompts with their image counts. In recorded
Lite, a submitted prompt keeps its exact image bytes across restarts and
changes to the original files. Use a direct Lite route with known vision
support. If the route cannot deliver the images, the queue pauses with the
prompt intact. Use `/model find has:vision` to select a compatible route,
then run `/queue resume`.

The classic REPL supports the same quoted paths, image lists, removal and
clearing. If its current route cannot send an image, the numbered vision
picker keeps the caption and the staged bytes. You can choose a route and
press Enter again to send, or cancel and keep editing the draft.

### Reference workspace files in AVUI

Copy files in the desktop file manager and use `Ctrl+V` in the owning AVUI
composer. Wairu accepts local clipboard file lists and terminal pastes
containing only local file URIs. For terminals that drop shell-quoted paths,
type `/attach ` first, drop the paths, then press Enter to prepare the draft.
For example, use `/attach "notes v2.md" "/tmp/screenshot.png"`.

A selection can contain up to 32 paths. Workspace documents and directories
become path references under the current file grants. PNG, JPEG, GIF and WebP
files stage like `/image` and can come from outside the workspace. `/image paste`
also accepts a file list containing only images. If any path fails validation,
the selection leaves the draft intact. A separate Enter sends or queues the
prepared prompt.

In the owning terminal, type `@` or `@partial-path` in your prompt and press
Tab. Type to refine the filter in place. A directory prefix such as `src/wairu/`
limits the scan to that directory. Use the arrow keys to select a file and Enter
to insert its path. Esc returns to the draft. Results respect the configured file roots and project
ignore rules. Paths are relative to the launch directory. The agent can
read the selected path through its usual file tools after you send the prompt.

For an exact excerpt, run `/quote "notes v2.md" 4 12`. Wairu replaces the
command with numbered lines and the file's SHA-256 revision, ready for review
and editing. Omit the last line number to quote one line. The quote supports
UTF-8 files up to 2 MiB and excerpts up to 200 lines and 12 KiB. It stays in
the draft until you send it and keeps the staged text if the file changes.

### Reuse a set of workspace excerpts

Save a context preset from either terminal. Use `#L4-L12` for a range,
`#L4` for one line, or a plain path for a short file.

```text
/context preset save parser "docs/parser notes.md#L4-L12" src/parser.py#L50-L90
/context preset use parser Compare these rules with the current parser.
```

`/context preset list` and `/context preset show parser` display the saved
selection. `/context preset delete parser` removes it from the current
checkout's llmcore preset store. Each use checks your current file grants and
reads the selected lines from disk. Wairu places their file revisions and
numbered text in the draft so you can review it before pressing Enter.
A preset can hold up to 12 excerpts and stage up to 24 KiB of quoted text.

### Find and quote code from search

Press **Ctrl+F** in the AVUI composer to search without losing your draft.
Enter runs the query. In the results, Space verifies and appends the selected
excerpt and leaves the panel open. Ctrl+O opens the source at the verified line
in your editor. Use Ctrl+F again to refine the query or Esc to return to the
prompt. `/search` opens the same panel and `/search QUERY` runs an initial search
you can refine there.

Press **F3** after a successful search to save the displayed results as a
private JSON receipt. Enter a new file path. Wairu saves the original excerpts,
search time, and generation without rerunning retrieval. The panel shows the
receipt digest and a `wairu index verify` command. Add `--checkout DIRECTORY`
when verifying to check whether the saved excerpts still match the files.

Use `/search --open-receipt PATH [--expect SHA256]` to reopen a receipt without
running retrieval. AVUI checks the saved revisions and spans with the current
file grants. Inspect historical hits in the result list. Space adds only a
current hit and rechecks it before staging the excerpt with its receipt digest
and rank. The classic terminal shows the saved hits with source state unchecked.

Press **F2** inside the panel to browse published keyword indexes across
collections in this checkout. Select an active or retained generation to pin
subsequent queries to that snapshot. These queries use local keyword ranking
and take the search text literally. Press F2 again and choose **Default
workspace search** to restore automatic strategy selection and query options.
You can add verified excerpts from several searches before returning to the
draft.

Use `/search parse_request` to find a live identifier in the current workspace.
Use `/search --strategy lexical 'retry after (timeout)'` to find that exact text
in current files, including unindexed edits. Quote phrases to preserve spacing
and punctuation.

Use `/search chessdawn::Position::make` to locate a qualified C++ declaration
in current files. The same query works with `wairu index search`.
Automatic and local search use Semantiscan's C++ parser for qualified
names. A suffix such as `Position::make` matches complete scope components.
A leading `::` requires the full scope. The result shows the exact
qualified name, any available overload selector, the source line and a
revision-bound read. Text mentions and similar spellings contribute zero
declaration hits. Use `--strategy cpp-symbol` to select this lookup explicitly.

The lookup uses the active collection directory, file grants and project
ignore rules. Limit the scan with `--path` or configure its bounds.

```toml
[wairu.plugins.semantiscan.cpp_symbol_search]
file_limit = 4096
byte_limit = 67108864
file_byte_limit = 4194304
```

Search reports identify time, scope and parser limits when they affect
coverage. A saved declaration receipt carries the current path, revision
and excerpt. Reopen the receipt to inspect an older location and use
`wairu index verify RECEIPT --checkout DIRECTORY` to check whether it is still current.

Add `--path src/wairu` or `--path src/wairu/cli/main.py` to search a
checkout-relative directory or file. A path defaults to lexical search
for ordinary text or parser-backed lookup for a qualified C++ name.
Use `/search '^async def .*search' --strategy regex --path src/wairu` to match
a regular expression one line at a time. Both options work with
`wairu index search`. Live search respects the collection's source directory,
file grants, and project ignore rules.

Configured language servers can contribute exact declarations. Questions such as
`/search what imports acme.store?` use the live dependency graph. Other phrases
use the published keyword index when it has verified matches. For searches
returning more than one hit, Wairu scans up to 32 changed files, including stale
index candidates and modified or new files reported by Git inside the indexed
directory. It interleaves their live matches with verified indexed results and
keeps stale index candidates in the withheld count. In a fresh checkout, or when
the index supplies no verified hits, Wairu ranks matching lines in current files.
It splits snake_case and
camelCase identifiers into words and ranks lines matching more query terms first. These defaults work
without a provider request. Use `--strategy live-keyword` to search current
files directly, even when a published index exists.
Select `dense`, `hybrid`, or `auto` when you want to use configured retrieval.
Dense and hybrid retrieval can call the configured embedding provider.
Budgeted conversations fall back to the keyword index for embedding searches,
then to live keyword search if the index supplies no verified matches.

Use `/search what includes board.hpp?` to find C++ callers or
`/search what does src/engine.cpp transitively include?` to follow headers.
The graph uses literal quoted includes in the current checkout. It checks
the including file's directory first, then the ordered include roots you
configure in the profile.

```toml
[wairu.plugins.semantiscan]
cpp_include_roots = ["include", "generated/include"]
```

Directories are checkout-relative and must lie within the search scope
and file grants. Conditional directives show their source without
evaluating the condition. The search uses no compiler invocation or
embedding request. A saved search receipt detects changed source and a
new header that takes precedence over the recorded match.

Use `/index --keyword-only` or `wairu index build --keyword-only` to build a
BM25 snapshot with local SQLite FTS5. Add `--foreground` to wait in the shell.
The build publishes a generation with verified source coordinates. Hybrid
search uses keyword results for that generation and reports its coverage.
Use a regular build when you want vector retrieval as well.

Use `/search QUERY --generation ID` or `wairu index search QUERY --generation ID`
to reopen a specific published generation from the same checkout and collection.
Exact-generation searches use sparse ranking by default. Choose `--strategy
dense` or `--strategy hybrid` for a generation with vectors. Results still
require matching file revisions. A pruned generation returns an unavailable
result, and a running search holds its generation while it verifies hits.

The agent can request `start_code_index` with `keyword_only: true` to build
the same index in an approved background job. The approval shows the mode,
and recovery reuses the recorded job. `index_code` offers the same option
for synchronous builds. Budgeted turns require keyword-only mode for both tools.

`get_context` binds verified workspace excerpts to the synthesis request.
Its `passages` rows carry the file and excerpt revisions and report which
excerpts were included, left out by the local context budget, or refused before
dispatch. With llmcore's prepared-query observation, Wairu returns the answer
and citations only after confirming the answering adapter received the exact
query. Older clients can report excerpts as supplied with preparation
unobserved.

In AVUI, Enter inspects a match and Space adds its exact excerpt to the draft.
Wairu rechecks the file revision and the exact excerpt against its recorded
line and column range. A dependency hit also rechecks the imported files.
Use `/search what imports src/server.ts?` to inspect local ECMAScript imports.
Relative `import` and `export … from` declarations can resolve an extensionless
file or an `index` file. A TypeScript importer can also resolve the source
corresponding to an emitted JavaScript extension. Wairu reports ambiguous
choices and rechecks inferred paths before quoting a result or verifying its
saved search receipt. An existing exact source path in scope takes precedence.
Run the search again if any of those sources changed. The quote stays in the
draft until you send it.

### Recall recent prompts in AVUI

Press `Alt+Up` to recall an earlier prompt. Press `Alt+Down` to move forward
through prompt history and return to the draft you were editing. Reopening
a conversation restores its recent saved prompt text for recall. Slash commands,
steering, and background answers are excluded from this restored history.
Recalled text enters the composer and waits for Enter. Images can be staged again
separately.

### Edit a draft in an external editor

Press `Ctrl+G` in the main AVUI composer on POSIX. The editor opens the current
draft in a private temporary file. Save and close to bring the text back into
the composer, then press Enter when ready to send it. Closing without saving
or exiting with an error keeps the original draft. The composer accepts up to
256 KiB of UTF-8 text and removes terminal control sequences on return.
While the editor has the terminal, `Ctrl+C` goes to the editor.

`/editor COMMAND` selects an editor for this terminal. Use `/editor` to see
where the choice comes from, and `/editor auto` to clear the override. The
owning terminal next checks `[wairu.editor].command` in trusted configuration.
Both the owning and attached terminals then try `$VISUAL` and `$EDITOR` in
that order. The command can include quoted arguments, such as `code --wait`.
Use an editor that waits for the draft to close before exiting.

Use `/open "src/my file.py" 42` in the owning AVUI terminal to open an existing
workspace file. Omit the line to use the editor's default position. Vim, Neovim,
Nano, Emacs, and VS Code are passed the line when one is given. Other editors
receive the file path. The same editor setting applies to **Ctrl+O** in search
and language-server results.

### Interrupt and quit in AVUI

The line above the composer shows the active model request and provider phase,
streaming response, running tools, or foreground shell job. The tool count
updates as parallel calls finish. Approval and question prompts show their
required action in the status line. Run `/status` during the turn for more detail.

Press `Ctrl+C` to stop foreground work from the owning or attached terminal.
When the focused widget has selected text, `Ctrl+C` copies the selection.
Press `Ctrl+C` twice within one second, or `Ctrl+\`, to open the quit confirmation.
Escape returns to the previous view and preserves the draft. Confirming closes
that terminal. An attached terminal can request a stop when the host grants
cancellation access.

### Queue follow-ups in AVUI

Press Enter on a plain-text prompt while a chat turn is running, including
while it waits for approval. Wairu shows how many prompts are waiting. Each
prompt starts a separate turn in submission order, with the current session
route and tool permissions. An unsent draft stays in the composer. The queue
holds up to 16 prompts of at most 32 KiB of UTF-8 text each.

- `/queue` lists the pending prompts and their short IDs.
- **Alt+Q** or `/queue manage` opens the queue in AVUI. Use the arrow keys to
  browse, Enter to edit, Alt+Up or Alt+Down to reorder, and Delete to remove
  the selected prompt. Space pauses or resumes the queue, F5 refreshes it,
  and Esc returns to the draft. Follow-ups start after you close the panel.
- `/queue add TEXT` queues a prompt and any staged images. Use `/queue pause`
  first to build a batch while idle, then `/queue resume` to send it in order.
- `/queue edit ID` opens a waiting prompt in the AVUI editor. Enter saves it
  and Esc cancels. Use `/queue edit ID TEXT` to replace the text inline.
  The prompt keeps its ID and attached images.
- `/queue move ID POSITION` changes the order. Use `1` to put a prompt first.
  Text and order changes survive restart in recorded Lite sessions.
- `/queue remove ID` withdraws one pending prompt.
- `/queue pause` holds the queue even when it is empty. `/queue resume` lets prompts run
  again when chat is idle. `/cancel` interrupts the current turn and pauses
  its waiting follow-ups. A failed turn also pauses the queue. A recorded
  tool-loop stall or terminal tool-proposal rejection pauses waiting prompts
  when the turn closes. Use `/queue resume` after reviewing the stop.

In recorded Lite, `Ctrl+C` in either owner terminal saves the stop request
and pauses waiting follow-ups together. AVUI also accepts `/cancel`.
Wairu stops and archives the active turn, keeping completed edits in the
workspace. The next prompt
continues from the verified conversation before that turn. If Wairu exits
before the archive finishes, reopen the turn with `--resume-turn TURN_ID`.

In recorded Darwin, **Ctrl+C** or `/cancel` in the owning AVUI terminal
interrupts the current turn and keeps its journal open for recovery.
Use `/recovery` to inspect its saved decisions, then `/resume-turn` to
continue. If a model request was already sent and its reply is unconfirmed,
recovery shows the exact attempt to authorize with
`/resume-turn --retry-provider-at NUMBER`. Inspect unconfirmed tool effects
before deciding how to proceed. The turn's activity history shows the
operator interruption at its committed journal sequence.

With `--record-turns` on Lite, the queue belongs to the workspace and session.
Reopen the original conversation in AVUI or the classic REPL to continue it.
Use `/queue resume` to release a paused queue. An unsent restored draft or
staged images take precedence over automatic queue dispatch in the classic REPL.
If the last turn was
interrupted, reopen it using `--resume-turn TURN_ID` before the waiting prompts
can run. Each queued ID becomes the native turn ID at admission, so recovery
can resume an admitted prompt in place. In an unrecorded session the queue
lives in the open AVUI conversation. Use `/sessions` to switch conversations
while a recorded queue is waiting.

### Steer the active turn in AVUI

On a recorded Lite turn with a compatible native session, type a correction
in the composer and press **Ctrl+S**, or submit `/steer TEXT`. Wairu queues it for the next model step
of that turn. The in-flight request and any pending approval keep their
original input. A queued correction can also continue a turn that reaches a
natural stop. Plain prompts still enter the next-turn queue.

The owner can steer without a companion host. For steering from an attached
terminal, enable `accept_attached_prompts = true` in `[wairu.protocol]` when
starting the turn. Each turn accepts up to eight corrections of up to 4,096
UTF-8 bytes each. If the receipt is unavailable, retry the unchanged correction
with Ctrl+S or `/steer` to check the original submission. Drafts with staged
images use Enter to start a follow-up turn.

Recorded Darwin also accepts corrections in the owning AVUI terminal.
Enable recording in your profile and start with
`wairu run --engine darwin --tui-backend avui`.

```toml
[wairu.darwin]
repl_record_turns = true
```

Ctrl+S or `/steer TEXT` queues text for the next eligible planning, thinking or
finalization request. A pending approval still covers its original change.
Wairu shows delivered corrections before the saved answer and reports any
corrections whose delivery could not be confirmed. Set
`[wairu.darwin].repl_owner_steering = false` to disable owner steering for
new Darwin turns.

In AVUI, including attached turns, job completions and requests for attention
appear as brief alerts while you work. `/notices` opens their recent history
for the current terminal. Use `/jobs read ID` for job output, and use the
conversation's approval or question commands to respond to a waiting request.
Tower activity in the main terminal also appears in this history.

### Keep working on a conversation goal

In recorded Lite or Auto, type `/goal OBJECTIVE` to start working in the
current checkout and conversation. For example, `/goal Fix the parser
regression and run the relevant checks`. Goal rounds use Lite with the
active model, tools, and approval settings. In Auto, they can use settled
Darwin findings from the same conversation. The default allowance is four
rounds per start or resume. Set `conversation_rounds_per_run` under
`[wairu.goals]` to change that default. Ready follow-ups take precedence.
NEXT also waits while you have an unsent draft or an open inspector.

```text
/goal start --rounds 2 Fix the parser regression and verify the change
/goal resume --rounds 1
```

Use `/goal status` to inspect the objective, round count and latest
recorded turn. It identifies the turn that blocks progress and points to
`/recovery` when that turn is still open. A goal explicitly resumed before
another recorded turn opens waits for that turn and keeps its authorization.
In AVUI,
`/goal pause` lets the current round settle and holds the next one. Closing
Wairu saves the goal. Reopen the same conversation and use `/goal resume`
to authorize a fresh allowance based on the rounds already admitted. Use
`--rounds N` for an override on a start or resume. Reopening and recovering an
interrupted round preserve the recorded allowance. Recover an interrupted
turn through `/recovery` first. When the assistant says the work is ready,
inspect its results and use `/goal complete` or `/goal resume`. Use `/goal cancel` to stop
continuation while keeping the recorded conversation. Switching to explicit
Darwin disarms continuation. Switch back to recorded Lite or Auto and use
`/goal resume` when you want the objective to continue.

The existing `/goal track` and `/goal run AT` commands support goals that
require a pinned worktree verifier. `/goal set TEXT` retains its legacy behavior.

Use `/goal next OBJECTIVE` to line up another goal in the recorded conversation.
The first objective starts immediately in an idle conversation with no current
goal. When you confirm `/goal complete`, Wairu starts the first waiting goal with
the configured allowance for the owner who admits it.
Queued objectives stay out of the running goal's model requests. Pausing or
cancelling the current goal leaves the queue saved. After a cancellation, use
`/goal next start` when you're ready to work on the first waiting goal.

Use `/goal next list` to see the queue and its IDs. `/goal next edit ID TEXT`,
`/goal next move ID POSITION` and `/goal next remove ID` update it. Positions
start at 1. In AVUI, `/goal next manage` opens the keyboard manager. Use Space
and the arrow keys to reorder goals, E to edit, and D to remove the selected goal.

In an AVUI companion attached with `--conversation`, the same commands show
and edit the owner's queue. Adding a goal from an attachment saves it for
later. Use `/goal next start` to request the head of the queue and `/goal next
withdraw` to withdraw the request before admission. An AVUI owner in recorded
Lite or Auto with `accept_attached_prompts = true` starts it once the
conversation is idle. A read-only companion can browse the queue and use
`/goal status`.

The attachment also shows verified worktree goals with `/goal status` and
`/goal history`. Use the same verified lifecycle and evidence commands as in
the owner terminal. `/goal run AT` takes the same worker route, budget and round
flags and queues the run for the idle AVUI owner. Use `/goal run status [ID]`
to inspect its admission or `/goal run withdraw ID` to withdraw a request
that is still queued.

### Choose a terminal theme

Start the AVUI REPL from your Wairu environment.

```sh
wairu run --tui-backend avui
```

In the shared workspace, the launcher is
`/av/venvs/wairu/bin/wairu`. To make `wairu`
open AVUI from your profile, set these interactive options.

```toml
[wairu.interactive]
tui = true
tui_backend = "avui"
```

In the owner or attached AVUI terminal, `/theme` opens the picker. Use the
arrow keys to preview, Enter to apply for this terminal, S to save, and Esc
to restore the previous palette.

```text
/theme light
/theme high-contrast --save
/theme status
/theme auto
```

`auto` uses the terminal's own colors. Saved choices go to
`[wairu.interactive].theme` in the active profile, including a profile passed
with `--config`. In the classic REPL, `/theme NAME --save` prints the command
to open AVUI with that profile.

### Wairu NEXT views

Use `wairu-next run --tui-backend avui`. The NEXT picker adds `minuano`,
`farol`, `revoada` and `cais`. Try Alt+V in an inspector, or enter
`/theme revoada --save` from chat. `/theme motion off --save` freezes
the artwork. NEXT writes `next_theme` and `next_motion` under
`[wairu.interactive]`. The shared `theme` remains the fallback.

F2 follows the active Swarm. Alt+P in the graph changes the progress
layout. F5 opens Council history. Choose a memo and its follow-up row to
read polls, workgroups, evidence requests and records. A poll preview
can be staged with S. Review it before pressing Enter in the composer.
The [illustrated manual](docs/guides/next-views.md) includes both workflows.

### Other command forms

```
/model                    Show current model
/model <name>             Switch model
/model auto               Toggle smart routing (needs [wairu.model_tiers])

/persona                  Show the active persona (or 'none')
/persona list             List available personas
/persona show <name>      Show a persona's details
/persona use <name>       Apply a persona (prompt / tier / toolset)
/persona off              Deactivate the current persona

/sessions [SEARCH]        Browse recorded workspace conversations
/resume                   Open the AVUI browser or list recent sessions in the classic REPL
/resume SESSION_ID        Reopen a recorded conversation by ID

/memory search <query>    Search stored memories
/memory explain [query]   Inspect the latest automatic recall or preview a query
/memory recent            Show the most recent memories
/memory forget <id>       Exclude a memory and show cleanup evidence

/skills                   List local skills, Grimoire knowledge, and recipes
/skills show <name>       Show skill instructions, a document, or a rune contract
/skills use <name> <request>  Apply a skill to this turn
/skills run <ritual>      Review a recipe and render its prompt text
```

Use `wairu mcp add` to register a server and `/mcp` to inspect or toggle it
from the REPL. Enabled servers expose tools as `<server>__<tool>`.

`/memory forget <id>` excludes the memory and its linked derivatives in the
active memory namespace. The receipt summarizes recall exclusion in MetaStore
and exact-ID cleanup in the configured vector index. Repeat the command to
retry incomplete cleanup. MetaStore audit records and session history are kept.

### Name recorded conversations automatically

In interactive recorded Lite sessions, Wairu can generate a short title after
the first successful reply. Enable it in your profile and use a configured
instance and exact model with priced, guarded transport. Create a separate
workspace budget with `wairu budget create --usd 0.25 --max-output-tokens 48`.

```toml
[wairu.session_titles]
enabled = true
route = "deepseek:deepseek-chat"
budget = "<workspace budget ID>"
```

The background call sends up to 2 KiB of the displayed opening prompt to
that route. It has no tools and edits only the workspace title. Manual
renames always take precedence. Forked and migrated titles are preserved.
An interrupted or rejected request leaves the opening-prompt preview in place.
`wairu budget show ID --by-workload` reports the attempt under `session-title`.

### Suggest the next prompt in AVUI

To opt in, create a separate budget in the current workspace with `wairu budget
create --usd 0.25 --max-output-tokens 64` and put its ID in the Wairu profile.
Use a configured instance and exact model with a pricing card and guarded
transport.

```toml
[wairu.prompt_prediction]
enabled = true
route = "deepseek:deepseek-chat"
budget = "<workspace budget ID>"
```

After a successful local reply, Wairu can send the last user and assistant
messages, capped at 2 KiB each, to the configured prediction route. A suggestion
appears for up to 30 seconds while the composer is empty. Tab inserts an editable
draft, Esc dismisses it, and typing replaces the suggestion with your own input.
Enter submits the draft. `/usage run` shows prediction tokens and budget
separately from chat, including held spend when a cancelled request has an
uncertain provider outcome. `/status` shows the configured prediction route.

## Headless / Scripting Mode

Headless mode (`-p` / `--print`) runs ONE agentic turn — chat, tool calls, tool
results, final answer — with no interactive UI, then exits. Built for CI and
shell pipelines.

```bash
# One-shot prompt, plain-text answer on stdout
wairu -p "summarize the failing tests"

# Read the whole prompt from stdin
wairu -p - < prompt.txt

# Piped stdin is appended to the literal prompt as context
git diff | wairu -p "review this diff"

# Machine-readable output
wairu -p "list the TODOs in src/" --output-format json

# Attach an image (vision model required)
wairu -p "describe this screenshot" --image ./shot.png --provider openai --model gpt-4o
```

Headless Darwin sends the same image through planning, tool selection
and final synthesis. Set `--engine darwin`, or let `--engine auto`
select it for the task. Choose a direct route with an adapter and a
model card that declare vision support. An unavailable route ends the
turn before a model request and reports `image_unavailable`.

JSON output is a single object:

```json
{
  "response": "…final assistant text…",
  "session_id": "headless-1a2b3c4d",
  "turns": 1,
  "tokens_used": 1234,
  "tool_calls": [{"name": "run_command", "approved": true, "ok": true}]
}
```

### Authorize tools in an unattended Lite run

Lite offers tools that can run under the effective approval policy.
Ungated tools remain available. In `default` and `allow-low`, gated
tools need low risk or a name in `--allowed-tools`. `deny-all` removes
gated tools, and `approve-all` allows them. The persona and workspace
policies still apply.

```sh
wairu -p 'Edit the failing handler and run its tests' --record-turn \
  --allowed-tools edit_file,run_command
```

An unattended required check needs authorization for `run_command`.
The opening context preview uses the same approval filter as the live
request. A recorded turn keeps its opening catalog policy on resume.
Use `--review-tools` when an operator will decide gated calls during the
run. [Review an exact proposal](#review-one-tool-call-in-a-headless-run)

### Use a named dotenv key for an interactive launch

```sh
wairu run --record-turns --model openrouter:z-ai/glm-5.3-flash --effort low \
  --key-from-dotenv /path/to/private.env OPENROUTER_API_KEY_NEW
```

Select a configured instance with `--provider`, an exact
`--model INSTANCE:MODEL`, or `--route NAME`. Wairu uses the named entry
as a session key for that provider and keeps it in memory. An existing
environment or profile key for the provider takes precedence and must be
cleared before launch. Both the classic terminal and AVUI support the
flag. For a settled conversation, `run --continue` or
`run --resume SESSION_ID` uses the latest saved direct provider, model,
and effort. Supply the key for that provider. An explicit route can
override the saved selection when the conversation has no pending turn.

For a recorded direct Lite turn, `run --resume-turn TURN_ID` and the
same key-file flag reopen the turn on its saved provider. Use the
original profile. The launcher checks the saved destination before
reading the file. The conversation selectors also use the original turn
route whenever work is pending. For an older turn without a destination
receipt, reopen the terminal and use `/auth session`.

### Use a named dotenv key for one headless launch

```sh
wairu --config profile.toml --model openrouter:z-ai/glm-5.3-flash \
  --key-from-dotenv /path/to/private.env OPENROUTER_API_KEY_NEW \
  --record-turn -p 'Verify the project and report the results.'
```

Select a configured provider with `--provider`, `--model INSTANCE:MODEL`,
or `--route`. Wairu reads that one literal entry and uses it in memory
for the selected provider and endpoint. The launch skips automatic dotenv
discovery. It leaves the process environment and keyring unchanged. If the
provider already has a key from the inherited environment or configuration,
clear that source before using the flag.

Use the same flag with `--resume-turn ID` to supply the key again for
the recorded provider route. A completed turn can be replayed without
opening the source file.

Use `--engine darwin` to run a new Darwin turn. Every model phase uses
the selected provider and model, including at default effort. Add
`--record-turn` to make that turn resumable. Named routes for recorded
turns currently require Lite.

```sh
wairu --config profile.toml --engine darwin --model openrouter:z-ai/glm-5.3-flash \
  --effort low --key-from-dotenv /path/to/private.env OPENROUTER_API_KEY_NEW \
  --permission-mode deny-all --allowed-tools read_file_lines \
  -p 'Review the project and cite the relevant source ranges.'
```

### Bound a headless Darwin cycle

Add either of these optional settings to the launch profile.

```toml
[wairu.darwin]
headless_max_model_attempts = 12
headless_cycle_timeout_seconds = 120
```

The first setting is a positive integer. Each call into the provider adapter
uses a slot, including retries and forced finalization. The second is a finite
positive number of seconds measured from cycle entry after setup. It covers
provider awaits, retry delays, and async tool execution. Client setup and
cleanup have their normal time limits. With either setting active, Darwin
requires provider admission support from llmcore.

A limit stop exits 1. JSON contains `termination_reason` as
`model_attempt_limit`, `deadline`, or `limits_unavailable` and keeps recorded
usage and settled tool outcomes.

After a progress-only circuit break, headless Darwin can use its remaining
budget to synthesize an answer from the settled observations. An explicitly
required verifier still runs before Wairu publishes that answer. The result
uses `progress_stall_finalized`. Set
`headless_synthesis_on_progress_stall = false` in `[wairu.darwin]` to use
the stop behavior. Supported llmcore builds enable the headless policy by
default.

Press Ctrl+C during headless Darwin to stop the active cycle. Wairu exits 130
and reports `operator_interrupt` with observed usage and tool outcomes in JSON
and JSONL. The trace links the stop to the model and tool calls that preceded
it. An effect interrupted during execution is `unconfirmed` and may have
changed the workspace. A completed result stays available if interruption
arrives during its post-tool hook.

### Preview the opening headless context

Use `--preview-context` with a new Lite prompt to estimate the opening native
request before Wairu sends it. The report shows the locally resolved route,
message and schema counts, reserves, context budget, and available tool names.
Recorded profiles include their opening tool declarations and project guidance.
A named pool shows a separate estimate and guarded limits for each member.

```sh
wairu --record-turn --model openrouter:namespace/model --preview-context \
  --output-format json -p 'Verify the project and report the results.'
```

Add `--context-text` for bounded private message excerpts. Wairu skips the
generation, opening journal receipt, and session hooks. The preview uses local
estimates and reports preparation that depends on live routing or tool
discovery.

Use `--trace-draft` with `--trace-file` to record and send a fresh Lite prompt
and compare its locally prepared opening draft with each observed opening
adapter attempt. Inspect the counts, changes and coverage with
`wairu trace context PATH`. The draft is prepared after session startup and
before live recall or tool admission. Draft text stays out of the trace.

```sh
wairu --model openrouter:namespace/model --trace-draft --trace-file opening.jsonl \
  -p 'Verify the project and report the results.'
```

### Preserve the task across headless tool rounds

Use `--pin-task` with a fresh Lite prompt to record the turn and keep the
original task in later model requests. Wairu combines the exact task with
the current scoped workspace guidance as required input, including after
`--resume-turn`. This can increase prompt usage when the original task also
remains in history. The turn pauses if the required guidance cannot fit.

JSONL shows `pin_task` at opening and `task_pinned` on each subsequent model
request. `wairu turn show TURN` also shows the saved policy. Pinning works
independently of provider-rejection recovery.

### Compact history during a recorded headless turn

Set a rolling watermark for a long recorded Lite run. Use estimated message
tokens, estimated request message bytes, or both.

```toml
[wairu.compaction]
headless_threshold_tokens = 16000
headless_threshold_bytes = 128000
keep_recent = 8
```

Start the run with `--record-turn`. Wairu can replace older settled tool
exchanges with a local extract before the next model request. It keeps the
original task, recent messages and current native tool feedback. The byte
estimate includes replayed reasoning and tool data in the projected messages.
It can cross its watermark before the token estimate does. The saved cut
and watermarks survive `--resume-turn`. Check `wairu turn watch ID --once`
or the private trace timeline for before and after estimates.

Set `headless_tokenizer = "provider"` with `headless_threshold_tokens` to
compare the original prompt and proposed cut using the serving tokenizer.
For vLLM, set `rendered_chat_tokenizer = "auto"` on the selected provider.
Wairu uses the saved route and reduces the token watermark when the serving
window minus the response reserve is smaller. Set
`headless_tokenizer_timeout_ms` to change the 5,000 ms comparison deadline.
The JSONL stream and private timeline show provider counts and any fallback
to local estimates. A saved cut or fallback applies to the same step after
restart. Set `headless_tokenizer = "local"` for local estimates.

If the measured prompt still exceeds the serving limit, Wairu can shorten
current shell output or a saved local file read when its historical reader
is available. It saves the excerpt only when the serving tokenizer confirms
the smaller input fits. Set `headless_tokenizer_offload_feedback = false` to
keep full current feedback in this comparison.

When the byte policy reaches a watermark and cannot use a cut, the same
watch shows `context.headless_compaction_skipped` with its reason and size
estimates. The turn continues with its active history projection.

Set `headless_reopen_text_reads = true` in the same section to let a new
native Lite turn reopen abbreviated `read_file`, `read_file_lines` or `read_file_ranges`
feedback. The handoff can publish up to 32 `saved_text` references from
trusted reads inside the workspace. `read_saved_text` pages the original
feedback, including the numbered pages' recorded revisions and rows, through
the corresponding active read grant. This includes numbered pages shortened
to fit an earlier model request. Rolling cuts can continue after a settled
retry that only shortened feedback. A batch gets one reference when every
page has a verified workspace source. The recorded policy and references
survive restart.

Set `headless_reopen_grep = true` alongside `headless_reopen_text_reads`
to reopen a verified built-in `grep` page from a cut. For recorded Lite
terminal turns, use `interactive_reopen_grep` with
`interactive_reopen_text_reads`. With a `saved_text` selector from grep,
pass `match` to read exact, case-sensitive matching source records as
JSON lines with the saved path, line, revision and text. Follow
`next_offset` with the same match to continue that result. Omit `match`
to page the raw original feedback. The current grep grant must cover
every source in the saved page. Use a live read for the revision needed
by a new edit.

If Wairu shortens native workspace `search_code` feedback, each eligible
hit can include a `saved_text` selector for its original excerpt. Pass the
selector to `read_saved_text` with an optional byte `offset` and `limit`.
The result includes the hit's rank, path, line span and recorded revisions.
Use the hit's `next_read` with `read_file_lines` to check the working copy
at the recorded revision, or start a new live read to inspect the latest
revision. With an explicit tool allowlist, include `search_code`,
`read_file_lines` and `read_saved_text`. Both the search and file-read
grants must cover the source when Wairu reopens it.

After a later history cut, the search's quote can carry one `saved_text`
selector for a paged index of the original hits. The index returns JSON lines
with each hit's rank, path, line span and excerpt selector. Follow
`next_offset` to continue the index or pass a hit's selector to
`read_saved_text` to open its original excerpt. Wairu skips rows whose
paths have lost read access and reports their positions in `withheld_ranks`.
Offsets still address the saved index. Follow `next_offset` even when a
page has empty `data`. When rows are withheld, `disclosed_bytes` counts
the original bytes returned before any Base64 encoding. An excerpt read
checks the grants for its own path.

For rolling cuts, JSONL and `turn watch` show the number of references
without their contents. For shortened search feedback, the private trace
timeline counts the saved excerpts.
`turn usage` reports settled historical pages, their byte count, and their
source results. In the JSON output each recent page links the original
result, the cut, and the page's own result receipt. `turn tools` shows the
same link for the model attempt that requested the range.

Set `headless_reopen_shell_commands = true` for the same receipt-backed
shell reader in recorded headless turns. If using an explicit tool
allowlist, include `run_command` and `read_saved_command`.

### Keep large shell logs out of the model prompt

Set `offload_shell_feedback = true` under `[wairu.protocol]` in a recorded Lite
profile. Before sending shell feedback, Wairu may replace a large stream with
head and tail excerpts plus a retained artifact reference. It verifies the
complete artifact. During tool rounds, the model can page it with
`read_tool_output`. At a tools-disabled final request, a successful command
with fully retained output can use the same excerpts and an operator
reference. The original tool status and native call ID remain in the exchange.

The saved turn keeps the chosen feedback across restart. Headless JSONL emits
`context.feedback_offloaded` with the original and projected byte counts.
Final excerpts carry `reader: owner`. Use `wairu turn artifacts TURN` to find
the artifact, then `wairu turn output` to inspect the retained log.
For a settled supervised shell, the model's `read_tool_output` and the
local `wairu turn output` can recover a missing artifact copy from the
original job. Wairu verifies the saved byte range and digest and honors
the original expiry.
The policy also applies in recorded AVUI, classic, and
ACP editor turns. In AVUI, `/tools live` still shows running output and
`/usage last` reports the recorded projection bytes. `wairu turn usage TURN`
shows the same counts from the journal.

In recorded Lite turns, a failed GCC or Clang build can retain the first
workspace source locations before the shell preview. This gives the model
a file and line to inspect even when `output_tail_lines` clips the error.
Those locations stay in the settled tool result when you resume the turn.

### Review one tool call in a headless run

Start with `--review-tools` to wait for an operator decision on gated calls
that the active policy leaves unapproved. This enables recording. In another
terminal, use the turn ID from the run or watch output.

```sh
wairu -p 'Implement and verify the change' --review-tools --output-format jsonl
wairu turn approval TURN_ID
wairu turn approval TURN_ID REQUEST_ID
wairu turn decide TURN_ID REQUEST_ID allow --at SEQUENCE
```

`turn approval` displays private arguments and any recorded edit preview.
With one pending request, the request ID is optional. `turn watch` shows the
request ID and waiting stage. Use the current `through_seq` from the review
and choose `allow` or `deny`. The running owner picks up the decision. A
reopened owner uses the same proposal and checks the current file revision
before an approved edit.

To explain a denial in recorded Lite, enter `/deny 1 Add a depth limit first`
in AVUI or fill in **Denial reason** in the browser approval. In an attached
AVUI terminal, use `/review 1` first. The CLI accepts the same reason
with `--reason`.

```sh
wairu turn decide TURN_ID REQUEST_ID deny --at SEQUENCE --reason 'Add a depth limit first'
```

Wairu sends the optional reason to the selected model with the denied tool's
result. Use one printable line of up to 512 UTF-8 bytes.

The usual tool policy still applies. Calls covered by `--allowed-tools` or
the permission mode keep their automatic approval. An explicit deny-all
policy and `--review-tools` cannot be combined. You can inspect and decide
an outstanding request while the turn is paused, then continue with
`--resume-turn`.

### Answer questions during a headless turn

Start a Lite or Darwin run with `--allow-questions` to offer native blocking
questions and forms. The flag enables recording. Use the turn ID shown by the run and
the question ID and `at` returned by `turn question` in another terminal.

```sh
wairu -p 'Implement and verify the change. Ask about essential design decisions.' --allow-questions --output-format jsonl
wairu turn watch TURN_ID
wairu turn question TURN_ID
wairu turn answer TURN_ID QUESTION_ID --at QUESTION_REVISION --choice CHOICE_ID
```

Use `--text 'your answer'` for a single question that accepts free text.
For private text or a complete form, pass a JSON file or stdin via
`--answer-file -`. A single free-text answer has the shape `{"text":"Answer"}`.
A form uses `{"answers":[{"id":"board","answer":{"choice_ids":["3d","2d"]}},{"id":"note","answer":{"text":"Show move history"}}]}`.
Supply the published item IDs in order. Use `choice_id` for single selection
and `choice_ids` for multiple selection.

The watch and JSONL output show the question ID, deadline, resolution and
elapsed wait. Read the question content with `turn question`. An answer can
be submitted before the original deadline even while the run is paused or
its owner has exited. `--resume-turn TURN_ID` restores the same question.
Reusing `--command-id UUID` makes an identical answer submission idempotent.

Add `--engine darwin` for a Darwin run. Darwin keeps the original question
deadline within the recorded turn's configured cycle deadline. A local
companion can discover the question by its exact turn ID and answer it
when the companion allows writes. For local CLI-only answers, set
`[wairu.darwin].headless_share_questions = false` before starting the turn.
Set `headless_question_poll_seconds` in the same section to change how
often the run checks for a committed answer. It defaults to 0.1 seconds.
The recorded policy applies on resume.

Darwin also carries earlier answers through later tool steps in the same
turn. `[wairu.darwin].question_context_bytes` limits the added context and
defaults to 8,192 bytes. Set it to zero to disable carrying earlier answers.
The immediate reply to the question still uses the recorded answer.

### Steer a running headless turn

Start a Lite run with `--allow-steering`. This enables recording. In another
terminal in the same workspace, get the turn ID and current journal cursor
from `wairu turn watch TURN_ID` or `wairu turn show TURN_ID`.

```sh
wairu -p 'Implement the requested change' --allow-steering --output-format jsonl
printf '%s\n' 'Cover the invalid-input case before finishing.' |
  wairu turn steer TURN_ID - --at SEQUENCE
```

Wairu applies queued corrections in submission order at the next safe model
request, alongside the existing tool feedback. It keeps the current tool,
permission, and spending policy. An outstanding request remains bound to its
original inputs, including when you authorize a resend after a restart.

`turn watch` and `turn show` report whether each correction is queued, admitted,
or delivered. Delivered means the model step settled. The status omits the
correction text. If the cursor moved, refresh it before submitting. Use
`--command-id UUID` to safely repeat the same submission with its original
cursor and text. `-` keeps the text off the command line and reads standard
input. A recorded turn accepts up to eight corrections of 4,096 UTF-8 bytes each.

### Pause a recorded headless turn

Read the current receipt cursor from `wairu turn watch TURN_ID` or `wairu
turn show TURN_ID`, then queue a pause from another terminal.

```sh
wairu turn pause TURN_ID --at SEQUENCE
wairu --resume-turn TURN_ID --output-format jsonl
```

New recorded Lite and Darwin turns support pause. The pause blocks new
model requests, tool admissions, and final publication. `turn watch`
shows `pausing` until the coordinator records `paused`, and keeps watching
through continuation. The original process exits with code 10 and a
`paused` result in JSONL.

Lite lets admitted work settle. A correction queued while paused can join
the next request when the turn enabled steering. A recorded native job
wait without tool hooks can park at its next poll. The jobs keep running.
Resume continues the same wait under its original deadline. If the
deadline passed, Wairu checks the jobs once and sends the result.

Darwin interrupts the current wait and retains committed tool results.
You can answer its open question or form while it is paused. The original
question deadline applies. If a model request is still unconfirmed,
`turn show` reports its cursor and resume requires
`--retry-provider-at CURSOR` for an eligible direct request. A turn with
a saved spending receipt follows its guarded recovery path. Set
`headless_shared_pause = false` in `[wairu.darwin]` to disable pause for
new recorded headless Darwin turns. `headless_pause_poll_seconds` defaults
to 0.15.

`--command-id UUID` makes a retry of the same pause and cursor idempotent.
If the coordinator already exited, the command can park the turn offline
under its lease.

### Stop a recorded headless turn

Use the turn ID and current journal cursor from `wairu turn watch TURN_ID`
or `wairu turn show TURN_ID`.

```sh
wairu turn cancel TURN_ID --at SEQUENCE
```

New recorded Lite runs support this command. The stop request immediately
fences new model requests, tool invocations, and final answer publication.
A live coordinator unwinds its foreground work and records `turn.cancelled`.
If the coordinator has exited, the command acquires the idle turn's lease
and records the stop without contacting the provider.

`turn watch` shows `watch.cancel` with the requested cursor and the final
stop receipt. An original headless JSONL stream ends with `status: cancelled`
and exit code 130. Use `--command-id UUID` and the original cursor to safely
retry a submission. A cancelled turn replays its terminal status with
`--resume-turn ID`. The workspace retains completed changes and evidence of
unconfirmed provider or tool effects. Independently supervised jobs retain
their own lifecycle.

### Follow a headless turn as JSONL

```sh
wairu --record-turn -p "Review the current diff" --output-format jsonl
wairu --resume-turn TURN_ID --output-format jsonl
```

Stdout contains one UTF-8 JSON object per line. Every frame has
`version: 1`, a per-invocation `seq` starting at 1, and a `type`. Read through
the final `result` frame and check the process exit status. On success, the
frame's `result.response` is the final answer. Earlier `response.delta` frames
are previews from supported streams. Treat EOF before a result as an
interruption. Diagnostics appear on stderr.

Recorded Lite includes durable model and tool progress. Join a tool by
`(turn_id, step, call_id)`. The `at` value is a journal sequence and
`replayed: true` identifies a receipt from before this invocation. Referring
to that receipt again does not execute its effect again. This includes
`model.started`. After `--resume-turn`, a `model.started` frame with
`replayed: true` reports a model call that was already recorded. It is not a
new model call and does not add provider charges. Count a live model start
only when `replayed` is false. Resume in the
original workspace with the original approval flags and configuration.
Unrecorded Lite exposes live text where supported and reports local
tool activity. Darwin returns its final structured result.

Join a `model.settled` frame to `model.started` by `(turn_id, attempt_at)`,
using `at` on the start frame. A settled frame includes `usage` when its
receipt recorded usage, with available route details and token counts. Use `usage.source` to
distinguish provider-reported values from local estimates. `context` includes
observed input occupancy, tool schema size, response reserve, safety margin,
and whether llmcore shortened the context. A recovered reply can carry usage
without a context measurement. Older turns can lack either field.

During a slow recorded request, `model.progress` reports elapsed wait time
about once a second. It includes the latest observed adapter phase, route,
HTTP exchange state, `prepared_context` message and tool declaration counts,
and first visible text timing when available. Join it to
`model.started` with the same `attempt_at` field. `wait_ended` marks the end
of that wait. The settled receipt still supplies the outcome. These samples
carry no request or response text, require no trace file, and do not replay.
Swarm workers emit `swarm.model.progress` with their own worker-turn ID.

`dispatch_timing.resolved_ns` and `dispatch_timing.adapter_entered_ns` are
local monotonic offsets from the recorded model dispatch. They mark the
observed route resolution and entry to the adapter. The adapter field is
present only after that boundary. Dispatch to adapter can include session
loading, context preparation, routing and admission. Compare it with
the separate HTTP and first visible text measurements when diagnosing a wait.
For a fallback, each route's offset uses the original dispatch as its origin.

`http_transfer` reports the buffered request size, observed response bytes
and fragments, and measured times from the request to headers or the first
observed body sample. Available fields depend on the adapter's observations.
`turn watch` also shows these measurements while a request is active or
unconfirmed. An outstanding response is labeled as a prefix. The first
visible assistant text has its own timing.

`stream_activity` counts normalized chunks received from the adapter. It gives
the total, the counts that contain reasoning, text, tool-call fragments or
usage, and the most recent reasoning, text or tool-call category. A chunk can
contribute to several counts. These counts describe what the adapter yielded.
Visible text timing, tool execution and token usage have their own records.
The headless progress events and `turn watch` expose this metadata when the
installed llmcore supplies it.

In recorded Lite AVUI chat, the activity line shows the current request's
age, HTTP status, bytes received and latest output category as observations
arrive. Open `/status` during the request to see the journal step and sequence, route, phase,
dispatch timings, first visible text, prepared input counts, HTTP transfer
measurements and stream counts.
Trace context and retained request text remain available through the private
trace inspector when enabled.

When llmcore supplies a context manifest, `/status` also shows the prepared
request's estimated token budget, message sources, and packing changes such
as history dropped to fit the budget. Scroll the report to see the details.
The `context_packing` field in JSON progress, watch and request history
preserves the same counts and reasons. The report still has those measurements
if the trace file disappears. Compatible llmcore builds supply this summary
for ordinary recorded requests. On earlier builds, use `--trace-context` or
`/trace capture context` to collect it.

After a tool round or retry, **Prepared input change** in `/status` compares
the current input with the immediately preceding request in that turn. It
shows the earlier request number and the measured changes on the same
model route. A different route or missing preparation evidence is shown
explicitly. `turn watch`, `swarm watch`, and `turn usage --attempts` use the
same comparison. Token changes use local preparation estimates. Provider
usage still comes from the request settlement.

`model.preflight_refused` reports the required and available input tokens
when a request failed local context preflight before reaching the provider.
`context.feedback_compacted` records how many tool results were projected for
a subsequent request. These frames expose counts. Use a private trace for
prepared prompts or other message contents.

When an MCP tool reports progress, both Lite modes emit `tool.progress` with
its `step`, `call_id`, `name`, reported `progress`, and `total` (null when
unknown). Recorded calls include `effect_at` pointing to the `tool.started`
receipt. Live progress carries `replayed: false`. On resume, use the recorded
`tool.settled` frame for the outcome.

With `stream_tools = true` under `[wairu.protocol]`, a new direct, unbudgeted
recorded Lite turn can stream through JSONL on routes with native llmcore
stream receipts. Text arrives as provisional `response.delta` events.
Wairu emits `tool.proposed` only after the provider's terminal frame and the
tool group have been verified. `model.settled` includes the finish reason.
With `max_output_tokens` set, a confirmed cutoff during an ordinary native
tool proposal can use one remaining tool round to propose a smaller call.
This also applies in the recorded terminal. The existing route, cap, tool
scope and approval policy apply, and the reserved check round stays available.
Set `retry_truncated_tool_proposal = false` for new turns to use the
summary-only behavior. `model.settled.retry_truncated_tool_stream` records
when a replacement was admitted.

On a supported direct Kimi or DeepSeek route, a recorded Lite turn with a
spending budget can recover a confirmed native tool cutoff after a restart.
Resume with `--resume-turn TURN_ID` using either launcher. Wairu keeps the
original charge and any completed tools, discards the clipped proposal, and
reports the turn as incomplete. A terminal turn may request a short report
with tools disabled if the saved budget allows. Required checks and edits
still follow their recorded policies. An unconfirmed provider reply follows
the existing recovery flow.

If the final answer is clipped, Wairu tries one shorter answer using the saved
results with tools disabled. A still-incomplete answer exits with code 8
and reports `status: incomplete` and `output_truncated: true`. This streaming
option applies to plain answers without moderation or a response schema.

If a Lite turn ends with an empty or whitespace-only answer, it exits with
code 8. JSON and JSONL show `completion_issue: empty_response` and keep the
tool results in the result payload. Replay uses the saved answer and tool
outcomes without issuing another provider request.

A recorded Lite turn can finish after a crash from a terminal OpenRouter
draft whose provider charge already settled. Resume headless with
`wairu --resume-turn TURN_ID`, or reopen the terminal with
`wairu run --resume-turn TURN_ID` or `wairu run --record-turns --session NAME`. Wairu uses the
original configuration and checks the retained reply, charge, and recorded
work. Recovery needs no model credential. Drafts with pending accounting
or another tool proposal continue through ordinary recovery.

In the Lite coding profile, two consecutive tool rounds with the same
arguments and failures stop ordinary tool calls for that turn. JSONL shows a
`tools.stalled` receipt for recorded turns and a final `status: stalled`.
The result has `tool_stop: repeated_tool_failure` and the process exits with
code 6. Reopening a closed turn returns the same outcome.
New recorded headless text turns close repeated failures from the saved
results. `local_tool_stop_at` selects the stop receipt. In the local result,
`tokens_used` counts settled model requests and is zero if token coverage is
incomplete. To request a final model synthesis for new turns, set
`headless_stall_synthesis = "model"` under `[wairu.protocol]`.
For a failed shell command with output saved to disk, Wairu compares the
digests of the complete stdout or stderr it retained. Output retained only
in part cannot establish a repeated failure.

When `--reserve-check-round` or `/verify reserve` is active and the current
candidate still needs verification, Lite uses the next round for the exact
required command. The command goes through its normal approval. The
reservation takes precedence over local stall closure, and the turn retains
its stall status after the check. `turn watch` links the verifier request to
the original stop. `trace loops` shows the verifier verdict beside the
recorded stall.

Two consecutive rounds can also stop with
`tool_stop: repeated_mixed_tool_round`. This happens when the failures
repeat and all successful calls were local reads that returned the same
evidence. A successful edit, a changed read, or new model input allows
the loop to continue. The stop shows both the failed and successful
result receipts in `trace loops` and `turn watch`.

Wairu also stops when a two- or three-round sequence containing a failure
repeats, such as a read that returns the same revision followed by a patch
that fails on the same arguments. Comparable failures and unchanged local
reads must repeat in the same round order. A new result or instruction breaks
the comparison. The stop is `repeated_failure_cycle`, and its receipt identifies
each round and result. A recorded text turn can close locally from the saved
results. Read-only workers and turns configured for model synthesis can ask for a final
explanation with the tool catalog disabled.

Lite coding stops after three consecutive rounds of unchanged local reads,
or after two passes through the same two- or three-round read sequence.
It compares exact arguments and results, including available file revisions.
Reordering independent reads within one round still counts as the same group.
New evidence, steering, reviewer updates, or a changed route, instruction or
history handoff start a fresh comparison. Wairu asks for a final summary with
tools disabled and keeps it alongside the stall notice.

New recorded Lite turns and recorded read-only swarm workers use these same
rules. A stalled worker retains its summary and stop reason in the batch
result while other workers continue. Headless coding returns
`tool_stop: repeated_unchanged_reads` or `tool_stop: repeated_read_cycle` and
exit code 6. A recorded stop adds `tools.stalled` and includes `cycle_length`
for a cycle. Reopening a recorded turn uses its saved reads and admitted
policy. Inspect a recorded coding stop with `/trace loops` or
`wairu trace loops --turn TURN_ID`.

With a compatible llmcore, Lite rejects a malformed native tool group and
can ask for one corrected proposal within the turn's remaining tool rounds.
Recorded JSONL shows `tools.rejected` and whether a correction is scheduled.
An unrepaired proposal reports `invalid_tool_proposal` and exits with code 7.
When the host rejects a group, it reports `host_validation` before any
approval or handler runs. With flattened tool feedback, Lite can send one
correction request with the validation reason and the available tool schemas.
Reopening a recorded turn continues from that saved rejection. A second
invalid proposal or an exhausted round limit ends the turn with code 7.

When a tool proposal reaches dispatch, Wairu checks known handler signatures
before asking for approval. A signature mismatch reports `invalid_args`.
An exception inside the handler reports `execution_failed`, or `timeout` when
the handler times out. The recorded `tool.settled` JSONL event and trace timeline
show the failure code along with whether the tool ran.

Shell outcomes in Lite and Darwin include the `exit_code` and `timed_out` when
available. Darwin sends them as `tool.activity` events and includes them in
the final `tool_calls`. Blocked commands, unconfirmed outcomes and detached
jobs have their own states. A timed-out shell run uses the existing `-1`
sentinel. For a recorded Lite turn, use `wairu turn show TURN_ID` to inspect
the saved outcome offline and `wairu turn output TURN_ID ARTIFACT_ID` to read
an artifact's retained bytes in pages.

### Delegate reviews from a headless turn

`--swarm` enables recording and gives the model an `agent_swarm` tool.
By default, the tool starts independent read-only reviewers. The parent gets
their results in assignment order as native tool feedback. The normal
headless approval policy applies, so name `agent_swarm` in
`--allowed-tools` to let it run.

```sh
wairu --swarm --allowed-tools agent_swarm --output-format jsonl \
  -p 'Have reviewers inspect the parser and serializer independently, then summarize the findings.'
```

Use the `batch_id` from `tool.started` to follow the batch with `wairu swarm
status`, `wairu swarm attach`, `wairu swarm timeline`, or `wairu swarm usage`.
The invoking JSONL stream also shows live `swarm.batch.*`, `swarm.member.*`,
`swarm.model.*`, and `swarm.tool.*` frames as receipts commit. `turn_id` is the
parent turn. Join worker events by `worker_turn_id` and `at`, with `attempt_at`
linking a settlement to its request. `generation` identifies the coordinator
invocation, and `stream_origin` identifies the original worker stream when a
later generation resumes it. Worker model settlements include provider usage
and aggregate context measurements when available. Tool activity shows names,
call IDs, and outcome flags. Resuming a Lite parent emits its committed batch and
worker history with `replayed: true` before any new worker activity. Replay
keeps worker receipt coordinates and does no model or tool work. Use
`wairu swarm timeline BATCH` to inspect the same history independently.

A budgeted Lite Swarm uses the same budget as the parent and the selected
route or pool. Use a profile without pre-tool or post-tool hooks for a Lite
headless Swarm. A headless Darwin Swarm uses the parent's direct
provider instance and model by default. It follows the saved Darwin
tool approval policy.

```sh
wairu --engine darwin --swarm --allowed-tools agent_swarm \
  -p 'Delegate independent checks of the parser and its tests.'
```

Pin reviewers to a separate configured instance with
`--swarm-route 'INSTANCE:MODEL?effort=LEVEL'`. The effort suffix is
optional. Use `--swarm-budget ID` to put review requests on a workspace
budget through a supported guarded stream. With a budget alone, the
reviewers use the parent's model. On a recorded Darwin turn, `--budget`
and `--pool` configure the parent. Use `--swarm-budget` and
`--swarm-route` to configure the reviewers. Use the same budget ID on both
options to share one balance, or give the parent, reviewers and Council
distinct IDs to account for them separately.

Wairu saves the reviewer destination before the first parent request.
Resume uses the same destination, model, effort and budget. If the
endpoint has changed, restore the original reviewer provider settings.
The recovery view shows the saved route and budget. Its command
supplies the original batch and generation.

For reviewers that need provider failover, choose a configured
`[routing.pools.NAME]` with `--swarm-route pool:NAME --swarm-budget ID`.
The turn pins the pool's members, destinations, tariffs and routing
policy. While completing a reviewed assignment, Wairu may use another
member allowed by that policy. Use `wairu swarm status BATCH` to check
which configured instances served a worker and which reservations are
still held. Changing a pool's membership, destination, tariff or
routing policy requires a fresh grant on a new turn.

#### Delegate an edit and an independent review

Create a managed checkout with `wairu worktree create` and copy its
assignment ID. From the original workspace, grant it to a new recorded
Lite or Darwin parent. Each granted checkout must start clean at its
registered base.

```sh
wairu --engine lite --swarm --swarm-worktree ASSIGNMENT \
  --swarm-worker-engine darwin --swarm-require-edit ASSIGNMENT \
  --allowed-tools agent_swarm --output-format jsonl \
  -p 'Use a Lite worker to review the original parser and a Darwin worker to fix it in ASSIGNMENT. Verify the edit and report both outcomes.'
```

Repeat `--swarm-worktree` for additional managed checkouts.
`--swarm-worker-engine darwin` allows the agent to choose Darwin for
individual granted assignments. Readers use Lite. Each worktree listed
with `--swarm-require-edit` requires a recorded native edit when assigned
to a worker. Buffered workers need a persistent llmcore session store.

Use repeatable `--swarm-role ROLE` to grant specialist roles to either
recorded parent. Run `wairu swarm roles` to list qualified role IDs and
persona selectors. You can append `@SHA256` to require the exact revision
you inspected. The parent sees the granted names and selects a common
`role` or one `member_roles` entry per fresh item. Use a review role for
a read-only worker and a coding role for a granted worktree. For example,
add `--swarm-role wairu/subagents/roles/explore` and ask for the Explore role
on the independent review.

Wairu saves the resolved Grimoire instructions and persona revision with
the turn. Recovery reuses the saved role even if its source is edited or
removed. The worker still needs its approved tools and checkout. Grant a
role on a new turn to adopt a later revision.

The launch saves the worktree grants and Darwin policy with the parent.
After interruption, use `wairu turn recovery TURN` or
`wairu swarm recovery BATCH` and resume without resupplying grant flags.
If a worker saved its edit before the interruption, recovery verifies
that edit and can finish the writer while keeping its completed reviews.

Use `[wairu.swarm_compaction]` to compact settled history in the recorded
reviewers. For example, set `auto = "literal"` and
`rolling_threshold_tokens = 8000` to use local extractive handoffs. Wairu
records the selected policy with the parent before the model starts its
Swarm. A resumed parent and its saved Swarm retain that policy.

Set `rolling_tokenizer = "provider"` in the same section to count rendered
worker requests on a supported route. When the parent supplies an explicit
provider instance and model, Wairu can pin that same destination for its
headless reviewers before their first requests. A saved worker cut reports
whether the measurement came from the provider.

Add `--trace-file review.jsonl --trace-workers --trace-context --trace-http`
to capture each worker's prepared inputs, tool interactions, and provider
exchanges. Worker captures are private files in `review.jsonl.workers/`. Use
`wairu swarm timeline BATCH --member N --capture FILE --tree` to join a capture
to the worker journal. Add `--trace-worker-http-bodies MINUTES` to retain
exact supported worker requests and replies for that duration. Inspect an
exchange with `wairu trace body FILE ATTEMPT EXCHANGE --direction request`.
Use `--output PATH` to write its exact body to a private file. The parent
uses its own `--trace-http-bodies` setting.

Resume with the original configuration and approval policy. A sealed batch
replays its saved result. For an unfinished batch, `wairu swarm recovery BATCH`
shows a command based on the current generation and available worker receipts.
For Darwin, start with `wairu turn recovery TURN`. If the parent approved a
batch and stopped before opening it, run `wairu --resume-turn TURN --swarm-retry BATCH`.

```sh
wairu --resume-turn TURN --allowed-tools agent_swarm --output-format jsonl \
  --swarm-retry 'BATCH --generation 1 --member 2'
```

Include `--retry-unknown` inside the selection if you authorize another send
for a worker whose provider outcome remains unconfirmed. For a recorded
buffered worker with an unconfirmed reply, the recovery report offers a
saved-reply lookup and a separate explicit resend. Both commands carry the
same worker, generation and journal cursor.

### Require a recorded shell check

Use `--require-check COMMAND` when a script needs evidence that its verifier
passed. Headless Lite enables recording and asks the model to run that exact
command after its other tool work. The command goes to the model and into
the private turn journal. Normal tool approval rules still apply.

```sh
wairu -p "Fix the failing tests" --allowed-tools run_command \
  --require-check "python -m pytest -q" --output-format json
```

The check passes when the latest exact invocation has a recorded local shell
exit of zero and any later effects are verified local reads. If retained
output shows failures in a terminal pytest, CTest, Node TAP, Cargo libtest,
plain-text Go package, Vitest or Python unittest summary alongside exit
zero, new turns record an `inconsistent` check. Node TAP cancellations,
Vitest unhandled errors and unittest unexpected successes also leave
verification incomplete. The shell receipt keeps
its actual exit code. JSONL and tool inspection show the observed runner
counts. Run the configured verifier again after further edits.

New recorded Lite turns, including terminal `/verify` and spec workflows,
supervise exact built-in local checks when tool hooks are disabled. The
ordinary shell can supply its default `timeout=0` and `output_tail_lines=0`
when neither setting was pinned. Wairu supervises that invocation just
like the command with both defaults omitted. Reserved and scheduled
checks still require the exact arguments in their schemas. The
supervisor keeps the check attached until its exit, timeout, or
cancellation, even if other foreground jobs have a detach deadline.
It saves the approved file observations for `--require-edit` or the
pinned spec input and tracker fingerprints with the exit. After an
interruption, resume can start the original queued check or use its
saved exit. Set `supervise_required_check = false` in `[wairu.protocol]`
for new turns to use direct execution when foreground jobs are disabled.
A missing supervisor exit leaves the turn unverified.

New recorded Lite turns with a required check track approved native
workspace edits by default. Set the check with `--require-check COMMAND`
or use `/verify COMMAND` in the classic or AVUI terminal. Wairu confirms
the approved revisions at the verifier, before asking the model to
summarize a pass with tools disabled, and when saving the final result.
If they no longer match, the terminal reports `superseded` with
the affected paths. The JSON receipt lists them in
`required_check.unconfirmed_edit_inputs` and retains the original shell
exit. Set `observe_required_check_edits = false` in
`[wairu.protocol]` before starting a turn to disable this automatic
tracking and the final recheck. Explicit `--require-edit` verification
keeps its execution-time checks. Resume uses the original setting.

If a file changes between the check and that summary request, Wairu tells
the model which paths need verification. The JSONL `model.started` event
reports `unconfirmed_edit_count` without the names. Resending a pending
request preserves its original warning. Always use the closing
`required_check.status` for automation. If the approved files match again
at close, `reconfirmed_edit_inputs` names those paths and the terminal
explains why the answer can still describe an earlier mismatch. Wairu
reuses the original shell result throughout this recovery.

If the model finishes with a missing or superseded
check and has a tool round left, Lite makes one follow-up request with only the
exact verifier available. The command goes through normal tool approval.
If the check already found that approved edits were missing or changed,
the model can use the remaining tools to repair them. If it instead
answers while the mismatch persists and no new action occurred, Wairu
reports the superseded check and skips the automatic follow-up. Restore
the intended files or approve a repair before verifying again.
Missing, denied, timed-out, unconfirmed, failed, inconsistent, or superseded
checks yield exit code 9 when the turn otherwise succeeds. JSON and JSONL
include a `required_check` result with its status, command digest, and the
shell receipt sequence and exit code when available. `test_summary_conflicts`
names the runners whose results disagree with the shell exit in a new turn.
`wairu turn show ID`
reports the same state. `wairu --resume-turn ID` keeps the original requirement
and reuses a saved result.

#### Require a terminal verifier in headless Darwin

```sh
wairu --engine darwin -p "Fix the failing tests" --allowed-tools run_command \
  --require-check "python -m pytest -q" --check-timeout 60 --output-format jsonl
```

Darwin reserves the exact command for a host-run check. After the model
finishes, Wairu runs the native shell verifier in the launch directory
with normal approval, moderation and hooks. The verifier uses the
remaining cycle time and the configured shell timeout. It uses no extra
Darwin model request. When the model answered, a failed, denied,
inconsistent, superseded or missing verifier yields exit code 9. The `required_check`
result reports the observed shell outcome. Use `--trace-file` to retain
the tool timing and approval evidence. Add `--record-turn` to keep the
Darwin turn in the local journal.

Recorded Darwin verifies approved native edit revisions at shell execution
and again before saving the final answer. This applies to headless checks
and recorded terminal checks selected with `/verify`. A mismatch reports
`superseded` with the affected paths and preserves the shell exit. If the
host restarts after the shell exits, Wairu uses the original execution.
`[wairu.protocol] observe_required_check_edits = false` disables automatic
edit tracking for new turns.

Recorded Darwin turns supervise approved local final checks and configured
early checkpoints. A configured pre-tool guard keeps its own receipt.
A configured post-tool hook receives the original supervised result.
If the host exits, `wairu turn recovery ID` shows the original job.
`wairu --resume-turn ID` can adopt its observed exit or start the original
queued job under the recorded policy. An early checkpoint restores its
bounded diagnostic before the next model decision. The supervisor honors
the shell timeout and any earlier cycle deadline. The setting
`[wairu.protocol] supervise_required_check = false` selects direct execution
for future turns.

If a pre-tool guard settled before the shell was approved, resume uses
the saved guard decision and continues with the original moderation and
tool approval. An interrupted guard with an unknown outcome blocks the
shell. Review its effects before starting a new turn.

If a post-tool hook was due when the host stopped, resume runs the original
hook using the saved shell result. If the hook started and its outcome is
unknown, review the turn with `wairu turn recovery ID` and use
`wairu turn skip-hook ID --at SEQUENCE` to continue with the saved shell
result. In AVUI, `/recovery` shows the current cursor and the
`/recovery skip-hook CURSOR --resume` command. A skip records whether the
hook had started.

Darwin recognizes terminal pytest, CTest, Node TAP, Cargo libtest,
plain-text Go, Vitest and Python unittest summaries in the native verifier's
output. A failing summary
with shell exit zero is inconsistent. A short `--check-tail-lines` preview
can hide the summary while the saved verdict and counts remain available.
When resuming a recorded turn, Wairu uses the verifier policy admitted by
that turn.

To give Darwin time to repair a failed check within the same turn, add this
to the launch profile.

```toml
[wairu.darwin]
headless_check_after_iterations = 1
headless_check_diagnostic_bytes = 2048
```

Wairu runs the same required command once at an eligible iteration boundary
and sends bounded, redacted failure output to the next model decision. The
checkpoint needs room for a repair and answer under the current budgets.
The final verifier still runs against the resulting workspace. JSONL emits
`check.checkpoint_result`, and `required_check.checkpoint` preserves the
earlier outcome separately from the terminal result. Set the iteration
threshold to `0` for terminal verification alone.

#### Require a terminal verifier in interactive Darwin

```sh
wairu run --engine darwin --tui-backend avui \
  --require-check 'python -m pytest -q' --check-tail-lines 20
```

You can also set the command with `/verify COMMAND` in Darwin. Use
`/verify --tail-lines N` to change its preview or `/verify save` to keep
the selection as the workspace default. `/verify off` clears the check
for the current session.

Wairu reserves the exact command, then requests normal shell approval once
Darwin has an answer. The shell timeout and the active persona's tool grants
apply. Verification uses zero model requests and no Darwin work iteration.
The terminal reports the shell verdict before showing the answer. A failed,
denied or unconfirmed verifier marks the turn incomplete. For a trace, pass
`--trace-dir DIR`. The verification call appears in its terminal iteration.
With `[wairu.darwin] repl_record_turns = true`, `/recovery` shows an interrupted
final verifier job and `/resume-turn` continues it from the original approval.

When Darwin stalls on progress, it can spend one final synthesis request on
the work it already completed. The same operator approval still governs
the verifier. Hard iteration, time and cost stops keep their own limits.
Set `[wairu.darwin].repl_synthesis_on_progress_stall = false` to disable
the synthesis attempt. A stopped turn shows the specific circuit breaker
cause in the terminal and in an enabled trace.

To keep the terminal verifier through a process restart, add this to the
profile.

```toml
[wairu.darwin]
repl_record_verifier = true
```

Wairu saves the drafted answer and exact check arguments in the private
session journal. After a restart, open the same workspace with
`wairu run --engine darwin --session SESSION_ID`. Use `/recovery` to inspect
the saved verifier and `/resume-turn` to continue. A check that never
reached an effect boundary asks for new approval against the current
workspace, even when the model credential is unavailable. Wairu checks
the original persona, shell policy and Grimoire tool identity before
asking. A saved verdict and answer reopen offline. If Wairu had
already admitted an effect and has no saved exit, inspect the shell and
workspace before using the abandon cursor from `/recovery`. Abandoning
records the unknown outcome and releases the conversation for new prompts.

#### Resume a recorded interactive Darwin turn

```toml
[wairu.darwin]
repl_record_turns = true
# repl_history_turns = 6
# repl_history_bytes = 8192
# repl_verifier_diagnostic_bytes = 2048
# repl_history_recall_turns = 2
# repl_history_recall_candidates = 96
# repl_history_recall_bytes = 2048
# repl_history_recall_min_score = 0.6
# repl_history_recall_prefer_recent = true
# repl_stream_native_decisions = true
# repl_stream_decision_bytes = 2097152
# repl_share_approvals = true
# repl_shared_approval_bytes = 65536
# repl_max_model_attempts = 40
# repl_cycle_timeout_seconds = 600
# repl_diagnostic_context_lines = 2
# repl_diagnostic_prefix_bytes = 16384
# repl_diagnostic_read_hints = true
# repl_correct_read_prefixes = true
# repl_correct_edit_prefixes = true
# repl_observe_file_edits = true
# repl_read_observation_bytes = 4096
# reflect_initial_context = true
```

With this profile, Darwin saves the task, original context, provider
route, completed iterations, and native effect receipts as it works.
Reopen the same launch directory and session with
`wairu run --engine darwin --session SESSION_ID`. Use `/recovery` to
inspect the pending turn, then `/resume-turn` to continue. A verified
post-image protects the matching approved edit from re-execution.

After a failed final check, the next recorded prompt in that conversation
can use the redacted diagnostic from the previous workspace state. Ask
Wairu to repair the failure after reopening the session. The repair and
its new check follow the usual approvals. Use `repl_verifier_diagnostic_bytes`
to set the per-stream capture limit or set it to `0` to disable capture for
new turns. The excerpt uses the existing `repl_history_bytes` limit.

To give terminal Darwin a workspace spending ceiling, start a new
conversation with `--budget` and a card-priced native Chat Completions
route. A configured llmcore pool can select the route for each phase.

```sh
wairu run --engine darwin --tui-backend avui --session coding --budget BUDGET_ID --model INSTANCE:MODEL
wairu run --engine darwin --tui-backend avui --session pooled --budget BUDGET_ID --pool POOL_NAME
wairu run --tui-backend avui --session pooled
```

The budget enables Darwin recording. Reopening by session ID restores
the engine, budget and route. Use `/recovery` to see whether a pending
phase has a saved reply, a provider rejection or an unresolved charge.
`/resume-turn` verifies the receipt before continuing. A saved native
edit proposal still goes through the terminal's ordinary approval.
Guarded terminal recovery covers text-only card-priced native routes.

Use Ctrl+S in AVUI or `/steer TEXT` to queue a correction while a
guarded turn is running. Each eligible model phase fixes the order and
text of its corrections when it admits its first request. A pool
fallback and a restarted terminal use that same set. A correction
arriving after admission waits for the next fresh phase. Configure
`[wairu.darwin].repl_shared_steering` to grant the same queue to an
attached terminal. Guarded recovery verifies the original reply and
charge before marking a correction delivered.
The saved verifier still asks for separate shell approval.

On compatible llmcore versions, Wairu can resume an approved local
`patch_file`, `edit_file` or `write_file` in its original Darwin iteration.
`/recovery` and `wairu turn show TURN_ID` identify the saved call. During
resume, Wairu uses the saved native result or verifies the approved
post-image before continuing. A partial edit carries its saved applied
and failed counts. Set `repl_observe_file_edits = false` to use the earlier
historical feedback for new turns. Each turn keeps the setting it opened with.

Set `repl_read_observation_bytes` to retain small completed
`read_file_lines` and `read_file_ranges` results in the private turn journal.
The setting defaults to zero and accepts up to 65,536 UTF-8 bytes per
result. A resumed turn continues its original iteration with the saved
result, even if the source has since changed. Results above the limit
and results flagged by secret detection follow the usual read path.
`/recovery` and `wairu turn watch` show the tool, iteration and result size.

Positive read limits also cover built-in workspace `grep` and `glob` for
newly recorded turns. Set `[wairu.darwin].observe_workspace_searches = false`
to omit search capture. A saved result keeps its original matches. A
saved search decision runs with the same arguments, so `grep` still
refuses a continuation cursor if the earlier matches have changed.

Recorded Darwin can recheck local numbered reads, plain reads, and
`grep` matches before reasoning, including after a restart. A changed
file gets a revision-checked reread cursor. A deleted file gets a missing
marker. Unchanged results keep their text when the saved page fits.
The journal keeps the original tool result. For changed `grep` matches,
Darwin can start a fresh search to recover the next page. Set
`[wairu.darwin].retire_grep_sources = false` to omit this projection from
new turns. `source_live_max_bytes` and `source_live_max_paths` under
`[wairu.darwin]` set the live check budget. Either value can be zero to
disable live checks for new turns. Existing turns keep their recorded
budget.

Set `[wairu.darwin].withhold_unverified_restored_sources = true` to
require a successful revision check before a resumed turn reuses a saved
numbered read, plain read or `grep` match in its decision history. If the
check cannot complete, Darwin sees an unavailable-source notice and can
read the file again with the current tool grants. A newly performed read
can still supply evidence when the full file exceeds the check budget.
The setting defaults to false, requires live checks and applies to new
recorded turns in either terminal and in headless mode.

Recorded Darwin also rechecks verified workspace `search_code` hits
and dependency relationships before a new model request. A changed
hit gets a current read cursor. A changed or shadowed dependency
prompts a fresh search while retaining unaffected evidence. When the
saved search is clipped, Darwin uses bounded read cursors and verified
relationships. Set `[wairu.darwin].retire_workspace_search_sources = false`
to turn this off for new turns.

Set `[wairu.darwin].recover_read_decisions = true` to preserve the native
file-read choice before the read returns. Use a positive
`repl_read_observation_bytes` or `headless_read_observation_bytes` for the
recorded surface. When only the decision survived, Darwin reopens the
original call in the same iteration and reads the current contents. A
saved result takes precedence. A completed pre-tool guard is reused.
With a configured post-tool hook, Wairu saves the bounded read result
before dispatching the hook. Resume runs an unstarted hook with its saved
input and reuses a settled hook. For an interrupted hook with a saved read
result, review it in `/recovery` or `wairu turn recovery TURN_ID` and use
the reported skip action to continue. If the result could not be retained,
review the turn before abandoning it.

On compatible llmcore builds, Darwin carries the admitted workspace and
persona guidance into reflection. Set `reflect_initial_context = false`
under `[wairu.darwin]` to omit it in new CLI turns and Darwin advice.
Hosted Darwin Swarm workers use the same setting under
`[wairu.swarm_darwin]`. Recorded turns and workers keep their admitted policy
when reopened.

New recorded Darwin turns carry recent settled prompt-and-reply pairs
from the same workspace and conversation. Matching recorded Lite
exchanges carry over when you switch to Darwin. When you return to Lite,
the recorded Darwin exchanges join the next request alongside Lite's
native history. Use `/engine lite` in a Darwin terminal, or reopen with
`wairu run --engine lite --record-turns --session SESSION_ID` for
recoverable Lite turns. Set either history limit to zero to disable
this context on new turns. Recovery keeps the original context.
`wairu turn show TURN_ID` reports source turn IDs, bytes and clipping
for recorded turns. `/export-md` includes the settled exchanges when
you reopen the conversation.

Use `/history browse` to page committed exchanges, `/history find PHRASE`
for a literal search, and `/history read TURN_ID` to inspect one source.
`/history older TURN_ID [PHRASE]` continues from the cursor in a previous
page. The local CLI returns the same kind of page as JSON.

```bash
wairu turn dialogue SESSION_ID "release decision"
wairu turn dialogue SESSION_ID --turn TURN_ID
wairu turn dialogue SESSION_ID "release decision" --before CURSOR
```

Recorded Lite and Darwin can also use `recall_conversation` during an
ordinary coding turn. It reads the earlier history admitted to that
turn. A search result gives its turn ID, line count and the line of a
literal match. If an exchange is clipped, the assistant can read a
specific inclusive range with `turn_id` and `lines`, such as `30-32`.
The range returns numbered text and the corresponding source selector.
If the full range exceeds the page budget, a model read returns the
complete lines that fit and a `next_line` cursor.
Use `/history read TURN_ID --lines 30-32` to inspect the same source.

The `[wairu.history]` settings `lookup`, `lookup_candidates`,
`lookup_limit` and `lookup_bytes` control availability, scan size,
page length and encoded bytes, including for exact ranges. The owner's `/history` commands
remain available when the model tool is disabled.

With `/swarm on --fork`, a recorded Lite turn can also share the
earlier Darwin exchanges already included in that turn's prompt.
Workers receive them as historical evidence alongside the native
Lite history and their independent assignments. Set
`[wairu.darwin].repl_history_fork_swarm = false` to keep future forks
to native Lite history. A resumed batch uses its saved evidence.

If another terminal finishes a turn in the conversation while Wairu
prepares your prompt, Wairu rebuilds the prompt using the newer dialogue
before sending it. `[wairu.history].admission_refresh_retries` defaults
to `1`. Set it to `0` to keep the draft in the composer and let you
resubmit it yourself. If every refresh encounters another change, the
draft also returns to an empty composer.

On installations with Semantiscan, a question with distinctive terms
can recover older exchanges outside the recent window. Include the
project name, option or setting you want to recall. `turn show` marks
each lexical match and reports its relevance, source turn and closing
sequence. Set `repl_history_recall_turns = 0` to keep recent dialogue
only. This recall runs locally and uses the same conversation scope.
For a clipped older exchange, Wairu centers the excerpt on the line
that best matches the question. Set
`[wairu.darwin].repl_history_recall_focus_line = false` to center on the
first matching term.

If the terminal stopped with a native file edit open for review,
`/resume-turn` reopens the same proposal without a model request.
Check the diff and give fresh approval. A saved denial stays in force.
If the current file yields a different preview, inspect the workspace
and abandon the saved proposal using the cursor from `/recovery`.

If the model's native file action settled before review opened,
`/resume-turn` can validate the saved action and prepare its first
preview without repeating planning or the model's choice. A settled
pre-tool hook keeps its original outcome. The review still needs your
approval before the file changes.

If a per-call Council or Swarm proposal was pending, `/resume-turn`
reopens its original review in the same conversation. An approval or
denial already saved applies to that call. A recovered Swarm or Council
review covers one launch. The commands `/swarm recover BATCH` and
`/council resume ID` apply once the launch is recorded.

When its report is sealed, `/resume-turn` continues from the original
Council or Swarm tool result. Use `/recovery` to see its pending
iteration, or `wairu turn watch TURN_ID` to follow the recorded result.
This also applies to calls made with `/council tool on ... --automatic`.
If a configured post-tool hook is still due at recovery, Wairu runs it
before continuing the turn. An interrupted hook with an unknown outcome
pauses recovery for inspection. After checking its effects, use
`/recovery skip-hook CURSOR --resume` with the cursor shown by `/recovery`.
The journal keeps the hook outcome unknown and Darwin continues from the
saved Council or Swarm result.

From a separate terminal in the same workspace, read `through_seq` from
`wairu turn show TURN_ID` and run
`wairu turn skip-hook TURN_ID --at SEQUENCE`. This records the decision.
Continue the conversation with `/resume-turn`.

To review an exact recorded Darwin proposal from another terminal,
set `repl_share_approvals = true` in the recorded profile. Start
`wairu host --socket SOCKET` in the same launch directory and
inspect the offer from that workspace. The socket directory must
be private to your user.

```bash
wairu turn review TURN_ID --socket SOCKET
wairu turn review TURN_ID --socket SOCKET --approve REVIEW_ID
wairu turn review TURN_ID --socket SOCKET --deny REVIEW_ID
```

Use the `review_id` from the displayed file diff or ordinary
local shell review. You can also attach in AVUI.

```bash
wairu turn attach TURN_ID --socket SOCKET
```

The attachment follows model attempts, approvals, effects and
verifier results. Press **Alt+R** to open the exact pending review,
then **Alt+A** to approve or **Alt+D** to deny. An inspection-only
host uses `--read-only`.
The first decision from either terminal settles the offer. If the
original terminal is gone, reopen its session and use `/resume-turn`
to consume the saved decision. The companion records approval.
The Darwin owner checks the current file revision or shell scope
before it executes. The required final verifier keeps its own
approval path. Reviews outside the shared workspace or above
`repl_shared_approval_bytes` stay in the owning terminal.

Set `repl_stream_native_decisions = true` to receive native tool
decisions over a verified stream on a supported provider route. Wairu
checks the entire stream before it saves a recoverable proposal or
opens a review. The saved turn keeps its transport setting and
`repl_stream_decision_bytes` limit after a restart. That limit defaults
to 2 MiB of visible answer and tool proposal data. An incomplete or
oversized stream keeps the recorded attempt open. Run `/recovery` and
use the displayed `/resume-turn --retry-provider-at N` to authorize a
new request under the original attempt limit.

Recorded unguarded terminal turns bind a planning or decision retry to
the original request. A resumed decision can use its saved plan and
verified file reads. `/recovery` identifies a changed or unavailable
file before another model request is sent. Restore the original file
revision to authorize the same resend, or use `/recovery pick` to close
the interrupted turn before working with current files.

The private journal can keep one pending request up to
`[wairu.darwin].repl_provider_retry_bytes`, 2 MiB by default. Set it to
zero to require a match from rebuilt input. The journal retains a
request only when it passes the credential check. Set
`repl_pin_provider_requests = false` to use the earlier behavior for
new terminal turns.

For `wairu -p ... --engine darwin --record-turn`, set
`headless_stream_decision_bytes` under `[wairu.darwin]` to a positive byte
limit. Zero keeps headless decisions buffered. Wairu restores the
turn's original limit and route on `--resume-turn`. `wairu turn show`
reports the limit and any unconfirmed attempt. To authorize a new
request for that attempt, use `wairu --resume-turn TURN --retry-provider-at N`.

New unguarded buffered headless turns also verify the original planning
and decision inputs. After an interruption they can reuse the saved plan
and resend the same decision without planning again. The private journal
keeps one vetted request up to `[wairu.darwin].headless_buffered_retry_bytes`
bytes, which defaults to 2 MiB. Set it to zero for fingerprint-only
recovery. A changed fingerprint stops the resend before dispatch. Set
`headless_pin_buffered_requests = false` to use the earlier behavior for
new buffered turns.

New streamed turns bind that authorization to the original provider
request. Wairu keeps one pending request in the private journal when it
fits `headless_stream_retry_bytes` and passes the credential check. The
default is 2 MiB. Set it to zero to use fingerprint verification with
rebuilt input only. If Wairu cannot match the original request, it stops
before calling the provider. A settled request is removed from the pending
store.

With live source checks enabled, Wairu rechecks revisions from verified
local file reads before resending a recorded unguarded buffered or
streamed decision. If a source changed, disappeared or cannot be
verified, `wairu turn recovery TURN` identifies it and the resend stops
before dispatch. Restore the original revision to resend that attempt,
or open a new turn to work from the current files.

An ordinary local `run_command` can also resume at review. The
approval shows the exact command, working directory, shell and
effective options. A saved denial stays denied. A changed working
directory or execution profile stops recovery. If the shell exit was
saved, Wairu continues from its exit code and available diagnostic
excerpt. When `/recovery` shows **Saved shell exit**, Darwin resumes
the original iteration from its settled tool result. A configured
post-tool hook must settle before this recovery point is available.
Changing output or timeout options leaves the recovered
command covered until a recorded file edit changes the workspace.
If the command was admitted and the exit is still unknown,
`/recovery` shows the effect for inspection before you continue.

When a failed local C or C++ build reports a usable source location,
Darwin receives a suggestion for a short numbered read. A relative
location from a wrapper needs a matching numbered source line in the
diagnostic. The normal read tool checks access and revision when the
model requests the range. `repl_diagnostic_context_lines` controls the
number of neighboring lines on either side, from 0 to 20.
If the output preview drops an early error, Wairu can still extract its
location from the beginning of each approved shell pipe. The per-pipe
limit `repl_diagnostic_prefix_bytes` defaults to 16 KiB. Use `0` for
preview-only diagnostics or a value up to 131,072 for a longer scan.
Wairu saves the eligible coordinates and discards the prefix bytes.
`/recovery` shows the last recorded local shell exit and any saved
locations. Open `/trace timeline` to see the exit at its original
journal entry, including after recovery. `wairu turn show TURN_ID`
includes the same most recent exit as `last_shell_exit` in JSON.

For a built-in local read, Wairu can remove a repeated launch-directory
prefix when the original path is missing and the corrected path exists
under the tool's grants. Hooks and the tool receive the corrected path.
Both settings default to `tool_argument_feedback`, which is enabled by
default. Set `repl_diagnostic_read_hints` or `repl_correct_read_prefixes`
to `false` to disable either behavior for new recorded turns. A resumed
turn keeps its opening settings.

Recorded Darwin can also correct a repeated launch-directory prefix
on a built-in local `patch_file` or `edit_file` proposal. The original
path must be missing. The corrected path must already name an
authorized regular file where the exact edit applies. The review
shows both paths and the pinned diff. The correction keeps the
normal pre-tool checks and requires your approval. If the original
path appears or the corrected preview changes, Wairu stops recovery.
Set `repl_correct_edit_prefixes = false` to keep the retry hint for new
turns. The setting defaults to `tool_argument_feedback`.

For a task whose delivery condition is a passing verifier on named
file edits, set both options in the recorded Darwin profile.

```toml
[wairu.darwin]
repl_record_turns = true
repl_finish_on_verified_edits = ["src/engine.cpp"]
```

Start Darwin with `--require-check COMMAND` or set the command with
`/verify COMMAND` before the turn. Wairu waits for approved native
edits to all named paths and asks for separate shell approval. A failed
check feeds diagnostics into the remaining turn. A passing check on
the confirmed file images completes delivery without another model call.
For a local verifier with tool hooks disabled, the supervisor records the
approved file images before execution and at exit. `/recovery` identifies
the saved job. `/resume-turn` can adopt its result and deliver the edits
offline when the current files still match the verified images. A queued
job requires those approved images before it can start.

An unconfirmed provider attempt requires
`/resume-turn --retry-provider-at NUMBER`. An unconfirmed tool hook or
an edit whose post-image changed requires inspection. The abandon cursor
in `/recovery` releases the conversation and keeps its evidence. A
finished answer and shell verdict can reopen offline with `/resume-turn`.
The optional attempt cap and wall-clock deadline cover the whole turn,
including any resumed segment.

Use `wairu turn show TURN_ID` to check the saved state. Launch with
`--trace-dir DIR` to retain captured activity and use
`wairu trace timeline --turn TURN_ID` to inspect all registered segments.

#### Resume a recorded headless Darwin turn

```sh
wairu --engine darwin --record-turn -p "Fix and verify this change" \
  --allowed-tools patch_file,run_command --require-check "python -m pytest -q"
wairu turn recovery TURN_ID
wairu --resume-turn TURN_ID --output-format jsonl
```

Resume uses the original task, route, approval policy and saved limits. A
settled edit can supply recovery context and is protected from an identical
tool invocation. New recorded Darwin turns preserve JSON argument types
in decision history on compatible llmcore versions. This keeps an integer
such as a range offset usable when Darwin copies the arguments into a
corrected call. Set `[wairu.darwin].typed_history_arguments = false` to
select the earlier history projection for new recordings. Existing turns
use the policy saved at admission.

Headless Darwin uses the native decision prompt when the request carries
function schemas. Set `[wairu.darwin].headless_native_decision_prompt = false`
to use the textual ReAct prompt on new turns. A recorded turn keeps its
preference through restart. Requests without function schemas use the
textual prompt.

Darwin preserves blank-separated numbered plans and their indented
notes on compatible llmcore versions. Set
`[wairu.darwin].markdown_plan_steps = false` to use the earlier plan
reader on new foreground turns. Recorded turns retain their admitted
reader across restarts.

On compatible llmcore versions, foreground Darwin gives the planner the
remaining action iterations after reserving any configured forced
synthesis. The planner can focus on the edits needed for a host-run
verifier. Set `[wairu.darwin].plan_action_budget = false` to omit this
guidance on new turns. Recorded turns retain their setting on resume and
calculate the allowance from the remaining segment.

Darwin's planner can use grouped source reads and revision-checked
patches when the active turn admits those tools. Set
`[wairu.darwin].plan_tool_guidance = false` to omit these hints on new
turns. Enable `[wairu.plugins.files].batch_reads` to offer grouped reads
through `read_file_ranges`.

On compatible llmcore versions, foreground Darwin asks supporting
providers for one native proposal per decision. Set
`[wairu.darwin].single_native_proposal = false` to opt out on new turns.
Recorded turns keep the setting on resume. `turn usage TURN_ID --attempts`
shows when a confirmed reply supplied multiple proposals. Its JSON output
includes `native_proposal_count` for verified native tool replies under
this policy. Each iteration can consider one proposal.

Compatible recorded Darwin turns restore source excerpts using the
limits admitted at turn creation. Set `[wairu.darwin].headless_resume_snapshot`
to tune the checkpoint window and excerpt size for new turns. Set
`[wairu.darwin].preserve_snapshot_history = false` to select the earlier
restore policy for new recordings. The active phase can still apply its
own context limit before sending a request.

`turn recovery` reads the journal and prints the next
available action. Use `--json` for the action kind and argument list. If a
recorded unguarded Darwin request disconnects before confirming a reply,
Wairu saves the failure and stops the turn. Recovery shows the diagnosis
and the attempt number to pass with `--retry-provider-at`. Plain resume
leaves the provider untouched until you authorize continuation.

Wairu saves the verifier verdict when the native shell reports its exit.
You can reopen a saved terminal answer and verdict offline even if the original process
stopped before printing them. If the process stops before the verifier's
effect boundary, resume uses the saved answer and evaluates the original
approval policy again without making a model request. The boundary is
committed before shell execution or, when configured, before the pre-tool
hook. An admitted verifier with no saved outcome requires inspection.
A saved early verifier supplies its diagnosis on resume.

Once Darwin saves the final answer, a pending local required verifier can
resume without the model credential. Use `wairu --resume-turn TURN_ID` or
`/resume-turn` in the owning recorded terminal. Wairu restores the shell
policy and reruns approval if the command had yet to be admitted. An
already queued check uses its original job. A check with an unknown exit
still requires inspection.

On a budgeted Darwin turn, resume can settle a saved provider reply's
original charge before loading provider credentials. `turn recovery` and
the terminal's `/recovery` show when the charge is settled. Restore the
original provider and credentials to continue the pending phase. Darwin
checks the rebuilt input against the saved request and applies its usual
approval policy before acting on a tool proposal.

With a recorded JSON Schema, resume can validate a saved terminal answer
locally once its required verifier has settled. A saved, budgeted schema
correction can also finish offline. Wairu verifies the correction's exact
request, original charge and saved schema. A pending model call or an
enabled moderation check still follows the configured provider path.

To review related file edits in one native call, grant `patch_files` in
the recorded headless Darwin turn's `--allowed-tools`. Include
`run_command` when you set `--require-check`. Each existing source
needs its exact revision from a workspace read. If the process stops
while installing the patch, `turn recovery` identifies the grouped
edit. Resume reports which approved images reached disk and lets Darwin
read and repair the remaining files. Set
`[wairu.darwin].headless_grouped_patches = false` to disable grouped
edits for new headless turns.

Use `[wairu.darwin].headless_resume_snapshot` to set positive limits on
saved iterations, string length, observation length and collection size.
The admitted prompt and settled answer are saved in full. The original
model-attempt cap continues across restarts. If configured, the saved cycle
deadline also counts time with the process stopped.

To inspect a recorded Darwin turn across process restarts, pass a new
`--trace-file` on each launch or resume. Add `--trace-http` to observe
HTTP exchanges. Read the saved timeline from the original workspace.

```sh
wairu trace timeline --turn TURN_ID --tree
```

The timeline discovers registered captures for you. It shows each
segment's iterations, tool calls and provider activity alongside the
turn's cumulative attempts, native effects and verifier status.
Omit `--tree` for JSON.

Darwin advertises the current persona's `tool_allow` catalog. Set the
list to `[]` for a text-only role. With `--trace-context` and
`--trace-http`, Wairu can check which allowed schemas reached a
compatible provider request without storing that request's body.

When a Darwin tool call has invalid arguments, Wairu returns declared
field requirements to the agent so it can propose a correction. An
invalid proposal is visible as a blocked call in the trace. Set
`tool_argument_feedback = false` in `[wairu.darwin]` to use generic
validation feedback.

New recorded Lite turns, including interactive runs, reserve the last
round for the verifier when both an edit and a check are required and there are
at least two rounds. Set `reserve_check_after_required_edits = false` in
`[wairu.protocol]` to let the model use all the rounds. Use
`--reserve-check-round` to request the reservation explicitly, including
on check-only turns. With a reservation, `--max-tool-rounds 4` gives the
model three ordinary rounds and one for the exact required command. If
the verifier already passed on the current work, the model can finish
without using the reservation. The
reservation and the normal approval policy are restored automatically on
resume. The `required_check` result includes `ordinary_round_limit` for
these turns. Headless JSONL and `wairu turn watch` report `check.reminder`
when Wairu requests the check.

Set `verifier_only_run_command = true` in `[wairu.protocol]` for a
reserved-check turn whose local shell is dedicated to verification. The
model can use native tools for inspection and edits. Its `run_command`
catalog lists the configured final verifier, smoke commands and shell
readiness probes. Each command still goes through its usual approval.
Wairu saves this scope with the turn and restores it on resume.

If Wairu runs out of proposal corrections during ordinary work, Lite can
use the reservation immediately to verify the candidate left on disk.
Only the exact required command is available, and it goes through the
usual approval. A passing check still records the turn's
`invalid_tool_proposal` stop. The headless exit remains 7 for that stop,
or 4 when it also invalidates a requested structured response.

Add `--check-tail-lines N` to bind 1 to 2,000 final lines per output stream
to the exact verifier. A dedicated verifier request pins both arguments.
The normal shell exit still governs the check, and `required_check` includes
the bound `output_tail_lines` value. Recovery uses the original selection.
For a failed pytest run with a terminal summary, recorded native shell
feedback also includes the reported test names and missing collection
imports. The saved result carries those details even with a one-line
preview or after the original output artifact expires.

To leave room for repairs within the same turn, configure an early check.
This applies when a new recorded Lite turn has a selected verifier and a
reserved final round, including interactive turns using `/verify reserve`.

```toml
[wairu.protocol]
max_tool_rounds = 5
check_after_rounds = 2
```

After two settled tool rounds, Wairu requests the exact verifier if its
result is missing or stale. The checkpoint uses one of the existing tool
rounds and follows normal approval rules. Wairu restores the regular tools
for repair and keeps the final reserved round for any necessary recheck.
In a new turn, a timed-out exact verifier is eligible for that recheck
after an edit or another recorded effect that may have changed the
candidate. The recheck uses the original command, timeout and approval
policy. Read-only inspection alone leaves the timeout as the last result.
Set `check_after_rounds = 0` to run the checkpoint before the first ordinary
request. The verifier is the only tool offered on that opening request,
which still carries your task and attachments.
The setting must leave room for the checkpoint, an ordinary repair round,
and final verification. A resumed turn uses its recorded setting.
`wairu turn usage ID --json` shows `check_checkpoint`, and JSONL records
`check.checkpoint` when Wairu requests the early check.

For a turn with named required edits, set `verify_when_required_edits_ready = true`
under `[wairu.protocol]` to let Wairu choose the early step. The turn needs
a selected verifier and a reserved final round. Wairu asks for the exact
check once all the named edits match the approved file revisions on disk
and there is still room to repair. It uses the existing approval policy
and retains the final round for a recheck. `wairu turn usage ID --json`
reports this early result under `required_edits_checkpoint`.

Use `check_checkpoint_command` under `[wairu.protocol]` to run a separate
smoke check at that checkpoint. For example, set it to
`"python3 scripts/check_startup.py"` while keeping the full verifier selected
with `/verify` or `--require-check`. Wairu records the early result separately
under `check_checkpoint.result`. The final verification still uses the
selected full command. Renewed profiles apply to new turns.

To run several smoke checks, configure a schedule in place of
`check_after_rounds` and `check_checkpoint_command`.

```toml
[[wairu.protocol.checkpoints]]
after_rounds = 0
command = "python3 scripts/check_startup.py"

[[wairu.protocol.checkpoints]]
after_rounds = 4
command = "python3 scripts/check_browser_play.py"
```

Put the checks in round order and leave an ordinary tool round between
checks and before the final reserve. Each smoke command must differ from
the required verifier. `wairu turn usage ID --json` shows the ordered
`checkpoints` list with a separate result for each command.

To check as soon as a component is ready, set `ready_after` on its entry.

```toml
[[wairu.protocol.checkpoints]]
ready_after = "python3 scripts/check_server_ready.py"
command = "python3 scripts/check_browser_play.py"
after_rounds = 12
```

Wairu tells the model about the readiness command on the opening request.
A recorded passing result from that exact standalone `run_command` can
bring the next scheduled check forward. The command uses normal approvals.
If there is no passing result in the preceding ordinary tool round, Wairu
can still request the smoke check at the round deadline. The schedule keeps
its order and the reserved final verifier. `checkpoints` and JSONL expose the
actual step, deadline and readiness result cursor when readiness triggered
the check. Resume uses the original schedule and its admitted check step.

Use `ready_files` when a checkpoint can run as soon as its inputs exist.

```toml
[[wairu.protocol.checkpoints]]
ready_files = ["build/chess-engine", "perft-command.json"]
command = "python3 scripts/check_engine.py"
after_rounds = 8
```

List one to eight regular files relative to the workspace. Wairu checks
at turn opening and after settled tool rounds. A missing file, symlink,
or unsupported observation leaves the deadline in effect. Choose one
readiness option for each checkpoint. The exact checkpoint command still
goes through the normal approval path.

Use `ready_edits = true` with `--require-edit` to trigger a checkpoint
when all required paths have accepted native edits and the files still
match those edits. Set `ready_edits` to a list of required paths to
check one component while edits to other required paths are pending.
Existing files alone do not trigger the check. The
checkpoint uses the recorded edit receipts, so an interrupted turn can
reopen the same check and keep the reserved final verifier.

```toml
[[wairu.protocol.checkpoints]]
ready_edits = true
require_ready = true
command = "python3 -m pytest -q tests/test_api.py"
after_rounds = 10
```

Add `require_ready = true` to a readiness option when running the
check before its inputs are ready would be unhelpful. Wairu keeps working
past `after_rounds` and requests the first pending check once its readiness
evidence is available. Supply `after_rounds` as a target for schedule order
and reporting. If readiness never arrives in time for a repair round, the
final verifier retains its reserved slot. `wairu turn usage ID --json`
reports `require_ready` and the evidence from any admitted check.

For an edit-triggered checkpoint, `local_verifier_fallback` can offer
the enrolled smoke command through normal approval after a settled model
reply omits the call or submits an invalid one. The next edit round uses
the recorded smoke result. An unconfirmed reply leaves the request open.

Set `independent = true` for a checkpoint with its own prerequisites. For
example, an engine check can use `ready_files` for the engine binary and
run while a browser check is still waiting. Wairu checks the first pending entry, then
considers later independent entries in schedule order. Usage and trace
events show which checks ran under the independent setting.

#### Repair a headless turn after its verifier fails

```sh
wairu turn repair TURN_ID --plan
wairu turn repair TURN_ID --output-format jsonl
```

Use the same workspace and profile as the failed turn. Repair starts a
new recorded Lite turn from a completed standalone Lite turn with a
settled failed or timed-out required verifier. An ordinary `--require-check`
turn is eligible when it recorded the necessary tool and route evidence.
The repair carries the original task, the verifier result and bounded,
redacted diagnostics. Wairu uses the saved direct route or checks that
the buffered replies all came from one recorded provider destination.
It verifies the destination again before starting the repair.

When the original scope admits the built-in `read_file`, a full-scope
repair returns the exact byte revision with complete editable text.
The editor can use that value as `expected_revision`. Incomplete reads
direct the model to bounded `read_file_lines` pages. Set
`[wairu.protocol].repair_revisioned_reads = false` to keep plain read
feedback in new repairs. Resumed repairs use their recorded setting.

Wairu keeps the original tool scope when present. For an opening without
an explicit scope, it keeps the local file tools and verifier available
in the settled requests. The repair inherits the approval policy and
exact verifier. Individual approvals belong to their own turn. The
opening identifies the source turn and verifier receipt. Run the same
`turn repair` command to reopen its saved attempt after interruption.
This includes the default one-attempt repair. You can also reopen the
child directly with `--resume-turn CHILD_ID`.

Add `--require-edit PATH` to require a settled native edit in the repair
alongside any outstanding paths from the original turn. Repeat the option
for multiple paths. The inherited editor and approval rules still apply.
Set `[wairu.protocol].last_required_edit_source_bytes = 4096` to reserve
the last ordinary action when exactly one named edit is missing and the
turn already read complete numbered lines or a revision-bearing whole
file from that path. Wairu offers
one revision-bound `patch_file` and keeps the reserved verifier. Zero
keeps normal tool selection. `--plan` shows the admitted setting.

Set `[wairu.protocol].last_required_edit_group_limit = 2` to extend
that reservation to two missing paths. The limit accepts 1 to 16 and
defaults to one. All missing paths must have usable saved numbered
source or complete revision-bearing reads. The active tool scope must
already admit `patch_files`.
In a scoped headless launch, include `edit_file` to supply the native
editor that backs `patch_files`. The source budget is shared across the
files. The group receives one approval and the original verifier.
The copied rows are sent only with the grouped edit request by default.
Set `[wairu.protocol].last_required_edit_group_request_local = false`
to include those excerpts in subsequent requests as conversation history.
Set `[wairu.protocol].last_required_edit_whole_file_reads = false` to
use numbered reads alone as evidence for the reservation.

Set `[wairu.protocol].last_required_edit_refresh_bytes = 1048576` to
allow one source refresh before the reserved model request. The budget
is shared across changed named files. Zero disables
refresh. Wairu uses the same reader and file grants and reviews a patch
against the new revisions. `wairu turn watch TURN_ID` shows the refresh.

When the last-round policy allows an argument correction, a reserved
group keeps the same files and revisions for that correction. Set
`[wairu.protocol].last_required_edit_group_retry = false` to use the
ordinary correction catalog for new turns.

Use `--focus` after a repeated failure to narrow the repair to one
previously edited file. For complete pytest reports with the same
recorded failed cases, a change confined to the elapsed time in the
terminal summary counts as the same failure. The plan reports that basis
as `pytest_elapsed_only`. The saved verifier output remains available.

Post-edit verification runs the exact required verifier after a settled
edit while there is still time to correct it. Focused repair enables
this by default with at least five tool rounds, including its opening
read. When an early check fails and no later effect changes the candidate, the
last ordinary round offers only the editor for the admitted file. Wairu
uses complete saved reads and approved edits to reconstruct current
source when both revisions can be verified. The source projection
defaults to 4 KiB. Set `[wairu.protocol].repair_correction_source_bytes = 0`
to supply revision evidence alone. A rejected out-of-catalog tool proposal
can get one additional model reply with the same editor and evidence.
Set `[wairu.protocol].repair_retry_correction_proposal = false` to disable
that retry. Wairu verifies any correction in the final reserved round. Set
`[wairu.protocol].repair_reserve_correction = false` to keep the full
focused tool set in the last ordinary round. Set
`[wairu.protocol].repair_verify_after_edit = false`
to opt out or set it to `true` to enable early verification for ordinary
repairs with at least four tool rounds. `repair_edit_check_limit` caps
early checks and defaults to two. The verifier keeps its recorded
timeout and approval policy. `turn repair --plan` shows the latest
eligible checkpoint round and whether the correction is reserved. Resume
uses the saved policy. A current passing result can finish the turn.

If a repair also fails, use its new turn ID for the next repair. Wairu
uses the first task in the chain, the latest failure details, and any
comparable test counts from the preceding verifier. `--plan` shows
`task_turn_id` for the original task and `source` for the immediate
failed turn.

Use `--instruction` to add guidance for that attempt and `--max-tool-rounds` to
change the round cap. `--diagnostic-bytes` controls the excerpt taken
from each retained verifier stream. Zero carries the structured
diagnostics alone. `--plan` reads the same evidence
without contacting a provider or opening a turn.

If a repair edited one file and its verifier returned the same saved
failure, the next repair can focus on that file while its verified
postimage is current. The focused request offers the numbered reader,
one already permitted editor, and the exact verifier. The opening round
reads source and requirements within the usual workspace access. Later
edits are scoped to the identified file. The repair needs at least three
tool rounds to leave time for the read, edit, and verifier. `--plan` shows
`headless_repair_focus` and `focused_tools` when that policy applies.
Use `--focus` to opt in for one repair with eligible evidence or set
`[wairu.protocol].repair_focus_unchanged_failure = true` for the profile.
`--full-scope` selects the original catalog for that repair.
Focused Python repairs can add revision-bound caller excerpts to their
opening prompt when the saved scope explicitly permits `grep` and
`read_file_lines`. `--plan` shows the excerpts and their source revisions.
The notes distinguish generator expressions so the repair can preserve
single-pass inputs. Set `[wairu.protocol].repair_caller_search_seconds`
to change the local discovery budget, or to `0` to skip caller discovery.

Recorded Python verifier failures can include workspace-relative source
locations, exception types, and an identifier such as a missing
attribute. These observations are available in JSONL tool results and
remain in repair plans at `--diagnostic-bytes 0`. `[wairu.protocol].python_verifier_sites`
can disable this capture for new turns.

Repairs use the configured headless compaction watermarks. Without one,
they use a 32 KiB estimated message watermark with four recent messages.
`[wairu.compaction].repair_history_bytes` changes this fallback. Set it
to `0` to disable the fallback and use `keep_recent` to change the retained
suffix. `--plan` reports the effective `headless_compaction` policy. The
watermark triggers compaction of settled history. The current native
tool result and original task can still require a larger request.

Repair uses the best comparable pytest result in its recorded chain as
a reference. When the exact verifier reports more failures on the same
total of completed cases, Wairu highlights the regression and any
verified edits made in the current turn since the reference. That
guidance stays active until another required check settles. When both
pytest summaries identify every failed case, Wairu also reports newly
failed IDs and earlier IDs absent from the current failure list. A
changed set can trigger guidance even with the same number of failures.
Set `[wairu.protocol].pytest_verifier_cases = false` to stop collecting
case IDs on new required checks. `wairu turn recovery TURN_ID` shows the
comparison, and JSONL tool results carry its journal coordinates. Set
`[wairu.protocol].repair_regression_feedback = false` for new repairs
to disable it.

From the same workspace, preview restoration of the files tracked by a
recorded repair.

```bash
wairu turn restore-repair TURN_ID
wairu turn restore-repair TURN_ID --apply DIGEST
```

Copy the digest from the preview after reviewing the reverse diff.
Wairu checks the current bytes and modes and stops when a tracked file
has changed independently. Reuse the same digest after an interruption.
The ordinary `/undo` can reverse a completed restoration. Run the exact
verifier on the restored workspace before drawing conclusions about its
current test result. Use `--json` for the reference and file states.

In a reserved Lite turn with `--require-edit`, Wairu switches to a
tools-disabled summary once all required paths have edits and the final
verifier passes on that work. Wairu saves the decision for the turn, so a
restart after the recorded pass can proceed directly to the summary.
The `check.finish` event and `check_finish` usage field link that request to
the passing shell result. Early smoke checks, failed checks and superseded
results leave the repair path available.

If a tracked file changed after the passing exit and ordinary editing
rounds are still available, Wairu keeps the editing tools available.
It gives the model the original shell result and the affected paths.
A repair and a new check each follow the original approval policy.
JSONL and the trace timeline link the `check.repair_needed` event to the
original shell result and report the number of affected paths.

Set `finish_after_check = false` under `[wairu.protocol]` if more work
should be possible after verification. This is the default for reserved
turns without required edits. Set it to `true` to finish those turns on a
current pass too. Wairu still rechecks the approved file revisions
before the next ordinary tool request when automatic finish is disabled
or when the turn has no verifier reservation.

In a recorded headless turn with this setting, an apparent final answer
can trigger the exact verifier once while an ordinary round still remains
for repairs. The usual shell approval applies. A pass goes to the final
summary. A failed check returns its output to the model with the ordinary
tools available. The final reserved round remains available for a fresh
check after the repair. The JSONL checkpoint includes
`before_completion: true` and survives a restart at the same turn cursor.

### Require a JSON Schema for the answer

```sh
wairu --engine lite --response-schema ./report.schema.json \
  --output-format jsonl --record-turn -p "Summarize the review findings"
```

Use a local JSON Schema Draft 2020-12 document. Wairu checks the schema before
provider dispatch. Document-local references are supported. The Lite loop
validates the final answer as one JSON value. If it fails, Wairu gives the
model one correction step with the finished work in context and no tools.
Recorded and budgeted runs use their existing provider and spending policy
for that step.

Set `headless_native_response_repair = true` under `[wairu.protocol]` to send
the object schema with that tool-free correction on a capable direct route.
The default is false. A recorded correction pins its chosen format before
dispatch. JSONL identifies it with `format: json_schema` on
`response.repair_requested`. Local validation governs the final result.

Headless `--engine darwin` accepts the same schema file and result fields.
Darwin carries the schema into its decisions and validates its final answer
after the work and any required check settle. One bounded correction can use
the saved tool results on the selected route. It shares Darwin's configured
model-attempt allowance and deadline. Add `--record-turn` to resume with
the original schema and correction request after interruption.

On success, plain text mode prints the JSON value. The JSON and JSONL result
objects also contain `structured_response` and `response_validation`.
If the correction still fails, exit code 4 means `invalid_response`. JSON
and JSONL report a validation reason and the number of correction steps.
Tool outcomes retain their own status.

In a recorded turn, a verified provider output cutoff uses the same
single correction step with a request for compact JSON. If that step
also hits its output limit, exit code 4 carries
`response_validation.reason: output_limit` and `output_truncated: true`.
Wairu withholds the partial value even when it parses and matches the schema.

Resume a recorded run with its saved schema and the original approval flags.
You can omit `--response-schema` on resume, even if the file has moved. If you
provide the file, its canonical schema digest must match the recorded one.

For an interactive Lite session, use `wairu run --record-turns --response-schema
./report.schema.json`. For Darwin, enable `repl_record_turns = true` under
`[wairu.darwin]` and use `wairu run --engine darwin --response-schema
./report.schema.json`. In AVUI or the classic terminal, `/schema FILE` selects a
schema for new turns, `/schema` shows the current selection, and `/schema off`
clears it. A recorded turn uses its original schema and correction after a
restart, even if the schema file has moved. Reopen the owning Darwin session
with `wairu run --engine darwin --session SESSION_ID`, then use `/resume-turn`.

Set `interactive_native_response_repair = true` under `[wairu.protocol]`
to use native JSON Schema for the correction of a recorded Lite or Darwin turn
on a capable direct route. This applies when the terminal, ACP client
or attached companion submits an object schema. Recovery uses the
format saved for that correction. `wairu turn show` reports
`response_repair_format` when the correction uses native decoding.

Companion clients can include a JSON Schema document in the `response_schema`
field of `turn.submit` when the host advertises `response_schema: 1`. The
submission receipt includes `response_schema_sha256`. The admitted turn
retains the same schema on reconnect. Read `response_validation` on the
`turn.closed` transcript record. On success its text is canonical JSON,
available in byte ranges through `session.transcript.text` for large answers.
The Python client can return the typed value with
`await client.read_structured_response(turn_id, closed_record["seq"])`.
Pass `expected_schema_sha256` from the submission receipt to check the
schema binding. A valid JSON null appears as `structured_response=None`.
A validation failure returns only `response_validation`.
For a Darwin turn, pass its closing sequence from `wairu turn show TURN_ID`
to the same client method.

ACP clients can set `_meta["wairu.dev/responseSchema"]` on a fresh
`session/prompt`. The capability is advertised in `initialize`. A settled
prompt returns `_meta["wairu.dev/responseValidation"]` and sends the validated
JSON or the validation failure as an assistant message. `resume` uses the
schema already saved with the turn.

## Clients and companion hosts

### Attach a companion client to a recorded turn

Launch `wairu host` in the same workspace as a recorded turn. The process
accepts one JSON request per line on stdin and writes its reply on stdout.
Use `--read-only` to inspect the workspace and pending proposals with
approval and stop methods disabled.

This read-only client pages through the latest recorded transcript.
Persist `next_after` after processing each page and pass it as `after_seq`
when reconnecting. Starting at the snapshot tail would skip existing work.

```python
import asyncio
from pathlib import Path

from wairu.host.client import connect_host


async def inspect():
    async with connect_host(Path.cwd(), read_only=True) as host:
        latest = (await host.call("session.list", limit=1))["streams"]
        if latest:
            turn_id = latest[0]["id"]
            async for page in host.transcript_pages(turn_id, limit=10):
                print(turn_id, page["next_after"], page["turn_state"], len(page["records"]))


asyncio.run(inspect())
```

Use `interaction.read` to view a pending tool call, including its original
arguments and file diff if present. To answer through a control connection,
send `interaction.decide` with its `turn_id`, `request_id`,
`arguments_sha256`, `through_seq` as `at`, and the boolean `approved`.
If a reply is lost, reconnect and replay the same decision or inspect the
request. The recorded terminal proceeds from the original decision receipt.

`swarm.tree` accepts any batch ID in the review tree. To stop one member,
send `swarm.stop` with the exact `batch_id`, original one-based `member`
ordinal and observed `generation`. Follow the settlement with
`swarm.read` using the last observed cursor for that batch.

### Run Wairu in an ACP editor

The pinned preview in `/av/venvs/wairu` includes ACP. For other installs, use
Wairu’s `acp` extra. Register `/av/venvs/wairu/bin/wairu acp` as a local stdio
agent. Pass `--workspace /path/to/project` to bind the process to that
workspace. Wairu selects the model, tool catalog and
hooks from its own config, which you can select with `--config` before `acp`.

For example, add this entry to Zed's `agent_servers` settings and select
**Wairu** in the new-thread menu.

```json
{
  "agent_servers": {
    "Wairu": {
      "type": "custom",
      "command": "/absolute/path/to/wairu",
      "args": ["acp", "--workspace", "/absolute/path/to/project"]
    }
  }
}
```

The ACP v1 profile accepts text, inline images and resource context in recorded
Lite. It streams visible text, presents tool status and asks for one-time
permission with the native proposal. MCP calls that report progress update the
running tool entry with the current count and optional total. For targeted file
edits, Wairu compares the editor's current text
with the approved disk revision before starting the effect. Save or
reconcile an unsaved conflicting buffer before retrying. This check requires
the editor's `fs.readTextFile` capability. Wairu uses its local revision-checked
file tools for writes. For `patch_files`, one permission shows every affected
path. A conflict in any buffer stops the whole patch before installation.

Reopening an existing recorded session replays its committed history. If the
old process left a turn pending, send `resume` in that session. An unanswered
approval reopens the same request and diff. A recorded approval carries over,
and a compatible editor still checks its active buffer before writing. Cancel
uses the same durable stop and archive as the attached terminal. [Zed external agent configuration](https://zed.dev/docs/ai/external-agents#custom-agents)

#### Attach screenshots from an ACP editor

Choose a Wairu profile with a direct model that supports vision and attach
an image in the editor's prompt. Wairu accepts PNG, JPEG, GIF and WebP, up to
eight images and 10 MiB of decoded image data per prompt. Add text to say
what to inspect. An image-only prompt asks the model to describe the image.
Send ACP commands in their own prompts. [ACP image blocks](https://agentclientprotocol.com/protocol/v1/content#image-content)

The image block must carry base64 data. Any source URI is ignored. Recorded
Lite treats the images as required model input and retains their bytes in the
private journal for recovery. After reopening a pending turn, send `resume`
without reattaching the images. The editor's saved transcript replay shows
the prompt text. If the configured route lacks vision support, choose a
compatible Wairu profile before sending the attachment.

#### Mention files and attach editor text

Use the editor's file mention or attachment control to send a resource link
or an embedded text snapshot. Wairu resolves local file links within the
workspace and includes their paths and any URI fragments. Other resource links
carry their supplied URI. Wairu keeps each reference in its original position
among the prompt's text blocks. A linked resource is opened only through the
usual tools and permissions.
[ACP resource blocks](https://agentclientprotocol.com/protocol/v1/content#embedded-resource)

An embedded text snapshot uses the exact text the editor supplies, including
unsaved changes. Wairu records it with the original model input and reuses it
on recovery. The saved display transcript shows the prompt caption. Text and
rendered resource context share the 32 KiB ACP prompt limit. Use a resource
link for a larger file, or attach the relevant selection. Embedded PNG,
JPEG, GIF and WebP data uses the vision route and image limits above.

#### Recover an unanswered model request

Reopen the original editor session and enter `resume` to check for a saved
reply. If the model request remains unsettled, the editor displays its step,
journal sequence and, when the input is pinned, an exact resend command. Enter
`recovery` to refresh the available coordinates. Use `retry-provider TURN_ID
CURSOR` to authorize one resend, then enter `resume` to continue the same turn.
The earlier request may have incurred usage charges. Wairu verifies the
recorded input and reuses settled tool results on recovery.

#### Archive an interrupted turn from the editor

Enter `archive-review` in the original editor session to see the recorded
pre-turn message count and any unconfirmed operations. Enter the displayed
`archive TURN_ID CURSOR` command to verify and bind that prefix. The next
prompt uses the verified conversation. Workspace edits and command effects
stay in place, and the original interrupted turn stays in the journal.

If the archive is interrupted after reserving its fork, reload the editor
session and repeat the command with the original review cursor.

#### Run a prompt queued by a companion

Enable `accept_attached_prompts = true` under `[wairu.protocol]` in the editor's
Wairu profile. Once the editor conversation has a settled turn, use the
[companion host](#share-a-companion-host-between-local-clients)
to queue its next prompt. Reopen the same editor session to see the reserved
turn ID, or look for the advisory in an editor that supports ACP notices.
Enter `resume TURN_ID` in the composer to run exactly that prompt. Bare
`resume` continues an interrupted turn first, then a ready background answer,
then a companion prompt. Sending an ordinary editor draft first supersedes
the companion prompt at that conversation position.

While the editor is running a turn under that profile, use `/steer TEXT` in
the attached terminal to send a correction to the next native model step.
Delivered corrections appear as **Steer** messages when the turn closes. On
reopen, the editor replays them before the saved reply in the original turn.

#### Inspect an editor turn across reconnects

Create a private capture directory and add `--trace-dir /absolute/path/to/traces`
to the editor's Wairu launch arguments. Each recorded prompt or recovery writes
its own private file. ACP clients can read its basename in the prompt response's
`_meta["wairu.dev/trace"].file`. You can also locate the captures by their common
turn ID prefix in the configured directory.

From the original workspace, inspect one capture or join both sides of a restart.

```sh
wairu trace show /absolute/path/to/traces/first.jsonl --tree
wairu trace timeline /absolute/path/to/traces/first.jsonl /absolute/path/to/traces/resumed.jsonl --tree
```

The timeline shows when an edit was offered and acknowledged, when a recorded
question resolved, and when cancellation committed. Extra capture modes use
`--trace-context`, `--trace-workers`, `--trace-http` or `--trace-http-bodies MINUTES`
at launch. For sharing, use `wairu trace export FILE --profile shareable --output NEW_FILE`.

#### Hand approved file edits to the editor

Add `--edit-handoff` to the `wairu acp` launch arguments. First approve the
proposed diff. In the manual handoff, apply it in the editor, save the exact
reviewed file, and choose **Verify saved edit**.
Wairu verifies the saved bytes against both the editor buffer and the
workspace file before reporting success to the model.

If the buffer or file differs, keep your draft and reconcile the change.
Send `resume` to reopen the same handoff, or choose **Skip this edit** to
let the turn continue without an acknowledgment. Reconnects use the original
diff and tool identity. The edit belongs to the editor's undo history.

Use an editor that advertises ACP file reads and a profile without pre-tool
or post-tool hooks. The mode covers the native `patch_file`, `edit_file`
and `write_file` tools. A `patch_files` handoff shows one diff and every
affected path, including both ends of moves. Apply and save the whole patch,
then choose **Verify saved patch**. Wairu checks every buffer and saved file,
including intended absences and permission bits. For a removal, the editor's
file-read response needs to report the path as missing. After an incomplete
save or a reconnect, `resume` reopens the same reviewed patch. Shell commands
still use their own approval flow.

#### Apply reviewed edits with ACP version checks

An editor that implements Wairu's versioned edit extension can apply an edit
after the original approval. It compares the current editor and disk revisions
with the approved input while it applies the change. If a buffer changes before
apply, the editor can return a revision conflict and keep the draft. Wairu checks
the saved post-images before continuing with model feedback. Enable this flow
with `--edit-handoff`. Editors without the extension use the manual handoff.
[ACP capability extensions](https://agentclientprotocol.com/protocol/v1/extensibility)

For editor integrators, advertise `"wairu.dev/versionedEdit": 1` in
`clientCapabilities._meta` and enable `fs.readTextFile`. Wairu echoes the
version in `agentCapabilities._meta`. The agent sends the following extension
request for an approved native file edit or grouped patch.

```json
{
  "method": "_wairu.dev/applyReviewedEdit",
  "params": {
    "sessionId": "the ACP session ID",
    "requestId": "the original approval request ID",
    "toolCallId": "the reviewed ACP tool call ID",
    "files": [
      {
        "path": "/absolute/workspace/path.py",
        "before": "sha256:approved_input_digest",
        "after": "sha256:approved_output_digest",
        "text": "exact replacement text"
      }
    ]
  }
}
```

Revisions identify the exact UTF-8 bytes, including line endings and the final
newline. `absent` identifies a missing file. A `null` replacement text requests
an approved removal. A grouped manifest also carries `mode` and, where
applicable, `post_mode` or `move_to`. A move supplies both its destination
and source. Check paths, file modes, buffer revisions and replacement digests
at the commit boundary. Check all members before updating the group and apply
them in one editor transaction so a conflict cannot install a partial patch.

Return `requestId` and an `outcome` of `applied` after saving, `already_applied`
for a previously committed identical request, or `conflict` when the comparison
prevents the transaction. Bind the result to the session, request ID and exact
manifest. Preserve the committed result for repeat requests. After a disconnect,
`resume` uses the original request and replacement text. Pending versioned
edits require a compatible editor to resume. The replacement text is retained
in the private turn journal. Requests over 4 MiB of JSON-encoded replacement
text and edits inside coding programs use the manual handoff.

#### Answer a recorded question from the editor

Enable blocking questions in the Wairu profile.

```toml
[wairu.protocol]
interactive_questions = true
tool_loop = "coding"
```

An editor that advertises ACP form elicitation can show choices, multiple
selections and free text. After reconnecting, load the same session and send
`resume` to reopen the pending form.

When the editor falls back to text, Wairu displays the question and the
exact answer command in the conversation. Use its displayed ID and choice
IDs. For example, if the editor showed `58a2f746a96e` and the choice `brief`,
enter this as one prompt.

```text
answer 58a2f746a96e {"choice_id":"brief"}
```

The displayed command for a grouped question includes one entry per item.
Wairu sends the answer through the original tool call and continues the
recorded turn. Send `cancel` followed by the displayed ID to stop that turn.
A second client can also answer through the shared workspace host.

#### Answer a background question from the editor

Set `background_questions = true` in the same protocol section. Wairu can
finish the current turn while the answer window remains open. The editor
shows background questions after the origin turn and when you reopen the
conversation. Send `questions` to refresh the list. Send `question` to review
the only open form or paste the displayed `question TURN_ID/QUESTION_ID@REVISION`
command to select a specific one.

Copy the displayed **Next page** command to browse more open windows. That
command can reopen the same page range after reconnecting to the conversation.
Send `questions TURN_ID` to browse one origin turn or `questions` to
refresh the conversation list.

Review opens a form in editors that advertise elicitation. For a text reply,
use the displayed `answer TURN_ID/QUESTION_ID@REVISION JSON_ANSWER` template.
Use `questions` again if a foreground question has moved to its background
window and the address has changed.

An accepted late answer reserves one follow-up. The editor runs it in the
same prompt when the conversation is idle and the answer is first in the
queue. If another client answered or the follow-up stayed queued, send
`resume` to run it when ready. A normal prompt can finish first. After a
disconnect, `resume` either runs the queued answer or reopens its already
admitted turn. An editor that advertises session notices can show a brief
notification when a late answer becomes runnable.

### Answer a background question in your AVUI terminal

Run the recorded Lite terminal with `--tui-backend avui`. Set
`background_questions = true` in `[wairu.protocol]` and use
`tool_loop = "coding"`.

Press **F8** to open the inbox, even if you have a draft in the chat composer.
With an empty composer you can also enter `/questions`. Choose a question
with the arrow keys and Enter. Use the displayed form commands to record
choices or text, then enter `/submit FORM`. **Next page**, **Previous
page**, and **Refresh questions** help you find an open window.

Press **F8** again to return to chat. Wairu runs an accepted late answer
after the chat draft and active turn settle. Use `/withdraw FORM` from
an open background form to close that window. Each form command uses the ID
shown in the review.

### Share a companion host between local clients

On Linux, run this from the original workspace and keep the process running
while other local clients attach. Use the same socket path to restart the
host after a crash.

```sh
wairu_host_dir=$(mktemp -d /tmp/wairu-host-XXXXXXXX)
printf '%s\n' "$wairu_host_dir/host.sock"
wairu host --socket "$wairu_host_dir/host.sock"
```

From another terminal in the same workspace, attach AVUI to any recorded batch
on that host.

```sh
wairu swarm attach BATCH_ID --socket /path/to/host.sock
```

Use the socket path printed by the first terminal.
Wairu's host and built-in clients can use a socket inside a deeply nested
private directory when Linux exposes `/proc/self/fd`. Use a short filename
such as `host.sock`. On systems without that descriptor directory, use a
shorter socket path.
The inspector keeps its selected worker and draft during reconnect. It
verifies the current roster before it enables controls. For steering, retry
and wake, resubmitting the same retained draft after a lost reply reuses its
command ID. The listener's `--read-only` option applies to the inspector too.

Attach to a specific recorded coding turn from another terminal in the same
workspace. `wairu turn list` gives the turn ID from the owner's environment.

```sh
wairu turn attach TURN_ID --socket /path/to/host.sock
```

The transcript follows committed prompts, approval decisions, tool outcomes
and the saved final response. It opens on the latest 100 committed events with
current hosts. Enter `/history` to browse a captured transcript. Use `]` for
older pages, `[` for newer pages, and Esc to return to the live view. Pending
approvals stay available even when the original request is on an older page.
In history, scroll a saved prompt or reply to the top and press Enter to open
its complete text. From the composer, `/text SEQUENCE` opens the same reader.
Use `/text POSITION` in a conversation attachment. In the reader, `]` and `[` move
through the entry's text and Esc returns to the previous view.
Failed tool entries link to `/tools receipt SEQUENCE`, or to the transcript
position in a conversation attachment. The receipt includes the proposal,
approval and effect cursors when available. Add `--output` to read a redacted
page. The same lookup works from a separate CLI with the full turn ID.

```sh
wairu turn receipt TURN_ID SEQUENCE --socket /path/to/host.sock --output
```

On Linux socket hosts, an MCP tool's latest numeric progress appears above the
composer while the call runs.
Use `/review` for the only pending approval, or
`/review SEQUENCE` to choose one. After reading the arguments and any patch
preview, enter `/allow SEQUENCE` or `/deny SEQUENCE`. A read-only host permits
review and refuses decisions. If the decision reply is lost, the terminal
reconnects to check the result. It shows a committed choice or retries once
when the exact reviewed request is still pending. If the check cannot complete,
repeat the same command after reconnecting. The original coordinator executes
approved work. Resume an interactive owner that exits with
`wairu run --resume-turn TURN_ID` from its original environment. Press Ctrl+Q
to close the observer.

For a recorded headless turn, attach by its exact turn ID. Enter `/pause` to
let active work settle and stop before the next admission. The observer shows
the committed pause and follows the turn when you run
`wairu --resume-turn TURN_ID` with the original profile and flags. If the
listener drops the reply, press Enter after reconnecting to retry the saved
`/pause` command. `/cancel` stops
the headless turn. With `--allow-steering`, `/steer TEXT` also works while
paused. The attached terminal can review tools admitted with `--review-tools`
and answer requests admitted with `--allow-questions`. A read-only host shows
the transcript, pause state, review requests and questions.

Enter `/artifacts` in the attached terminal to browse settled shell output
for the anchor turn, or `/artifacts TURN_ID` to inspect a different recorded
turn in the host's workspace. Esc returns to the transcript.

To keep watching later recorded turns in the same conversation, add
`--conversation`. Use any of that conversation's recorded interactive turn
IDs, including one that has been archived.

```sh
wairu turn attach TURN_ID --socket /path/to/host.sock --conversation
```

In this view, `/review`, `/allow` and `/deny` use the position shown next to
the pending approval. A position spans the conversation even when individual
turn sequences start again at one. The observer keeps following after the
current turn settles.

To send prompts from that conversation view, use a writable host and enable
prompt acceptance in the owner's profile.

```toml
[wairu.protocol]
accept_attached_prompts = true
```

Open the original session with
`wairu run --session SESSION --record-turns --engine lite --tui-backend avui`.
In the attached terminal, type the prompt and press Enter when the conversation
is settled. Use `/send TEXT` to send text that begins with a slash. The owner
uses its normal model, tools, budget and approval policy. A draft in the
owner's composer takes priority. If that draft becomes a turn, any prompt
queued against the previous position is superseded.

If a reply is lost, reconnect and resend the unchanged draft. That checks the
original receipt and reserved turn ID. A prompt that was queued before the
owner exited is still available when the same session reopens. Once the owner
admits the prompt, use its recorded turn ID for normal recovery.

For a conversation with recorded Darwin history, add `--include-darwin`
to the attachment. An opted-in recorded Lite or Darwin owner can admit
the prompt from that mixed view. For a Darwin owner, set
`repl_record_turns = true` in `[wairu.darwin]` or open a guarded recorded
Darwin session. The mixed view uses the full conversation position. A
read-only replacement listener can confirm an already queued or admitted
prompt when you repeat the original draft.

On a writable host, `/cancel` in either attached view requests a stop for the
last inspected recorded turn and sequence. If the turn changes before the host
receives the request, inspect the updated conversation and try again. If the
reply is lost, repeat `/cancel` after reconnecting to check the original
receipt. An interactive owner stops the running work and archives the turn using the
verified earlier conversation. Completed edits stay in the worktree. Any
unconfirmed request or effect stays visible in `wairu turn show TURN_ID`.
If the owner exits before the archive finishes, use
`wairu run --resume-turn TURN_ID` to complete cancellation recovery.

With attached prompt acceptance enabled, Ctrl+S or `/steer TEXT` sends a correction to
an active recorded Lite turn in either attached view. Use a writable host and
a native session that supports recorded model input and completion receipts.
The owner reads corrections in order at the next model step. This preserves
the request already sent and any approval currently displayed. If the current
reply ends at a natural stop, a queued correction can prompt another model
step in the same turn. Use the regular composer after the turn closes.

The terminal displays whether the latest correction is queued, included in an
admitted request, or delivered. Delivered means that Wairu settled the model
step that carried it. An interrupted turn can leave delivery unconfirmed.
When a turn closes, attached transcripts show its delivered corrections
before the saved reply. They reappear when you attach to that history later.
Repeat the exact `/steer` command if its reply is lost. Each turn accepts up
to eight corrections of up to 4,096 UTF-8 bytes each. From Python, get the
exact turn ID and sequence with `cancellation_target`, submit with `steer_turn`,
and read the receipt with `turn_steering`.

To steer a recorded Darwin turn from another terminal, set
`[wairu.darwin].repl_shared_steering = true` before opening the turn. Attach
to its full ID on a writable host. **Ctrl+S steer** appears when the view
has caught up to the current journal sequence. If the reply is lost,
reconnect and submit the unchanged correction to recover its receipt.
Python clients can obtain the current sequence and `steering_enabled` from
`darwin_activity` before calling `steer_turn`.

Use `/recovery` in an attached terminal to inspect the pending turn and its
current journal cursor. On a writable host, enter the displayed
`/retry-provider CURSOR` to authorize a resend. Resume from the original owner
client afterward. If the host reply is lost, the terminal checks for the
receipt at the same cursor before asking you to retry. The Python companion
exposes `provider_recovery` and `authorize_provider_retry` for the same actions.

For a recorded Darwin turn, set `[wairu.darwin].repl_shared_provider_retry = true`
before opening it to grant the same control to a writable companion. While the
owner is offline, attach to the turn and use `/recovery` to inspect the
unconfirmed attempt. `/retry-provider CURSOR` saves authorization at the
reviewed sequence. Use `/resume-turn` in the original AVUI terminal or `/resume`
in the original ACP session. Wairu checks the rebuilt model input against the
saved fingerprint before sending it. The resend uses the saved provider settings
and remaining attempt allowance. You can also inspect and authorize it locally
with `wairu turn recovery TURN_ID` and `wairu turn retry-provider TURN_ID --at CURSOR`.

To pause a recorded Darwin turn from a writable companion, set
`[wairu.darwin].repl_shared_pause = true` before opening the turn.
Attach to its full ID and use **Ctrl+C** or `/pause`. The request uses the
current journal position and preserves the turn, including any pending review
or unconfirmed effect. If the reply is lost, reconnect and repeat `/pause`
to check its receipt. Resume from the original owner. An unconfirmed model
attempt still requires its own resend authorization. The optional
`repl_pause_poll_seconds` setting controls how often the owner checks for
the request. Its default is 0.15 seconds.

Use `/archive-review` to inspect an interrupted turn and `/archive CURSOR`
to continue from its verified pre-turn messages. Launch the writable companion
host with the original Wairu profile, for example
`wairu --config PROFILE host --socket SOCKET`. The attached terminal can
finish a reserved archive after reconnecting. Use the original cursor shown
in the review. Python exposes `inspect_archive` and `archive_turn`.

Enable native operator questions for recorded Lite sessions with the following
settings in the owner's profile.

```toml
[wairu.protocol]
tool_loop = "coding"
interactive_questions = true
```

Start the owner with `wairu run --record-turns --engine lite --tui-backend avui`.
When the model calls `ask_user_question`, the terminal displays the question,
available choices, and the exact answer command. Use `/choose ID CHOICE` to
select a displayed choice, or `/answer ID TEXT` when free text is offered. The
same commands work in a writable attached terminal. A read-only observer can
inspect the pending question. A classic terminal shows the same commands in
its answer prompt.

The question keeps its deadline after the owner exits. An attached client can
answer while the owner is stopped. Resume the original turn with
`wairu run --resume-turn TURN_ID` to send the committed answer as the original
tool call's result. If the listener loses the answer reply, repeat the same
command after reconnecting. A deadline without an answer produces an `expired`
result. Each question accepts one answer, and a queued turn cancellation
closes admission to new answers. This profile requires native llmcore tool
feedback and a tool catalog without per-tool hooks or a conflicting tool name.

From Python, use `HostClient.pending_question` to discover the exact revision,
`answer_question` to submit with a stable command ID, and `read_question` to
inspect its receipt. The receipt reports the outcome without echoing the
answer content.

New recorded turns also offer `ask_user_questions` for two to four related
questions. The form shows one item at a time. `/next FORM` and `/back FORM`
keep the draft for each item. Use the displayed IDs to set a draft selection
or answer.

```text
/choose FORM ITEM CHOICE [CHOICE ...]
/answer FORM ITEM TEXT
/submit FORM
```

The question controls whether it accepts multiple choices or free text. Use
`/submit` after answering every item to save one complete response. Drafts stay
in the open terminal, including through a companion listener reconnect. If
the submission reply is lost, repeat the same `/submit` command. When the
deadline passes first, the owner reports each item as unanswered.

Python clients pass `form=True` to the same three SDK methods. The `answer`
parameter contains an ordered `answers` list of `{"id": ITEM, "answer": VALUE}`
entries. `VALUE` is a `choice_id`, a `choice_ids` array, or `text`, expressed as
a one-key object. Previously recorded turns keep their original tool catalog
when resumed.

#### Answer a question during a recorded Darwin turn

Darwin follows `[wairu.protocol].interactive_questions` for blocking questions
and forms. Set `[wairu.darwin].repl_questions` to override it. For an AVUI
owner, enable `repl_record_turns = true` in the same Darwin section. New
questions stay private to the owner by default. Set `repl_share_questions = true`
to expose them to a companion on the exact recorded turn. The owner checks
for an answer every `repl_question_poll_seconds` seconds, with a default of 0.1.

Use the same AVUI commands and SDK methods shown above. The original answer
deadline survives a pause or process restart. An ACP editor can offer its
own form. If it uses the composer, `/recovery` shows the question and exact
answer syntax. Enter the answer, then `/resume`. The owner uses the saved
answer to continue the original tool call.

`[wairu.darwin].repl_exact_question_feedback` defaults to true. If the
engine's context excerpt clips an answer, Wairu supplies the full saved
answer to the immediate reflection or decision that uses it. Set this to
false for new turns that should use ordinary context excerpting. An existing
turn keeps the feedback policy recorded at launch.

With exact feedback enabled, `question_context_bytes` also bounds the
earlier answers carried through subsequent tool steps. Wairu includes
their selected labels even after the original question leaves recent
history. The same setting works in headless Darwin.

#### Let Darwin work while an answer is pending

Set `[wairu.darwin].repl_background_questions = true` in the recorded profile,
or inherit `background_questions` from `[wairu.protocol]`. Darwin can call
`ask_user_in_background` with a short initial wait or `timeout_seconds = 0`
to open an answer window immediately. In owner AVUI, use **F8** to answer or
withdraw an open question. To expose the same window in a companion, enable
`repl_share_questions` beforehand and attach to the original turn. Use
`/questions`, then `/question ID` to inspect one entry.

A late answer reserves one Darwin follow-up. The owning terminal admits it
between turns, after any local draft. ACP uses `/questions` and `/question ADDRESS`
to inspect an open window, and `/resume` to start the queued answer. The
follow-up uses the provider, model, effort and tool authority of the original
turn. The saved answer stays queued if the original route or authority is unavailable.

To let the model send a question it can leave open while working, enable
`background_questions = true` under `[wairu.protocol]`. This adds
`ask_user_in_background` to new recorded Lite turns. A question may wait
briefly for an immediate answer or open its background window straight away.
The model can finish the turn while the window stays open.

In a writable attached terminal, enter `/questions`, then `/question ID` to
open a listed question. The form uses the same draft and `/submit` commands
as a blocking form. `/withdraw ID` closes the selected unanswered window.
A read-only listener can inspect both the form and its receipt. On a host
with paged discovery, use `/questions next` and `/questions back` to browse
and `/questions refresh` to include newly opened windows. The terminal
keeps the selected form across a listener restart. Older listeners offer
the original list of up to 16 entries. Attach to the original turn without
`--conversation` to narrow the scope.

An answer accepted before the foreground deadline goes back to the original
tool call. A later answer accepted during the background window reserves one
follow-up turn. If the answer reply is lost, reconnect and repeat `/submit`
to recover that same receipt. The owner AVUI admits the follow-up when idle
and after any local draft or active turn. A classic owner checks the queue
before its next prompt. If the owner exits after admission, run
`wairu run --resume-turn FOLLOWUP_TURN_ID` in the same session context.

The corresponding SDK methods are `background_questions`,
`read_background_question`, `answer_background_question`, and
`withdraw_background_question`. Use the `at` from the reviewed window. The
queued or admitted receipt identifies the follow-up without returning its
answer text.

On Linux, either scope also shows a **Live response** panel when the owner
uses a supported recorded streaming profile. Native tool rounds stream by
default on supported direct routes in the owner's TUI. Buffered routes
continue through the committed transcript.
The panel follows the producing attempt, including through a socket listener
restart. A paused panel marks previously viewed text as partial. Once a
streamed tool round settles, its visible assistant text appears in the
transcript before the tool entries. ACP replays that text under the original
attempt's message ID. The final response appears when the turn closes. The
owner's saved history and `/export` include the settled round text as well.

In the Python example above, replace `connect_host(Path.cwd(), read_only=True)`
with `attach_host(socket_path, workspace=Path.cwd())` and import `attach_host`
from the same module. Set `socket_path` to the running host's path.
`--read-only` on the listener applies to every connected client.
`HostClient.transcript_pages(turn_id, after_seq=cursor, follow=True)` replays
the committed transcript and then polls for new rows until the turn closes or
is archived. Store each consumed page's `next_after` for reconnect. Read
complete display text using `HostClient.transcript_text_range(turn_id, seq,
offset=offset)` for one byte range or `HostClient.transcript_text_chunks(turn_id,
seq)` for consecutive raw UTF-8 chunks. Pass `conversation=True` and the
conversation position to locate text under an anchor. Raw chunks can split a
UTF-8 character. Concatenate them as bytes or use an incremental decoder.
For scripts, use `wairu turn text TURN_ID SEQUENCE` or
`wairu turn text ANCHOR_ID POSITION --conversation --socket PATH`. The command
writes just the saved UTF-8 bytes, preserving any final newline exactly. Check
the exit status before using redirected output from a socket transfer.

For recorded Darwin, use the turn ID and journal sequence. The companion
transcript shows the prompt and settled answer or diagnostic. In `wairu turn
attach TURN_ID --socket PATH`, `/history` opens the saved transcript and
`/text SEQUENCE` opens the full text. That same view shows interactive Darwin
activity and shared approval requests when the owner enables them. Headless
Darwin attachments show activity and saved text with read access.

To inspect a supervised verifier after the owner exits, copy its job ID
from `wairu turn recovery TURN_ID`. From the original workspace, start
`wairu host --socket PATH --read-only` and attach with
`wairu turn attach TURN_ID --socket PATH`. Use `/jobs` to list the jobs or
`/jobs follow JOB_ID stderr` to follow retained diagnostics. Omit `stderr`
for stdout. In the local browser companion, open **Jobs** and select
stdout or stderr. The browser follows that stream through a host
reconnect and shows the recorded exit code when the job finishes.
Use `[wairu.web].job_poll_ms` and `[wairu.web].job_output_chars` to
adjust the idle poll interval and the displayed output window.

`HostClient.conversation_pages(anchor_turn_id, after_position=cursor,
follow=True)` continues across turns until cancelled. Save the latest
`next_after` as a conversation cursor. Each record also carries its source
`turn_id` and `seq` for exact text or approval requests.
For a conversation that switched between recorded Lite and Darwin, add
`--include-darwin` to `wairu turn attach ANCHOR_ID --conversation --socket PATH`
and to `wairu turn text ANCHOR_ID POSITION --conversation`. Either engine's
interactive turn can anchor this view. Use `/history` to browse both engines
and `/text POSITION` to see the full text and its source turn ID. On a writable
host, answer a shared question with the displayed `/choose` or `/answer`
command. For forms, move with `/next` and `/back`, then use `/submit`.
`/questions` lists background questions. If an answer acknowledgement is
lost, repeat the same answer after reconnecting to check the original receipt.
Use `Alt+R` or `/review POSITION` to inspect a shared approval from either
engine. On a writable host, decide with `Alt+A` or `Alt+D` in the review,
or enter `/allow POSITION` or `/deny POSITION` after reviewing it.
If the reply is lost, repeat the same choice to check the original receipt.
If the owner or another client already decided, AVUI shows that saved
outcome and its sequence.
Read-only hosts can show shared reviews. Darwin reviews that were offered
locally remain with the owner.

In the same mixed view, type a correction and press **Ctrl+S** or use
`/steer TEXT` when the active turn allows companion steering. **Ctrl+C**
runs the stop control displayed by the terminal. It uses `/cancel` for
recorded Lite or `/pause` for Darwin when the owner enabled shared pause.
Darwin retains the turn for `/resume-turn` in the owning terminal.
After a lost reply, repeat the same control or unchanged correction.
A read-only listener can confirm an already recorded receipt.

On Linux, a mixed attachment also follows the active turn. It displays
filtered text for streamed Lite replies and the current phase for recorded
Darwin. Darwin shows the number of checked frames when the phase uses a
native stream. The live panel pauses when the listener or producer goes
away. The committed answer appears in history when the owner settles it.

In Python, pass `include_darwin=True` to `conversation_pages` and to text
or structured-response reads that use these positions. For question
discovery, use `pending_question(ANCHOR_ID, conversation=True, include_darwin=True)`.
Store the mode with the transcript cursor. Lite-only positions and mixed
positions use separate numbering.
Pass `include_tool_text=True` to either paging method to include settled
`assistant.tool_text` rows on a host that advertises `transcript_tool_text`
in its hello response. Each row carries its producing `attempt_seq`. Pass
`include_tool_text=True` to `session.transcript.text` for the full text of a
clipped tool-round preview.
`HostClient.read_live_response(turn_id)` reads one transient snapshot.
Pass `conversation=True` to follow the active turn under that anchor.
Use the snapshot's `turn_id`, `attempt_seq` and UTF-8 byte `offset` to decide
whether to refresh the currently displayed text. Keep the committed replay
cursor from the transcript pages.
`HostClient.submit_turn(anchor_turn_id, command_id, at=cursor, text=prompt)`
returns the durable submission receipt. Save the UUID, exact text and cursor
before sending. Repeat those arguments after a lost response, or use
`HostClient.turn_submission(anchor_turn_id, command_id)` to check current
disposition. The status method also works on a read-only host.
For cancellation, use `HostClient.cancellation_target(turn_id)` or pass
`conversation=True` for the active turn under an anchor. Send its `turn_id`
and `at` with a new UUID to `HostClient.cancel_turn(turn_id, command_id, at=at)`.
Read the disposition with `HostClient.turn_cancellation(turn_id, command_id)`.

For an interrupted recorded review, call `swarm.tree` from any batch to find
the original root. Call `swarm.retry` with the root `batch_id`, optional
`turn_id`, observed `generation`, root `through_sequence` as `at`,
one or more original `members`, a fresh UUID `request_id`, and the boolean
`retry_unknown`. Reopen the original coding turn in AVUI and use
`/swarm accept REQUEST_ID`. Read `swarm.retry.status` with the root batch and
request ID to see which generation admitted it.

If the coordinator exits after admission, reopen the original coding turn.
It can continue the unfinished members in the admitted generation within
its original deadline. The retry's permission to resend an unknown request
covers requests recorded before that admission. If a newer request has an
unconfirmed spending receipt, the branch stays pending and its hold stays
visible. Inspect the current root generation before authorizing another send.

Use `swarm.address` with the original `worker_id` to find a continued worker.
Use `swarm.steer` for a running worker or `swarm.wake` for a parked reviewer.
Both accept the original `worker_id`, the inspected `target`, observed
`generation`, your `message_id` and `text`. Use `wake_generation` from
the address when queuing a wake. The original owner accepts the wake with
`/swarm activate REQUEST_ID` or an enabled `--accept-wakes` coordinator.
`swarm.steer.status` takes the worker and message IDs.
`swarm.wake.status` takes the worker and returned request IDs.
`swarm.wake.history` takes `batch_id` and an optional exclusive `before`
sequence. The response has up to 12 related receipts and a `next_before`
cursor when more exist.
Use `swarm.peer_authority.preview` with `batch_id` and a `request`. Choose
`action` equal to `create_group`, `link` or `wake`. Link and wake take the
original `sender` and `recipient` IDs. A wake also takes `activation_limit`
and `ttl_seconds`. On a writable host, `swarm.peer_authority.apply` takes the
same parameters plus the preview digest as `expected` and an application
`command_id`. Reuse the UUID and exact parameters to recover a lost reply.

#### Open the local browser companion

With the host running, launch the browser bridge from the same workspace.

```sh
wairu web --socket /path/to/host.sock
```

Open the printed loopback link in your browser. It contains the access token
for this bridge, so keep it private. The browser removes the token from the
address bar and keeps it in tab storage. Stop the bridge with Ctrl+C to end
access. Use `--port PORT` for a fixed loopback port.

Select a recorded Lite or Darwin turn, or enter its full ID. The transcript
follows committed events and can page back. Lite also shows live model output,
MCP tool progress, the saved plan, reviewed diffs and job output. Darwin shows
recorded model attempts, tool effects and approvals in its transcript. Both
engines support opening verified artifacts.

Switch to **Workflows** to follow a run's steps, dependencies and mapped work.
Open a worker roster or a swarm or council timeline from its admitted step.
Use **Artifacts** for the run's published deliverables. The address bar retains
the selected turn or workflow ID when you reload the tab.

Use **Deliverables** to find retained generated media, research reports and
council memos across the local workspace. Select a producer to filter the
catalog. Open an artifact to preview supported images, audio and Markdown.
**View verified bytes** opens the original text or hex ranges. **Download**
saves the complete retained bytes after checking their digest. Use
`--retain-artifacts` when running research or exporting a council memo.
For generated media, set `retain_artifacts = true` in `[wairu.plugins.media]`.

To approve or deny a reviewed proposal from the browser, start the bridge
with `--control` and use a writable host. Decisions go to the same journal
the terminal follows. The original turn or workflow runs the approved work.
For an interactive Darwin turn, enable `repl_share_approvals = true` in
`[wairu.darwin]` when recording that turn. Open the proposal to see the
reviewed arguments and any file, shell or coordination preview.
If the host disconnects, the browser keeps its transcript cursor and reconnects
for reads. Check the transcript for a decision or reopen a still-pending
proposal before acting again.

To send the **Next prompt**, start the local bridge with `--control` and
use a writable host. Open the latest settled turn in a recorded Lite or
Darwin conversation whose owner has enabled
`[wairu.protocol].accept_attached_prompts`. The browser queues your text
for the owning terminal. The owner chooses the route and admits the next
turn. Select **Open admitted turn** to follow it.

If the submission reply is lost, **Check prompt receipt** verifies the
same draft, even through a read-only replacement listener. The tab
retains the draft through a reload. Use a fixed `--port` and the same
tab to keep that draft across browser bridge restarts.

The local **Questions** panel opens individual questions and forms. For
Darwin, enable `repl_questions` and `repl_share_questions` for blocking
questions, or `repl_background_questions` and `repl_share_questions` for
background questions in `[wairu.darwin]`. A writable host and `--control`
allow you to send a complete answer. If the turn has closed, an answer to an
open background question queues a follow-up in the original conversation.
The panel is available on the local browser link.

Use **Steer this turn** on an eligible recorded turn to send a correction
while Wairu works. Start the browser with `--control` and use a writable
host. For a Darwin REPL turn, set `repl_shared_steering = true` in
`[wairu.darwin]` before opening the turn. For a recorded Lite REPL turn,
set `accept_attached_prompts = true` in `[wairu.protocol]`. For a recorded
headless Lite turn, start it with `--allow-steering`.

The correction waits for the next eligible model step. Review any pending
tool action separately. If the turn advances before the correction is
saved, read the updated transcript and submit again. If the reply is
lost, **Retry the same correction** checks the original submission. Use
a fixed `--port` and reopen the new bridge link in the same tab to recover
that submission after a bridge restart. The browser shows the most recent
correction's delivery state and keeps settled corrections beside the final
reply. Share links can still show the recorded transcript.

Use **Pause turn** from that same local link to park a recorded headless
Lite turn or a recorded interactive Darwin turn. For Darwin, set
`repl_shared_pause = true` in `[wairu.darwin]` before starting the turn.
The browser shows when the pause is queued and when the owner has reached
the paused boundary. If the reply is lost, **Retry the same pause** uses
the original command. Reuse the same browser origin and tab to recover
that command after a bridge restart.

Resume an interactive Darwin turn with `/resume-turn` in owning AVUI or
`/resume` in ACP. Resume a headless Lite turn with `--resume-turn ID`
using its owner CLI. An interrupted model request can still require a
separate resend decision.

Use **Provider recovery** on the local browser link to inspect the recorded
route and unanswered request. With `--control` and a writable host, select
**Authorize one resend** for an eligible attempt. For interactive Darwin,
enable `repl_shared_provider_retry = true` in `[wairu.darwin]` before
starting the turn. Eligible direct Lite routes also offer a read timeout in
whole seconds for that one resend. After a lost host reply, the browser
checks for the receipt on the same review. Use **Retry the same authorization**
if the outcome remains unconfirmed. Reopen the review if its cursor changed.
The owning client performs the resend when you resume it.

#### Share one turn or workflow through an HTTPS tunnel

Configure your HTTPS tunnel to forward the public origin to the dedicated
loopback upstream while preserving the public `Host` header. For example,
forward `https://wairu.example.net` to `http://127.0.0.1:8791` and run

```sh
wairu web --socket /path/to/host.sock --share-origin https://wairu.example.net --share-port 8791
```

Open the local link printed by Wairu. Select a turn or workflow, open
**Share a record**, and create a link with a lifetime from one minute to one
day. Read-only links include the selected record's transcript or graph,
live progress, review details, and artifacts. Start the bridge with
`--control` and use a writable host to issue links that can decide reviewed
approvals. The owner uses the local listener for grant management.

Copy a link when you create it. A recipient can use it until it expires or
you revoke it in **Share a record**. Stopping or restarting the bridge ends
all its links.

## Headless permissions and exit codes

### Tool approval policy

Headless runs can wait for a reviewer. For a recorded Lite turn, use
`--review-tools` and inspect `turn approval TURN_ID` from another terminal.
Use `--review-only edit_file,run_command` with `--review-tools` to select
specific tools for review. Check the remaining policy before assuming that
every call will wait. [Walk through both decisions](docs/guides/verified-fix.md).

| Mode | What happens to approval-gated tools |
|---|---|
| `default` | Low-risk tools and those named in `--allowed-tools` can run |
| `allow-low` | Low-risk tools and explicitly allowed names can run |
| `deny-all` | Gated tools are excluded. Ungated readers remain available |
| `approve-all` | Every available gated tool is approved. Use only where its full effects are acceptable |

An allowance for `run_command` covers more than the specific check you
requested. Approval settings do not isolate the process or prevent code
from reaching a provider. Review the provider, workspace and catalog too.

```bash
wairu -p "audit this repo" --permission-mode deny-all
wairu --record-turn --review-tools -p "fix the lint errors"
```

### Exit codes

| Code | JSONL `status` | Meaning |
|------|----------------|---------|
| 0 | `ok` | Success |
| 1 | `error` or `unsettled` | Runtime validation error, empty prompt, turn failure, or an unsettled recorded turn |
| 2 | (no frames) | CLI usage error before the run, such as an unknown option or a rejected flag combination |
| 3 | `provider_unavailable` | Provider / llmcore unavailable, including missing credentials |
| 4 | `invalid_response` | The answer failed `--response-schema` after one correction |
| 5 | `approval_required` | A recorded coding program needs a workflow approval |
| 6 | `stalled` | Coding loop stopped on identical failures, repeated failures with unchanged reads, or unchanged read rounds |
| 7 | `invalid_tool_proposal` | Coding loop stopped on an invalid native tool proposal |
| 8 | `incomplete` | The saved response is incomplete after reaching an output limit or returning blank at the tool round limit |
| 9 | `required_check_failed` | A required local shell check lacks a qualifying successful exit |
| 10 | `paused` | A recorded headless turn paused; continue with `--resume-turn TURN_ID` |
| 11 | `required_edit_missing` | A required native edit is missing, reverted or superseded. Inspect `required_edits.missing` and `turn diff` |
| 130 | `interrupted` or `cancelled` | Interrupted (Ctrl-C) or cancelled with `wairu turn cancel` |

The [headless output reference](docs/reference/headless-output.md#exit-codes)
lists the typical next step for each code.

```bash
# CI: fail the job only on real errors
wairu -p "review this diff for bugs" --output-format json > review.json || exit 1
```

## Execution Engines (lite vs darwin)

Wairu ships two execution engines for `fly` (and routed REPL turns). Select with
`--engine` or `[wairu.autonomous] execution_engine`:

- **`lite`** (default): llmcore's `chat()` loop driven by wairu's own outer
  iteration loop and solver strategies (`[wairu.solver]`). Bounded per-iteration
  context via `[wairu.context]`. This is the default and is not changed by any
  opt-in feature.
- **`darwin`**: llmcore's enhanced agent manager running the 8-phase Darwin
  cognitive cycle (PERCEIVE→PLAN→THINK→VALIDATE→ACT→OBSERVE→REFLECT→UPDATE).
  When selected it streams live phase updates per iteration by default
  (`[wairu.darwin] streaming = true`).
- **`auto`**: try Darwin, fall back to lite when the enhanced manager is
  unavailable.

```bash
wairu fly "Investigate the flaky test" --engine darwin
wairu fly "Quick doc fix" --engine lite
```

Routing COMPLEX-classified REPL turns through the streaming Darwin engine is
opt-in via `[wairu.darwin] repl_routing = true`.

In `wairu fly`, a confirmation authorizes one retry of the displayed tool
call on the next iteration or Darwin stream segment. A different argument,
workspace, or reviewed file revision requires a fresh approval. One-use
grants expire when that attempt ends or the process exits. Checkpoints from
older Wairu versions require fresh approvals for their saved tool names.

Darwin Fly stores the current effect and the latest settled receipt for each
earlier exact tool invocation. On `--resume`, Wairu rejects repeats covered
by those receipts before requesting approval or dispatching the tool. The
model sees a summary of the latest 16 receipts, and the guard checks the
entire saved history. If the latest effect is still uncertain, recovery
checks the approved file revision or accepts `--skip-unknown-effect ID`
after you inspect the workspace. The default is a workspace-scoped
checkpoint under `wairu/state/fly/` in `XDG_DATA_HOME`. A matching legacy
`wairu/state/fly_state.json` can also be resumed.

New Darwin Fly runs save the resolved provider instance and model before
the first model request or tool call. `wairu fly GOAL --resume` keeps that
route if the profile's default provider or model has changed. An explicit
provider or model must match the saved selection. A change to the saved
provider's endpoint or adapter settings stops recovery before runtime
startup or effect reconciliation. `wairu status --fly --json` shows the
saved provider and model without opening the provider. Older checkpoints
save a route when resumed on a compatible launcher. Completed answers can
still be displayed offline.

Fly checkpoints each Darwin model attempt before dispatch and saves the
observed usage when the adapter returns. Each attempt contributes one amount
toward `--max-cost`. Fly uses the provider's reported USD fee when present and
the catalog estimate otherwise. A reported zero is a fee. The same amounts
count on resume, including after a cut before the first iteration finishes.
Attempts with no usage receipt are reported separately. Darwin Fly requires
llmcore's model admission hook for this accounting.

Darwin headless JSON and JSONL include `reported_fees_usd` and `fee_calls`
when the provider supplies a fee, separately from `estimated_cost_usd`.
`budget_cost_usd` shows the basis used for the Fly limit. `/usage darwin`,
`/usage session`, and the workspace report can reopen reported fees.

Use `wairu status --fly`, `wairu status --fly --json`, or `/status fly` in the
original workspace to inspect the saved Fly run offline. The view uses the
same `[autonomous.state].path` setting as `fly`. It shows the saved phase,
iteration, tokens and budget usage, up to 16 recent model attempts, and the
latest tool effect with its receipt ID. The text view shows recent reported
fees and catalog estimates separately. A model attempt with a saved start
and no observed checkpoint writer is shown as unconfirmed when the lease is
idle. The writer observation is a snapshot and resume still checks the lease.
Older snapshots without workspace evidence show a status without run details.

In the REPL and `wairu -p`, Wairu can switch to Lite automatically if Darwin
setup fails. Once the cycle starts, a stop without an answer ends the turn.
Check for effects from the interrupted turn before retrying. Headless Darwin
reports exit code 1 and includes `terminal_mode: "interrupted"`, the
termination reason if available, and known tool outcomes in JSON or JSONL.

Darwin's interactive approval for the built-in `patch_file`, `edit_file`, and
`write_file` tools requires an exact preview. It binds the displayed diff to
the resolved file and its byte revision.
If the target or its contents change while the prompt is open, Wairu rejects
the edit and asks the model to read the current file before proposing another.

Darwin accepts native tool calls and text requests that llmcore translates
to registered tools. Wairu checks their arguments against the declared
tool schema before running hooks, moderation, or the approval prompt.
Tools that require approval need an active host approval policy.
When Wairu exposes no tools, Darwin runs with an empty tool catalog.
Bounded fly mode uses the completed Darwin answer when the last permitted
iteration finished it.
Wairu's REPL, headless, and fly sessions reject text
requests that would use llmcore's separate activity executor. That executor
has its own approval policy.

## Plugin & Tool Catalog

Built-in plugins are loaded automatically; toggle them with `wairu plugin` and
tune per-plugin config under `[wairu.plugins.<name>]`. Tools whose risk is
elevated require approval (interactive prompt in the REPL/fly, policy-driven in
headless mode). Use `/tools` to inspect the known tool catalog in a session.

### Inspect tools and integration readiness

- `/tools` lists tools eligible under the active persona. It marks tools
  advertised on demand under the normal Lite tool loop.
- `/tools all` includes persona-blocked tools. `/tools search TERMS` searches
  known names, sources, and descriptions. `/tools explain TOOL` shows one
  tool's source, risk, approval policy, permissions, and Grimoire rune when
  present.
- `/tools sources` distinguishes a disabled integration, a missing executable,
  a source that has yet to start, and a connected catalog. Use `/tools sources
  mcp:NAME` to see build, platform, owner grants, and observed authentication.
  The source view also shows the local model card's tool-calling declaration
  when available.

Inspection reads the current local catalog and its cached source metadata.
In AVUI it works while a response is streaming. Use `/context DRAFT` to preview
the opening request, or the recorded trace to inspect what a previous attempt
actually received. [Tool inventory design](docs/TOOL_INVENTORY.md)

### Inspect shell checks

Shell commands show their exit code or timeout when they finish. Use
`/tools checks` to list checks from the latest recorded turn with a shell call
in the current conversation. Use `/tools checks TURN CALL_NUMBER` to open one
recorded command, its result receipt, and excerpts of stdout and stderr. The list
also identifies denied commands, pending approvals, detached jobs, and commands
whose exit is unconfirmed. Use `/tools output` to browse saved stdout, stderr,
and MCP results from the latest turn with retained output in this conversation.
In AVUI it opens a paged viewer inside chat. In the classic terminal, the
catalog lists IDs for `/tools output TURN ARTIFACT [OFFSET]` and gives the byte
offset for the next page. Supply `/tools output TURN` to inspect an earlier turn.

While an approved local shell tool runs in a recorded AVUI turn, `/tools live`
follows the latest 16 KiB of stdout. Use `/tools live stderr` or the right arrow
for stderr. The viewer shows omitted byte counts and stays on the same command
through exit. **Esc** returns to chat while the command continues. Use
`/tools checks` for the recorded exit or `/jobs follow` for a managed job.

### Reopen a recorded tool inventory

`/tools saved` opens the first model attempt in this conversation's latest
recorded turn. Supply a turn ID to pick another recorded turn. The report
lists the attempt receipt sequences, including retries of the same step. Use
`/tools saved TURN SEQUENCE` to inspect one attempt. For JSON, use
`wairu turn tools TURN --attempt SEQUENCE`. The local host SDK exposes the same
view with `await client.turn_tools(turn_id, attempt=sequence)`.

Each receipt records the ordered tool names prepared for llmcore, definition
digests, and the catalog policy at that attempt. A later step can show a
previously deferred tool in the prepared request. The outcome identifies a
recorded reply, a known no-send, a rate limit, a context rejection, or an
unconfirmed attempt. When available, the same report shows the selected
attempt's observed provider routes, HTTP status, and timings, even after a
later retry has succeeded.
For accepted tool calls, the same view lists approval, effect-start, and
result receipt numbers in proposal order, with states such as denied,
detached, or outcome unconfirmed. Shell results show the recorded exit code.
The view keeps tool arguments and output contents out of this report.
Recorded REPL and ACP turns also include locally observed source readiness.
For schemas observed at the provider boundary, use the optional native trace.

### Bundled tool sources

| Plugin | Tools | Notes |
|--------|-------|-------|
| **shell** | `run_command`, `read_file`, `write_file` | `run_command` is approval-gated (high risk) |
| **files** | `list_dir`, `glob`, `grep`, `read_file_lines`, `patch_file`, `edit_file` | Reads are safe; `patch_file`/`edit_file` mutate (snapshotted for `/undo`) |
| **lsp** | `lsp` | [Configured local language servers](#navigate-code-with-a-language-server) provide live navigation and diagnostics |
| **jobs** | `start_job`, `list_jobs`, `read_job`, `stop_job` | [Opt-in model tools](#run-commands-in-the-background) for persistent local commands |
| **web** | `web_search`, `web_fetch`, opted-in research tools | [Host-native research](#host-native-research-tools) or model-native routing via `[wairu.plugins.web] native_search`. |
| **semantiscan** | `index_code`, `search_code`, `get_context` | Requires the `[rag]` extra / semantiscan installed |
| **todos** | `todo_write`, `todo_read` | Session-scoped task list |
| **memory** | `note_save`, `note_load`, `note_delete`, `memory_store`, `memory_recall` | `memory_store`/`memory_recall` appear only when [long-term memory](#long-term-memory) is enabled |
| **media** | `read_image`, `describe_image`, `ocr`, `transcribe`, `generate_image`, `generate_speech` | Read tools reported "unsupported" if the model lacks the capability; generation tools write files and stay approval-gated |
| **subagents** | `task`, `batch_task` | Delegate a scoped subtask / fan a list out in parallel (F10) |
| **research** | `get_sources`, `format_citations`, `research_verify`, `research_ingest`, `research_search` | Active under the research preset; `research_ingest`/`research_search` require `[wairu.research] ingest = true` |
| **llmcore_sandbox** | `sandbox_shell`, `sandbox_python` | **Opt-in**: advertises no tools unless `[wairu.plugins.llmcore_sandbox] enabled = true` and a Docker/VM backend is up |

MCP servers add their tools as `<server>__<tool>` (see [MCP](#mcp-client--server)).

For `task` and `batch_task`, each child uses the provider instance and model
that served the parent turn. Switching with `/model` applies to newly delegated
work. Children use the provider's configured effort defaults. If Wairu cannot
confirm the parent route, it returns an error before launching a child.
Swarm supports [explicit worker routes](#choose-a-separate-model-for-fresh-swarm-workers)
and [shared spending limits](#stream-budgeted-review-workers).

<a name="deep-research-details"></a>
### Deep research tools

Under `wairu research` (or `[wairu.research] enabled = true`) the agent keeps a
deduped citation ledger and can:

- `get_sources` — list the URLs gathered so far;
- `format_citations` — render the ledger as numbered citations;
- `research_verify` — run a claim-verification pass over drafted claims;
- `research_ingest` / `research_search` — (opt-in, `ingest = true`) extract,
  chunk, and index fetched documents (PDF/EPUB/HTML) into a private, ephemeral
  per-run collection `wairu-research-<run-id>` (never your main index), then
  retrieve from it. The collection is deleted on completion unless
  `keep_collection = true`.

## Personas & Skills

### Personas (F7)

A persona is a named bundle of a prompt overlay, an optional model tier, and an
optional tool allowlist. Define custom ones as `[wairu.personas.<name>]`; the
name also resolves to an llmcore builtin (`assistant` / `analyst` / `developer`
/ `researcher` / `creative`).

```toml
[wairu.persona]
default = ""                 # no persona unless set

[wairu.personas.reviewer]
description = "Careful code reviewer; read-only tools"
system_prompt = "You are a meticulous code reviewer. Do not modify files."
tier = "capable"             # needs a matching [wairu.model_tiers] entry
tool_allow = ["read_file_lines", "glob", "grep", "list_dir"]
```

Apply with `--persona reviewer` (`run`/`fly`) or `/persona use reviewer` in the
REPL. A `tool_allow` list is a real security boundary — non-allowed tools are
hidden **and** blocked if called anyway.

### Local Agent Skills

Put a `SKILL.md` with YAML `name` and `description` in each skill folder
under the checkout's `.agents/skills/` or your `~/.agents/skills/`. Use
`/skills` to list them and `/skills use review Review this change` to select
one. Use `workspace/review` or `user/review` to choose between variants.

In AVUI, **F9** opens the skill browser from your draft. Use `/skills pick`
or `/skills pick FILTER` to open it from the command line. Enter previews
instructions and Space stages the selection on the draft. Press Enter in
the composer to send. If the resolved instructions change, Wairu keeps the
draft so you can review and select the skill again. Grimoire sections come
from the repository loaded by the current session.

Lite REPL and print also give the model a `skill` tool for search and
selection. Search sends summaries. Selecting a skill sends its instructions
and can read supporting text from its own folder. Use
`disable-model-invocation: true` for manual-only skills or
`user-invocable: false` to hide a model-only skill from the command.

The same catalog includes Grimoire knowledge from the composed llmcore and
user packs. Use `/skills show grimoire/skills/llmcore/routing` to see the
document and its section IDs. Select one section with
`/skills use grimoire/skills/llmcore/routing#mental_model Help me choose a route`.
The model can use the same IDs with `skill`.

### Review and publish a workspace skill pack

Run `/skills review` to find skills with overlapping names, tags, or Grimoire
namespaces. To group selected procedures, run `/skills draft NAME SKILL...`
with up to eight local skill IDs or Grimoire documents or sections. The draft
records the exact text, each source digest, and same-name conflicts. Use
`/skills review DRAFT 1` with the displayed draft digest to inspect one entry.

Run `/skills publish DRAFT 1 3` to accept entries 1 and 3 for that pack
revision. `/skills packs` lists recent publications and drafts. Inspect
the current pack with `/skills show pack/NAME` or apply one entry to a turn
with `/skills use pack/NAME#1 REQUEST`. Use `pack/NAME@REVISION#1` to select
an older publication. The selected turn records the exact revision and source
digest even when you use the short name.

The workspace's private journal stores the snapshots. Packs preserve the
reviewed instruction text. Supporting files and tool or role declarations
stay with their original sources. To apply a pack entry, select it explicitly
with `/skills use`. The turn uses its current tool and approval policy.
[Skill pack design](docs/SKILL_PACK_REVIEW.md)

### Grimoire skills & recipes (F8, opt-in)

Set `enabled = true` under `[wairu.grimoire.skills]`. Set
`user_repo_path` under `[wairu.grimoire]` to include your local Grimoire repo.
Wairu reads typed **runes** as read-only
skill descriptions (surfaced via the `skill_describe` tool and `/skills`), and
**rituals** become prompt recipes (`/skills run <ritual>`). Review the spell,
condition, and capture for each step. In AVUI, use Tab to select **Render** and
press Enter, or press Esc to dismiss. The classic prompt asks for `y` to
continue. Missing spells block rendering and are listed in the plan.

The recipe renders prompt text locally. The report shows rendered, skipped,
and no-spell steps, with previews of up to eight lines per spell. Use `/cancel`
during rendering to stop waiting and discard the result. To apply a
skill to a model turn, use `/skills use <name> <request>`.

## Long-Term Memory

Opt-in cross-session memory backed by semantiscan (`[wairu.memory] long_term =
true`; requires semantiscan installed). When enabled:

- the agent gains `memory_store` / `memory_recall` tools;
- one episodic memory is written when a session ends;
- the top `recall_top_k` relevant memories are injected as context before each
  turn / iteration;
- `/memory search|recent|forget` manages the store.

Headless Lite uses the same scoped recall when the active profile enables
long-term memory. A recorded run saves the selection with its opening prompt
and reuses it on resume. `wairu turn show TURN_ID` shows the selection
metadata and its preparation status. Headless JSONL and the trace timeline
show the selected count and lookup time when available.

`/context DRAFT` and `--preview-context -p DRAFT` can read the existing
SQLite memory store in the active scope. With vector storage disabled, the
draft estimate includes the selected memory in its normal prompt slot.
Text excerpts remain opt-in. With vectors configured, the preview shows
the SQLite fallback count and leaves vector retrieval for send time.
Non-SQLite memory backends are deferred to send time.

```toml
[wairu.memory]
long_term = true
scope = "project"
purpose = "coding"
recall_top_k = 3
```

Project scope follows the physical checkout, so starting from a subdirectory
of the same Git checkout uses the same memories. Separate checkouts and linked
worktrees each have their own scope. Outside Git, the launch directory is the
scope. The default owner identity is local to the hostname and user account.
Set an explicit `owner` label in a trusted profile to select an owner identity,
and use labels such as `coding` or `review` for separate purposes. Use
`/memory scope` to inspect the current scope.

Existing `namespace = "NAME"` profiles use their named stores. The legacy
`"auto"` namespace uses the working directory's basename. You can reopen
either kind of profile to access the memories stored there.

> Enabling this writes to a real metastore (SQLite by default at
> `~/.llmcore/metastore.db`).

## MCP: Client & Server

Wairu is both an MCP **client** (it consumes other servers' tools) and an MCP
**server** (it exposes its own tools). Install the SDK first:
`pip install "wairu[mcp]"`.

### Client — consume MCP servers

Configured servers' tools appear in REPL, fly, and Lite print as
`<name>__<tool>`. Every MCP tool defaults to `requires_approval = true` / high
risk; list tools in `allow` to auto-approve them. Servers connect lazily; a
server that fails to start is skipped with a warning.

In scripts, approve a gated tool by its qualified name.

```bash
wairu -p "Search the project notes" --allowed-tools semantiscan__search
```

Recorded print turns resume with their original MCP configuration and tool
definitions. Reopening a completed turn returns its saved answer.

When a connected server announces a tool change, the next turn picks up the
updated list. Wairu checks the tool's advertised definition before asking for
approval and again before dispatch. The coding loop checks every call in a
group before executing any of them. The single-round profile reports invalid
MCP arguments to the model before requesting approval or calling the server.
If the definition changes while a turn is open, start a new turn to use the
current one.

Set `deferred = true` on a server to keep its schemas out of the initial
request in the native coding loop. Wairu gives the model `find_tools` to
search by capability or qualified name. A match enables the schema on the
next step of that turn and follows the normal approval policy when called.
If your persona restricts tools, include `find_tools` among its allowed
tools to use discovery. The server inventory is still fetched at turn start.

Use `/mcp` to see configured servers, connection status, the known tool count
and retry delays without connecting. Both AVUI and the classic terminal support
these commands.

| Command | Result |
|---|---|
| `/mcp tools SERVER [TOOL]` | Discover the tool inventory or inspect a tool's input schema |
| `/mcp resources SERVER` | List advertised resources |
| `/mcp templates SERVER` | List advertised URI templates |
| `/mcp read SERVER URI` | Preview the text at a resource URI |
| `/mcp prompts SERVER` | List advertised prompts and their arguments. Required arguments have a `*` |
| `/mcp prompt SERVER NAME 'KEY=VALUE'` | Render and preview a prompt with the supplied arguments |
| `/mcp enable SERVER` | Save the enabled flag and connect before publishing the tool catalog |
| `/mcp disable SERVER` | Save the disabled flag, withdraw its tools and disconnect |

Resource and prompt previews are local terminal reports. Between Lite turns,
`/mcp reconnect SERVER` opens a fresh connection
with that server's loaded settings and fetches its tool catalog. A successful
reconnect replaces the old connection and updates the available tools. A
failed reconnect preserves the current source.

Enable and disable apply to a server declared in the active profile. Settle
any pending recorded turn first. Wairu saves the flag for subsequent launches
and reports if the running session could not apply it. If that happens, the
current tools stay in place until a successful `/config reload` or a fresh
launch. Unrelated edits on disk require their own reload.

If a call loses its reply after dispatch, Lite stops the turn with an
unknown outcome. A recorded turn keeps the admitted call pending for review.
Use `/recovery` or `wairu turn recovery TURN_ID` to inspect it and verify the
effect with the server. To continue the conversation from its verified history,
use `/archive-review` in chat. A fresh turn can reconnect after the retry delay.

Set `call_timeout_seconds = 60` in a server's `[wairu.mcp.servers.NAME]` table
to bound the time waiting for an MCP tool reply. A timeout stops the turn the
same way. The server may still finish the action.

When an MCP server reports tool progress, AVUI updates its activity line and
the classic terminal shows periodic counts. These updates are separate from
the recorded result and do not include server message text.

After editing MCP server settings, run `/config reload` between turns in
a Lite session. Wairu opens the added or changed servers and checks their
tool inventories before switching. If the profile is invalid or a new server
cannot connect, the session keeps its current servers and approval rules.
Removed servers disconnect after a successful reload. With Grimoire-backed
tools, install Grimoire 0.4.1 or later. Other runtime settings take effect
when you restart Wairu.

```bash
wairu mcp list                                   # configured servers + status
wairu mcp add semantiscan semantiscan-mcp --allow search    # stdio subprocess
wairu mcp add files uvx -- mcp-server-filesystem /data      # stdio, dashed args
wairu mcp add remote --transport sse --url https://host/sse --allow search
wairu mcp disable semantiscan                     # edit the active profile without connecting
wairu mcp enable semantiscan
wairu mcp test semantiscan                        # connect, list tools, disconnect
wairu mcp resources semantiscan                   # list resources (--read <uri> to read)
wairu mcp templates semantiscan                   # list parameterized resource URIs
wairu mcp prompts semantiscan                     # list MCP prompts
wairu mcp remove semantiscan
```

Add flags: `--transport stdio|sse|http`, `--url`, `--env/-e KEY=VALUE`,
`--header/-H KEY=VALUE`, `--allow TOOL`. Servers can also be written directly as
`[wairu.mcp.servers.<name>]` blocks (see [config](#configuration-reference)).

Set `expose_resources = true` on a server to let the model list and read its
resources. The namespaced list tools return up to 20 entries and a
`next_cursor` for the rest. Start a new listing if the server changes the
inventory or reconnects. The read tool takes either a listed `uri` or a
listed `uri_template` with a `variables` object.

#### Continue after verifying a lost MCP result

Use the server's records to check the original action. Save what you observed
in a UTF-8 JSON file. Use `{"success":true,"result":VALUE}` for a returned
result or `{"success":false,"error":"MESSAGE"}` for a reported failure. Inline
observations and failure messages have an 8 KiB limit. On turns with MCP output
retention, a larger success is stored as private JSON under the 16 MiB
per-result limit and the usual output quotas. Wairu labels the result as your
observation in model feedback. The model can page retained bytes with
`read_mcp_output` when its tool policy permits it.

In AVUI, open `/recovery pick` and choose **Supply result** for the pending
MCP effect. Enter the file path, review the JSON or excerpts and choose **Record
observation**. Choose **Resume saved turn** when ready. Wairu records the
previewed JSON even if the file changes after you open it.

`wairu turn recovery TURN_ID` shows the pending effect number and review
cursor. Record the observation with this command.

```sh
wairu turn resolve-mcp TURN_ID EFFECT --at CURSOR --result observed.json
```

In the original chat, `/recovery` shows the equivalent command
`/resolve-mcp TURN_ID EFFECT CURSOR observed.json`. Then use `/resume-turn` in
chat or `--resume-turn TURN_ID` with the original launch options from the CLI.
The journal keeps both the original admission and the observation. Resuming
uses the saved result for that call and applies normal tool permissions to
the remaining work. If you cannot verify what happened, the outcome stays
pending and you can archive the interactive turn with `/archive-review`.

#### Read a retained MCP result

New recorded Lite turns return normalized MCP results inline up to 8 KiB of
UTF-8 JSON. A larger reply supplies short opening and closing excerpts, byte
counts, and an artifact ID when Wairu can retain the full JSON. The per-result
limit is 16 MiB. The artifact shares the turn and workspace output quotas and
expires after 24 hours. If the size limit or storage prevents retention, the
feedback names the gap and keeps the excerpts. A reported tool error remains
an error after projection.

Successful inline results of at least 4 KiB can also keep a private copy. If
llmcore confirms that required tool feedback exceeded the context window before
sending a request, Wairu can retry with a shorter excerpt and a page reference
to the verified JSON. This applies when the next request can use
`read_mcp_output`. The recorded turn reuses the settled tool result on resume.

The model can use `read_mcp_output` with an artifact ID, byte offset, and a
limit up to 4 KiB. Each page verifies the bytes against the settled result.
The reader checks that the original MCP tool and its catalog contract are
still authorized in the same turn. It reads local bytes without invoking the
server tool again. A restricted persona needs both the producer and the
reader in its tool allowlist. If the schema budget defers the reader, the
model can look it up with `find_tools`.

From the original workspace, use `wairu turn artifacts TURN_ID --tui` to
browse the result in AVUI or `wairu turn output TURN_ID ARTIFACT_ID` to read
its bytes. Access starts when the result receipt commits and survives process loss.

### Server — expose wairu's tools

```bash
wairu mcp serve                                  # stdio; read-only tools only
wairu mcp serve --http 127.0.0.1:8000 --allow write_file
wairu mcp serve --sse 127.0.0.1:8000
```

There is **no** interactive approval in server mode, so only read-only (low
risk) tools are exposed by default. Mutating/higher-risk tools must be named
explicitly via `--allow` (or `[wairu.mcp.serve] allow`) and then run without
HITL — prefer stdio or a trusted, bound host:port.

## Multimodal I/O

The **media** plugin (`[wairu.plugins.media] enabled = true`, on by default)
bridges vision and media tools onto the tool bus. Read-only tools
(`read_image`, `describe_image`, `ocr`, `transcribe`) return a typed
"unsupported" result if the active model/provider lacks the capability — they
never crash. Generation tools (`generate_image`, `generate_speech`) write files
and always stay behind approval.

In Lite turns, media tools use the configured provider instance that served
the tool request. Image descriptions and native web search also use the exact
chat model. Image and speech generation use that instance's dedicated media
models. Recorded turns keep the provider and model with the tool request for
recovery. In budget-admitted turns, media tools report that auxiliary provider
calls need their own admission. Web search uses its external search path.

To keep a private copy of the bytes from approved image and speech generation,
set `retain_artifacts = true` under `[wairu.plugins.media]`. Wairu retains the
copy for 24 hours under the shared workspace quota, even if the generated
file is later moved or deleted. Results that contain only a URL do not have
retained bytes.

In chat, use `/artifacts` for all retained media and research in the current
workspace, or `/artifacts media` and `/artifacts research` to filter by producer.
In AVUI, select a catalog and then an artifact. Images open as verified
previews. Reports and other files open as verified text or byte ranges.
The classic REPL prints commands to open each catalog and artifact directly.

```bash
wairu artifact recent media
wairu artifact list media CATALOG_ID --tui
wairu artifact export media CATALOG_ID ARTIFACT_ID --expected SHA256 --output recovered.png
```

Attach an image to a turn:

```bash
# REPL
/image ./diagram.png What does this architecture diagram show?

# Headless
wairu -p "transcribe the text in this image" --image ./scan.png \
  --provider openai --model gpt-4o
```

## Content Moderation

An opt-in two-stage gateway on the tool dispatcher (`[wairu.moderation] enabled
= true`). When enabled it moderates the **turn input** before calling the model
(a block makes no LLM call) and the **model output** before executing any tool
of a round (a block replaces every tool result with a moderation error and runs
no tool). It covers both the lite loop and the native tool-role feedback path.

```toml
[wairu.moderation]
enabled = true
provider = "openai"        # "openai" endpoint, or "noop" (wiring/dry-run only)
fail_safe = true           # block (not allow) if the gateway itself errors
default_action = "block"   # or "warn"
```

> With `provider = "openai"`, every moderated input and model output is sent to
> OpenAI's moderation endpoint and `OPENAI_API_KEY` is required. An
> enabled-but-unbuildable gateway fails loudly at session start rather than
> silently running unmoderated.

## Smart Model Router

Opt-in per-turn model tiering (`[wairu.router] enabled = true` +
`[wairu.model_tiers]`). Each REPL turn / fly goal is classified by llmcore's
heuristic `GoalClassifier` (pure regex/length matching — no extra LLM call) and
run on the model configured for the suggested tier: trivial→`fast`,
simple/moderate→`balanced`, complex→`capable`.

```toml
[wairu.router]
enabled = false

[wairu.model_tiers]
fast     = { provider = "deepseek", model = "deepseek-chat" }
balanced = { provider = "deepseek", model = "deepseek-chat" }
capable  = { provider = "anthropic", model = "claude-sonnet-4-20250514" }
```

Runtime controls: `/model auto` (REPL, per session) and `--model auto` (`run` /
`fly`, per run). An explicit `--provider` / `--model NAME` always wins — routing
is never applied over a pin.

## Project Intelligence & Hooks

**Project context (F3)** — with `[wairu.project] enabled = true` (default),
wairu looks for a `WAIRU.md` file (nearest one from the working directory up to
the git root) and injects it into the system prompt. It can also inject a short
"Repository state" block (branch, dirty-file count, last 5 commit subjects) when
`git = true`. `wairu init` scaffolds a `WAIRU.md` in a detected project.

**Undo** — `/undo` reverts the most recent retained file mutation. Recorded
patches and supported native single-file edits can be selected by turn and
operation in [`/diff`](#review-several-file-edits-together). Legacy snapshots live
under `.wairu/undo`.

Configure lifecycle hooks as shell commands or argument lists under
`[wairu.hooks]`. Each invocation is bounded by `timeout`.

- `session_start` — once at session init (`WAIRU_SESSION_ID` in env);
- `pre_tool` checks tool invocations. A non-zero exit blocks the tool.
- `post_tool` observes the result and reads its JSON summary on stdin.

```toml
[wairu.hooks]
session_start = "notify-send 'wairu session started'"
pre_tool = ["/usr/local/bin/wairu-tool-guard"]
require_pre_tool = true
post_tool = "logger -t wairu-tool"
timeout = 10
```

With `require_pre_tool = true`, Lite and Darwin require an exit code of zero
from the guard before invoking a tool. A missing guard, startup failure,
or timeout blocks the call. Ordinary pre-tool hooks allow the call after
a startup failure or timeout. Recorded Lite saves each native hook's start
and outcome in the turn journal. Use `wairu turn watch <turn-id>` to follow
hook activity, or `wairu turn show <turn-id>` to read the saved hook status
for each call. The outcome includes duration, exit code when available,
and whether a pre-tool guard allowed the call. A hook with a recorded start
and no settled outcome appears as `unconfirmed`.

Lite saves the tool result before starting its post-tool observer. If the
observer is interrupted, recovery reuses the tool result and leaves the
observer's recorded outcome unconfirmed. Hook commands, arguments and
output stay out of the journal's hook records and native trace metadata.

Lifecycle hooks, native shell tools, and native process jobs receive a
filtered copy of the launcher environment. Wairu and llmcore can still
use the provider keys. Their child processes omit known provider key
variables, suffixed variants such as `OPENROUTER_API_KEY_NEW`, and custom
variables named by `api_key_env_var` in their effective provider settings.
Ordinary values such as `PATH` and the hook's `WAIRU_TOOL_NAME` remain
available to the child.

## Configuration Reference

CLI settings load from package defaults, `~/.config/wairu/config.toml`, and
`--config` or `$WAIRU_CONFIG` in that order. Runtime and MCP scopes take their
override from the explicit profile when supplied, or the user file by default.
`wairu init` creates a commented starter and `wairu config explain KEY`
shows where a setting comes from.

### Workspace preferences

Set `workspace_settings = true` under `[wairu.project]` in your user config
or explicit profile to load the checkout's `.wairu/config.toml`. Outside
Git, Wairu uses the working directory as the root.

```toml
[wairu.interactive]
tui = true
tui_backend = "avui"

[wairu.project]
max_chars = 4096
```

Workspace preferences sit between packaged defaults and trusted file layers.
The supported keys are `wairu.interactive.tui` and `tui_backend`,
`wairu.project.git` and `max_chars`, and the three `wairu.context` caps
`max_context_tokens`, `max_history_turns` and `max_history_tokens`.
`config show` and `config explain` report rejected preferences.

### `[wairu.*]` sections

| Section | Key highlights (one line each) |
|---------|--------------------------------|
| `[wairu]` | `default_provider`, `default_model`, `tui_enabled`, `log_level`, `data_dir` |
| `[wairu.interactive]` | `show_banner`, `auto_save`, `max_history`, `prompt_style` (`simple`/`full`) |
| `[wairu.autonomous]` | `execution_engine` (`lite`/`darwin`/`auto`), `warm_up`, `max_iterations`, `max_cost_usd`, `max_hours`, `confirm_destructive`, `checkpoint_interval`, `escalation_mode`, `resource_throttle_wait_seconds` |
| `[wairu.darwin]` | `streaming`, `repl_routing`, `repl_max_iterations` (Darwin engine only) |
| `[wairu.context]` | `enabled`, `max_context_tokens`, `max_history_turns`, `max_history_tokens` (lite-loop prompt bounding) |
| `[wairu.resilience]` | `max_attempts`, `base_delay`, `max_delay` (retry/backoff for LLM calls) |
| `[wairu.protocol]` | `tool_role` (`auto` prefers native, `off` flattens with paired call IDs for coding batches, `legacy` uses tool-name text blocks) |
| `[wairu.moderation]` | `enabled`, `provider`, `fail_safe`, `default_action`, `default_threshold`, `[wairu.moderation.thresholds]` |
| `[wairu.budget]` | `max_output_tokens`, `council_max_output_tokens`, `warn_tokens`, `warn_usd` |
| `[wairu.project]` | `enabled`, `context_file`, `max_chars`, `git` (WAIRU.md injection + git awareness) |
| `[wairu.hooks]` | `session_start`, `pre_tool`, `require_pre_tool`, `post_tool`, `timeout` |
| `[wairu.router]` | `enabled` (heuristic goal→tier routing) |
| `[wairu.model_tiers]` | `fast` / `balanced` / `capable` = `{ provider, model }` |
| `[wairu.grimoire]` | `enabled`, `repo_path`, `register_plugin_tools`, `register_prompt_registry`, procedural-selection knobs |
| `[wairu.grimoire.skills]` | `enabled`, `tags` (consume runes/rituals as skills — F8) |
| `[wairu.persona]` | `default`; custom personas as `[wairu.personas.<name>]` |
| `[wairu.memory]` | `long_term`, `scope`, `namespace`, `owner`, `purpose`, `recall_top_k`, `[wairu.memory.metastore]` |
| `[wairu.semantiscan]` | `enabled`, `collection`, `strategy`, `top_k`, rerank/retrieval knobs (Darwin external memory) |
| `[wairu.mcp.servers.<name>]` | `transport`, `command`/`args`/`env` (stdio) or `url`/`headers` (sse/http), `enabled`, `allow`, `expose_resources`, `deferred` |
| `[wairu.mcp.serve]` | `allow` (mutating tools exposed by `wairu mcp serve`) |
| `[wairu.plugins.media]` | `enabled`, `max_bytes` (multimodal tools — F12) |
| `[wairu.plugins.web]` | `native_search` (`auto`/`on`/`off` search routing) |
| `[wairu.research]` | `enabled`, `ingest`, `keep_collection`, `max_ingest_bytes` (deep-research preset — F9) |
| `[wairu.daemon]` | `socket_path`, `pid_file`, `log_file`, `shutdown_timeout`, `health_check_interval`, `checkpoint_interval` |
| `[wairu.solver]` | `default_strategy` (`reactive`/`proactive`/`hybrid`) and replan/failure limits (lite engine) |
| `[wairu.transcript]` | `auto_export`, `default_format` (`markdown`/`json`/`text`), `directory` |

### `[llmcore.*]` passthrough

`[llmcore]`, `[llmcore.providers.<name>]`, `[llmcore.storage.*]`,
`[llmcore.embedding]`, `[llmcore.rag]`, and `[llmcore.agents.*]` are passed
through to llmcore's own configuration (provider defaults, session/vector
storage, embeddings, RAG, and Darwin agent settings). See the llmcore
documentation for those keys.

### Environment variables

| Variable | Description |
|----------|-------------|
| `WAIRU_CONFIG` | Path to the config file |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `DEEPSEEK_API_KEY` / `OPENROUTER_API_KEY` / … | Provider API keys |

## Spec-driven workflows

From an OpenSpec or Spec Kit project, use `wairu spec status` to see the
current change or feature, its artifacts, and task progress. Use
`wairu spec init openspec` or `wairu spec init speckit` to initialize the
minimal stock layout in a new project.

In the classic or AVUI terminal, use `/opsx:propose Add service health`,
`/opsx:apply service-health`, or `/speckit.plan`. Use `/spec status` to
check the selected item. Use `--item` when choosing a particular change
or feature.

```bash
wairu spec status --json
wairu spec context speckit plan --item 001-service-health
wairu spec run speckit plan --item 001-service-health --review-tools
wairu spec run openspec apply --item service-health --allow-tool patch_file \
  --require-check 'python -m unittest discover -s tests' --check-timeout 60 \
  --allow-tool run_command
```

The context command displays the artifact revisions and tool scope before
sending any request. Workflow turns use the Lite file tools with the
existing approval policy. The recorded scope follows the turn across
recovery. Planning writes stay within the selected artifacts.

For an existing change with a repository-local OpenSpec schema under
`openspec/schemas/NAME/`, use `/opsx:continue --item CHANGE` to author
the next ready artifact. Preview the dependency decision, template and
permitted output with `wairu spec context openspec continue --item CHANGE`.
Wairu checks the schema, template and selector revisions before admitting
a write to that output. After the artifact exists, the next invocation
can select its dependent work.

Use `/opsx:apply --item CHANGE` to implement a change that uses a local
custom schema. The schema's `apply.requires` determines when implementation
can start. If `apply.tracks` is a glob, Wairu records every matching
checklist and follows those exact files through approval, verification and
resume. A schema with `tracks: null` can still use a verifier for the
implementation. Use `--allow-incomplete-tasks` if a project-wide setting
would otherwise require a checklist for that run.

From the project root, `spec run openspec apply` and `spec run speckit implement`
accept `--require-check COMMAND` to pin a single local verifier and reserve a
tool round for it. Specify `--check-timeout SECONDS` to pin the timeout, or use
the configured shell timeout. Approve the shell with `--allow-tool run_command`
or review its call with `--review-tools`. Review is useful when the verifier
executes project code that the workflow can edit. Wairu records the exit and
uses it to determine whether the implementation was verified. Resume with
`wairu --resume-turn TURN_ID` from the root and reuse the original route and
approval options.

`wairu spec status`, `wairu spec show`, and their `/spec` equivalents show the
latest recorded verification for each change or feature. A checked box can still
lack a passing receipt for the current `tasks.md` revision. The status shows the
recorded exit and turn ID. JSON also includes the result receipt and whether the
task file matches the bytes Wairu observed when the verifier finished.

New checks also fingerprint the project input files before and after the
command. The default covers tracked and unignored untracked Git working
files under the project root, plus the selected `tasks.md`. To check a
specific file selection, repeat `--check-path FILE` for source files, tests
and configuration the verifier depends on. Use this option in a project
without a Git inventory. Paths are literal and relative to the project.
Configure the file count, bytes and scan time with `verification_max_paths`,
`verification_max_bytes` and `verification_scan_seconds` in
`[wairu.spec_workflows]`.

Status keeps the actual verifier exit and separately shows whether the
checked inputs still match. Edits during or after the check invalidate the
freshness evidence. Verifier-generated files belong in ignored locations
when using the Git scope. A new spec verifier stays attached until its
recorded exit so the host can capture both observations.

With `--require-check`, `spec run` includes `spec_verification`, which
records the input and task revisions at turn completion. Exit code 9 reports a failed
verifier or unavailable or stale evidence for the delivered files. JSON
keeps the original process exit under `required_check`. Reopening a closed
turn returns its saved result. Use `spec status` for the current files.

Add `--require-complete-tasks` to require a passing verifier and a fully
checked `tasks.md`. Wairu pins the existing checklist labels and reports
exit 9 if a row remains open or membership changes. Verified partial
implementations report their task progress and can exit successfully.
Set `require_complete_tasks = true` in `[wairu.spec_workflows]` to enable
the gate for verified runs, or pass `--allow-incomplete-tasks` for a
particular partial implementation.

For the same check in a recorded Lite terminal, enter the project root and
start `wairu run --engine lite --record-turns`. Invoke `/spec run` or one of
its implementation aliases in the session.

```text
/speckit.implement --require-check 'python -m pytest -q' --check-timeout 90 --require-complete-tasks
/opsx:apply service-health --require-check 'python -m pytest -q' --check-path src/health.py
```

Quote the verifier as one argument. The turn uses that command under the
normal tool approval and keeps the conversation's `/verify` selection for
other turns. If the terminal exits while approval is pending, reopen it
with `wairu run --resume-turn TURN_ID`. The saved result keeps the check
exit and checklist verdict separately.

To give Swarm workers stock task assignments, repeat `--task` with
OpenSpec IDs such as `1.1` or Spec Kit IDs such as `T001`.
`--source TASK=PATH:FIRST-LAST` attaches the selected lines and their
file digest. Use paths relative to the project root. For example:

```sh
wairu spec swarm speckit --item 001-temperature --model lan-qwen4:qwen4 \
  --task T001 --source T001=specs/001-temperature/spec.md:3-3 \
  --task T002 --source T002=specs/001-temperature/spec.md:5-5
```

Each listed task gets one read-only reviewer. Add `--worktree TASK=ID`
to give that task a writer with an existing managed worktree.
`--draft-check TASK=CHECK` pins a named verifier for that writer.
Use `--preview` to inspect the exact assignment text locally and
`--expect-plan SHA256` to launch the same plan. A repeated
`--request-id` reopens the original batch when the plan matches.
Use `wairu swarm assignment BATCH MEMBER` to inspect what each worker received.

If the tasks are already on a Swarm board, use the saved assignments
directly. The board supplies the item and exact requirement excerpts.

```sh
wairu spec swarm speckit --board "$board" --parent "$conversation" \
  --task T001 --model lan-qwen4:qwen4 --preview
```

The selection must contain ready, unclaimed tasks from one item. Add
`--worktree` and `--draft-check` for a writer. The launch rechecks the
selected board revisions and writers require current matching specs.
The worker receives the saved excerpts in its opening assignment. The
batch is available under `wairu swarm status BATCH` after the board advances.

In a recorded Lite conversation, enroll the imported board with
`/swarm on --board BOARD --budget BUDGET --guarded-stream --route INSTANCE:MODEL`.
Ask Wairu to use a ready spec task by ID. It can read `team_task_board`
and propose `agent_swarm` with `board_tasks` and their current revisions.
Approval shows the exact assignments. Wairu opens the batch and offers
each task to the corresponding worker together. Workers can claim and
submit their assigned task with `team_task_update`. An outstanding offer
can be withdrawn from the board if the worker leaves it unclaimed.

For a verified board writer, add `--worktree ASSIGNMENT --draft-check ASSIGNMENT=CHECK`
to `/swarm on`. `CHECK` names an entry in that worktree's pinned verifier
profile. Wairu runs it after successful edits and gives the worker the
result. A passing check on the submitted files is required to submit.
Review the draft in Council, commit and land it through the worktree
workflow, then apply `spec reconcile` and `spec board-complete` to the
submitted task revision. The board releases dependent tasks after the
landing and checklist update have both settled.

Review a verified writer draft with Council before integrating it.

```sh
wairu council run --spec-draft "$batch/1@1" \
  --seat "maintainer=$maintainer_route" --seat "verifier=$verifier_route"
```

The selector identifies the batch, worker ordinal, and generation.
Append `#RESULT` to require a particular result receipt. Council receives
the original task assignment, selected source lines, the patch from the
draft Git commit, and its passing verifier receipt. Use `--preview-roster`
to inspect the evidence digest and `--expect-evidence SHA256` to bind
the run to that preview. Open a saved decision with `wairu council show ID`
or export its evidence coordinates with `wairu council memo ID`.

Once the reviewed candidate has landed through `wairu worktree land`,
reconcile its task from the target checkout.

```sh
wairu spec reconcile "$batch/1@1"
wairu spec reconcile "$batch/1@1" --apply "$preview_sha256"
```

Use the `sha256` returned by the preview. The command checks that the
landed paths match the verified draft and still match the target, then
updates only the original task checkbox. Use `--landing SHA256` to select
a particular settled landing. Repeat the same `--apply` after an interruption
or to read the saved reconciliation receipt.

If you imported that task into a Swarm board, close its ready board row
using the settled reconciliation’s `sha256` and the current board task
revision. Its dependents become ready when their other prerequisites pass.

```sh
wairu spec board-complete "$board" "$reconciliation_sha256" --parent "$conversation" --revision "$revision"
```

In the owning conversation, use `/spec board-complete BOARD SHA256 --revision N`.
The command checks the original task and requirement excerpts against the
approved delivery and verifies that the landed changes and checked row are
still present. It preserves outstanding offers, claims, and submissions.
Rerunning the same command returns the recorded decision.

For artifact edits, Wairu's tool schema requires `expected_revision`. Copy
the revision from a complete `read_file` result or from `read_file_lines`.
Use `read_file_lines` for bounded ranges when the whole file exceeds the
read limit. Use `absent` to create a file.

Add `--trace-http` with `--trace-file` to inspect supported provider
exchanges. `--trace-http-bodies MINUTES` retains the private wire bodies
for the selected time.

OpenSpec 2.3.0 can optionally validate and merge stock or repository-local
custom schema changes through Wairu. Point `--upstream` to the installed
executable or use the shell PATH for sync and archive.

```bash
wairu spec validate openspec service-health --upstream /path/to/openspec --json
wairu spec sync service-health --upstream /path/to/openspec
wairu spec archive service-health --upstream /path/to/openspec
```

Sync previews canonical spec edits while retaining the change. Archive
previews the move and any spec updates. A nested delta such as
`specs/network/health/spec.md` keeps the same layout under `openspec/specs`.
Repeat the chosen command with its displayed `--apply` digest. A custom
schema's files and templates are part of that reviewed input. Bulk archive
reports overlapping canonical targets so you can review those changes individually.

If `spec sync` is interrupted, repeat `wairu spec sync CHANGE --apply DIGEST`
using the digest you approved. Wairu reuses the saved merge, keeps any
installed spec that still matches it, and finishes the pending files.
If an input or target has changed, inspect the reported conflict before
continuing. Reusing a settled digest prints the original receipt.

Archive uses the same `--apply` recovery. Wairu finishes admitted canonical
edits before moving the original change directory into the dated archive.
If an archive or bulk archive is interrupted, repeat the original command
with its reviewed digest. In a bulk run, Wairu reopens completed members
and finishes the outstanding ones in the original order. The configured
`[wairu.spec_workflows].bulk_archive_max_bytes` bounds the total size of
the batch's retained pre- and post-images.

## Troubleshooting

**No LLM providers configured** — set at least one provider API key in the
environment and confirm with `wairu status`.

**Provider / llmcore unavailable (headless exit code 3)** — the selected
provider could not be reached (missing key, network, or bad `--provider`/
`--model`). Check `wairu status` and your key env vars.
If Wairu can identify a missing credential, it reports the provider instance
and the name of its key environment variable. JSON and JSONL report
`provider_credentials_required`. Restore the key and rerun the command against
the same turn when resuming.

A managed vLLM-compatible gateway that requires a key reports the same
diagnostic when selected through the profile default. New recorded
headless turns open after provider startup succeeds. A Lite turn
enrolled in a named pool starts through the pool's configured routes,
even when the profile's default provider is unavailable.

**MCP commands do nothing / "mcp SDK not installed"** — install the extra:
`pip install "wairu[mcp]"`.

**Memory / retrieval tools missing** — long-term memory and the semantiscan
tools require semantiscan: `pip install "wairu[rag]"` and enable
`[wairu.memory] long_term` / the `semantiscan` plugin.

**Session not found** — list stored sessions with `/resume` inside the REPL, or
start fresh with `wairu run`.

### Debug logging

```bash
wairu --debug run
# Default log file is ~/.local/share/wairu/logs/wairu.log
```

### Getting help

```bash
wairu --help
wairu run --help
wairu fly --help
wairu mcp --help
```
