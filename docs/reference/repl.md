# REPL command reference

[Documentation](../README.md) / [Terminal guide](../guides/terminal.md) / Slash commands

Enter these at Wairu’s prompt. A leading slash selects a command. Use
`/help` for the current registry and `/help verify` for the syntax of
one command. Command names are case insensitive. Availability depends on
the engine, client, enabled integrations and current turn. Plugins can add
commands. For shell syntax, see the [CLI](cli.md).

## NEXT views and team navigation

[Illustrated key guide](../guides/next-views.md) · [Full poll syntax](../COUNCIL_POLLS.md)

| Context | Input | Effect |
|---|---|---|
| NEXT composer | Alt+K or `/help --browse` | Search help, aliases, options and plugins. Enter places a canonical name in an empty draft or replaces a simple slash prefix. |
| Command browser | ↑↓, PageUp, PageDown, Tab | Choose a result, move by a page or switch between search and scrollable help. Esc returns to the composer. |
| NEXT composer | Alt+U or `/usage view` | Open a run snapshot. `/status view` starts on page 3. `/status workspace view` opens page 9 for standalone turns. Plain `/usage` and `/status` write reports. |
| Activity dashboard | 1–8, ↑↓, Tab, R | Choose Run, Last, Status, Saved, History, Workspace, Latency or Tools. Inspect one value, switch focus or refresh. |
| Turn history | N, P, Enter, A, C | Older page, newer page, full turn report, pin or release the left turn, compare with the cursor. Esc backs up one level. |
| NEXT composer | `/theme [NAME] [--save]` | Minuano is the default. Choose it, Farol, Revoada or Cais. Omit the name to open the picker. `--save` updates only `next_theme` for a NEXT view. |
| NEXT composer | `/theme motion on` or `/theme motion off` | Set motion. Append `--save` to persist it. |
| NEXT workspace outside the picker | Alt+V | Cycle illustrated views without submitting a draft. |
| Active Swarm or recorded batch | F2 from the composer or `/swarm watch BATCH` | Inspect progress and the graph. Alt+P with graph focus changes the split. |
| Council memo | Polls · workgroups · evidence requests | Browse the parent and child records. Direct entry uses `/council polls PARENT`, `/council workgroups PARENT` or `/council requests PARENT`. |
| Council polls | B or Enter | B shows the selected child’s counted votes and sealed report. Enter opens its memo or receipts. Use tab 4 for the parent. |
| Council browser | 1–4, R, N | Switch tabs, refresh, prepare a vote. In the form F2 toggles evidence reuse. Enter previews. S in the preview stages for review in chat. |
| Classic or NEXT prompt | `/council retry-ballots ID --replace SEAT=INSTANCE:MODEL --preview` | Inspect a closed Council's replacement plan. Use `--expect-retry CHILD_ID` to run the reviewed plan. |

## Function keys in the wairu-next composer

When the AVUI chat composer has focus, F5 opens council history, F6 opens
the model picker and F7 opens tasks. To inspect long-term memory, enter
`/memory`. To show the current persona, enter `/persona`.

| Focus | F5 | F6 | F7 |
|---|---|---|---|
| Chat composer | Council history | Models | Tasks |
| Swarm assignment draft | Reload the selected preset | Browse presets when available | Follow the draft’s displayed actions |

A focused dialog has its own shortcuts. Return to the composer to use its
keys. For example, `/help swarm` describes the draft’s preset controls.
The older F5, F6 and F7 labels in the classic engine, memory and persona
help refer to project milestones. They do not assign keys to these commands.

## Choose by intent

| You want to… | Try this sequence |
|---|---|
| See which model will answer | `/status` → `/model` → `/effort` |
| See what a prompt will include | `/context Explain the parser` → `/tools` |
| Review before changing a file | `/permission ask` → `/plan on` → submit the task → `/plan show` |
| Leave an unaccepted plan | `/plan off` |
| Require a passing check | `/verify python -m unittest -q` → `/verify reserve` → submit the task → `/verify off` |
| Change a run in progress | `/steer Preserve the existing public API` |
| Save a separate task for later | `/queue add Review the resulting diff` → `/queue list` |
| See what changed | `/diff TURN_ID` for recorded edits or `/diff workspace --unstaged` for live Git changes |
| Check evidence for a review | `/findings run MANIFEST -- PROMPT` and `/findings show [TURN_ID]` |
| Shorten a long conversation | `/compact --preview --keep-recent 6` → review → `/compact --commit PROPOSAL --keep-recent 6` |
| Find a pending decision | `/recovery` → inspect the request → `/resume-turn` when appropriate |
| See which turn ran and what it used | `/status` for the recorded engine, route and context. `/usage last` for its usage and `/usage last --attempts` for its calls |

Classic `wairu run --record-turns` and AVUI `wairu-next` support the
same coordination commands in recorded `/engine auto` mode. Use
`/swarm on` to grant worker access or `/council tool on PRESET --budget ID`
to grant private consultations. Lite and Darwin draw from the same Council
call limit. `/council tool status` shows the engines covered by the grant.
Swarm history forks and specification boards keep the parent on Lite.
For interrupted work, `/recovery` identifies the pending batch or
consultation and the action to continue it on its saved engine.

## Alphabetical index


[A–F](#af) · [G–M](#gm) · [N–R](#nr) · [S–Z](#sz) · [Workflow shortcuts](#workflow-shortcuts)

## A–F

| Command | Aliases | Purpose |
|---|---|
| `/add-dir` | — | Attach a read-only reference directory in Lite or recorded Auto. Use `list` or `remove PATH`. |
| `/archive` | — | Continue from the verified prefix with `/archive` CURSOR from `/archive-review` |
| `/archive-review` | — | Review the verified prefix and effects of an interrupted turn |
| `/artifacts` | — | Browse retained decisions, media, and research in this workspace |
| `/attach` | — | Stage image files and insert workspace references in AVUI. `/attach` PATH [PATH …] |
| `/auth` | — | Manage provider keys |
| `/btw` | `/side` | Ask a side question from the completed conversation. `/btw` [QUESTION] |
| `/cancel` | — | Stop the active turn in the owning AVUI terminal and pause waiting follow-ups. `/cancel` |
| `/clear` | `/cls` | Clear the screen |
| `/compact` | — | Compact older Lite context and keep the full transcript |
| `/config` | — | Apply MCP profile edits with `/config` reload |
| `/context` | — | Show the latest context or preview a draft with `/context [--route INSTANCE:MODEL ...] [--text] DRAFT`. Recorded Auto forecasts Lite or Darwin from the draft. Use `--track` for recorded Lite or `--recovery [TURN_ID]` for saved decisions |
| `/copy` | — | Copy the latest completed assistant reply to the clipboard. `/copy` |
| `/cost` | — | Show token usage and estimated cost |
| `/council` | — | Consult selected models and inspect recorded decisions. Use `/council` for options |
| `/dictate` | — | Transcribe a workspace recording into an unsent draft. `/dictate` PATH |
| `/draft` | — | Park chat text and staged images. `/draft [list [QUERY]]`, `/draft save NAME TEXT`, `/draft restore NAME`, `/draft drop NAME`. Use `-` for a generated name or Alt+Z to prepare a save from the current composer. |
| `/diff` | — | Review recorded edits or current Git changes |
| `/findings` | — | Run and reopen a source-checked review in recorded Darwin |
| `/editor` | — | Choose the editor launched by Ctrl+G in AVUI. `/editor` [COMMAND\|auto] |
| `/effort` | — | Show reasoning levels or use `/effort` LEVEL (default clears) |
| `/engine` | — | Show the engine and recording mode, or switch with `/engine lite`, `/engine darwin` or `/engine auto`. Auto can route recorded turns |
| `/export-md` | `/export` | Export the visible conversation. `/export-md` [PATH] |
| `/fork` | — | Fork a settled Lite or Darwin reply with `/fork` [TURN] [--name NAME] |

[Index ↑](#alphabetical-index)

## G–M

| Command | Aliases | Purpose |
|---|---|
| `/goal` | `/g` | Manage goals |
| `/help` | `/h`, `/?` | List commands or use `/help` COMMAND for syntax |
| `/history` | — | Browse settled exchanges, read `TURN [--lines FIRST-LAST]`, or find saved file ranges with `/history files PATH [--line N] [--before TURN]` |
| `/image` | `/img` | Stage an image with `/image` PATH or submit it with `/image` PATH MESSAGE. Use a Lite or Darwin vision route |
| `/image-ref` | — | List saved Darwin images with `/image-ref list [LIMIT]`, or reattach one with `/image-ref REF [MESSAGE]`. Existing handoff references also work. |
| `/import-sessions` | — | Import settled conversation text with `/import-sessions` kimi\|deepseek PATH |
| `/index` | — | Rebuild with `/index` [DIRECTORY] [--keyword-only] |
| `/init` | — | Analyze this checkout and create or update its AGENTS.md through the normal edit review |
| `/jobs` | — | List jobs or use `/jobs` read ID [stdout\|stderr] [OFFSET], `/jobs` attach ID [OFFSET], `/jobs` stop ID or `/jobs` detach ID |
| `/login` | — | Register a key with a hidden prompt. `/login` [INSTANCE] |
| `/logout` | — | Clear the session and vault keys for a provider. `/logout` [INSTANCE] |
| `/lsp` | — | Query the configured language server for a workspace file |
| `/mcp` | — | Inspect the MCP servers enabled in this conversation |
| `/memory` | — | Inspect long-term memory |
| `/model` | `/models` | Choose a provider, model and reasoning effort |

[Index ↑](#alphabetical-index)

## N–R

| Command | Aliases | Purpose |
|---|---|
| `/new` | — | Start a fresh conversation and keep the previous one |
| `/notices` | — | Open recent activity notifications in AVUI |
| `/open` | — | Open a workspace file in the local AVUI editor. `/open` PATH [LINE] |
| `/participants` | — | Invite and address read-only personas in this conversation |
| `/permission` | — | Inspect or change tool approval for this terminal conversation |
| `/persona` | — | Show, switch, or clear the active persona |
| `/plan` | — | Review a recorded session plan with `/plan` on, show, accept or revise |
| `/provider` | `/providers` | Choose a provider, with key setup for missing credentials |
| `/queue` | — | Manage waiting follow-ups. `/queue` [list\|manage\|add TEXT\|pause\|resume\|remove ID\|move ID POSITION\|edit ID [TEXT]]. Darwin and recorded Lite save the queue with the conversation. In AVUI, `/queue manage` opens the queue and `/queue edit ID` opens the editor |
| `/quit` | `/exit`, `/q` | Exit Wairu. `/quit` --after-turn waits for the current turn in AVUI |
| `/quote` | — | Stage numbered workspace lines in an unsent AVUI draft. `/quote` PATH FIRST [LAST] |
| `/recovery` | — | Inspect the pending turn and spending holds. `/recovery` pick opens actions. `/recovery` route reviews a model change for a restorable first prompt. `/recovery` draft TURN_ID restores the archived prompt and any saved images. `/recovery` skip-hook CURSOR [--resume] keeps an interrupted hook outcome unknown |
| `/reload` | — | Reload the profile and reopen this conversation in the same terminal |
| `/resolve-mcp` | — | Attach an observed result. `/resolve-mcp` TURN_ID EFFECT CURSOR RESULT_FILE |
| `/resolve-shell` | — | Record an interrupted shell outcome. In a Darwin conversation, `/recovery pick` lets you review a JSON result or enter a reason the exit is unknown, then resume separately. The direct command takes the turn, effect and cursor shown by `/recovery`. Lite uses a numeric effect sequence. Darwin uses its invocation ID. `/resolve-shell TURN_ID EFFECT CURSOR RESULT_FILE` or `/resolve-shell TURN_ID EFFECT CURSOR --unknown "REASON"` |
| `/resume` | — | List or reopen conversations |
| `/resume-turn` | — | Reopen the pending recorded turn in this terminal |
| `/retry-provider` | — | Authorize one resend with `/retry-provider` CURSOR [--retry-read-timeout SECONDS] [--resume] from `/recovery` |
| `/review` | — | Review the complete tracked Git change. AVUI opens a draft with the captured patch |
| `/rewind` | — | Open a new branch at a settled Lite or Darwin reply. `/rewind` [TURN] [--name NAME] |

[Index ↑](#alphabetical-index)

## S–Z

| Command | Aliases | Purpose |
|---|---|
| `/save` | — | Save current session |
| `/schedule` | — | Inspect or control a workspace schedule |
| `/schema` | — | Show, set or clear the response schema for new turns. `/schema` [FILE\|off] |
| `/search` | — | Search verified workspace code. `/search` QUERY [--path PATH] [--strategy STRATEGY] [--collection NAME] [--generation ID] [--top N] |
| `/secondary-model` | — | Choose the model for fresh independent swarm workers |
| `/session` | — | Show session info or export history. Use `--include-images` for a private image archive or `--redacted` for shareable text. |
| `/sessions` | — | Browse workspace conversations with `/sessions` [SEARCH], `/sessions` --pending or `/sessions` --turns SEARCH |
| `/settings` | — | Inspect session route and effective settings. `/settings` [--disk\|--diff] [KEY] |
| `/shell` | — | Open a local terminal or run one command. `/shell` [COMMAND] (shortcut: ![COMMAND]) |
| `/skills` | — | `/skills`               List available skills and recipes |
| `/spec` | — | Inspect and run OpenSpec and Spec Kit workflows |
| `/status` | `/s` | Show session status, provider setup or recent route outcomes |
| `/steer` | — | Guide a recorded turn at its next model boundary. `/steer` TEXT or Ctrl+S in AVUI |
| `/swarm` | — | Review with parallel workers. In AVUI, `/swarm` opens the swarm list |
| `/tasks` | `/task` | Browse jobs and swarm workers. `/tasks` reviews [--before CURSOR] lists saved background reviews |
| `/theme` | — | Choose the AVUI palette. `/theme` [list\|status\|NAME [--save]] |
| `/title` | `/rename` | Show or change the conversation title. `/title` [TEXT] |
| `/todos` | — | Inspect tasks and their linked criterion evidence |
| `/tools` | — | Inspect the session tool catalog and explain availability. `/tools receipt SEQUENCE` opens a saved result |
| `/tower` | — | Coordinate managed worktrees in this Git repository |
| `/trace` | — | Inspect private or shareable traces |
| `/undo` | — | Revert the most recent file mutation. `/undo TURN --operation N` previews one recorded edit. `/undo TURN --all` previews a settled turn's recorded file edits together. Apply with the exact `--apply DIGEST` from the preview. |
| `/usage` | — | Show token, caching, context and cost coverage |
| `/verify` | — | Choose the required shell check for new coding turns |
| `/version` | — | Show the installed Wairu version |
| `/worktree` | — | Review and integrate committed changes in a managed worktree |

[Index ↑](#alphabetical-index)

### Inspect a saved file read

In either launcher, run `/status tools read_file_lines` or
`/status tools read_file_ranges`. If Darwin retained the result, its
**Saved file read** row gives the exact command
`/tools receipt SEQUENCE --turn TURN --output`. It shows the saved
numbered lines under the normal receipt redaction policy even if the file
has since changed. Use `--offset N` and `--limit N` for longer output.
Interactive Darwin retains eligible reads when `repl_read_observation_bytes` in
`[wairu.darwin]` is greater than zero at the time of the read.

The agent can also look up those numbered reads after switching engines
in a recorded conversation. It uses `recall_conversation` with `turn_id`
and `file_reads={}` to find receipts, or with `file_reads.path` to find a
file's earlier reads when the turn is unknown. Set
`lookup_file_reads = false` in `[wairu.history]` to disable these options
for new turns.

## Workflow shortcuts

These shortcuts depend on the spec workflow and alias settings. Use [the spec guide](../guides/spec-workflows.md) to inspect the project and target before authoring.

| Command | Aliases | Purpose |
|---|---|
| `/opsx:apply` | `/opsx-apply`, `/openspec-apply-change` | Work through the selected tasks. Check off each task after its implementation is verified |
| `/opsx:archive` | `/opsx-archive`, `/openspec-archive-change` | Apply a reviewed delta merge and archive the change |
| `/opsx:bulk-archive` | `/opsx-bulk-archive`, `/openspec-bulk-archive-change` | Review overlapping changes before applying any archive |
| `/opsx:continue` | `/opsx-continue`, `/openspec-continue-change` | Author the next ready missing artifact in the stock dependency order |
| `/opsx:explore` | `/opsx-explore`, `/openspec-explore` | Explore the problem using existing specifications. Present options and open questions |
| `/opsx:ff` | `/opsx-ff`, `/openspec-ff-change` | Author the remaining planning artifacts in dependency order |
| `/opsx:new` | `/opsx-new`, `/openspec-new-change` | Create the change scaffold and its .openspec.yaml metadata using the admitted stock schema |
| `/opsx:onboard` | `/opsx-onboard`, `/openspec-onboard` | Explain the stock workflow with the existing projects and changes as examples |
| `/opsx:propose` | `/opsx-propose`, `/openspec-propose` | Create the change metadata, proposal, delta specifications, design, and task list. Give each new capability an authored Purpose section. Stop at the plan |
| `/opsx:sync` | `/opsx-sync`, `/openspec-sync-specs` | Merge change deltas into the canonical specifications |
| `/opsx:update` | `/opsx-update`, `/openspec-update-change` | Update the existing change's planning artifacts and reconcile them against the request |
| `/opsx:verify` | `/opsx-verify`, `/openspec-verify-change` | Review the implementation against the requirements, design, and tasks. Cite exact findings |
| `/speckit.analyze` | `/speckit-analyze` | Review specification, plan, and tasks for gaps, conflicts, and constitution violations. Cite evidence |
| `/speckit.checklist` | `/speckit-checklist` | Author a feature-specific requirements-quality checklist |
| `/speckit.clarify` | `/speckit-clarify` | Identify ambiguities and use native questions for decisions. Record only answers the user supplies |
| `/speckit.constitution` | `/speckit-constitution` | Author the project constitution, retaining deliberately chosen principles |
| `/speckit.converge` | `/speckit-converge` | Assess the implementation and add evidence-backed remaining tasks without marking unfinished work complete |
| `/speckit.implement` | `/speckit-implement` | Implement the selected tasks and check off only verified outcomes |
| `/speckit.plan` | `/speckit-plan` | Use the specification and constitution to write the plan and applicable design artifacts |
| `/speckit.specify` | `/speckit-specify` | Write a testable feature specification at the selected path. Record the feature_directory selector and preserve other JSON keys |
| `/speckit.tasks` | `/speckit-tasks` | Translate the accepted plan into testable ordered tasks. Preserve existing completed task evidence |

[Index ↑](#alphabetical-index)
