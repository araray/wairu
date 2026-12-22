# Wairu NEXT in the terminal

[Documentation](../README.md) · [Command directory](../reference/repl.md) · [Maintain a screen](next-theme-authoring.md) · [Swarm](swarm.md) · [Council](council.md)

![A conversation about an overnight crossing in Minuano](next-views/conversation.png)

A ferry leaves at 23:55 and docks at 00:20. A negative trip time looks like a small subtraction error. Before changing the calculation, you might want a reader to check the timetable, a second worker to check midnight and a Council to decide whether equal clock times imply a day or zero minutes. This guide follows that investigation through the AVUI terminal.

The pictures show the actual AVUI cell grid with demonstration data, rasterized at 120 × 36 unless marked otherwise. The Council examples use a disposable local journal. The worker names and phases illustrate a running batch. The loops use the same drawing functions and cadence as the terminal.

[Open the offline gallery](next-views/gallery/index.html) from a local checkout. The gallery pairs each of 20 states with all four views. Use ← and → to compare the same selection across themes, then ↑ and ↓ to follow the workflow. Each address ends with a view and screen, such as `#farol/tally`. If your Git host shows the HTML source, open `docs/guides/next-views/gallery/index.html` in a browser from disk. No server or provider is needed.

## Watch a live session

[![Review the proposed ferry clock in a 123 × 42 Minuano terminal](next-views/minuano-live/review.png)](next-live-session.md)

The [live walkthrough](next-live-session.md) starts with a blank directory and a question about the last ferry. Watch two file reviews, two shell approvals and the usage dashboard in the [42-second recording](next-views/minuano-live/cais-live.gif). The screenshots in that walkthrough show an actual OpenAI session at 123 × 42. Cais is the name of the little program. Minuano stays active throughout.

## Send a screenshot through Darwin

Use `/engine darwin` in a settled conversation, or start either launcher with `run --engine darwin`. Use `/model` to choose a direct vision route without a parent budget. Use `/image "path to screenshot.png"` to stage a file. In NEXT, `/image paste` also stages an image from the clipboard. Enter your question to send the staged images in order.

With `run --engine auto --record-turns`, either launcher can choose Darwin for a complex prompt with staged images. Use `/context QUESTION` to preview the engine and model before sending. If automatic model tiers suggest a text-only model, the image prompt keeps the session's selected vision route.

Darwin records the original image bytes when it admits the prompt. If the terminal stops mid-turn, reopen the same conversation and use `/recovery` then `/resume-turn`. A request whose outcome is unknown requires explicit resend approval. Recovery uses the saved bytes even if the original files moved.

Use `/image-ref list` to find images on settled Darwin replies. Run one of the listed commands to stage its image, then send a new prompt. `/session export --include-images PATH` carries these images into an imported conversation, where `/image-ref list` shows the destination references.

To park the caption and its staged images, press **Alt+Z**, then Enter. Replace `-` on the first line with a memorable name if you want one. Reopen the same conversation in Classic or NEXT and run `/draft list` and `/draft restore NAME`. Review the restored text and attachments in the composer, including after an **Alt+V** view change. Enter sends separately. [Park an unfinished prompt](../../USAGE.md#park-an-unfinished-prompt)

To save an image and question for later, use `/queue pause`, stage the image and run `/queue add QUESTION`. Reopen the same conversation in either launcher with Darwin or recorded Auto. Use `/queue list` to inspect the saved item, `/queue edit ID QUESTION` to change the caption, and `/queue resume` to send it. NEXT also exposes these actions in the queue inspector. A refusal leaves the item paused with its images.

## Take a guided tour without a model account

From the root of a source checkout with Wairu NEXT and AVUI installed in the active environment, choose one of the commands below. Each opens a new disposable project. You can leave your normal Wairu profile as it is.

```sh
python -m benchmarks.next_tour swarm
python -m benchmarks.next_tour council
python -m benchmarks.next_tour usage
```

* **Usage** opens Cais after recording two scripted turns. Press Enter, then 5. Follow [Compare two recorded turns](#compare-two-recorded-turns) to measure the difference between the planner and coder.
* **Swarm** opens Revoada. Press Enter on the prefilled `/swarm` command. Observe the first completed assignment, then follow the second as a new receipt arrives every three seconds. Use Alt+P to expand and Alt+V to compare the layout. Move to member twelve. Its task stays the same when you change views.
* **Council** prepares a local case before opening Farol. It starts a loopback fixture, records two scripted voters, appoints the Guaíba workgroup and records a follow-up vote. The fixture stops before the terminal opens. The model names in the receipts are sample labels. Press Enter on `/polls`, then B. Read the totals, escape, and press 2 to see the workgroup. N opens the editor. Try the three choices in [Prepare a named poll](#prepare-a-named-poll).

Press Esc to return through the screens. All tours support `/theme`, Alt+K and Alt+U. The Swarm and Council tours include `/swarm`. The Council tour also supports `/polls`. A staged vote cannot send a model request from the tour. Use `/quit` to exit and discard the temporary profile and journal. These short commands belong to the [tour script](../../benchmarks/next_tour.py). The normal launcher uses full batch and Council IDs.

## Try a view in one minute

[Install the terminal](getting-started.md#install-the-four-next-views) if needed. Open a project directory and run `wairu-next` in an interactive terminal. To select AVUI explicitly, use the following command.

```sh
wairu-next run --tui-backend avui
```

Start with an empty composer. Type `/theme`, then move the highlight with the arrows. The viewport changes immediately. Esc returns to the accepted view. Open it again and press Enter to accept or S to save. To try the same interaction over an unsent prompt, type a sentence and press **Alt+V**. Every press changes the view. The sentence, its cursor and the active operation stay where you left them.

![The selected view previews in the same terminal](next-views/picker.png)

| Action | Input and scope |
|---|---|
| See the current session, profile and motion preference | `/theme status` |
| Inspect installed names | `/theme list` |
| Pick one for this terminal | `/theme minuano`, `/theme farol`, `/theme revoada` or `/theme cais` |
| Start future sessions with a view | `/theme farol --save` or S in the picker |
| Freeze the illustration | `/theme motion off`. Add `--save` for future launches. |
| Let the illustration move again | `/theme motion on`. AVUI reduced motion still takes precedence. |
| Use plain terminal colors | `/theme terminal` or `/theme auto` |
| Choose a static palette | `/theme light`, `/theme dark` or `/theme high-contrast` |

**Minuano is the NEXT default.** The classic `theme` setting only controls `wairu`. If `next_theme` is absent or unrecognized, NEXT uses Minuano for the session and leaves the file alone. A valid saved NEXT view or static palette takes precedence. If you previously relied on the classic palette carrying over, select it once in NEXT with a command such as `/theme dark --save`. Choose `/theme minuano --save` to restore the illustrated default.

For a separate profile use `wairu-next --config /path/to/profile.toml run --tui-backend avui`. In this example NEXT opens in a still Farol while classic AVUI stays dark. Removing the `next_theme` line brings back Minuano with motion still disabled.

```toml
[wairu.interactive]
theme = "dark"
next_theme = "farol"
next_motion = false
```

## Four ways to read the same session

| Minuano | Farol |
|---|---|
| [![Minuano over the warm ridges](next-views/minuano.png)](next-views/minuano.png) | [![Farol with the lighthouse in the left margin](next-views/farol.png)](next-views/farol.png) |
| The sky changes as the condor crosses the hills. During a conversation the banner gets shorter. Follow the speaker labels and the pending input below. | A daylight palette and a margin for the current operation. The light passes behind the tower and then catches the water on the near side. |
| **Revoada** | **Cais** |
| [![Revoada field guide](next-views/revoada.png)](next-views/revoada.png) | [![Cais sunset and ferry](next-views/cais.png)](next-views/cais.png) |
| The field guide becomes a roster when workers are available. A species can repeat. The member number identifies the worker. | The ferry crosses the Guaíba on a 22-second loop. Use the sequence of saved events to establish what happened. |

The illustrations run independently of any task. A moving light can be present while the terminal is idle. Follow the heading and the active panel for pending approval, questions, failed operations and worker state.

<details>
<summary>Play the motion studies for Minuano, Farol and Cais</summary>

![Wind over the hills](next-views/minuano-loop.gif)

![One rotation of the lighthouse and its reflection](next-views/farol-loop.gif)

![The ferry crossing the Guaíba](next-views/cais-loop.gif)

</details>

## Read the command list at terminal width

Use `/help` for the list and `/help theme` for the full syntax of a single command. Both work locally. The transcript measures the space available when you ask. If you change the window size or switch to a view with a side illustration, run `/help` again for a new layout.

All four terminals below have **123 columns and 42 rows**. In Minuano and Cais the list uses the full width. Farol and Revoada reserve 36 columns for their illustrations. Follow the second line of `/tasks` or `/theme` down the description column. A long alias wraps in the name column. Below 60 available columns each description moves beneath its command.

| Minuano · 123 text columns | Farol · 87 text columns |
|---|---|
| [![Minuano with the complete WAIRU wordmark above the help list](next-views/minuano-help.png)](next-views/minuano-help.png) | [![Help alongside the lighthouse](next-views/farol-help.png)](next-views/farol-help.png) |
| **Revoada · 87 text columns** | **Cais · 123 text columns** |
| [![Wrapped descriptions beside the bird field guide](next-views/revoada-help.png)](next-views/revoada-help.png) | [![Command descriptions beneath a Guaíba sunset](next-views/cais-help.png)](next-views/cais-help.png) |

## Find a command without leaving a draft

Try **Alt+K** in an empty composer and type `swarm`. An exact name or alias comes first, then prefixes, then matches in the help text, source and options. Search words can occur in different fields. Try `swarm changes` to narrow the list. The results come from the command registry in this session. A tour exposes a small set of rehearsal commands. An installed session may include plugins with their own aliases and options.

![Minuano showing six commands whose public text mentions swarm](next-views/gallery/minuano-commands.png)

1. Use ↑ and ↓ to read each result. PageUp and PageDown jump by a screenful. Press Tab to focus the help, scroll it, then Tab to return to search.
2. With the search field focused, press Enter. The canonical name appears in the composer, even if you searched by alias. For example, `/swarm ` has a trailing space for the task or subcommand.
3. Read the draft. Add the arguments you want. Submitting from the composer is a separate decision. Commands that dispatch workers or models can incur charges.

If you started with `/sw`, the search opens on `sw`. Enter replaces the slash prefix. Try again from `/swarm inspect the ferry timetable`. The **Draft protected** hint means you can look up syntax without replacing your arguments. Esc returns you to the same cursor. Selections, staged images and commands held during a busy turn also protect the draft. If the command registry changes underneath a selection, reopen the browser.

When the terminal reserves Alt+K, submit `/help --browse`. Plain `/help` lists commands in the transcript. `/help swarm` prints one entry. Browsing uses the registry's published text, so a context-dependent completion may still require Tab in the composer.

## Review a Grimoire recipe

Use `/skills` to find an installed recipe, then enter `/skills run RECIPE_ID`
with its actual identifier. Read the plan before choosing an action. Focus starts
in the plan. **Tab** moves to **Cancel**, then **Render**. **Shift+Tab**
moves back. Press **Enter** on **Render** to evaluate the recipe.

**Ctrl+C** closes the review without rendering and returns focus to the
composer. While the review is open, cancellation stays inside the dialog.
If rendering has already started, use `/cancel` to stop waiting for the
result.

## Read a run snapshot

Open **Alt+U** while the assistant is working, or submit `/usage view`. The dashboard takes a local snapshot. Read the full selected value below the rule, including any qualification cut off in the table. Use ↑↓ to move, Tab to switch between rows and details, **R** to take another reading and Esc to return. Alt+V keeps the current page, selection and draft. If the heading reports a pending approval, return to chat and inspect the request with Alt+R.

![Revoada with two named serving routes and the observed input and output counts](next-views/gallery/revoada-usage.png)

| Key | Question | Equivalent report |
|---|---|---|
| 1 Run | How much has this process observed? | `/usage run` |
| 2 Last | What happened during the current or most recent turn? | `/usage last` |
| 3 Status | Which engine, route and permissions are active? | `/status`. Open here directly with `/status view`. |
| 4 Saved | What was recorded for this conversation? | `/usage recorded` |
| 5 History | Which closed turn changed the totals? | `/usage history --limit 10` with older pages available |
| 6 Workspace | What other recorded activity belongs to this project? | `/usage workspace` |
| 7 Latency | What do the available provider attempts say about timing? | `/status latency` |
| 8 Tools | How much time did local tools take? | `/status tools` |
| 9 Queue | Which standalone Lite or Darwin turns need attention? | `/status workspace`. Open the queue directly with `/status workspace view`. |

Read the Run chart from left to right. Solid cells show input tokens. Shaded cells show output. The longest fully measured route sets the scale. In the capture, the coder processed 19,898 input tokens and returned 4,974 output tokens. A short bar can hide a small output segment through rounding. Use the numbers for arithmetic. A route that lacks either count on a call shows **Partial coverage**. Rows below the chart retain the route details and coverage, even if the terminal is too short for a chart. Up to four routes fit in the chart.

Keep the scopes separate. Run can include merged workers and side questions. A saved turn may also appear in the conversation and workspace totals. Adding those totals double-counts work. An estimated price, a reported provider fee and a settled budget entry answer different questions. Opening these pages never requests a provider balance. Use `/usage account INSTANCE` separately if you want a supported provider lookup.

The queue shows up to five open turns and the most recent finished turn. Select a row to see its full ID, recorded route, saved cursor and required shell check when available. **R** reloads the receipts and keeps the selected turn when it is still visible. Use the displayed `wairu turn watch ID` or `wairu turn recovery ID` from a shell for further inspection. Classic `wairu` shows the same turn records in its `/status workspace` text report.

When a failed Lite turn already has a repair, **Saved repair** shows its latest attempt and **Inspect saved repair** names the exact child to inspect. A repair row shows its ordinal and original limit. The shell inspection works even after the queue advances to a newer finished turn.

For a standalone Lite or Darwin turn using a private Council, the
queue shows the recorded call allowance and the child it is waiting
for. **Council recovery** shows a command for the exact child or for
the parent once the memo is sealed. A live Council offers a watch command. Run a
displayed command from the original workspace with its original profile.

## Compare two recorded turns

In a checkout try `python -m benchmarks.next_tour usage`. Press Enter to open the run page, then **5**. The tour writes two synthetic turns to its own local journal. An actual session needs closed recorded turns in the current conversation. A fresh session may have live counters with no history yet.

![Farol with a pinned turn, a different selected turn and one incomplete observation](next-views/gallery/farol-history.png)

1. History lists the newest closed turn first. A full bar represents the highest complete provider token total **on this page**. An incomplete observation has no bar and remains inspectable when its receipts verify. Enter opens a single report. Esc returns to history.
2. Move to the older turn, the planner in the tour. Press **A** to pin it on the left. A second A on the same turn releases it. Use **N** for older pages or **P** for newer ones. The full identity stays pinned as you page.
3. Select a different turn, the coder in the tour. Press **C**. Check the left and right IDs and scroll up to inspect the serving routes. A positive change means the right turn used more. Here input rises from 2,080 to 5,780, a change of **+3,700**. Reversing the comparison changes the sign.
4. Read the fractions. `1/1` means one of one possible observations supplied the measurement. Wairu reports changes only when both sides have full coverage for the metric. A missing change is not evidence that performance stayed constant.
5. Esc returns to the selected history row. Press Esc again to return to the draft. If the scope changed while you were reading, reopen the dashboard for the new conversation.

![Cais comparing receipt timing with coverage and a signed delta](next-views/gallery/cais-compare.png)

The gallery uses a longer fixture with nine turns, including one with local estimates. Its timestamps reflect local journal writes. Use the tour to learn the controls and your own repeated measurements to evaluate performance.


## Watch a Swarm

Start with the [Swarm guide](swarm.md) to configure allowed work, routes and a budget. For our example, give each worker a single question. Which trips span midnight? Does equality already mean zero? Which fixtures demonstrate this? Check each scope before approving a launch.

![Revoada assignment picker with the boundary reviewer selected](next-views/swarm.png)

When the composer advertises **F2 workers**, press F2. To follow a recorded batch in this workspace, run `/swarm watch BATCH` with its full ID. The grid summarizes the batch above the original graph. Each title is followed by its latest observed activity. A small grid becomes a series of pages as the batch grows.

To require a particular file in a fresh writer draft, use
`/swarm launch --draft --require-edit-path "1=regression check.py"`.
Write the assignment, open **F2**, and use **F4** to select a worktree
that owns the file. **F8** shows the required files for the selected
position before launch. Esc returns to the same worker and draft.

![A five-worker roster with a selected reviewer, a waiting worker and a queued task](next-views/roster.png)

Read the example from the top. Generation 2 has **one settled out of five**. Two are working. One awaits a provider. One is still queued. The selected second worker appears in the grid, the graph and the bird column. The graph supplies detail and keeps the keyboard focus. Use the arrows to follow a worker, Enter for its detail and the on-screen commands for available results, messages, reads or retries. F2 in the open roster returns to the previous view. A read-only watcher has fewer actions than an owner.

| Marker | Meaning | What to check |
|---|---|---|
| `···` | Queued | A dispatch hold can stop new work. |
| `■··` | Waiting or in cooldown | Read the phase before intervening. |
| `■■·` | Active | Look for a model request, tool group or verification checkpoint. |
| `■■■` | Completed | A result link, when present, opens the recorded report. |
| `!` or `x` | Failed or stopped | These count as settled. Check the outcome before repeating anything. |
| `?` | Another recorded state | Read its exact wording. A saved reply can still need settlement. |

With the graph focused, press **Alt+P** to expand progress. Press again for graph only and once more to return to the summary. This is useful when comparing a dozen workers on a small display. The board follows the selected member automatically. History nodes beneath a worker never increase the denominator. No symbol is a completion percentage or a time estimate.

![Cais showing the same worker assignments and progress](next-views/progress.png)

![The expanded grid tracks all twelve assignments, including eight still in the queue](next-views/gallery/revoada-progress.png)

In the expanded example, **one of twelve** workers has settled. Read the second row of each card to distinguish a worker waiting for its provider from the eight workers that have yet to start. To check the last assignment, follow the selection to member 12. In Revoada the margin moves to the page containing members 9–12.

If the journal or host becomes unavailable, the graph may retain the last observation. The live totals are withdrawn. Wait for a verified refresh before using them to decide which worker needs attention. [See the interrupted refresh in Cais](next-views/gallery/cais-disconnected.png).

## Follow a Council vote

Press **F3** in the composer to start selecting seats. Review the question, allowed evidence, roles, route and budget before any paid action. For a finished decision, **F5** opens history. Use `/council history --workspace` if the parent was recorded from another conversation in the same workspace.

![Cais with a history of decisions about the crossing](next-views/council.png)

Enter opens a decision. Inspect sealed ballots, sources and dissent where available. To compare decisions, mark at least two rows with Space in history and press d. For follow-up work, select **Polls · workgroups · evidence requests** in the memo. The same browser opens directly with `/council polls PARENT`, `/council workgroups PARENT` or `/council requests PARENT`. Replace `PARENT` with the full ID. The history label shows only a prefix.

| Key | Inspect | Next step |
|---|---|---|
| 1 | Named child polls, latest first | Check voters, seal and budget. Enter opens the selected child's saved decision or pending receipts. **B** reads its sealed ballots. |
| 2 | [Workgroups](../COUNCIL_WORKGROUPS.md) | Check the current revision, invited seats and roles. N uses this group. |
| 3 | [Evidence requests](../COUNCIL_EVIDENCE_REQUESTS.md) | Read who needs what, why, and which polls already responded. |
| 4 | Parent records | Open the decision, sealed ballots, audits or [usage](../COUNCIL_USAGE.md). |
| R | Current tab | Reread the local journal. |
| Tab and arrows | Scrolling details | Read long records, then return to the list. |
| Esc | Back one level | Return to the same memo row or leave a direct inspection. |

| Follow-up vote | Parent evidence |
|---|---|
| [![A closed vote with its two pinned routes](next-views/polls.png)](next-views/polls.png) | [![Parent ballots selected on the records tab](next-views/records.png)](next-views/records.png) |

### Read a close vote

Highlight a poll on tab **1** and press **B**. Check the child ID above the question. The round and seal identify which vote you are reading. Each bar shows the option’s share of the counted votes, rounded to sixteen cells. Trust the integer counts for close results. Two votes out of two counted can still represent fewer people than the invited seats. A round with zero counted votes has empty bars.

![Farol showing counted votes and the original sealed report](next-views/gallery/farol-tally.png)

Scroll down for the recorded outcome and individual ballots. Check dissent before using the result. The longest bar alone cannot tell you whether the Council reached a decision. **Esc** returns to the same poll. To compare with the original decision, press **4**, choose **Sealed ballots and dissent** and press **Enter**. If a child has no seal yet, inspect its receipts with Enter on tab 1 and refresh with R later. Reading a poll never restarts it.

### Prepare a named poll

A follow-up poll requires a closed parent with a sealed round. It creates an independent question. Use a fresh name if you change the decision. In the browser press **N**, then use Tab to fill the four lines. Here is an example for a parent with seats named `reader` and `skeptic`.

![Poll editor with a question and three options](next-views/form.png)

* **Poll name** identifies this child under its parent. The example uses `overnight`.
* **Question** asks for one decision. “Which crossing needs a regression test first?” is narrow enough for each seat to answer independently.
* **Options** takes two to twelve distinct choices separated by `|`. The example offers the last departure, first arrival or both.
* **Voting seats** accepts names separated by spaces. Leave it blank for the full eligible parent roster or when starting from a workgroup. F2 in the form toggles reuse of prior evidence grants. The default is off.

**Enter in the form only previews.** Check the named seats, routes, source counts, plan, parent seal and any budget or workgroup revision. A zero source count is significant. A reviewer asked for evidence may have received none.

![Cais preview with independent voters, source counts and plan digest](next-views/preview.png)

Esc returns to the fields. **S stages the command** in an empty composer. A draft you were already writing is protected. **Enter from the composer can spend money.** The command carries `--expect-plan` so a changed roster or grant requires a fresh review. If the terminal disconnects after submission, reopen the polls list before trying again.

For [linked evidence requests](../COUNCIL_EVIDENCE_REQUESTS.md), fresh citations, question files, literal vertical bars in an option or a separate budget, use the [full poll command](../COUNCIL_POLLS.md). A new poll from the requests tab never silently grants access or marks a request answered. Use explicit typed options for filtered workgroups and machine-readable reports.

## Review an approval in a small terminal

| 120 × 36 | 80 × 24 |
|---|---|
| [![Approval beside the lighthouse](next-views/approval.png)](next-views/approval.png) | [![Same unanswered request with the margin removed](next-views/compact.png)](next-views/compact.png) |

Read the path and proposed change, then check which grant is being requested. Resize or change the view with Alt+V before answering. The review and draft survive. Leaving the inspection returns to the request. Only an explicit answer grants or refuses the action.

If artwork is missing, first check `/theme status`. Try a 120 × 36 window. Below 116 columns the bird and lighthouse margins give their space back. Below 100 columns the landscape banners disappear. The heading yields below 64 columns or 22 lines. When the terminal intercepts Alt+V, use a typed theme choice from the composer instead. When a save fails, keep a session-only choice and check which profile you opened.

For implementation and verification, see [the maintainer's guide](next-theme-authoring.md).
