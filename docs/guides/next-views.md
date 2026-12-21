# Wairu NEXT in the terminal

[Documentation](../README.md) · [Command directory](../reference/repl.md) · [Maintain a screen](next-theme-authoring.md) · [Swarm](swarm.md) · [Council](council.md)

![A conversation about an overnight crossing in Minuano](next-views/conversation.png)

A ferry leaves at 23:55 and docks at 00:20. A negative trip time looks like a small subtraction error. Before changing the calculation, you might want a reader to check the timetable, a second worker to check midnight and a Council to decide whether equal clock times imply a day or zero minutes. This guide follows that investigation through the AVUI terminal.

The pictures show the actual AVUI cell grid with demonstration data, rasterized at 120 × 36 unless marked otherwise. The Council examples use a disposable local journal. The worker names and phases illustrate a running batch. The loops use the same drawing functions and cadence as the terminal.

[Open the offline gallery](next-views/gallery/index.html) from a local checkout. The gallery pairs each of 16 states with all four views. Use ← and → to compare the same selection across themes, then ↑ and ↓ to follow the workflow. Each address ends with a view and screen, such as `#farol/tally`. If your Git host shows the HTML source, open `docs/guides/next-views/gallery/index.html` in a browser from disk. No server or provider is needed.

## Take a guided tour without a model account

From the root of a source checkout with Wairu NEXT and AVUI installed in the active environment, run either command below. Each opens a new disposable project. You can leave your normal Wairu profile as it is.

```sh
python -m benchmarks.next_tour swarm
python -m benchmarks.next_tour council
```

* **Swarm** opens Revoada. Press Enter on the prefilled `/swarm` command. Observe the first completed assignment, then follow the second as a new receipt arrives every three seconds. Use Alt+P to expand and Alt+V to compare the layout. Move to member twelve. Its task stays the same when you change views.
* **Council** prepares a local case before opening Farol. It starts a loopback fixture, records two scripted voters, appoints the Guaíba workgroup and records a follow-up vote. The fixture stops before the terminal opens. The model names in the receipts are sample labels. Press Enter on `/polls`, then B. Read the totals, escape, and press 2 to see the workgroup. N opens the editor. Try the three choices in [Prepare a named poll](#prepare-a-named-poll).

Press Esc to return through the screens. In chat, `/theme` and `/swarm` are available in either tour. The Council tour also supports `/polls`. A staged vote cannot send a model request from the tour. Use `/quit` to exit and discard the temporary profile and journal. These short commands belong to the [tour script](../../benchmarks/next_tour.py). The normal launcher uses full batch and Council IDs.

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

For a separate profile use `wairu-next --config /path/to/profile.toml run --tui-backend avui`. A saved NEXT choice uses `next_theme`. A valid explicit shared `theme` is the fallback, followed by Minuano. A saved motion setting has a separate key. For example this profile opens NEXT in a still Farol and keeps the classic palette dark.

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

## Watch a Swarm

Start with the [Swarm guide](swarm.md) to configure allowed work, routes and a budget. For our example, give each worker a single question. Which trips span midnight? Does equality already mean zero? Which fixtures demonstrate this? Check each scope before approving a launch.

![Revoada assignment picker with the boundary reviewer selected](next-views/swarm.png)

When the composer advertises **F2 workers**, press F2. To follow a recorded batch in this workspace, run `/swarm watch BATCH` with its full ID. The grid summarizes the batch above the original graph. Each title is followed by its latest observed activity. A small grid becomes a series of pages as the batch grows.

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
