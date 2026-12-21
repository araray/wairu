# Maintain a NEXT screen or add a theme

[Operator manual](next-views.md) · [Agent guide](../AGENT_GUIDE.md) · [Source directory](../../src/wairu/tui/views/) · [Keyboard reference](../reference/repl.md)

![A review in the compact layout](next-views/compact.png)

Start with the approval above. It has one recipient, one live request and one answer. A designer can move its surroundings, and a developer can add evidence to the review. Neither change should replace the pending request. Verify this by retaining the original future, focused control and draft in a test, then changing theme and width. Complete the request once and check the transcript for exactly one result.

## Check a source pairing before release

The initial four-view branch was checked against [AVUI’s transcript and rendering changes](https://github.com/araray/avui/tree/feature/agent-transcript-styles) through `d895555`. Use both source trees with the Python environment that supplies the `wairu-next` console entry. From the root of the Wairu checkout, the following commands scope the imports to a single process. Replace the sample AVUI path with the root of its checkout.

```sh
avui_root=/path/to/avui
PYTHONPATH="$PWD/src:$avui_root/python" python -m benchmarks.next_tour swarm
PYTHONPATH="$PWD/src:$avui_root/python" python -m benchmarks.next_tour council
PYTHONPATH="$PWD/src:$avui_root/python" python -m benchmarks.next_tour usage
PYTHONPATH="$PWD/src:$avui_root/python" python -m pytest -q tests/integration/test_next_tour.py
```

Use [the tour instructions](next-views.md#take-a-guided-tour-without-a-model-account) to inspect the same screens as another reviewer. The Swarm tour creates journal receipts when you open the inspector. The Council tour requires the NEXT launcher next to the active Python interpreter and an available loopback port. The terminal tests cover startup, worker changes, a vote read, a new preview and cleanup. Inspect a real project with `wairu-next run --tui-backend avui` only when you want to work with its actual profile and journal.

## Where to make a change

All paths below are relative to [src/wairu](../../src/wairu/). The table doubles as a review order for an AI coding agent.

| Concern | File and entry point | Invariant |
|---|---|---|
| Launcher and feature selection | [cli/main.py](../../src/wairu/cli/main.py), [tui/avui_app.py](../../src/wairu/tui/avui_app.py) | `next_main` sets the profile. Require `next_profile is True`. A classic session and the non-interactive CLI must still work. |
| Names, parsing, persistence | [repl/appearance.py](../../src/wairu/repl/appearance.py), [repl/commands.py](../../src/wairu/repl/commands.py) | The plain REPL must parse the preference without importing AVUI. Use the profile writer. Keep classic names and help separate. |
| Selection and color | [tui/theme_view.py](../../src/wairu/tui/theme_view.py) | `preview` applies candidate colors, `select` accepts, `restore` returns to the last accepted setting. Compile before writing. |
| Visual vocabulary | [views/design.py](../../src/wairu/tui/views/design.py) | `VIEWS` gives an ordered set of `View` definitions. `SCREENS` maps stable identities to `Screen(title, pattern)`. |
| Current context | [views/projection.py](../../src/wairu/tui/views/projection.py) | `snapshot(host)` supplies the active screen, route, state, detail, notice count and optional member page. Limit and sanitize the facts. |
| Terminal space | [views/stage.py](../../src/wairu/tui/views/stage.py) | `arrange(frame, name, screen)` is pure. `Stage` retains the same workspace, and `Scene` owns its drawing timer. |
| Pixel work | [views/artwork.py](../../src/wairu/tui/views/artwork.py) | Local half-cell graphics. Cached backdrops are shared. Draw each pose into a private copy. |
| Worker observation | [tui/swarm_inspector.py](../../src/wairu/tui/swarm_inspector.py), [views/progress.py](../../src/wairu/tui/views/progress.py) | Read the verified roster once. The graph owns the cursor, permissions and action targets. Treat history and unavailable reads explicitly. |
| Voting and follow-ups | [tui/council_history.py](../../src/wairu/tui/council_history.py), [tui/council_desk.py](../../src/wairu/tui/council_desk.py) | Preview through [the canonical Council implementation](../../src/wairu/cli/commands/council.py). Preserve the parent, child, seal and plan. Only the composer submits the staged vote. |

### Trace a frame

```mermaid
flowchart LR
    K[Keyboard] --> F[Focused AVUI control]
    F --> H[Wairu handler]
    H --> D[Session and journal]
    D --> I[Inspector model]
    I --> F
    I --> P[Short presentation facts]
    P --> S[Stage and scene]
    T[Profile or preview] --> V[Theme controller]
    V --> S
    V --> A[AVUI style rules]
    A --> C[Committed terminal cells]
    S --> C
    F --> C
```

The main content is always the original mounted workspace. A theme change calls the controller, updates the AVUI theme and arranges the same subtree. A newly opened inspector may cover history or a previous detail. Check the last mounted child before deriving a heading. A pending approval still has priority over an attractive route label. The space reserved for a notice has priority over both.

## Add a screen once

Suppose the next feature is a read-only report comparing a worker's proposed checks with their receipts. Start at the code that owns the report. Settle what identifies one observation and how to distinguish running, unknown, failed and empty. A theme cannot infer success from a green row or a missing error.

1. **Reuse the host action.** Locate its session or journal reader, ownership check and redaction policy. Use the existing command path when possible. Give a new read a cancellation path. Never do I/O in `snapshot`, `arrange` or paint.
2. **Build the body.** Prefer AVUI `ListView` for selectable reports, `TextView` for scrollable evidence, `TextInput` for a bounded field, `AgentGraph` for dependency navigation and `AgentDiffView` for edits. Supply stable IDs, a focusable first child, an escape path and labels for missing data. Keep a detail available in narrow mode.
3. **Mount through the host.** With the NEXT guard in place, create the inspector under the workspace. Follow `_mount_view` and `_unmount_view` for a top-level view. For a nested inspection use a covered parent, restore its visibility and request its original focus on return. Add an owned inspector to the open-inspection check. Close pending tasks and unregister handlers on unmount.
4. **Register the screen.** Use the exact root identifier. For the hypothetical panel the mapping could be `"worker-checks": Screen("Check receipts", COMPARE)`. When a widget changes mode without changing identity, map that subpage in `_active_screen`. See the poll editor and preview. Unknown inspectors receive the neutral detail pattern.
5. **Project only facts the operator can already see.** An example is `"3 of 5 checks reported"`. Avoid raw commands, credentials, unbounded output and file contents in the heading. Keep labels independent of identity. Check an empty and a stale selection.
6. **Invalidate every dependent viewport.** A tree can repaint one row while a sibling summary still shows the previous worker. Compare the projected value on a refresh and invalidate the affected widget. Geometry changes need arrangement. A new pose needs paint alone. Verify this with animation off.
7. **Prove the return path.** Start from a draft with a pending request, select the second of two similarly named rows, inspect a receipt, switch views, shrink and restore the terminal, then leave. Assert the original key, text and request. For a write, test rejection of a stale revision before any irreversible call.

## Build a dashboard or a command inspector

The [help listing](next-views.md#read-the-command-list-at-terminal-width) also needs the width of that workspace. `WairuAvui.command_help_width` reads the surface after arrangement. The REPL uses it to size the Rich panel before AVUI captures the result as transcript text. Keep that measurement independent of dock, view name and provider. Existing messages are snapshots. Submit a new `/help` after resizing when you check wrapping.

The [shared inspector](../../src/wairu/tui/views/inspector.py) supplies a native AVUI list, a wrapped selectable `TextView` and an optional `TextInput`. It measures labels in display cells. The heading, summary strip, list, detail rule and hint are laid out inside the workspace left by the current illustration. Check both shapes in [Farol history](next-views/gallery/farol-history.png) and [Cais comparison](next-views/gallery/cais-compare.png).

| Change | Implementation | Check before publishing |
|---|---|---|
| A command, alias or published option | Register a `CommandSpec` with the owning REPL handler. Put a concise summary on line one, examples below it. | Use a real alias and one help term together. Verify that no handler runs until a separate composer submission. |
| Search or staging policy | [CommandBrowser](../../src/wairu/tui/views/commands.py) indexes public metadata. [WairuAvui](../../src/wairu/tui/avui_app.py) owns the draft and rechecks the selected registration. | Open from a partial name, a multiline draft and a draft with staged images. Test an empty result after a successful match. |
| New snapshot | Add a local reader to the appropriate [usage or status report](../../src/wairu/repl/usage_stats.py). Link a fixed scope in [ActivityDashboard](../../src/wairu/tui/views/activity.py). | Match report order, units and unavailable fields. Try a failed read, a delayed read and an active approval. Keep remote queries out of automatic loads. |
| New drill-down | Resolve the full row key in the owning service. Map its `screen_id` in [design.py](../../src/wairu/tui/views/design.py). | Reorder the records between opening and returning. Confirm the original stable key is still selected if present. |

### Follow the data in one frame

`Alt+U → WairuAvui._open_next_panel → ActivityDashboard.reload → _statistics_rows → usage_rows → Inspector.replace_rows`

Page 9 uses the same flow with `workspace_headless_status` as its reader. It is registered as `activity-queue` with the event summary pattern. Its refresh preserves selection by full turn ID, including when a turn moves from open to finished.

For a new report, prefer an ordered sequence of `Row(title, summary, detail, key)`. Repeated titles are valid. The title and summary are the compact projection. Include the full scope, unit and coverage in the detail, with a durable key for any action. Keep the cursor index private to the current model. A ten-character ID prefix can help the reader recognize a row. Only the full ID belongs in a command or comparison.

For a chart, take an immutable copy of the structured measurements alongside the text report. The run chart reads `RouteTokens` before the report awaits budget I/O. `chart_height` may return zero. Keep every count available in the rows. Draw within the returned height using the theme parts `accent`, `done`, `muted` and `error`. Give series distinct shapes or labels so the chart survives loss of color. Use the compact and high-contrast profiles before declaring a new layout complete.

### Review an asynchronous change

Start one load, switch to another page, then allow the first load to finish. The second selection must win even if the old service deferred cancellation. Close the view while reading and verify that completion cannot move focus or add transcript text. A changed workspace or parent invalidates the observation. Reopen against the current scope. The [panel tests](../../tests/unit/test_next_panels.py) exercise this sequence alongside real journal writes, missing measurements and a pending approval.

When adding a page, update the numeric shortcuts, visible hints, help and [reference card](../reference/repl.md). Run the [usage tour](next-views.md#compare-two-recorded-turns) and switch views while comparing the recorded pair. A new palette reuses the same chart, focus path and services.


## Choose a pattern

Use the information the user needs to act. The same panel may host several patterns through its lifetime. Patterns supply a caption, an inspection cue and a starting bird for the field guide. The actual control owns its input bindings.

| Constant | Good first example | Failure to exercise |
|---|---|---|
| `START` | Empty session | First transcript block evicts welcome shortcuts |
| `SEARCH` | Session, file or skill picker | Empty result then cleared query |
| `FIELD` | Settings, model selection or poll editor | Invalid input retains the field |
| `CHAT` | Conversation or side chat | Live reply with unsent input |
| `ATTACH` | Artifact | Preview missing, content still identified |
| `ORDER` | Goals, follow-ups or batch history | Paused work retains order |
| `DECIDE` | Approval or vote preview | Expired request cannot dispatch |
| `TREE` | Trace or worker report | Parent survives return from a child |
| `CHANGE` | Diff or rewind | A wide line and an omitted change |
| `OUTPUT` | Shell or managed job | Missing exit status stays unknown |
| `EVENT` | Recovery, timeline or Council records | Receipt and proposal remain distinct |
| `ROLES` | Seats or workers | Same label, distinct IDs |
| `SOURCE` | Citation, search or evidence request | Missing or moved source |
| `COMPARE` | Decisions or worker findings | Insufficient comparable records |
| `BOARD` | Tasks and blockers | Blocked task remains reachable |
| `METER` | Swarm usage | Unknown cost and actual zero remain distinct |

## Build a fifth theme

Choose a headline reading problem, such as emphasizing the exact source line under review. Sketch a conversation, a held approval, a twelve-member roster and an unresolved Council decision. Choose a lower-case token, one of the existing dock positions and a static illustration first. The public name must not collide with `auto`, `motion`, `list`, `status` or the classic palettes.

### 1. Register identity and palette

Add the token to `NEXT_VIEWS` in `repl/appearance.py` and the same position in `VIEWS` in `views/design.py`. Use the existing `View` type. This example describes the shape of an entry, using illustrative colors.

```python
"serra": View(
    label="Serra  ·  Mountain survey",
    dock="top",
    period_ms=12000,
    tick_ms=300,
    text="F1FAF8",
    background="102524",
    accent="8AF3D5",
    secondary="BDCED1",
    error="FFA68E",
    inset="183634",
    alternate="FFDB85",
    illustration=artwork.serra,
    banner_rows=9,
    sky="183634",
),
```

A label and palette alone cannot draw a new landscape. Finish the drawing and its dispatch before trying the picker. Keep colors as six RGB hex digits. Inspect the normal and reversed cursor, match emphasis, input inset, failed and interrupted transcript headers, speaker labels, reminders and inactive text. Preserve textual states on monochrome terminals. The controller compiles and caches each palette. A preview has no authority to save it.

### 2. Supply the illustration and layout

Keep the startup choice separate from the view a developer happens to use. `NEXT_DEFAULT_THEME` in [appearance.py](../../src/wairu/repl/appearance.py) supplies Minuano when `next_theme` is missing or invalid. Test that case with a saved classic palette and again with a saved NEXT override. Opening a view must leave the profile untouched.

Add a deterministic function to `artwork.py`. For a top banner return a `Pixel` image 120 pixels wide. Every two vertical pixels share a terminal cell. Set the native height to twice the desired row count. A minimal starting point for a still study is below.

```python
def serra(phase):
    p = Pixel(120, 18)
    p.rect(0, 0, 120, 18, "183634")
    for x in range(120):
        ridge = 6 + abs(x % 36 - 18) // 3
        p.rect(x, ridge, 1, 18 - ridge, "102524")
    p.plus(12 + round(18 * (1 - math.cos(math.tau * phase))), 4, "FFDB85")
    return p
```

**Keep lettering at native resolution.** Minuano draws on `Pixel(120, 18, fixed_left=44)`. Its first 44 columns contain WAIRU. The stage centers this strip vertically, crops the surrounding sky and resamples only the landscape to its right. A new banner with no fixed lettering can leave `fixed_left` at zero.

At 123 × 42, compare [Welcome](next-views/minuano-live/task.png) with [Conversation](next-views/minuano-live/ticket.png). Welcome gets nine rows. Conversation gets seven, even in a tall terminal. Resampling the entire image from 18 to 14 pixels used to drop the top and crossbar of the A. At the smallest illustrated size of 100 × 29, only eight vertical pixels remain. Keep all seven rows of lettering inside that central band. The [wordmark regression test](../../tests/unit/test_next_views.py) reconstructs both halves of each cell at two animation phases.

The `illustration` callback and `banner_rows` in the registry connect this function to the existing stage. The optional `sky` color fills the sides beyond the 120-pixel canvas. A side illustration uses a 32 × 27 image and a `caption` in a 36-column margin. A side view without a callback uses the bird field guide. Test any new dock independently before making it selectable.

| Available rectangle | Layout contract |
|---|---|
| Below 64 × 22 in either dimension | All cells return to the workspace |
| 80 × 24 | One title line, no banner or margin. Opening shortcuts can occupy empty transcript space. |
| At least 100 × 29 | Top illustrations may use spare rows, retaining 24 work rows before opening shortcuts. |
| At least 116 × 27 | Side views can use 36 columns, leaving at least 80 for content. |
| 120 × 36 and wider | Check clipping, centered banners, notices, the inactive part of a split and a long provider name. |

Test a frame with a nonzero origin. Check every rectangle fits, no pair overlaps and their summed area equals the frame. Keep the artwork out of the focus chain. Use AVUI cell widths for user text. In particular an emoji, combining accent or wide CJK label can invalidate code that relies on `len` for truncation.

### 3. Give motion a useful still frame

[![Farol rotates past the tower and across the water](next-views/farol-loop.gif)](next-views/farol.png)

Farol uses 72 samples at 100 ms. At the far side the tower masks the projected beam. At the front the beam briefly lights the water. Minuano moves on a 14-second cycle, Cais on a 22-second crossing and Revoada on a nine-second hop cycle. A timer advances only the pose. State changes come from the host.

Choose positive intervals and a period divisible by the tick. `Scene` computes the pose from elapsed scheduler time. Handle a late tick by skipping poses. Stop on hidden art, suspension, reduced motion and unmount. Keep the first pose legible forever. For a permanently still design, skip scheduling for that design in `Scene._sync`.

### 4. Verify a change as a human or coding agent

Keep these checks with the patch. From the Wairu checkout and a configured development environment with the NEXT launcher installed, run these tests.

```sh
python -m pytest -q tests/unit/test_next_appearance.py tests/unit/test_next_views.py \
    tests/unit/test_next_panels.py tests/unit/test_swarm_inspector.py
python -m pytest -q tests/integration/test_next_swarm.py tests/integration/test_next_council.py
python -m pytest -q tests/integration/test_next_launchers.py tests/integration/test_next_tour.py
python -m pytest -q tests/unit/test_avui_app.py tests/integration/test_terminal_theme.py
```

The terminal tests use a disposable journal and a local scripted provider. They check terminal restoration, a completion recorded outside the client, and zero extra requests before an explicit poll submission. For a new theme, update the catalogue and cycle tests to include the new entry. Exercise save and reopen with an isolated profile. Switch within a covered memo, a live Swarm and an unanswered request. Check both light and dark backgrounds. Never attach a private terminal recording to a test.

### Keep the offline gallery in sync

Open [the gallery](next-views/gallery/index.html) locally and choose **Live progress**. Switch views with the left and right arrows. The selection and counts must stay fixed even when the margins move. Check **Sealed ballots** the same way, including the identity of the child, seal and numerical totals. Use **80-column review** to check the controls with artwork hidden.

When a view changes, capture the same state in all four themes with a disposable journal and scripted worker data. Use the committed terminal grid at 120 × 36, or 80 × 24 for the compact case. Preserve the 10 × 20 pixel cell size. Put each PNG beside the HTML as `<theme>-<scene>.png`. Check the samples for private data before publishing. A new state needs a row in `scenes` with its filename stem, label and an operator instruction. A new view needs its name and accent in the matching arrays and one image for every row. Verify both axes wrap, the new hash opens directly from disk and a narrow window can still reach every button.

For handoff, record the screen ID, owning command, source of each new fact, key sequence, return destination, tests run and intentional limitations. Include a committed-canvas capture of a populated screen and a compact or failure case. Explain which data is simulated. Update the [operator manual](next-views.md), the relevant command help and the Wairu NEXT specification in the documentation repository under `wairu/NEXT/terminal-views/`.
