# Configuration reference

How Wairu finds settings, where it keeps data, and the settings most
operators change. The full commented list lives in
[`src/wairu/config/default_config.toml`](../../src/wairu/config/default_config.toml),
which `wairu init` copies to your user profile. The
[USAGE configuration reference](../../USAGE.md#configuration-reference)
has the long per-section table.

## Layers and precedence

For the CLI scope, later layers win:

1. Packaged defaults (`src/wairu/config/default_config.toml`).
2. User profile `~/.config/wairu/config.toml`.
3. Explicit profile from `--config PATH` or `WAIRU_CONFIG`.

The `runtime` and `mcp` scopes use the explicit profile instead of the user
file when one is supplied. Optional workspace preferences in
`.wairu/config.toml` sit between the packaged defaults and the trusted file
layers, and only when `[wairu.project] workspace_settings = true`. They are
limited to a few display and context keys.

```sh
wairu config path                                   # files in play
wairu config show                                   # effective values with sources
wairu config explain wairu.protocol.max_tool_rounds # one key and its contributors
wairu config snapshot --scope runtime               # safe JSON snapshot (secrets redacted)
wairu config validate
```

`config snapshot` and `config show` redact credential-like keys (API keys,
tokens, headers, env blocks).

## Where Wairu keeps data

| Path | Contents |
|---|---|
| `~/.config/wairu/config.toml` | User profile. |
| `$XDG_DATA_HOME/wairu/` (default `~/.local/share/wairu/`) | Data home. |
| `…/wairu/journal/` | Private journal: recorded turns, conversations, swarms, councils, budgets. Records are scoped to the resolved working directory. |
| `…/wairu/logs/wairu.log` | Log file; always written. |
| `…/wairu/state/fly/<workspace-digest>.json` | Default Fly checkpoint for the resolved working directory. |
| `WAIRU.md` in the project | Project context injected into sessions started there (`wairu init` creates it; never overwritten). |

Run commands that inspect recorded work (`turn`, `session`, `swarm`,
`council`, `budget`) **from the same workspace** that created the work.

Set `[autonomous.state].path` to use a specific Fly checkpoint file.
Fly uses an existing `state/fly_state.json` from older versions in place
when its recorded workspace matches. To inspect an older checkpoint
without a workspace binding, select its file explicitly.

## Settings most people change

```toml
[wairu]
default_provider = "openrouter"         # instance name from [llmcore.providers.*]
default_model = "vendor/model-id"       # placeholder; use your provider's exact ID

[wairu.interactive]
record_turns = true                     # recoverable Lite conversations
tui = true
tui_backend = "avui"                    # or "textual"
# theme = "terminal"                    # terminal, dark, light, high-contrast

[wairu.protocol]
tool_loop = "coding"                    # "legacy" = single tool round
# max_tool_rounds = 8                   # new recorded Lite turns default to eight
# max_output_tokens = 8192              # per call in new unbudgeted recorded Lite turns
# reserve_output_context = true        # reserve the output cap when fitting input
# tool_schema_budget = 2304
# stream_idle_seconds = 90
# interactive_questions = true
# background_questions = true
# offload_shell_feedback = true

[wairu.council]
max_output_tokens = 15000
reasoning_tokens = 4096
max_parallel = 3
workflow_max_seats = 20
workflow_seat_seconds = 90
workflow_wait_for_peer_reservations = true
verified_reply_max_bytes = 262144
structured_ballots = false
line_citations = false
```

Provider endpoints and their default models live under
`[llmcore.providers.INSTANCE]`. The shipped `llmcore.default_provider` is
`ollama` (local, keyless). See [Providers and secrets](../guides/providers-and-secrets.md).

## Section index

`[wairu.council] workflow_max_seats` limits the voting roster admitted by
`workflow plan`, `open`, or `schedule create`. `workflow_seat_seconds`
sets the deadline for each voter and facilitator in the workflow. Both
accept positive integers. Concurrent voting uses the shared
`max_parallel` limit. The approved plan records the effective deadline,
roster, and concurrency so an existing run can resume after profile changes.
`workflow_wait_for_peer_reservations` allows a seat to wait within its
deadline when active seats in the same Council could release enough of
the shared budget. Set it to `false` to decline immediately on a budget
shortfall. Workflow approvals record this setting.
`verified_reply_max_bytes` controls the temporary private receipt for
supported direct Council replies and pools with pinned destinations.
This includes workflow-owned Councils. Use `0` to disable it. The
workflow approval pins the limit.

`[wairu.swarm_darwin]` sets `max_iterations`, `max_model_attempts`,
`max_tool_attempts`, and `planning_mode` for managed workers selected with
`swarm run --member-engine POSITION=darwin`. Set `reflection_mode` to
`on_action` for reflection after tool actions, `on_failure` (the default)
for model reflection only after failed actions, or `always` for every
unfinished iteration. With the default `require_final_answer=true`, a
worker continues after it completes the plan until it returns a final
report or reaches its limit. Resume uses the policies recorded at the
original launch.

`max_calls_per_reply` defaults to four for a fresh managed Darwin writer.
Set it to one to select the singleton protocol. The limit is pinned in the
roster with `max_tool_attempts`, which counts all admitted positions, including
positions skipped after an earlier failure. Before dispatch Wairu validates
every proposal against the offered schema. Each dispatched call keeps its
individual receipt and approvals. `swarm timeline` shows the batch size and
any positions that never ran.

`finalize_on_tool_limit=true` lets a worker report from settled results
when it spends its last admitted tool position. Darwin skips any further
reflection and uses one remaining model attempt with an empty tool catalog.
The request records why it is finalizing, and any verified draft still
depends on its named check. A pending approval or an unconfirmed effect
keeps its normal recovery behavior. Set the option to `false` for the
earlier loop behavior.
`max_draft_repair_turns` defaults to one for checked writers. When Darwin
finishes with an edited draft whose named check failed, Wairu gives the
same writer a fresh turn with the original brief and saved diagnostics.
The new turn verifies the saved checkout and uses the existing engine,
worktree, verifier and member deadline. The roster fixes the allowance
within `max_iterations_per_child`. Set it to zero to disable automatic
repair on new assignments. The latest failed draft stays available for
an explicit `swarm follow WORKER INSTRUCTION --verification RUN --recheck`.

With `skip_failed_draft_synthesis=true`, a compatible llmcore build lets
Wairu start that repair directly when the last tool group has settled.
The roster pins this policy and the timeline records the handoff. A passing
draft still proceeds through the ordinary report. Set the option to
`false` to request a model report before a failed-draft repair.

`max_proposal_repairs` defaults to three corrections across a fresh
Darwin worker turn. If a tool proposal fails validation, Wairu rejects
the entire group before dispatch and returns a diagnostic based on the
tool schema. Each correction uses a model attempt. The repair loop stops
if the same diagnostic repeats within a decision. Set the limit to zero
for the earlier stop-on-rejection behavior. The roster pins the limit
and `swarm timeline` shows the rejection and the correcting request.

Darwin timeline entries pair a settled phase's token usage with the request
that produced it. Run `swarm timeline BATCH --member POSITION --tree` for
the text view. New requests also record UTF-8 text and tool schema sizes
at the Wairu-to-llmcore boundary. Provider usage retains its provenance
and can include cache and reasoning counters when the provider supplies
them. These timeline entries carry counts without copying prompt text.

The default `compact_context=true` sends the native schemas once and
keeps one copy of a tool result when the observation repeats it. Distinct
observations and expected outcomes remain in context. Set it to `false`
to retain the full prompt projection for a new run. `swarm status BATCH`
shows the recorded settings for each Darwin writer under `engine_policy`.

With `compact_observation_actions=true`, the compact history can keep
the rendered action details separately when the structured arguments
were clipped. It suppresses a duplicate tool-result excerpt only when
it can verify that both views match the original operation. Set it to
`false` to keep the earlier compact projection.

`revision_context_paths` defaults to six and `revision_context_ranges`
defaults to two per path. The briefing keeps the latest observed file
revisions, applicable named draft check, and bounded range addresses
outside the rolling text history. Each address links to the saved
result and identifies the exact read. Set the path limit to zero to
omit the briefing. Customize its wording through the Grimoire system
spell `wairu/subagents/revision_context`. Each roster pins the limits
and the rendered instructions. `swarm timeline` reports the files,
ranges and draft check included in each request.

`repeated_read_excerpt_chars` caps the excerpt included when the latest
native group repeats a page still in the revision index. The path, range,
revision and excerpt must match a prior result. The briefing points to
both receipts and asks the worker to advance using the retained evidence.
The default is 1,200 characters. Set it to zero to omit repeat guidance.
The timeline exposes the two receipts and excerpt size.

Set `redirect_read_probe_bytes` to a positive per-file probe limit to
opt in to redirecting a duplicate native read group before dispatch.
`redirect_read_excerpt_chars` limits the total excerpt text attached
to the correcting request and defaults to 4,000. Both limits and the
proposal repair allowance must be positive. This policy checks each
file's current revision. A changed file, new range, or group containing
an edit follows the ordinary native path. A worker can repeat the read
in its correction if it needs a physical refresh. The correction
consumes a model attempt. Wairu pins the wording from the
`wairu/subagents/read_redirect` Grimoire spell and exposes the source
receipts and excerpt size in `swarm timeline`.

The optional `[wairu.swarm_darwin.history_limits]` table sets
`iterations` and `excerpt_chars` for the recent history projected into
decisions, and `finalize_iterations` and `finalize_excerpt_chars` for
the final synthesis request. Each supplied value must be a positive
integer. With an empty table, decisions retain up to three iterations
and 3,000 characters per observation or tool result. Final synthesis
retains up to five and 4,000 by default. If a native reply contained
several calls, they share the result excerpt allowance. Complete tool
receipts stay available to the operator. `swarm status` shows overrides
recorded in the roster, which also apply on resume.

Set `post_edit_evidence_paths` to a positive limit to opt in to a
briefing on that many recently edited checkout paths. The default is
`0`. It cites each edit's saved byte revision and a subsequent
read of that revision when available, with line coverage. Override
`wairu/subagents/post_edit_evidence` in Grimoire to customize the
instructions beside those receipts. The batch keeps the rendered
instructions and each model attempt keeps the receipt digest.
`swarm timeline` shows how many paths and read-backs the request carried.

| Section | Controls |
|---|---|
| `[wairu]` | Default provider/model for Wairu, log level, data dir. |
| `[wairu.interactive]` | Terminal: full-screen client, backend, theme, recording, trace capture. |
| `[wairu.drafts]` | Parked prompts per conversation. `max_entries` defaults to 16 (range 1 to 128). `max_saved_bytes` defaults to 96 MiB (range 1 to 536870912 bytes) and counts the encoded snapshots. Lower limits affect new saves. |
| `[wairu.protocol]` | Lite tool loop: rounds, output limits, streaming, checks and checkpoints, questions, feedback offload. |
| `[wairu.compaction]` | Headless history compaction watermarks (`headless_threshold_tokens`, `headless_threshold_bytes`, `keep_recent`). |
| `[wairu.swarm_compaction]` | Swarm history watermarks and the opening numbered source allowance for managed worktree continuations. |
| `[wairu.subagents]` | Worker limits and maximum size of opening Git excerpts for fresh managed writers. |
| `[wairu.context]` | Prompt bounding for the Lite loop. |
| `[wairu.autonomous]`, `[wairu.darwin]`, `[wairu.solver]` | Fly and engine behavior, Darwin headless limits. |
| `[wairu.darwin.history_limits]` | [Foreground Darwin decision, synthesis and retry history](../../USAGE.md#limit-darwins-working-history), shared by Classic, NEXT and headless. |
| `[wairu.council]`, `[wairu.coordination]` | Council generation policy; limits for the in-chat Council tool. |
| `[wairu.budget]` | Usage warnings. |
| `[wairu.hooks]`, `[wairu.moderation]`, `[wairu.router]`, `[wairu.model_tiers]` | Tool hooks, moderation gateway, model routing. |
| `[wairu.persona]`, `[wairu.personas.NAME]` | Personas and tool allowlists. |
| `[wairu.grimoire]`, `[wairu.grimoire.skills]` | Grimoire runes, rituals, skills. |
| `[wairu.memory]`, `[wairu.semantiscan]`, `[wairu.research]` | Optional memory, retrieval, research ingestion. |
| `[wairu.mcp.servers.NAME]`, `[wairu.mcp.serve]` | MCP client servers and server exposure. |
| `[wairu.daemon]`, `[wairu.transcript]` | Daemon paths, transcript export. |
| `[llmcore.*]` | Passed to llmcore: providers, storage, embeddings, agents. |

`wairu.protocol.required_read_tool_opening` defaults to `true` for new
checked Swarm assignments. An eligible direct buffered vLLM Lite
reviewer opens with a named numbered reader. When the member has two
to four required local ranges and the built-in `read_file_ranges` is in
its tools, `wairu.protocol.required_read_tool_opening_batch` defaults to
`true` and selects the batch reader. Enable the reader with
`wairu.plugins.files.batch_reads` and include it in the member's admitted
tools. Set the opening batch option to `false` to select `read_file_lines`
for future openings while keeping the batch tool available to the model.
The Swarm timeline shows the selected reader. An opened turn recovers
the recorded choice.

`wairu.protocol.required_read_tool_repair` defaults to `true`. After a
buffered Lite reviewer on a direct vLLM HTTPX route submits a report
with missing required local reads, the first request of an admitted
repair turn calls for the scoped numbered reader. The model still
supplies the read arguments. Wairu requires the exact source revision
and confirmation that the model received the result. This applies to
reviewers with the built-in reader, at least two tool rounds and an
immediately available tool catalog. Set the option to `false` for
prompt-only repair on future turns. An opened turn recovers its saved
policy.

`wairu.subagents.required_evidence_retry_turns` defaults to `0`. Set
it to a positive integer to authorize additional turns per checked
read-only Lite reviewer after its ordinary iteration allowance. Each
additional turn requires a completed reply with a failed required-read
or required-finding check. The batch saves the allowance at admission.
The existing request schedules, deadlines and spending limits also
apply to the additional turns. The Swarm inspector shows the saved
allowance.

For `swarm run --opening-source`, `wairu.subagents.opening_source_max_bytes`
defaults to 8,192 rendered bytes per writer.
`opening_source_batch_max_bytes` defaults to 131,072 bytes across the
batch. `opening_source_max_blob_bytes` defaults to 2,097,152 bytes per
committed file. These limits apply when admitting a new batch. Resuming
a worker uses the excerpts already recorded.

For `--opening-query`, `wairu.subagents.opening_query_results` defaults
to three ranked candidates per writer, with a range of 1 to 20.
`opening_query_lines` defaults to 24 lines per selected window, with
a range of 1 to 160. The opening source byte limits also apply.

In `[wairu.compaction]`, set `reactive = true` and `max_context_retries`
to a positive integer to give a recorded foreground Lite turn a retry
budget. The default is one. Each later retry requires a new model step,
a settled previous retry and proof of a local input refusal before
dispatch. To detect these refusals on a direct route, set
`[wairu.protocol] direct_input_window_preflight = true`. Capped guarded
pools use their admitted pool input limit. An already-open turn retains
its budget. Inspect usage with `/context --recovery` or
`wairu turn show TURN_ID`.

With `[wairu.protocol].max_output_tokens` set, a new direct, unbudgeted
recorded Lite turn reserves the larger of that cap and
`[context_management].reserved_response_tokens` when fitting input. Use
`/context` in either terminal or `--record-turn --preview-context` in
headless mode to check the resulting input allowance. Set
`[wairu.protocol].reserve_output_context = false` to prepare new turns
with the llmcore profile's default reserve. An opened turn with an
admitted reserve keeps that value on resume.

Recorded Lite Swarm workers add nested JSON shapes to schema
rejection feedback. Set
`wairu.protocol.native_argument_nested_repair_hint = false`
to keep the top-level labels only. The worker's recorded policy
controls recovery after restart.

Recorded foreground Lite turns can identify the declared field when a
tool argument falls outside its advertised choices. Set
`wairu.protocol.native_argument_enum_repair_hint = false` to use the
earlier diagnostic for that rule. The default is `true` with a compatible
llmcore. An open turn keeps its recorded policy on resume.

`wairu.protocol.retry_argument_at_boundary` defaults to `true` for
recorded foreground Lite turns with verified native argument diagnostics.
A verified schema rejection on the last ordinary tool round may use one
additional model request and one corrected tool call. It preserves the
reserved verifier, permissions, and any spending budget. Set it to
`false` to keep the ordinary round limit without this allowance. Resume
uses the setting recorded at the start of the turn.

Set `wairu.protocol.local_verifier_fallback = true` to let a recorded
Lite turn offer the exact reserved verifier after a settled reply
omits or rejects its tool call. It defaults to `true` when
`verifier_only_run_command = true`, and to `false` otherwise. The
local offer follows normal shell approval and uses the configured
command, timeout and output tail. Reopening the turn recovers the
same offer or result.

`wairu.protocol.retain_failed_check_guidance` defaults to `true` for
recorded Lite turns with a verifier-only shell, a reserved check and
required edit paths. The model keeps receiving guidance to act on the
saved failure after verified reads. An edit or an unverified effect
ends that reminder. Set it to `false` to disable the reminder after
reads. Reopening a turn uses the policy saved when it began.

Set `wairu.protocol.finish_after_verified_lite_cutoff = true` when a
managed Lite Swarm writer can deliver as soon as its named draft check
passes and every required file has a verified edit. If the provider cuts
off the final reply, Wairu can confirm the saved draft and supply a
local report without another model request. The timeline keeps the
provider cutoff and records the passing check behind the host report.
The setting defaults to `false`. An already opened turn keeps its
recorded setting on resume.

Focused managed writers can reopen the numbered reader after a
literal replacement is rejected. Set
`wairu.protocol.focused_anchor_read_retry = false` to disable all
anchor recovery, or `wairu.protocol.focused_batch_anchor_read_retry = false`
to limit it to single-file tools. Both switches default to `true`.

Set `wairu.protocol.focused_revision_read_retry = false` to disable
a focused managed writer's one-request recovery from a stale file
revision. By default, a native edit or multi-file patch rejected before
approval can reopen the numbered reader for the stale source path.
This shares the focused anchor recovery allowance and requires both a
positive opening read allowance and room for a fresh edit afterward.
Resumed workers use the recorded policy.

For managed Lite Swarm writers, literal compaction uses a 6,000-token
continuation threshold by default. An explicit literal
`[wairu.swarm_compaction]` section keeps that threshold unless it
sets `continuation_threshold_tokens` to a positive integer or to
`false`. Set it to `false` to use the route's relative opening
threshold. Rolling thresholds still govern compaction within a turn.
A resumed worker uses the policy already saved with its assignment.

Set `[wairu.swarm_compaction] reactive = true` and `max_context_retries`
to a positive integer to configure the retry limit for recorded Lite
workers. The default is one per turn. A higher limit allows another
retry at a later model step after a settled retry and a verified local
input refusal. The batch keeps its original limit through restarts.
Use `wairu swarm timeline BATCH --member N --tree` to inspect the
refusal, the smaller request and its saved history handoff.

Set `wairu.protocol.worker_feedback_guidance_after_bytes` to control
when a recorded Lite worktree worker moves appended native
tool-feedback reminders into request-local guidance. The default
trigger is 512 UTF-8 bytes. Zero keeps the complete reminder in the
saved conversation. A resumed turn uses its original setting.

For the built-in direct managed worktree follow-up policy, Wairu allows
8,192 UTF-8 bytes of numbered source in the opening history handoff. When
a saved check identifies a failing line, Wairu prioritizes exact saved
rows near that line. Larger pages retain a revision-checked reread
pointer. Both single reads and batches contribute to that allowance.
Batch evidence keeps its original range position and any continuation
cursor. Set `worktree_continuation_page_bytes` in an explicit literal
`[wairu.swarm_compaction]` policy to choose a different allowance.
An explicit policy with the setting omitted or set to `0` retains the
full-page behavior. `wairu swarm timeline` shows the full-page and
excerpt counts and the serialized numbered-source bytes in the cut.
With a positive allowance, repeated batch reread arguments share one
copy per handoff. Set `worktree_coalesce_batch_cursors = false` to render
each copy inline. The timeline reports how many copies were reused.

The entire opening handoff also has a 16,384-byte target when numbered
source is bounded and archival is enabled. Set
`worktree_continuation_handoff_bytes` to use another target, at least as
large as the numbered source allowance, or to `0` to disable the target.
Wairu can exceed it to keep original instructions and selected numbered
source. The timeline shows the target and the actual handoff size.

When every Lite worker in a managed worktree batch has a pinned direct
route that supports tokenization and sets `rendered_chat_tokenizer = true`
in its provider profile, the default rolling policy measures the rendered
request against each route's serving window. Route effort overrides and
pooled routes use local estimates by default. An explicit
`[wairu.swarm_compaction]` policy selects the tokenizer instead.

## Environment variables

| Variable | Effect |
|---|---|
| `WAIRU_CONFIG` | Same as `--config`. |
| `XDG_DATA_HOME` | Moves the data home (must be absolute). |
| Provider key variables, e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, `XAI_API_KEY` | Provider credentials. `wairu auth list INSTANCE` shows the variable each instance reads. |
| `EDITOR` | Used by `wairu config edit`. |

Wairu sets `HF_HUB_DISABLE_PROGRESS_BARS`, `TQDM_DISABLE`,
`TOKENIZERS_PARALLELISM`, and `TRANSFORMERS_NO_ADVISORY_WARNINGS` with
`setdefault` at startup; export your own value to override.
