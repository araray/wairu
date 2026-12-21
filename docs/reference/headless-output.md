# Headless output and exit codes

Reference for `wairu -p` output in `text`, `json`, and
`jsonl` formats. Use this page when you parse Wairu from a script, CI job, or
another agent. For a task-oriented walkthrough, see
[Automate Wairu from scripts and CI](../guides/headless-automation.md).

Sources of truth: `src/wairu/cli/commands/print_cmd.py`,
`src/wairu/cli/headless_jsonl.py`, and the exit constants listed below. Field
lists here describe what the current branch emits; treat unknown fields and
unknown frame types as additive and ignore them.

## Choosing a format

| `--output-format` | stdout | Use when |
|---|---|---|
| `text` (default) | Final assistant text only | Humans, shell pipelines |
| `json` | One JSON object after the turn ends | Scripts that need one result |
| `jsonl` | Versioned progress frames, then one `result` frame | Agents and dashboards that follow progress or need recovery coordinates |

Diagnostics, the recorded turn ID line, and recovery hints go to **stderr** in
every format. Do not parse stderr as JSON.

## `json`: the single result object

A completed Lite turn prints one object. Core fields:

| Field | Type | Notes |
|---|---|---|
| `response` | string | Final assistant text. Replaced by the validated JSON fields when `--response-schema` is used (see `structured_response`). |
| `engine` | string | `"lite"` or `"darwin"`. |
| `session_id` | string | Session the turn used. Recorded headless stalls use `headless-<turn_id>`. |
| `turns` | integer | Always `1` for a headless run. |
| `tokens_used` | integer | Settled model tokens. Can be `0` when coverage is incomplete. |
| `tokens_used_source` | string | Recorded turns only: `settled_requests`, `saved_session`, or `unavailable`. |
| `tool_calls` | array | One summary per call: `name`, `approved`, `ok` (plus outcome details on newer turns). |

Conditional fields (present only when they apply):

| Field | Meaning |
|---|---|
| `tool_stop` | Why the coding loop stopped tools: `repeated_tool_failure`, `repeated_mixed_tool_round`, `repeated_failure_cycle`, `repeated_unchanged_reads`, `repeated_read_cycle`. Pairs with exit 6. |
| `local_tool_stop_at` | Journal sequence of the recorded stall receipt. |
| `tool_round_limit_reached` | The turn hit `--max-tool-rounds` / `max_tool_rounds`. A boundary, not a verdict. |
| `output_truncated`, `truncated_tool_stream` | The saved answer ended at an output limit. Pairs with exit 8. |
| `completion_issue` | `empty_response` or `empty_tool_synthesis`. Pairs with exit 8. |
| `required_edits` | Lite `--require-edit` verdict. `status` is `passed` or `missing`. Each confirmed entry in `edits` has a `path` and `result_sequence`. Check `missing` and any `unconfirmed` paths before starting another run. |
| `required_check` | Result of `--require-check`: status, command digest, shell receipt sequence and exit code when available. |
| `recovery` | With `action: "repair"`, an eligible failed Lite check exposes its closing and verifier receipts in `source`. `plan_command` and `command` are argument arrays for inspecting and starting the repair from the same workspace and profile. |
| `repair_series` | `--repair-attempts N` and `turn repair`, including its default one attempt, report `root_turn_id`, the pinned `limit`, `stop` (`passed`, `limit_reached` or `stopped`) and ordered `attempts`. Each attempt has `turn_id`, `source_turn_id` and `closed`. The other result fields describe the last invocation in the series. |
| `structured_response`, `response_validation` | Present with `--response-schema`. |
| `verified_completion` | A stalled turn whose verifier evidence shows completion; exits 0. |
| `iterations`, `terminal_mode`, `termination_reason` | Darwin turns (`--engine darwin`). Reasons include `model_attempt_limit`, `deadline`, `limits_unavailable`, `operator_interrupt`. |
| `reported_fees_usd`, `fee_calls`, `estimated_cost_usd`, `budget_cost_usd` | Darwin fee accounting when the provider reports it. |

Early-exit objects are smaller and carry a `state` instead of `response`:

```jsonl
{"turn_id": "TURN_ID", "state": "provider_outcome_unknown", "detail": "...", "recovery": {"action": "retry_provider", "through_seq": 42}}
{"state": "provider_credentials_required", "credential_required": {"provider": "openrouter", "environment_variable": "OPENROUTER_API_KEY"}, "detail": "..."}
{"state": "provider_dependency_missing", "dependency_required": {"provider": "review", "package": "openai", "extra": "openai"}, "detail": "..."}
{"state": "storage_unavailable", "detail": "Could not initialize storage. Check the configured session and vector backends and their dependencies."}
{"turn_id": "TURN_ID", "state": "paused", "pause": {"pause_seq": 57}}
```

The values above are placeholders. Always branch on the exit code first,
then on `state`. `storage_unavailable` uses exit 3 and means llmcore could
not open the configured storage before provider startup.

## Saved repair lookup

`wairu turn recovery TURN --json` is a read-only report. For a failed
Lite verifier with a saved series, `repair_followup` names the latest
child using `turn_id`, `through_seq`, `attempt`, `limit` and `state`.
The state is `open`, `closed`, `cancelled` or `archived`. A closed child
can include `required_check` and `required_edits`. A follow-up whose
receipts cannot be verified has only `state: "unavailable"`.
`repair_attempt` on a child has `root_turn_id`, `source_turn_id`,
`attempt` and `limit`.

## `jsonl`: the frame stream

Every line on stdout is one JSON object:

```json
{"version": 1, "seq": 1, "type": "start", "mode": "print"}
```

| Envelope field | Meaning |
|---|---|
| `version` | Frame schema version. Currently `1`. Reject other major versions. |
| `seq` | Per-invocation counter starting at 1. Not a journal cursor. |
| `type` | Frame kind (table below). |
| `turn_id` | Added once a recorded turn is known. |
| `at` | On recorded frames: the journal sequence of the receipt. Use it as the `--at` cursor for `turn` commands. |
| `replayed` | `true` when the frame re-reports a receipt committed before this invocation (for example after `--resume-turn`). Replay never re-executes the effect. |

The first frame is `start` with `mode` set to `print`, `resume`,
`preview`, `repair` or `auto_repair`. Repair streams include
`max_attempts` and include `root_turn_id` when the root is already
recorded. A complete stream ends with a `result` frame. If the stream
ends early, check the process exit status and inspect the recorded turn
when you have its ID.

### Frame types

| Family | Types | Join keys |
|---|---|---|
| Lifecycle | `start`, `turn.opened`, `turn.paused`, `turn.resumed`, `turn.cancelled`, `result` | `turn_id` |
| Darwin pause | `darwin.paused`, `darwin.resumed` | `at` is the committed journal sequence. A pause includes `command_id`. A resume includes the original `pause_seq`. |
| Model | `model.started`, `model.progress`, `model.settled`, `model.retry_scheduled`, `model.preflight_refused`, `model.context_rejected`, `model.context_retry_prepared`, `model.context_retry_stopped`, `response.delta`, `response.repair_requested` | `(turn_id, attempt_at)`; `model.started.at` equals the later `attempt_at` |
| Tools | `tool.proposed`, `tool.approval_requested`, `tool.approval`, `tool.started`, `tool.progress`, `tool.shell_progress`, `tool.settled`, `tool.activity`, `tool.hook.started`, `tool.hook.settled`, `tools.rejected`, `tools.stalled`, `tools.stall_closed` | `(turn_id, step, call_id)` |
| Context | `context.pressure`, `context.feedback_compacted`, `context.feedback_offloaded`, `context.memory_recall`, plus headless compaction events | `step` |
| Checks | `check.checkpoint`, `check.reminder`, `check.repair_needed`, `check.finish` | `step` |
| Programs | `program.admitted` | |
| Swarm (with `--swarm`) | `swarm.batch.*`, `swarm.member.*`, `swarm.turn.*`, `swarm.model.*`, `swarm.tool.*`, `swarm.tools.*`, `swarm.reads.checked`, `swarm.findings.checked`, `swarm.context.*`, `swarm.replay_unavailable` | `batch_id`, `worker_turn_id`, `at`, `generation` |

Notes:

- `response.delta` frames are previews from supported streams. The final
  answer is `result.result.response`.
- A resumed turn can emit an earlier `model.started` frame with
  `replayed: true`. Count a live model start only when replay is false.
- `check.repair_needed` marks the next ordinary model step after an
  approved edit changed. Join `result_sequence` to the earlier
  `tool.settled.at` to find the original passing check.
  `unconfirmed_edit_count` reports the number of affected paths.
- During recorded model progress, `activity: "settling_reply"` means the
  producer confirmed the stream drain. `stream_drain.at_ns` is an offset
  from the host's monotonic request start. `finish_ns` appears when the
  provider route observation ends. The `model.settled` receipt confirms
  the recorded reply separately.
- `model.context_retry_stopped` carries a stable `code` and a
  `request_not_sent` flag. Known codes are `retry_exhausted`,
  `request_changed`, `projection_unavailable`, `mandatory_input_overflow`,
  and `retry_refused`. Older receipts whose cause cannot be identified
  report `unspecified`.
- `tool.activity` is the unrecorded / Darwin progress form; recorded Lite uses
  `tool.started` and `tool.settled`.
- `tool.settled` carries `executed`, `ok`, and failure summaries such as
  `invalid_args`, `denied`, `stale_target`, `execution_failed`, `timeout`.
  Shell results add `exit_code` and `timed_out` when available.
- `tool.approval_requested` includes `request_id` only when the turn uses
  `--review-tools`.
- Frames carry counts and identifiers, not prompt or tool bodies. Use
  `wairu turn show TURN --events` or a private trace for contents.

### The `result` frame

| Field | Present when | Meaning |
|---|---|---|
| `status` | always | See the exit-code table. |
| `exit_code` | always | Same value the process returns. |
| `result` | exit 0, 1, 4, 6, 7, 8, 9, 11, 12, and 130 without cancellation | The same payload as `json` output. |
| `replayed` | with `result` or cancellation | Whether the payload was replayed from the journal. |
| `repair_series` | `turn repair` or `--repair-attempts N` | The ordered repair summary. The stream has one terminal `result` frame, with `repair.attempt_finished` preceding each additional attempt. |
| `state`, `detail`, `recovery` | `status: "unsettled"` | `recovery` is `{"action": "retry_provider", "through_seq": N}` when a pinned resend is offered; pass `N` to `--retry-provider-at`. |
| `credential_required` | exit 3 with a known missing key | Provider instance and environment variable name. |
| `approval` | exit 5 | The workflow approval offer to decide before resuming. |
| `cancellation` | `status: "cancelled"` | Stop receipt. |
| `pause` | `status: "paused"` | Pause receipt including `pause_seq`. |

## Exit codes

| Code | `jsonl` `status` | Meaning | Typical next step |
|---|---|---|---|
| 0 | `ok` | Turn completed. | Read `response`. |
| 1 | `error` or `unsettled` | Runtime validation error, empty prompt, turn failure, or an unsettled recorded turn. | If `unsettled`, inspect `state` and `recovery`; see [Recover a turn](../guides/recover-a-turn.md). |
| 2 | (no frames) | CLI usage error raised before the run: unknown command or option, or a rejected flag combination (for example `--swarm` without `-p`). Nothing is printed on stdout. | Read stderr; check `wairu --help`. |
| 3 | `provider_unavailable` | A provider or llmcore could not start. | Inspect `state` for missing credentials or an SDK, then rerun or resume after setup. [Providers and secrets](../guides/providers-and-secrets.md) |
| 4 | `invalid_response` | Answer failed `--response-schema` after one correction. | Inspect `response_validation`. |
| 5 | `approval_required` | A recorded coding program needs a workflow approval. | `wairu workflow approval ...`, decide, then `--resume-turn`. |
| 6 | `stalled` | Coding loop stopped repeated or unchanged tool work (`tool_stop`). | `wairu trace loops --turn TURN_ID`. |
| 7 | `invalid_tool_proposal` | Model kept proposing malformed tool calls. | Change model or route; inspect `wairu turn tools TURN_ID`. |
| 8 | `incomplete` | Saved answer is incomplete (output limit, blank synthesis). | Raise `max_output_tokens` or rerun. |
| 9 | `required_check_failed` | `--require-check` lacks a qualifying successful exit. | Read `required_check` and any `recovery` offer. |
| 10 | `paused` | A recorded headless turn paused (`wairu turn pause`). | `wairu --resume-turn TURN_ID`. |
| 11 | `required_edit_missing` | A named file lacks a confirmed native change. | Compare `required_edits.missing` with `turn diff` and the live file. A reverted change or a shell-only write cannot satisfy the requirement. |
| 12 | `required_findings_missing` | The answer missed one or more checks in `--require-findings`. | Inspect `result.required_findings.report.findings` for missing citations, unavailable source lines, and value mismatches. |
| 130 | `interrupted` or `cancelled` | Ctrl-C or `wairu turn cancel`. | Effects already settled stay in the workspace. |

A broken stdout pipe while writing JSONL turns an otherwise successful run
into exit 1.

## Required findings

```sh
wairu --require-findings findings.json --output-format jsonl \
  -p 'Audit the source and answer the checks using numbered file reads.'
```

The manifest contains `ranges` and `checks`. Each range gives a
workspace-relative `path`, a `sha256:…` source `revision`, and inclusive
`start` and `end` line numbers. Each check gives an `id`, a `question`,
and allowed one-based `ranges`. Use `literal` to require a value from the
quoted source, `citation_literal` to extract one exact occurrence from
the model's verified quote, or `expected_value` for an exact JSON string,
integer or boolean. Choose one mode per check. Wairu supplies the answer
format and the check questions to the model. With `citation_literal`, the
model supplies the claim and citation, and Wairu reports the extracted
value and its UTF-8 byte range under `literal_extraction`.

The final payload includes `required_findings` and the model's answer. Each
citation must match a complete numbered line delivered in the turn. A new
turn can reconstruct that line from multiple observed pages of the same
revision. Gaps and conflicting fragments leave the source unavailable.
The report records the receipts used for the citation. Set
`"join_numbered_fragments": false` in the manifest to require whole lines
from a single page. The verdict survives a restart and requires no trace
file. Resume with `--resume-turn TURN_ID` to use the pinned policy. Passing
`--require-findings` again asserts that the manifest matches.

Add `--engine darwin` to use the recorded Darwin engine. Darwin credits a
successful native numbered read when the exact saved result reaches the
assembled input of a successful decision. By default, required citations
use the parent's numbered `read_file_lines` or `read_file_ranges` feedback.
If the draft fails verification,
Darwin can use a bounded correction iteration with the admitted readers
still available. Forced or exhausted turns still get a final verdict.

With `--findings-from-swarm --swarm --swarm-require-reads`, Darwin can also
cite exact archived lines from completed checked workers. A line must
match the parent manifest and the worker's approved range at the same file
revision. Wairu credits the line once it appears in the input of a
successful parent decision. The decision's `findings_feedback.swarm_reads`
store the worker read IDs for replay. A parent scoped to `agent_swarm`
can verify findings using this path with only worker-side read grants.

Set `[wairu.protocol].headless_findings_from_swarm = true` to enable it
in a profile or use `--no-findings-from-swarm` to override the profile.
It requires a positive `headless_findings_synthesis_excerpt_bytes`.
New worker excerpts and previously delivered excerpts share that allowance.

In Lite, when a numbered read stops mid-line and the reader is available on the
next request, Wairu gives the model the continuation's exact arguments.
The model chooses whether to make the call. Set
`[wairu.protocol].numbered_read_guidance = false` to disable the hint
for new recorded turns.

When native pages complete a line needed by the findings manifest,
Lite can provide the joined text with its range and line before the
answer. Larger lines can get a bounded excerpt around the page boundary
with its starting UTF-8 byte offset. The source receipts still determine
the final verdict.
Set `[wairu.protocol].headless_findings_synthesis_excerpt_bytes` to change
the 2,048-byte allowance. Zero disables the excerpts for new turns.

When the draft has check failures and Lite has usable source feedback,
it can ask the model to correct the answer with tools disabled. Both
engines allow one correction by default. Set `--findings-repairs N` on a request or
`[wairu.protocol].headless_findings_repairs` in the profile. Use zero to grade
the first draft. The profile's `headless_findings_repair_excerpt_bytes` limits
the source excerpts in each correction and defaults to 4096. Both settings
are pinned at admission. Lite JSONL emits `findings.repair_requested` with the
draft receipt and issue counts. `model.started.findings_repair_sequence` links
the request to that event. Both engines report `findings_repair_attempts` in
the final result. Lite's empty-answer recovery can redraft a blank
correction using the same evidence and with tools still disabled.

## Recorded turn ID

With recording enabled (`--record-turn`, or any flag that implies it such as
`--require-check`, `--require-findings`, `--swarm`, `--review-tools`, `--allow-questions`,
`--allow-steering`, `--pin-task`, `--council-preset`), Wairu writes

```text
Recorded coding turn TURN_ID
```

to stderr, and JSONL frames carry `turn_id`. Persist that ID: every recovery
command takes it.

## Read a stream offline

Use the [example reader](../examples/read_stream.py) on a saved JSONL file.
It checks version, sequence and terminal status, and never issues a retry.
The [walkthrough](../examples/README.md) includes a successful stream,
an unknown provider outcome and a truncated stream exercise.

## Related

- [CLI reference](cli.md) for every flag and its preconditions.
- [AI agent operating guide](../AGENT_GUIDE.md) for safe automation patterns.
- [USAGE: Follow a headless turn as JSONL](../../USAGE.md#follow-a-headless-turn-as-jsonl)
  for the full narrative, including timing and context fields.
