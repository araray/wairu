# Operating Wairu as an AI agent

This guide covers driving Wairu through the CLI, parsing its output, and
recovering from failures. For installation and a first interactive turn,
start with the [README](../README.md).

For work on the interactive client, follow the [NEXT screen and theme guide](guides/next-theme-authoring.md).
It lists the owning modules, focus and data boundaries, and the terminal tests for new features.
The [operator walkthrough](guides/next-views.md) shows Council polls and per-worker progress.

## Rules of engagement

1. **Discover, don't guess.** Run `wairu --help` and
   `wairu COMMAND [SUB] --help` before using a flag. Help output on the
   installed build overrides every document, including this one.
2. **Stay in the workspace.** Recorded work is keyed to the resolved current
   directory. Run every `turn`, `session`, `swarm`, `council`, `budget`
   command from the directory that created the work, with the same
   `--config` profile.
3. **Choose the tool policy for the task.** Use `--permission-mode deny-all`
   to exclude gated tools. Check which ungated readers remain. To
   preapprove named tools, use `default` with `--allowed-tools`.
   A shell grant can run other commands besides your intended verifier.
4. **Record anything you may need to resume.** Use `--record-turn` (or a flag
   that implies it) and persist the turn ID.
5. **Never resend blindly.** An unsettled provider request may already have
   been billed and acted on. Only use `--retry-provider-at` or
   `--retry-unknown` when the task owner accepts that risk.
6. **Don't read or echo secrets.** Do not open dotenv files, keyrings, or
   `turn show --events` / `turn approval` output into shared logs. Those
   carry private prompts, tool arguments and file contents.

## Capability boundaries

| You can | You cannot (by design) |
|---|---|
| Run one Lite or Darwin turn per `-p` invocation | Keep a process-free conversation open; continue with `--resume-turn` or `run --continue` instead |
| Read the workspace through tools the policy allows | Exceed the persona `tool_allow` list or the permission mode |
| Edit files and run shell commands only if allowed or approved | Bypass approval: gated calls without policy coverage are denied or wait for `turn decide` |
| Ask for operator input (`--allow-questions`) and accept corrections (`--allow-steering`) | Answer your own questions through the same turn |
| Spend up to `--budget` (shared workspace ledger) | Exceed a budget; admission stops before the request |
| Delegate read-only review (`--swarm`) or a council (`--council-preset`) | Let a worker or seat vote on or alter its own grant, route, or budget |

Mutation-capable surfaces you should treat with care: `edit_file`,
`write_file`, `patch_file(s)`, `run_command`, MCP tools from configured
servers, `swarm commit`, `worktree` commands, and `mcp serve --allow`.

## Interfaces, in order of preference

| Interface | Stability | Use for |
|---|---|---|
| `-p ... --output-format jsonl` | Versioned frames (`version: 1`) | Driving and monitoring a turn |
| `-p ... --output-format json` | Stable core fields | One-shot answers |
| JSON from inspection commands (`turn show`, `turn recovery --json`, `swarm status`, `budget show`, ...) | Read-only, additive fields | Recovery decisions |
| `wairu.host.client` (companion host) | Protocol 1.0 | Long-lived local integrations |
| Other `wairu.*` Python modules | **Internal** | Don't |

See [Headless output](reference/headless-output.md),
[Python API](reference/python-api.md), [CLI](reference/cli.md).

## Safe automation recipes

Read-only analysis:

```sh
wairu -p "Explain how retries work in src/. Cite file:line." \
  --model INSTANCE:MODEL --permission-mode deny-all --output-format json
```

For a project with the following parser and test, request an edit and a qualifying test. The shell grant below is broad. Use the supervised alternative when reviewing commands individually.

```sh
wairu -p "Make tests/unit/test_parser.py pass without changing the tests." \
  --model INSTANCE:MODEL --record-turn \
  --allowed-tools read_file_lines,edit_file,run_command \
  --require-edit src/parser.py --require-check "python -m pytest -q tests/unit/test_parser.py" \
  --max-tool-rounds 8 --reserve-check-round --budget BUDGET_ID \
  --output-format jsonl
```

Human-gated change (operator decides each gated call in another terminal):

```sh
wairu -p "Apply the migration." --review-tools --output-format jsonl
```

## Parsing JSONL

[Exercise the stream reader](examples/README.md) against saved data
first. Treat a missing final frame as incomplete evidence even if the
last visible tool succeeded.

- Read stdout line by line; each line is one JSON object.
- Require `version == 1`. Ignore unknown `type` values and unknown fields.
- Track `turn_id` (on frames once recording starts) and the latest `at`
  (journal cursor).
- Join tools by `(turn_id, step, call_id)`; join model frames by
  `(turn_id, attempt_at)`.
- `replayed: true` frames are history from before this invocation. Do not
  count them as new work.
- The answer is `result.result.response` on the final `result` frame (or the
  fields of `structured_response` with a schema). `response.delta` is a
  preview only.
- If EOF arrives without a `result` frame, record the process exit code and
  any `turn_id`. Inspect that turn before taking another action.

## Decide by exit code, then by fields

```text
0   ok                     → use result.response
1   error | unsettled      → if state == provider_outcome_unknown: STOP, report recovery.through_seq to the owner
2   CLI usage error        → fix the command line (read stderr); nothing ran
3   provider_unavailable   → surface credential_required, dependency_required or the startup error
4   invalid_response       → inspect response_validation; optionally retry once with a simpler schema
5   approval_required      → report the workflow approval offer; wait
6   stalled                → read tool_stop; run `trace loops --turn TURN_ID`; change approach before retrying
7   invalid_tool_proposal  → change model/route; do not retry unchanged
8   incomplete             → inspect the saved answer and output allowance before continuing
9   required_check_failed  → read required_check; fix and run a new turn
10  paused                 → an operator paused it; resume only when told
11  required_edit_missing  → examine required_edits.missing, recorded diff and live files before retrying
12  required_findings_missing → read result.required_findings.report and review the failed citation or value checks
130 interrupted/cancelled  → an operator stopped it; do not restart unprompted
```

## Sessions and continuation semantics

| Concept | Identifier | Continue with |
|---|---|---|
| Recorded turn (one prompt and its tool loop) | `turn_id` (32 hex) | `wairu --resume-turn TURN_ID` (headless) / `run --resume-turn` |
| Conversation (sequence of turns) | `session_id` | `wairu run --resume SESSION_ID`, `--continue` for the latest |
| Swarm batch | `batch_id`, member ordinal, `generation` | `swarm resume BATCH --generation G [--member N]` |
| Council | council ID | `council resume ID` |
| Journal cursor | `at` / `through_seq` | Required as `--at N` by control commands; re-read if rejected |

Resume semantics:

- `--resume-turn` takes the prompt, attachments, schema, required check and
  approval profile from the journal. Do not pass `-p` with it.
- Settled tool results are reused, never re-executed. A finished turn replays
  its saved result with no provider call.
- Control commands (`turn steer|pause|cancel|answer`) accept
  `--command-id UUID`. Reuse the same UUID to retry safely after a timeout.
- A headless `-p` without recording cannot be resumed.

## Where to check exact parameters

| Question | Look at |
|---|---|
| Flags and their constraints | `wairu … --help`; flag-combination rules in `src/wairu/cli/main.py` (`main_callback`) |
| JSONL frame fields | `src/wairu/cli/headless_jsonl.py` |
| Result payload | `_publish_headless_result` in `src/wairu/cli/commands/print_cmd.py` |
| Exit constants | `print_cmd.py`, `sessions/tool_outcomes.py`, `sessions/response_schema.py`, `sessions/required_check.py`, `sessions/turn_pausing.py`, `sessions/coding_program_contract.py` |
| Config keys and defaults | `src/wairu/config/default_config.toml`, `wairu config explain KEY` |
| Long-form behavior | [USAGE.md](../USAGE.md) |

## Experimental and conditional features

| Feature | Status |
|---|---|
| Swarm, Council, budgets, workflows, worktrees, goal runs | Experimental: large and changing surfaces; verify with `--help` |
| AVUI terminal | Conditional: needs the `avui` package (pinned preview); falls back to the classic terminal |
| `wairu acp` | Conditional: `acp` extra |
| `wairu mcp …` | Conditional: `mcp` extra |
| Memory, retrieval, indexed evidence, research ingestion | Conditional: `rag` / `index-evidence` / `research` extras and config |
| Darwin engine (`--engine darwin`) | Opt-in. Recorded turns retain their engine. Check [Darwin recovery actions](guides/recover-a-turn.md) before retrying |
