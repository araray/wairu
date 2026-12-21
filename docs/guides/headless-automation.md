# Automate Wairu from scripts and CI

`wairu -p` runs **one** agentic turn with no UI and
exits. This guide shows safe patterns; the exact output contract is in
[Headless output and exit codes](../reference/headless-output.md).

On Windows, Wairu writes UTF-8 to pipes and redirected
output files by default. Set `PYTHONIOENCODING` to use an explicit
encoding. When capturing Wairu from a Python script, use
`encoding="utf-8"` to read the default output.

## Pick a tool policy first

For unattended work, choose how `--permission-mode` handles gated tools.

| Mode | Gated tools that run |
|---|---|
| `deny-all` | None. Gated tools are removed from the catalog. Safest for review jobs. |
| `default` | Low-risk tools plus those named in `--allowed-tools`. |
| `allow-low` | Same as `default`, including tools named in `--allowed-tools`. |
| `approve-all` | All of them. Use only inside a disposable sandbox. |

`--allowed-tools run_command` can authorize any shell command within the
effective policy. It does not restrict the model to your verifier. For
supervised work, follow [the two-terminal lab](verified-fix.md).
`deny-all` leaves ungated tools available. Check the actual catalog with
`--preview-context` and use an isolated checkout for untrusted inputs.

Persona tool allowlists and workspace policy still apply on top. A denied
proposal can return a refusal to the model. Inspect the actual result
even when the model provides an answer. For a human decision use
`--review-tools` and [a second terminal](recover-a-turn.md#approve-a-tool-call-from-another-terminal).

## Pattern 1: read-only review in CI

Run this as a POSIX script in a branch checkout with `origin/main`
available. Verify that the diff contains only material the provider may
receive. Save it outside the project. A failed Git command must stop the
job before the provider sees an empty review request.

```sh
set -eu
reports=$(mktemp -d)
git diff origin/main...HEAD > "$reports/change.diff"
if [ ! -s "$reports/change.diff" ]; then
  echo "No changes to review."
  exit 0
fi
printf 'Private result directory: %s\n' "$reports" >&2
wairu -p "Review this diff for correctness bugs. List file:line and severity." \
  --model INSTANCE:MODEL --record-turn --permission-mode deny-all \
  --output-format json < "$reports/change.diff" > "$reports/review.json"
jq -er .response "$reports/review.json"
```

Piped stdin is appended to the prompt. Use `-p -` to read the whole prompt
from stdin instead.

## Pattern 2: fix and prove it with a required check

Replace the parser path with an actual test in your project. The next
command grants general shell access. If you want to inspect each proposal,
use [the supervised example](verified-fix.md) instead.

```sh
wairu -p "Fix the failing parser tests." \
  --model INSTANCE:MODEL \
  --allowed-tools read_file_lines,edit_file,run_command \
  --require-check "python -m pytest -q tests/unit/test_parser.py" \
  --max-tool-rounds 6 --reserve-check-round \
  --output-format json > fix.json
```

`--require-check` records the turn and asks the model to run that exact
command. The command still needs approval (here via `--allowed-tools
run_command`). Exit **9** means there is no qualifying pass for the final state. The JSON
`required_check` object says why (missing, denied, failed, timed out,
inconsistent, superseded). `--reserve-check-round` keeps the last of the six
rounds for the verifier.

Add `--repair-attempts 2` to that invocation to let Wairu open up to two
scoped repairs after an eligible verifier failure. The initial turn records
the limit before dispatch. `--resume-turn` on the original turn continues
the same series. A passing check ends the run, and an unresolved provider
request still requires explicit resend approval. Set
`[wairu.protocol].auto_repair_attempts` to change the default for new
headless Lite prompts with a required verifier. The default is zero.

An eligible recorded Lite failure also returns a `recovery` object with
`action: "repair"`. Run `plan_command` to inspect the saved diagnostics and
scope without a model request, or run `command` to start the repair under
the original verifier and approvals. Both arrays are ready to pass to a
subprocess from the original workspace. Text output prints the commands
to stderr.

For Python failures, a repair can start with the numbered source around
the saved traceback location. Wairu prefers the smallest containing
function, method or class when it fits. The original turn must have
explicitly allowed `read_file_lines`, and the current read policy must
also allow it. Set `--python-source-bytes 0` on `turn repair` to omit
the excerpts. `[wairu.protocol].repair_python_source_bytes` sets the
default and `repair_python_source_radius` sets the fallback window.

Repairs can also carry forward approved file reads from earlier attempts
when the current files match the saved revisions. Inspect them with
`turn repair TURN --plan`. Set `--saved-read-bytes 0` to omit them for
one repair, or set `[wairu.protocol].repair_saved_read_bytes` and
`repair_saved_read_turns` in the profile.

Later repair requests keep the original task and failure details in
pinned guidance. The source excerpts stay in the opening history.
Set `[wairu.protocol].repair_compact_guidance = false` for new repairs
that should repeat the full excerpts in pinned guidance.

For unattended repair, use the failed turn ID with a fixed attempt limit.
The default is one repair. `[wairu.protocol].repair_attempts` can set a
different default for a new series.

```sh
wairu turn repair TURN --attempts 3 --max-tool-rounds 6 --output-format jsonl
```

Each attempt uses the recorded task, route, approval policy and verifier.
Wairu stops on a verified pass, the attempt limit, or a boundary that
requires an operator decision. Run the same command after interruption
to continue the saved series, including when you used the default one
attempt. Its limit and planning options are pinned. A closed child
replays its result without rerunning the verifier. An uncertain provider
request goes through explicit recovery on the reported child turn.
Run `wairu turn recovery TURN` to find the saved child and see whether
its latest receipt is open or closed. The command gives the exact child
ID for further inspection.
Use that child ID as the source if you want to start another repair
after exhausting the limit on a failed verifier.

To require a change to the implementation, add `--require-edit src/parser.py`
on Lite. A shell redirect does not count. Wairu checks the final bytes
against the saved native edit. A missing edit returns **11**. Read
`required_edits` even when the verifier succeeded.

## Pattern 3: follow progress as JSONL

For a saved stream, use the [Python reader](../examples/read_stream.py).
In a script, preserve the exit status even when `set -e` is enabled.
Run the following from a Wairu checkout after choosing a route. It
includes the producer so that a file and an exit status cannot refer to
different runs.

```sh
set -eu
reports=$(mktemp -d)
printf 'Private result directory: %s\n' "$reports" >&2
producer=0
wairu --record-turn -p "Explain where the CLI handles provider retries." \
  --model INSTANCE:MODEL --permission-mode deny-all --output-format jsonl \
  > "$reports/run.jsonl" 2> "$reports/diagnostics" || producer=$?
reader=0
python docs/examples/read_stream.py < "$reports/run.jsonl" || reader=$?
if [ "$producer" -ne 0 ]; then
  exit "$producer"
fi
exit "$reader"
```

The reader reports only summary fields. It accepts additional frame types,
checks the sequence and fails on a missing terminal frame. A producer
usage error can leave stdout empty. Consult the private diagnostics before
deciding what to do. Try a successful stream, an unresolved provider
request and a truncated file in [the offline exercise](../examples/README.md).

## Pattern 4: bounded spend

```sh
budget=$(wairu budget create --usd 2.00 | jq -r .budget_id)
wairu -p "Summarize open TODOs by module." --record-turn --budget "$budget" \
  --model INSTANCE:MODEL --permission-mode deny-all --output-format json
wairu budget show "$budget" --by-workload
```

`budget create` prints the budget status as JSON: `budget_id`, `limit` and
`available` (amounts in `nanoUSD`), and `output_token_limit` (default 1200,
set with `--max-output-tokens`). Budgets live in the workspace journal and
can be shared by turns, swarms, and councils.

For a direct Lite turn, keep its printed turn ID. Run
`wairu --resume-turn TURN_ID` from the original workspace with the same
configuration profile. The turn supplies its saved instance, model,
effort and budget. If you pass route flags on resume, they must match the
saved choice. A verified final answer with a matching settled charge can
publish locally after credential loss.

For a pooled Lite turn, launch with `--pool NAME` in place of
`--model`. Continue with `wairu --resume-turn TURN_ID`. The turn keeps
its original pool, member destinations, tariffs, routing policy and
budget even if the profile's default provider, model or engine changes.
Resume checks the recorded pool before sending more work. If its
members or their settings changed, restore the original pool settings.
If a member was rate-limited, Wairu keeps it out of eligible routes
until the original cooldown expires. The corresponding spending hold
remains visible in the budget. Use `wairu turn show TURN_ID` for active
deadlines and `wairu turn watch TURN_ID --once` for recorded cooldowns.
When every member is cooling down, a resume that needs a new request
reports `pool_cooling_down`. An approved provider retry stays pending.
Resume the turn again once its earliest cooldown expires.

Add `--engine darwin` to the command above to cover the recorded parent
cycle on a direct card-priced native route. The parent stores a verified
reply and its spending evidence before using it. Run `wairu turn recovery
TURN_ID` to see whether the phase has a saved reply, then use
`wairu --resume-turn TURN_ID` to reopen it. Extend an exhausted budget
with `wairu budget extend` to keep the same plan and prior charges.
`[wairu.darwin].headless_guarded_reply_bytes` controls the bounded private
reply storage. If only a charge is available, recovery shows the attempt
for inspection. Council and Swarm grants keep their own budgets.

Use `--pool NAME` in place of `--model` to give the Darwin parent a pool
of native card-priced routes. Wairu pins the pool's members, destinations,
tariffs, and routing settings. A verified SDK rate-limit rejection can
advance to another member under the configured attempt limit. Recovery
reopens the selected offer or continues from the verified rejection.
Session affinity follows the last confirmed serving member across restarts.
Cooldowns also carry across a restart, including when the pool uses
no session affinity. `wairu turn recovery TURN_ID` shows active deadlines
for the pool members.

When every member rejects the same phase with HTTP 429 and Wairu records
each cooldown, `turn recovery TURN_ID` shows the retry command. Its JSON
form includes the rejected attempt numbers. Authorize one more walk with
`wairu turn retry-provider TURN_ID --at CURSOR`. Resume the turn once a
member is eligible. An early resume reports `pool_cooling_down` and
keeps the authorization pending. The retry keeps the original phase,
budget and held charges. The original per-walk and turn-wide limits
still apply.

`wairu turn watch TURN_ID` follows guarded Darwin phases from a second
terminal. It shows the current route, charge state, and whether a reply
is saved. For pools it prints rate limits, cooldown deadlines, and retry
authorizations. The view also updates when a deadline expires while the
owner is idle. Add `--json` for structured records or `--once --after
CURSOR` to inspect the current state without replaying earlier events.

## Pattern 5: structured answers

The checkout includes a [review schema](../examples/review.schema.json).
A verdict of `change` needs at least one observation with a file, line
and reason. An uncertain reviewer can return `unsure` with no evidence.

```sh
wairu -p "Review docs/examples/read_stream.py and cite the lines for any change." \
  --model INSTANCE:MODEL --permission-mode deny-all --record-turn \
  --response-schema docs/examples/review.schema.json --output-format json
```

Wairu validates the answer against a local JSON Schema (Draft 2020-12).
One correction step is allowed. Exit **4** means it still failed. Check
`structured_response` against the actual lines even on a successful exit.

## Recorded vs unrecorded headless turns

| | Unrecorded (`wairu -p`) | Recorded (`--record-turn` or implied) |
|---|---|---|
| Survives a crash | No | Yes: `--resume-turn TURN_ID` |
| Turn ID | None | stderr `Recorded coding turn ID`, and `turn_id` in JSONL |
| Blocking questions and forms | No | Lite and Darwin with `--allow-questions` |
| Pause | No | Lite and Darwin via `wairu turn pause TURN_ID --at SEQUENCE` |
| Steering, review, cancel | No | Lite with `--allow-steering` and `--review-tools`. Cancel is available on recorded Lite turns. |
| Inspect afterwards | Logs only | `wairu turn show/usage/diff/tools` |

Resume in the **same workspace** with the **same profile and approval
flags**. A finished turn replays its saved result without calling the model.

## Preview before you spend

```sh
wairu --record-turn --model INSTANCE:MODEL --preview-context \
  --output-format json -p "Verify the project and report the results."
```

Shows the resolved route, message and tool counts, reserves and context budget
without sending a request. Add `--context-text` for bounded excerpts.

## Related

- [Recover a turn](recover-a-turn.md)
- [AI agent operating guide](../AGENT_GUIDE.md)
- [USAGE: Headless / Scripting Mode](../../USAGE.md#headless--scripting-mode)
