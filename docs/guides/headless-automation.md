# Automate Wairu from scripts and CI

`wairu -p` (or `wairu-next -p`) runs **one** agentic turn with no UI and
exits. This guide shows safe patterns; the exact output contract is in
[Headless output and exit codes](../reference/headless-output.md).

On Windows, both Wairu launchers write UTF-8 to pipes and redirected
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
call does not crash the run: the model gets a "not approved" result and still
answers. When an operator *is* available in another terminal, prefer
`--review-tools` ([Recover a turn](recover-a-turn.md#approve-a-tool-call-from-another-terminal)).

## Pattern 1: read-only review in CI

```sh
git diff origin/main...HEAD |
  wairu-next -p "Review this diff for correctness bugs. List file:line and severity." \
    --model INSTANCE:MODEL --permission-mode deny-all --output-format json > review.json
wairu_exit=$?
[ "$wairu_exit" -eq 0 ] || { echo "wairu exited $wairu_exit" >&2; exit "$wairu_exit"; }
jq -r .response review.json
```

Piped stdin is appended to the prompt. Use `-p -` to read the whole prompt
from stdin instead.

## Pattern 2: fix and prove it with a required check

```sh
wairu-next -p "Fix the failing parser tests." \
  --model INSTANCE:MODEL \
  --allowed-tools read_file_lines,edit_file,run_command \
  --require-check "python -m pytest -q tests/unit/test_parser.py" \
  --max-tool-rounds 6 --reserve-check-round \
  --output-format json > fix.json
```

`--require-check` records the turn and asks the model to run that exact
command. The command still needs approval (here via `--allowed-tools
run_command`). Exit **9** means there is no qualifying pass for the final state. the JSON
`required_check` object says why (missing, denied, failed, timed out,
inconsistent, superseded). `--reserve-check-round` keeps the last of the six
rounds for the verifier.

To require a change to the implementation, add `--require-edit src/parser.py`
on Lite. A shell redirect does not count. Wairu checks the final bytes
against the saved native edit. A missing edit returns **11**. Read
`required_edits` even when the verifier succeeded.

## Pattern 3: follow progress as JSONL

```sh
wairu-next --record-turn -p "Audit src/ for unsafe subprocess calls." \
  --model INSTANCE:MODEL --permission-mode deny-all --output-format jsonl > run.jsonl
```

A minimal Python consumer that tolerates new frame types:

```python
import json, subprocess, sys

proc = subprocess.Popen(
    ["wairu-next", "--record-turn", "-p", "Audit src/ for unsafe subprocess calls.",
     "--permission-mode", "deny-all", "--output-format", "jsonl"],
    stdout=subprocess.PIPE, text=True,
)
turn_id, result = None, None
for line in proc.stdout:
    frame = json.loads(line)
    if frame.get("version") != 1:
        sys.exit("unsupported frame version")
    turn_id = frame.get("turn_id", turn_id)
    kind = frame["type"]
    if kind == "tool.settled":
        print(f"tool {frame['name']} ok={frame['ok']} at={frame['at']}", file=sys.stderr)
    elif kind == "result":
        result = frame
code = proc.wait()
if result is None:
    sys.exit(f"stream ended without a result; inspect: wairu-next turn recovery {turn_id}")
if result["status"] == "ok":
    print(result["result"]["response"])
else:
    print(f"status={result['status']} exit={code} turn={turn_id}", file=sys.stderr)
    sys.exit(code)
```

## Pattern 4: bounded spend

```sh
budget=$(wairu-next budget create --usd 2.00 | jq -r .budget_id)
wairu-next -p "Summarize open TODOs by module." --record-turn --budget "$budget" \
  --model INSTANCE:MODEL --permission-mode deny-all --output-format json
wairu-next budget show "$budget" --by-workload
```

`budget create` prints the budget status as JSON: `budget_id`, `limit` and
`available` (amounts in `nanoUSD`), and `output_token_limit` (default 1200,
set with `--max-output-tokens`). Budgets live in the workspace journal and
can be shared by turns, swarms, and councils.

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

## Pattern 5: structured answers

```sh
wairu-next -p "Return the release risks." --record-turn \
  --response-schema ./risks.schema.json --output-format json
```

The answer is validated against a local JSON Schema (Draft 2020-12). One
correction step is allowed; exit **4** means it still failed.

## Recorded vs unrecorded headless turns

| | Unrecorded (`wairu -p`) | Recorded (`--record-turn` or implied) |
|---|---|---|
| Survives a crash | No | Yes: `--resume-turn TURN_ID` |
| Turn ID | None | stderr `Recorded coding turn ID`, and `turn_id` in JSONL |
| Steering, questions, review, pause, cancel | No | With `--allow-steering`, `--allow-questions`, `--review-tools`; pause/cancel always |
| Inspect afterwards | Logs only | `wairu turn show/usage/diff/tools` |

Resume in the **same workspace** with the **same profile and approval
flags**. A finished turn replays its saved result without calling the model.

## Preview before you spend

```sh
wairu-next --record-turn --model INSTANCE:MODEL --preview-context \
  --output-format json -p "Verify the project and report the results."
```

Shows the resolved route, message and tool counts, reserves and context budget
without sending a request. Add `--context-text` for bounded excerpts.

## Related

- [Recover a turn](recover-a-turn.md)
- [AI agent operating guide](../AGENT_GUIDE.md)
- [USAGE: Headless / Scripting Mode](../../USAGE.md#headless--scripting-mode)
