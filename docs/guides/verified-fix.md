# Fix one bug and prove the change

[Documentation](../README.md) / [Manual](../MANUAL.md) / Guided exercise

**Goal** · Change one Python file, review the exact edit and shell command,
then reopen the result and verify that the test still passes. You need Git,
Python 3.11+, a configured tool-capable model, and two terminals in the same
environment. The setup and independent checks run locally. The coding turn
uses the provider and can incur charges.

## 1. Reproduce a small failure

In terminal A, make a disposable workspace. The discount applies to **each**
item. Three items at 12 cents with a 2-cent discount should cost 30 cents.
The existing code charges 34.

```sh
lab=$(mktemp -d)
cd "$lab"
git init -q
cat > quote.py <<'PY'
def quote(unit_cents, quantity, discount_cents):
    return max(0, unit_cents * quantity - discount_cents)
PY
cat > verify.py <<'PY'
from quote import quote

assert quote(12, 3, 2) == 30
print("Discount check passed")
PY
git add quote.py verify.py
pwd
python -B verify.py
```

Expect an `AssertionError`. The Git index now holds the original files, so
`git diff` will show subsequent edits without a commit. Keep the directory
printed by `pwd` for terminal B. The `-B` flag avoids Python bytecode files.

## 2. Start a supervised Lite turn

Use a configured `INSTANCE:MODEL` in place of the example route. Keep
terminal A open. The prompt states the behavior, the two requirements set
completion criteria, and the review flag controls permission.

```sh
route='deepseek:deepseek-chat'
wairu-next --engine lite --model "$route" --record-turn \
  --require-edit quote.py --require-check 'python -B verify.py' \
  --reserve-check-round --review-tools --output-format jsonl \
  -p 'Fix quote.py so each item receives the per-item discount, with a floor of zero per item. Make the smallest change, run verify.py, and preserve other files.'
```

Keep the turn ID printed on stderr. The headless process prints progress
as JSONL on stdout. When `tool.approval_requested` appears, the running
process waits for a decision. A model can choose a different sequence or
stop early. Use `turn recovery` to understand a stop before relaunching.

## 3. Read before you approve

In terminal B, change to the **exact directory** from step 1. Replace the
values below. Use the same installation, profile and data home.

```sh
cd /path/printed/by/pwd
turn='TURN_ID'
wairu-next turn watch "$turn" --once
wairu-next turn approval "$turn"
```

Read `state`, `tool`, `arguments` and the file preview when present.
Look for an edit equivalent to this one.

```diff
-    return max(0, unit_cents * quantity - discount_cents)
+    return max(0, unit_cents - discount_cents) * quantity
```

Check that `verify.py` is unchanged. For a shell proposal, inspect the
**whole command**, including any redirections or chained commands.
Approve only the request you just inspected. Copy `request_id` and
`through_seq` from that pending review.

```sh
wairu-next turn decide "$turn" REQUEST_ID allow --at THROUGH_SEQ
```

If the scope is wrong, use the following alternative for that request.

```sh
wairu-next turn decide "$turn" REQUEST_ID deny --at THROUGH_SEQ \
  --reason 'Keep verify.py unchanged. Edit only quote.py.'
```

Repeat the inspection for every later proposal, including the verifier.
Each decision has its own cursor. A stale cursor means something moved.
Read the pending request again. The original process performs the work.

## 4. Check the evidence

![The two reviews and their journal records](../diagrams/verified-fix.svg)

In a controlled run of this example, the edit settled at journal sequence
12 and the shell result at 18. Those values appear on JSONL frames 13 and
22 respectively. Streaming progress can change frame numbers. Use your
own `result_sequence` when looking up the tool result.

```sh
wairu-next turn show "$turn"
wairu-next turn diff "$turn"
wairu-next turn receipt "$turn" SEQUENCE --json
wairu-next turn usage "$turn" --attempts
git diff
git status --short
python -B verify.py
```

Check for `required_edits.status` and `required_check.status` both equal
to `passed`. A command that prints “passed” without a successful recorded
exit cannot satisfy the verifier. Now try two cases absent from the test
the agent saw. Inspect the code first, since importing it runs Python.

```sh
python -B - <<'PY'
from quote import quote
assert quote(3, 4, 9) == 0
assert quote(99, 1, 0) == 99
print("Floor and zero discount passed")
PY
```

## 5. Reopen the answer

After terminal A has closed the turn successfully, run this in terminal B.

```sh
wairu-next turn recovery "$turn" --json
wairu-next --resume-turn "$turn" --output-format jsonl
```

The final frame should include `"replayed":true`. The saved answer describes
the original checkout at completion. If someone changes the file later, run
the check again for the new bytes. In the scripted run used for this guide,
the initial turn used four model requests and replay used zero.

| If you see… | Inspect next |
|---|---|
| Exit 9 | `required_check`. Compare the exact command, timing and file revisions with the final edit |
| Exit 11 | `required_edits.missing`. A shell-only change, a revert or a replaced file can leave a required edit unconfirmed |
| Exit 1 with `provider_outcome_unknown` | [Review the resend decision](recover-a-turn.md#the-provider-outcome-is-unknown). A previous request may already have been charged |
| A pending shell effect | [Reconcile the observed outcome](recover-a-turn.md#an-interrupted-shell-command-or-mcp-call-left-an-unknown-effect) before running the command again |

[Read the stream in Python](../examples/README.md) · [See how recovery works](../architecture/README.md) · [Approval reference](../reference/cli.md)
