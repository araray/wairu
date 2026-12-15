# Wairu · Reference card

[Documentation](README.md) / [Cheat sheet](CHEATSHEET.md) / [CLI](reference/cli.md) / [REPL](reference/repl.md)

**At the shell** use `wairu-next`. **At the Wairu prompt** use `/help`.
Run recovery commands from the same directory with the same profile and
data home. Capitalized words stand for values from your own run.

| Operation | Shell | Inside Wairu |
|---|---|---|
| Inspect configuration | `wairu-next status` | `/status` |
| Choose a route | `wairu-next run --model INSTANCE:MODEL` | `/model` |
| Preview input | `wairu-next -p "TASK" --preview-context` | `/context TASK` |
| Require a test | `wairu-next run --require-check "CMD"` | `/verify CMD` |
| Find pending work | `wairu-next session list --pending` | `/sessions --pending` |
| Inspect a turn | `wairu-next turn recovery TURN` | `/recovery` |
| Reopen a terminal turn | `wairu-next run --resume-turn TURN` | `/resume-turn` |
| Inspect recorded edits | `wairu-next turn diff TURN` | `/diff TURN` |
| Read measured usage | `wairu-next turn usage TURN --attempts` | `/usage turn TURN` |

## Keep the right identifier

| Value | Where it comes from | What it addresses |
|---|---|---|
| `session_id` | `session list` | A conversation. Open with `run --resume SESSION` |
| `turn_id` | `turn list`, JSONL or stderr | One request and all its steps. Reopen headless work with `--resume-turn TURN` |
| `seq` in JSONL | Each stdout frame | Position in **one invocation**. Starts over at 1 |
| `through_seq` | The current review or recovery view | Reviewed journal boundary for `--at`. Refresh after any change |
| `result_sequence` | A saved edit or check | One tool result. Use `turn receipt TURN SEQUENCE` |
| `request_id` | `turn approval TURN` | One proposed action. Read the arguments before deciding |
| `batch_id` + ordinal + generation | `swarm status BATCH` | One worker assignment. A stable worker ID can span batches |

**Check first** · `turn recovery TURN` → `turn show TURN` → `turn diff TURN`.
If the provider outcome is unknown, a resend may incur a second charge.
If a tool outcome is unknown, establish what happened before repeating it.

**Headless exits** · 0 completed · 1 error or unsettled · 2 usage · 3 startup ·
4 schema · 5 program approval · 6 stalled · 7 proposal · 8 incomplete ·
9 check · 10 paused · 11 edit · 130 interrupted or cancelled.
[Full exit table](reference/headless-output.md#exit-codes)
