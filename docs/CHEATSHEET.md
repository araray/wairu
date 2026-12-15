# Wairu cheat sheet

[One-page card](REFERENCE-CARD.md) · [Command directory](reference/commands.md) · [Slash commands](reference/repl.md) · [FAQ](FAQ.md)

Copy one command at a time. Replace uppercase placeholders. `INSTANCE:MODEL`
keeps slashes in the model ID. At the top level `-p` means print a result.
After `run`, `fly`, `research` or `daemon` it selects the provider.

## Launch

```sh
wairu --version
wairu status
wairu run --record-turns --model INSTANCE:MODEL
wairu run --continue
wairu run --resume SESSION_ID
wairu -p 'Summarize the public API' --model INSTANCE:MODEL --permission-mode deny-all
wairu -p - --model INSTANCE:MODEL < prompt.txt
wairu acp --workspace /path/to/project
```

## Providers and keys

```sh
wairu auth list INSTANCE --json
wairu auth add INSTANCE
wairu run --key-from-dotenv FILE VARIABLE --model INSTANCE:MODEL
wairu status --check-provider INSTANCE:MODEL --check-chat
```

`auth add` stores a key. The last line sends a live request. Use `/model`
to see the reasoning levels available for the selected route.

## Headless flags

| Goal | Add to `wairu -p 'TASK'` |
|---|---|
| Preview without sending | `--preview-context --output-format json` |
| Retain progress | `--record-turn --output-format jsonl` |
| Remove gated tools | `--permission-mode deny-all`. Ungated capabilities remain |
| Review proposals from a second terminal | `--review-tools` or `--review-tools --review-only edit_file,run_command` |
| Require an actual file change | `--require-edit PATH` once per file, Lite |
| Require a passing test | `--require-check 'CMD' --reserve-check-round` for Lite. The command still needs approval |
| Validate the answer | `--response-schema FILE.json` |
| Limit a run | `--max-tool-rounds N` or `--record-turn --budget ID` |
| Allow intervention | `--allow-questions --allow-steering` |
| Capture a private trace | `--trace-file PATH`. Add `--trace-context` only if needed |

## Recorded turns

```sh
wairu turn list
wairu turn recovery TURN --json
wairu turn watch TURN --once
wairu turn show TURN
wairu turn diff TURN
wairu turn tools TURN
wairu turn receipt TURN RESULT_SEQUENCE --json
wairu turn usage TURN --attempts
wairu --resume-turn TURN --output-format jsonl
```

**For an open turn**, use the reviewed request ID and cursor from the
current view. Each action below is independent. Do not reuse a stale cursor.

```sh
wairu turn approval TURN
wairu turn decide TURN REQUEST_ID allow --at THROUGH_SEQ
wairu turn question TURN
wairu turn answer TURN QUESTION_ID --at REVISION --text "Preserve the API"
wairu turn steer TURN 'Keep the public signature' --at THROUGH_SEQ
wairu turn pause TURN --at THROUGH_SEQ
wairu turn cancel TURN --at THROUGH_SEQ
```

[Unknown outcome or stale decision](guides/recover-a-turn.md) · [Exit codes](reference/headless-output.md#exit-codes)

## Conversations, budgets, traces

```sh
wairu session list --pending
wairu session search TEXT
wairu session show SESSION_ID
wairu budget create --usd 2.00
wairu budget show BUDGET_ID --by-workload
wairu trace loops --turn TURN
wairu trace export FILE --profile shareable --output OUTPUT
```

## Swarm and Council (experimental)

```sh
wairu swarm run --template 'Review {{item}}' --item a.py --item b.py --model INSTANCE:MODEL
wairu swarm status BATCH
wairu swarm result BATCH 1
wairu swarm recovery BATCH --text
wairu council run --preview-roster --question 'Merge?' --option merge --option wait \
  --seat reader=INSTANCE:MODEL --seat skeptic=OTHER:MODEL --swarm-evidence BATCH
wairu council memo COUNCIL_ID
```

[Review the packet and pin its digests before voting](guides/swarm-and-council.md#3-hand-swarm-evidence-to-the-council).

## Terminal slash commands

`/help` · `/provider` · `/model` · `/permission` · `/tools` · `/context DRAFT` ·
`/verify` · `/steer TEXT` · `/queue` · `/diff workspace` · `/recovery` ·
`/usage` · `/trace` · `/quit`. [Terminal walkthrough](guides/terminal.md)

## Config

```sh
wairu config path
wairu config explain KEY
wairu config validate
wairu --config ./team.toml status
```

See [configuration](reference/configuration.md) for precedence, locations and defaults.
