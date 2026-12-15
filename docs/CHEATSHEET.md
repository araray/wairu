# Wairu cheat sheet

[One-page card](REFERENCE-CARD.md) · [Command directory](reference/commands.md) · [Slash commands](reference/repl.md) · [FAQ](FAQ.md)

Copy one command at a time. Replace uppercase placeholders. `INSTANCE:MODEL`
keeps slashes in the model ID. At the top level `-p` means print a result.
After `run`, `fly`, `research` or `daemon` it selects the provider.

## Launch

```sh
wairu-next --version
wairu-next status
wairu-next run --model INSTANCE:MODEL
wairu-next run --continue
wairu-next run --resume SESSION_ID
wairu-next -p 'Summarize the public API' --model INSTANCE:MODEL --permission-mode deny-all
wairu-next -p - --model INSTANCE:MODEL < prompt.txt
wairu-next acp --workspace /path/to/project
```

## Providers and keys

```sh
wairu-next auth list INSTANCE --json
wairu-next auth add INSTANCE
wairu-next run --key-from-dotenv FILE VARIABLE --model INSTANCE:MODEL
wairu-next status --check-provider INSTANCE:MODEL --check-chat
```

`auth add` stores a key. The last line sends a live request. Use `/model`
to see the reasoning levels available for the selected route.

## Headless flags

| Goal | Add to `wairu-next -p 'TASK'` |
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
wairu-next turn list
wairu-next turn recovery TURN --json
wairu-next turn watch TURN --once
wairu-next turn show TURN
wairu-next turn diff TURN
wairu-next turn tools TURN
wairu-next turn receipt TURN RESULT_SEQUENCE --json
wairu-next turn usage TURN --attempts
wairu-next --resume-turn TURN --output-format jsonl
```

**For an open turn**, use the reviewed request ID and cursor from the
current view. Each action below is independent. Do not reuse a stale cursor.

```sh
wairu-next turn approval TURN
wairu-next turn decide TURN REQUEST_ID allow --at THROUGH_SEQ
wairu-next turn question TURN
wairu-next turn answer TURN QUESTION_ID --at REVISION --text "Preserve the API"
wairu-next turn steer TURN 'Keep the public signature' --at THROUGH_SEQ
wairu-next turn pause TURN --at THROUGH_SEQ
wairu-next turn cancel TURN --at THROUGH_SEQ
```

[Unknown outcome or stale decision](guides/recover-a-turn.md) · [Exit codes](reference/headless-output.md#exit-codes)

## Conversations, budgets, traces

```sh
wairu-next session list --pending
wairu-next session search TEXT
wairu-next session show SESSION_ID
wairu-next budget create --usd 2.00
wairu-next budget show BUDGET_ID --by-workload
wairu-next trace loops --turn TURN
wairu-next trace export FILE --profile shareable --output OUTPUT
```

## Swarm and Council (experimental)

```sh
wairu-next swarm run --template 'Review {{item}}' --item a.py --item b.py --model INSTANCE:MODEL
wairu-next swarm status BATCH
wairu-next swarm result BATCH 1
wairu-next swarm recovery BATCH --text
wairu-next council run --preview-roster --question 'Merge?' --option merge --option wait \
  --seat reader=INSTANCE:MODEL --seat skeptic=OTHER:MODEL --swarm-evidence BATCH
wairu-next council memo COUNCIL_ID
```

[Review the packet and pin its digests before voting](guides/swarm-and-council.md#3-hand-swarm-evidence-to-the-council).

## Terminal slash commands

`/help` · `/provider` · `/model` · `/permission` · `/tools` · `/context DRAFT` ·
`/verify` · `/steer TEXT` · `/queue` · `/diff workspace` · `/recovery` ·
`/usage` · `/trace` · `/quit`. [Terminal walkthrough](guides/terminal.md)

## Config

```sh
wairu-next config path
wairu-next config explain KEY
wairu-next config validate
wairu-next --config ./team.toml status
```

See [configuration](reference/configuration.md) for precedence, locations and defaults.
