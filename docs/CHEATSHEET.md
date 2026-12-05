# Wairu reference card

One page for `feature/wairu-next`. `wairu` and `wairu-next` accept the same
commands; `wairu-next` records Lite turns and opens AVUI by default.
Exact flags: `wairu-next COMMAND --help`. Placeholders are in CAPS.

## Launch

```sh
wairu-next                                    # interactive terminal (= run)
wairu-next run --model INSTANCE:MODEL --effort low
wairu-next run --continue                     # reopen latest conversation here
wairu-next run --resume SESSION_ID
wairu-next -p "PROMPT"                        # one headless turn
wairu-next -p - < prompt.txt                  # prompt from stdin
git diff | wairu-next -p "Review this"        # stdin appended as context
wairu-next fly "GOAL" --max-iterations 15 --max-cost 2.0
wairu-next acp --workspace /path/to/project   # ACP editor agent (acp extra)
```

> Top-level `-p` = `--print`. After `run`/`fly`/`research`/`daemon`, `-p` = `--provider`.

## Providers and keys

```sh
wairu-next auth list [INSTANCE] [--json]
wairu-next auth add INSTANCE [--env-file FILE --env-var NAME]
wairu-next status --check-provider INSTANCE:MODEL --check-chat
wairu-next run --key-from-dotenv FILE VARIABLE --model INSTANCE:MODEL
```

Efforts: `none minimal low medium high xhigh max`. Exported keys win over keyring.

## Headless flags

| Need | Flags |
|---|---|
| Output | `--output-format text\|json\|jsonl` |
| Tool policy | `--permission-mode default\|allow-low\|deny-all\|approve-all`, `--allowed-tools A,B` |
| Recoverable | `--record-turn` → stderr `Recorded coding turn ID` |
| Prove it | `--require-check "CMD"` `[--reserve-check-round]` |
| Shape answer | `--response-schema FILE.json` |
| Limits | `--max-tool-rounds N`, `--budget ID`, `--tool-schema-budget TOKENS` |
| Human in loop | `--review-tools`, `--allow-questions`, `--allow-steering` |
| Delegation | `--swarm --allowed-tools agent_swarm`; `--council-preset P --council-budget ID --allowed-tools agent_council` |
| Look first | `--preview-context [--context-text]` |
| Capture | `--trace-file F [--trace-context] [--trace-http]` |

## Exit codes (`-p`)

`0` ok · `1` error/unsettled · `2` CLI usage · `3` provider/credentials ·
`4` schema invalid · `5` workflow approval needed · `6` tools stalled ·
`7` invalid tool proposal · `8` incomplete answer · `9` required check failed ·
`10` paused · `130` interrupted/cancelled

## Recorded turns

```sh
wairu-next turn list
wairu-next turn show TURN [--events]          # through_seq = cursor for --at
wairu-next turn watch TURN [--once] [--json]
wairu-next turn recovery TURN [--json]
wairu-next --resume-turn TURN [--retry-provider-at N]
wairu-next turn approval TURN ; turn decide TURN REQ allow|deny --at N [--reason TEXT]
wairu-next turn question TURN ; turn answer TURN Q --at N --choice ID|--text T
printf '%s\n' 'TEXT' | wairu-next turn steer TURN - --at N
wairu-next turn pause|cancel TURN --at N
wairu-next turn archive TURN --session S --at N
wairu-next turn usage TURN [--attempts] ; turn diff TURN ; turn tools TURN
```

## Conversations, budgets, traces

```sh
wairu-next session list [--pending] ; session search TEXT ; session show ID
wairu-next budget create --usd 2.00 ; budget show ID --by-workload
wairu-next trace show F --tree ; trace timing F --tree ; trace loops --turn TURN
wairu-next trace export F --profile shareable --output OUT
```

## Swarm and Council (experimental)

```sh
wairu-next swarm run --template 'Review {{item}}' --item a.py --item b.py --model INSTANCE:MODEL
wairu-next swarm status BATCH ; swarm watch BATCH --json ; swarm result BATCH N
wairu-next swarm recovery BATCH --text ; swarm resume BATCH --generation G --member N
wairu-next council run --question Q --option A --option B --seat x=I:M --seat y=I2:M2 --record
wairu-next council run ... --preview-roster --swarm-evidence BATCH   # then --expect-roster/--expect-evidence
wairu-next council show ID ; council resume ID ; council memo ID
```

## Terminal slash commands

`/help` `/model` `/provider` `/auth` `/tools` `/status` `/context DRAFT`
`/usage` `/trace` `/recovery` `/resume-turn` `/retry-provider CURSOR`
`/archive-review` `/steer TEXT` `/queue` `/cancel` `/skills` `/persona`
`/swarm launch …` `/council …` `/tasks` `/quit`

## Config

```sh
wairu init ; wairu-next config show ; config explain KEY ; config path
```

Layers: packaged defaults → `~/.config/wairu/config.toml` → `--config`/`WAIRU_CONFIG`.
Data: `$XDG_DATA_HOME/wairu/` (journal, logs). Log: `…/wairu/logs/wairu.log`.

More: [Manual](MANUAL.md) · [CLI](reference/cli.md) · [Output](reference/headless-output.md) · [Agent guide](AGENT_GUIDE.md)
