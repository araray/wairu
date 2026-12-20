# CLI reference

[Documentation](../README.md) / [Full command directory](commands.md) / [REPL](repl.md) / [Reference card](../REFERENCE-CARD.md)

Run `wairu COMMAND [SUBCOMMAND] --help` to see the exact options for
your installed build.

## Entry points

The public CLI follows your selected profile.

| Script | What it is |
|---|---|
| `wairu` | The CLI with the profile's own defaults. |
| `wairu-preview-check` | Self-check for the pinned preview bundle ([deploy/README.md](../../deploy/README.md)). |

Running `wairu` with no subcommand and no `-p` starts the interactive
terminal (same as `run`).

## Global options

Place these **before** any subcommand. Options in the second group apply only
to headless mode (`-p`) unless noted.

### General

| Option | Meaning |
|---|---|
| `-v`, `--version` | Print the version and exit. |
| `-c`, `--config PATH` | Profile file. Also read from `WAIRU_CONFIG`. |
| `-V`, `--verbose` / `--debug` | Echo INFO / DEBUG logs to the console. The log file is always written. |
| `--provider INSTANCE` | Configured provider instance for headless or bare launch. |
| `--model MODEL` | Model ID or `INSTANCE:MODEL`. |
| `--effort LEVEL` | Reasoning effort for a new direct route: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (provider support varies). |
| `--route NAME` | Launch with a route saved by `/model save NAME`. |
| `--key-from-dotenv FILE VARIABLE` | Use one literal dotenv value as the selected provider's key for this launch. |
| `--engine lite\|darwin\|auto` | Execution engine. Lite is the default. |
| `--continue` / `--resume SESSION_ID` (`--session`, `-S`) | Reopen the latest or a named recorded conversation. Use alone, or after `run`. |

`--effort`, `--route`, `--key-from-dotenv`, `--max-tool-rounds`,
`--tool-schema-budget`, and `--require-check` are rejected before a
subcommand; put them after `run` instead.

### Headless (`-p`)

| Option | Meaning |
|---|---|
| `-p`, `--print PROMPT` | Run one agentic turn and exit. `-` reads the prompt from stdin; other piped stdin is appended to the prompt. |
| `--output-format text\|json\|jsonl` | See [Headless output](headless-output.md). |
| `--permission-mode default\|allow-low\|deny-all\|approve-all` | Policy for approval-gated tools. |
| `--allowed-tools A,B` | Auto-approve these tool names under `default` and `allow-low`. This grants every permitted invocation of the named tool. |
| `--tool-scope A,B` | Give a recorded headless Lite task only these available tools. Persona restrictions and approval rules still apply. A required check needs `run_command` in scope. Resume reuses the saved list and accepts the flag as an assertion. |
| `--record-turn` | Record a recoverable Lite or Darwin coding turn. The CLI prints its ID on stderr. |
| `--resume-turn TURN_ID` | Continue a recorded turn. Takes the prompt and any saved route from the journal. |
| `--retry-provider-at CURSOR` | With `--resume-turn`, authorize one resend at the reviewed cursor. |
| `--retry-read-timeout SECONDS` | With `--retry-provider-at`, adjust the read timeout of an eligible authorized retry. |
| `--review-tools` [`--review-only TOOLS`] | Wait for an operator decision on gated calls (`wairu turn decide`). |
| `--allow-questions` | Let the turn ask blocking questions (`wairu turn answer`). |
| `--allow-steering` | Accept corrections from `wairu turn steer`. |
| `--pin-task` | Keep the original task in every later model request. |
| `--require-edit PATH` | Require a confirmed native file edit on a recorded Lite turn. Repeat for each path. A missing edit yields exit 11. |
| `--require-findings MANIFEST` | Require findings with citations to numbered source feedback in a recorded headless Lite or Darwin turn. An incomplete findings report yields exit 12. |
| `--findings-repairs N` | Set the maximum number of answer-only corrections for required findings. Defaults to the profile's `headless_findings_repairs`, normally 1. Zero grades the first draft. On resume, asserts the saved limit. |
| `--findings-from-swarm` / `--no-findings-from-swarm` | Allow exact verified worker reads to support required findings in a new headless Darwin turn. Enabling requires `--swarm --swarm-require-reads`. The opening pins the choice for resume. |
| `--require-check COMMAND` | Require a successful recorded shell exit for this exact command. |
| `--reserve-check-round`, `--check-tail-lines N`, `--check-timeout SECONDS` | Tune the required check. |
| `--response-schema PATH` | Validate the answer against a JSON Schema (Draft 2020-12). |
| `--max-tool-rounds N` | Tool-capable steps for new Lite turns. `0` disables tools. |
| `--tool-schema-budget TOKENS` | Cap tool schema tokens; extra tools are found with `find_tools`. |
| `--budget ID` [`--pool NAME`] | Workspace spending limit for a new recorded turn. Darwin accepts a direct card-priced native route or a pool of such routes. |
| `--swarm` | Give the turn a read-only reviewer swarm tool (`agent_swarm`). |
| `--swarm-retry 'BATCH --generation G [--member N]'` | Recover a headless swarm on `--resume-turn`. |
| `--council-preset PRESET` + `--council-budget ID` (or `--budget`) | Give the turn a private Council tool (`agent_council`). |
| `--preview-context` [`--context-text`] | Estimate the opening request without sending it. |
| `--trace-file PATH` and `--trace-context`, `--trace-draft`, `--trace-http`, `--trace-http-bodies MIN`, `--trace-workers`, `--trace-worker-http-bodies MIN`, `--trace-council` | Private trace capture. |
| `--image PATH` | Attach a local image (vision model needed). |

For a new Lite turn, the following options enable recording — `--require-edit`, `--require-check`, `--swarm`,
`--council-preset`, `--pin-task`, `--allow-steering`, `--review-tools`,
`--allow-questions`, `--trace-draft`.

> **Gotcha.** At the top level `-p` means `--print`. Under `run`, `fly`,
> `research`, and `daemon`, `-p` means `--provider`.

## Commands

The [command directory](commands.md) lists each registered command, its
positional arguments and required flags. Put `--config` before the command
and the command’s own options after it. For example, use
`wairu --config ./team.toml run --model INSTANCE:MODEL`.


### Work with the agent

| Command | Purpose | Key options |
|---|---|---|
| `run` | Interactive terminal (AVUI, Textual, or classic REPL). | `-p/--provider`, `-m/--model`, `--effort`, `--route`, `--tui/--no-tui`, `--tui-backend avui\|textual`, `--persona`, `--engine`, `--record-turns/--no-record-turns`, `--resume-turn`, `--continue`, `--resume`, `--require-check`, `--response-schema`, `--budget`, `--pool`, `--trace-dir` |
| `fly GOAL` | Autonomous goal loop. | `-n/--max-iterations` (10), `--max-hours` (24), `--max-cost` (10 USD), `--engine`, `--resume`, `--dry-run`, `--skip-unknown-effect ID`, `--persona` |
| `research TOPIC` | Research preset of `fly` with citations. | `--depth shallow\|medium\|deep`, `-o/--output`, `--evidence-output`, `--retain-artifacts`, `--resume` |
| `verify-research RECEIPT` | Offline check of a research evidence receipt. | `--expect SHA256`, `--source SHA256=FILE` |
| `acp` | ACP v1 agent on stdio for editors. Needs the `acp` extra. | `--workspace DIR`, `--edit-handoff`, `--trace-dir` |
| `goal ACTION` | Legacy goals, or verified conversation goals with `--session`. | `run AT --session S --rounds N --route R --budget B`, `watch --session S [--json]` |
| `daemon ACTION` | Background service: `start`, `stop`, `pause`, `resume`, `status`, `logs`, `systemd`. | `--goal`, `--worktree-handoffs`, `--workflow-schedules` |

Resume Fly with `wairu fly GOAL --resume` using the original goal, profile and
workspace. Omitting `--engine` or passing `--engine auto` reuses the saved engine.
Each working directory has its own default checkpoint and writer lock.
When `wairu status --fly` shows `completion_ready`, resume displays the saved
Darwin answer offline and clears the checkpoint.

Run `wairu research TOPIC --resume` from the original workspace and profile.
An interrupted study continues with its saved evidence and remaining limits.
If a new study fails during runtime startup, fix the profile and repeat its
original launch command. Wairu records the study and its effective engine
before goal planning and session hooks.
Medium and deep studies in Lite can make one planning request on the selected
model under the study budget. The local context check uses
`[wairu.context].max_context_tokens` and the model's known window. The planning
output cap uses `[context_management].reserved_response_tokens` when positive.
`wairu status --fly` shows the recorded context decision and token limits
without revealing the prompt. Resume reuses a saved plan or skip decision and
continues past an unconfirmed planning attempt without repeating it.
Lite chooses which recovered passages fit the first resumed prompt. The full
evidence stays with the study. If the required prompt is too large, status
shows `research_context_limit` and the available input. Adjust the context
cap or model window and resume to retry the same iteration.
When `wairu status --fly` shows `research_delivery_ready`, the same command
finishes delivery offline. To continue after exporting a partial receipt,
pass a fresh path with `--evidence-output`.
With `[wairu.research].ingest = true`, a resumed study can query its saved
document collection on the original persistent vector backend.
After a completed study delivers its report, Wairu retires its private
collection unless `[wairu.research].keep_collection = true`. If cleanup is
pending, the report is available. Restore access to the original vector
store and repeat `wairu research TOPIC --resume` to retry the cleanup without
a language model or an embedder.

### Inspect and recover recorded work

| Command | Purpose | Notable subcommands |
|---|---|---|
| `turn` | Recorded coding turns. | `list`, `show TURN [--events]`, `watch TURN [--once] [--json]`, `recovery TURN [--json]`, `approval`, `decide TURN REQ allow\|deny --at N`, `question`, `answer TURN Q --at N`, `steer TURN TEXT --at N`, `pause`/`cancel TURN --at N`, `retry-provider TURN --at N`, `archive TURN --session S --at N`, `usage`, `diff`, `tools`, `attempts`, `output`, `artifacts`, `receipt`, `handoff`, `resolve-shell`, `resolve-mcp`, `text`, `attach`, `compare`, `clean-output` |
| `session` | Recorded conversations in this checkout. | `list [--pending]`, `search`, `show`, `browse --socket`, `rename`, `usage`, `usage-history`, `tool-profile`, `export`, `fork TURN`, `inspect`, `migrate`, `import` |
| `trace ACTION [PATH ...]` | Private trace captures. | `show`, `follow`, `context`, `diff`, `timeline`, `loops --turn`, `tools`, `explain`, `http`, `body`, `wire-*`, `find --where`, `metrics`, `note(s)`, `export --profile shareable -o FILE`, `prune-bodies` |
| `todos` | Durable task list. | `--session ID` or `--turn ID` |
| `status` | Config, providers, workspace, Fly checkpoint. | `--providers`, `--provider I`, `--check-provider I[:M] [--check-chat] [--check-tools]`, `--account I`, `--workspace`, `--fly`, `--json` |

### Multi-model review (experimental surfaces)

| Command | Purpose | Notable subcommands |
|---|---|---|
| `swarm` | Read-only (and optional worktree) reviewer batches. Use `run --findings FILE` with required reads to check the worker's report. | `run`, `status`, `watch`, `attach`, `list`, `result`, `brief`, `recovery`, `resume`, `request-retry`, `stop`, `stop-worker`, `address`, `steer`, `broadcast`, `usage`, `timeline`, `reads`, `presets`, `roles`, `board`, `capacity` (40+ total; see `wairu swarm --help`) |
| `council` | Operator-selected model council with a sealed memo. | `run`, `show`, `list`, `watch`, `timeline`, `resume`, `review`, `retry-ballots`, `pause`, `memo`, `ballots`, `rank`, `diff`, `compare`, `usage`, `poll`, `polls`, `workgroup(s)`, `requests`, `presets`, `roles`, `sources`, `index-register`, `index-search`, `discuss`, `plan`, `inspect`, `reads`. Use `--require-recommendation` on `run`, `show`, `resume`, `review` or `retry-ballots` to require a completed recommendation for exit 0. |
| `budget` | Workspace USD budgets shared by turns, swarms and councils. | `create --usd N`, `extend`, `show ID [--attempts] [--by-workload] [--by-route]`, `list`, `quote`, `reconcile` |

Launch a checked writer with `swarm run --worktree 1=ASSIGNMENT --draft-check 1=CHECK`.
Repeat `--opening-source POSITION=PATH:FIRST-LAST` to quote committed
lines from the selected fresh writer's original Git base. Use the same
selector strings in the manifest field `member_opening_sources`.
Inspect the resulting prompt with `swarm assignment BATCH POSITION`.
With `--code-index COLLECTION[@GENERATION]`, use `--opening-query POSITION=QUERY`
or manifest field `member_opening_queries` to select excerpts through the
retained keyword index and verify them against the managed writer's Git base.
Use `council preview-memory PRESET 'QUESTION'` or `swarm preview-memory PRESET 'ASSIGNMENT' --worker NAME`
to inspect private lesson selection locally. Both accept `--details N` for omitted revisions.
Use `swarm follow AGENT_ID "instruction"` to keep the original worktree and
named check. Wairu reruns the check after successful edit rounds. A follow-up
that leaves the checkout unchanged reuses its checkpoint without rerunning
the check. Select an explicit failed run with `--verification RUN_ID --recheck`
to check edits against that run's verifier.

If the target branch advances, save the writer's changes on the assignment
branch with `swarm commit` and apply the preview from `worktree rebase ASSIGNMENT`.
The same writer can continue from the recorded rebased checkout. Run
`worktree verify-profile` against the new base and head to collect the
verifier result for that candidate.

### Setup and integration

| Command | Purpose |
|---|---|
| `spec` | Locate OpenSpec changes and Spec Kit features, preview context and verify work. [Workflow guide](../guides/spec-workflows.md) |
| `init [--force]` | Write `~/.config/wairu/config.toml`, and `WAIRU.md` when the directory looks like a project. |
| `config [show\|explain KEY\|snapshot\|edit\|validate\|path] [--scope cli\|runtime\|mcp]` | Inspect the layered configuration. |
| `auth list [INSTANCE] [--json]`, `auth add INSTANCE [--env-file F --env-var V]`, `auth remove INSTANCE` | Provider credential sources and keyring entries. |
| `model endpoints`, `model endpoint-profile` | Model catalog and upstream endpoint selection. |
| `plugin [list\|info\|enable\|disable] [NAME]` | Built-in plugins. |
| `mcp ACTION` | MCP client servers (`list`, `add`, `remove`, `enable`, `disable`, `test`, `resources`, `templates`, `prompts`) and `serve [--sse\|--http HOST:PORT] [--allow TOOL]`. Needs the `mcp` extra. |
| `host [--read-only] [--socket PATH]` | Local companion protocol on stdio or an owner-private Unix socket. |
| `web --socket PATH [--port N] [--control]` | Loopback browser companion for a running host. |
| `lsp OPERATION FILE [LINE CHAR]` | Query a configured language server; prints JSON. |
| `index`, `jobs`, `artifact`, `workflow`, `worktree`, `goal-waiver` | Code index, persistent jobs, verified artifacts, typed Grimoire workflows, Git worktree assignments, portable goal waivers. |

## Commands that do not exist

These names appear plausible but return a usage error (exit 2) on this
branch: `acp serve` (use `acp`), `swarm show` (use `swarm status`), `swarm
retry` (use `swarm resume` or `swarm request-retry`), `council retry` (use
`council resume --retry-request`), `council export` (use `council memo`),
`turn retry` (use `turn retry-provider`), and
top-level `usage`, `models`, `providers` (use `turn usage`/`session usage`,
`model endpoints`, `status --providers`).

For headless tool approvals, read `turn approval` before `turn decide`.
`turn review TURN_ID --socket SOCKET_PATH` is a separate interface for
a shared Darwin review. See [recovery](../guides/recover-a-turn.md).

## Related

- [Headless output and exit codes](headless-output.md)
- [Configuration reference](configuration.md)
- [USAGE.md](../../USAGE.md) for the long-form narrative of each command.
