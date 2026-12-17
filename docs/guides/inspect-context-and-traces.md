# Inspect context, usage and traces

Answer "what did the model see, what did it cost, and where did the time go?"
Wairu has three evidence layers; reach for the cheapest one that answers the
question.

| Layer | Always on? | Contains | Commands |
|---|---|---|---|
| **Preview** | On demand, nothing sent | Local estimate of the next request | `/context DRAFT`, `--preview-context` |
| **Journal** | Yes, for recorded turns | Receipts: requests, usage, tool calls, approvals, results | `wairu turn …`, `wairu session …`, `/status`, `/usage`, `/trace` |
| **Private trace capture** | Opt-in per run | Metadata timelines; optionally prepared context, HTTP metadata, HTTP bodies | `--trace-file` / `--trace-dir`, `wairu trace …` |

## Before sending: preview the context

In the terminal (Lite, classic or AVUI):

```text
/context Explain the retry logic in src/parser.py
/context --text Explain the retry logic in src/parser.py
/context --route INSTANCE:MODEL --route INSTANCE2:MODEL2 Explain the retry logic
```

Headless:

```sh
wairu --record-turn --model INSTANCE:MODEL --preview-context --output-format json \
  -p "Verify the project and report the results."
```

Both show the resolved route, context budget, message sources, tool schema
size, and active tools, using local estimates and no provider call.

For an exact Lite route with a workspace budget, both previews use the
configured model card's quoted input window. They show the output cap,
worst-case charge, and whether the current balance covers it. The headless
JSON response puts these in `guarded_limits` and reports an oversized
draft as `context_overflow`. Managed OpenRouter uses the adapter's local
window for an unsent preview. At send time, it obtains the endpoint quote
and uses the quoted window for automatic history compaction.

When a pool has `wairu.protocol.coding_pool_input_limit` set, each candidate
shows a local input forecast beside its quote. The forecast reserves the
quoted output allowance where it exceeds the normal response reserve. The
serving window and serialized input are checked at dispatch. If every
locally prepared candidate exceeds the estimated limit, the headless
preview reports `estimated_input_overflow` and exits with status 1.

With automatic compaction enabled, a pool's native input policy also
sets the watermark for saved history. `/context DRAFT` forecasts the
smallest message allowance after reserving space for tools. A reopened
turn reuses the handoff and allowance it recorded before dispatch.

### Read the estimate

![The context window and the breakdown of the allocated portion](../diagrams/context-budget.svg)

In one local `--record-turn --preview-context` example, the window was
131,072 tokens. Subtracting 3,383 for tool schemas and 500 for the answer
left 127,189 available input tokens. The prepared messages used an estimated
335, leaving **126,854**. The lower bar expands the 4,218 allocated tokens
so the small prompt is visible. This example used a zero safety margin.

Look at `context.changes`, `context.sources`, `tools` and `omissions`
together. A large catalog can dominate a short question. If you need to
free space, compare two previews with the same route and draft, changing
only `--tool-schema-budget`. Confirm that the needed tools are still
available or discoverable. Credentials may be checked during setup even
though a preview sends no chat request.

## After a turn: read the journal

```sh
wairu turn show TURN_ID                    # call states; add --events for private prompt/tool content
wairu turn usage TURN_ID --json            # model, tool, timing and worker usage
wairu turn usage TURN_ID --attempts        # per-request usage and transport observations
wairu turn tools TURN_ID                   # tool inventory offered to one model attempt
wairu turn attempts TURN_ID --help         # every recorded model request
wairu turn output TURN_ID --help           # read retained tool output bytes
wairu session usage --help                 # per conversation or whole checkout
wairu session tool-profile --help          # tool outcomes and timing
```

In the terminal, `/status` shows the live route, phase, and context packing of
an active request; `/usage last` and `/usage turn TURN_ID` show usage;
`/trace` opens the journal timeline for the current conversation.

`turn show --events` and `turn approval` print **private** prompt and tool
content. Do not paste their output into public places.

## Deep dive: capture a private trace

Headless (one file per run):

```sh
wairu -p "Fix the test and verify it" --record-turn \
  --trace-file run.jsonl --trace-context --trace-http
```

Interactive or ACP (one file per recorded turn, directory must exist):

```sh
mkdir -p ~/wairu-traces && chmod 700 ~/wairu-traces
wairu run --trace-dir ~/wairu-traces --trace-context
```

| Flag | Adds |
|---|---|
| (base) | Metadata: attempts, routes, token counts, tool decisions and outcomes. No prompts, arguments, file contents or bodies. |
| `--trace-context` | Prepared context and tool comparison evidence (private). |
| `--trace-http` | HTTP exchange metadata from supported providers. |
| `--trace-http-bodies MINUTES` | Exact request/response bodies, retained for 1–1440 minutes (private). |
| `--trace-workers` / `--trace-worker-http-bodies MINUTES` | Same for swarm workers. |
| `--trace-draft` (headless) | Compare the local opening draft with what the adapter received. |

Read a capture:

```sh
wairu trace show run.jsonl --tree           # summary
wairu trace timing run.jsonl --tree         # where the time went
wairu trace context run.jsonl --tree        # context progression
wairu trace loops --turn TURN_ID --tree     # why tools stalled (exit 6)
wairu trace timeline first.jsonl resumed.jsonl --tree   # join a restart
wairu trace follow run.jsonl                # stream frames as they are written
wairu trace metrics --session SESSION_ID --limit 8 --tree
```

Omit `--tree` for JSON. Share a capture only after exporting it:

```sh
wairu trace export run.jsonl --profile shareable --output run.shareable.json
wairu trace prune-bodies                    # drop expired retained bodies in this workspace
```

## Related

- [USAGE: Inspect a lite run offline](../../USAGE.md#inspect-a-lite-run-offline)
  and the following trace sections.
- [USAGE: Inspect context before sending](../../USAGE.md#inspect-context-before-sending)
- HTTP observation design: [docs/LLMCORE_HTTP_OBSERVATION.md](../LLMCORE_HTTP_OBSERVATION.md)
