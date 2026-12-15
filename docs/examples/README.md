# Examples you can run

[Documentation](../README.md) / Examples

Run these from the Wairu repository root with Python 3.11 or later. The
first two exercises work offline. The last one sends an explicit prompt to
your configured provider. Use only files you are authorized to share.

## 1. Detect a missing answer

[read_stream.py](read_stream.py) uses the standard library. It reads a single
invocation, tolerates new event types, and prints a small summary without
copying prompts, replies or tool arguments. The two input files are reduced
examples with illustrative values.

```sh
python docs/examples/read_stream.py < docs/examples/ok.jsonl
python docs/examples/read_stream.py < docs/examples/unknown.jsonl
head -n 1 docs/examples/ok.jsonl | python docs/examples/read_stream.py
```

| Input | Expected outcome | What your caller should do |
|---|---|---|
| [ok.jsonl](ok.jsonl) | `ok`, exit 0 | Check the required evidence for your task |
| [unknown.jsonl](unknown.jsonl) | `unsettled`, exit 1 | Look up the real turn before considering a resend. The sample ID is fictitious |
| Only the first line | Missing result, exit 65 | Keep the partial file. Find the producer’s exit status and the last turn ID |

Exit 65 belongs to the example reader. Run these independently in a shell
that exits on failure. When capturing live output, save the producer’s exit
code separately. A valid file cannot establish how the process exited.
Avoid concatenating a replay onto its original stream. Both start at frame 1.

## 2. Page through a recorded Lite turn

[inspect_turn.py](inspect_turn.py) uses the [Python host client](../reference/python-api.md).
Activate Wairu’s environment and put `wairu` on `PATH`. Set `workspace`
to the exact directory where the turn ran. Use the same private data home.

```sh
workspace="$PWD"
python docs/examples/inspect_turn.py "$workspace"
```

With no saved turn you get a short message. Otherwise the script prints
the turn ID, record count, next cursor, snapshot boundary and state of each
page. Pass a full Lite turn ID as a second argument to inspect a specific
turn. The read-only host exits when the context manager closes. A real
example from the [discount exercise](../guides/verified-fix.md) is a good
way to compare the page cursor with JSONL frame numbers.

## 3. Ask for a machine-readable review

[review.schema.json](review.schema.json) requires one verdict and up to five
observations. A recommendation to change the code must cite at least one
file and line. Set `route` to a configured provider and model first.

```sh
route='deepseek:deepseek-chat'
wairu -p 'Review docs/examples/read_stream.py. Return change, keep or unsure with evidence. Cite only lines you read.' \
  --engine lite --model "$route" --permission-mode deny-all \
  --record-turn --response-schema docs/examples/review.schema.json \
  --output-format json
```

On success, read `structured_response` and confirm the lines against the
current file. A schema can enforce a positive line number but cannot
verify a claim about that line. Exit 4 means validation failed. Inspect
`response_validation` before changing the schema or paying for another call.

[Output contract](../reference/headless-output.md) · [Automation patterns](../guides/headless-automation.md) · [Agent guide](../AGENT_GUIDE.md)

## Discuss a proposal with a team

[Six more hours](library/README.md) includes three persona definitions, a two-worker review and a split Council decision. The [voting simulator](https://x-y.dev/projects/wairu/lab/) runs without a provider.
