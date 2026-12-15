# Council decision methods

`wairu council run --method METHOD` and `/council run --method METHOD` run a
fixed advisory workflow. They share the council's decision brief, ballot
format, private journal, scoped passages and route receipts.

| Method | Routes | Stages | Advisory result |
|---|---|---|---|
| `single` | One seat | One assessment | That seat's choice |
| `self-critique` | One seat | An assessment, then a critique of its sealed ballot on the same route | The second assessment |
| `paired` | Two distinct voting models | Two independent drafts, then synthesis by the first seat | The synthesis. Both original ballots remain available. |
| `facilitated` | Two to sixteen voters and an explicit `--facilitator` route | Blind ballots, a facilitator's questions, then another vote | A majority with at least two distinct serving model identities |

An abstention remains visible and can leave the decision unresolved. A
missing or invalid required assessment yields an incomplete stage and clears
the final recommendation. The CLI exits with failure for an incomplete
method and emits the recorded stage and reason. An incomplete draft round
closes at its seal. A failed facilitator remains visible and ends the run
before follow-up ballots are sent.

![Call counts by method, using three voters for the ordinary and facilitated examples](diagrams/council-methods.svg)

## Scope and spending

Supply explicit voting seats. Wairu pins the serving destinations and uses
the declared order. With `paired`, grant the same passages in the same order
to both seats. The second stage can then consider both exact prior ballots.
With `facilitated`, the facilitator receives only common passages and sees
ballot text only within that source scope. Other evidence and citations use
the existing council grant rules.

Use a shared `--budget ID` to meter every attempt across stages. The roster
preview includes exact routes, planned calls, prompt and role bindings,
and pricing when available. `--expect-roster` pins that plan and
`--expect-evidence` pins source grants. A solo or synthesized recommendation
has the authority of its final assessment. Ordinary council votes and the
facilitated method use the quorum and model-diversity rules.

The memo shows the council's locally settled spend and remaining holds
alongside the workspace budget. `wairu council usage ID --attempts` shows
the settled and unconfirmed attempts. Use `--round N` to isolate a
single stage for comparison. [Spending and usage contract](COUNCIL_USAGE.md)

## Recovery and comparison

`wairu council show ID` reopens the memo and every sealed earlier stage.
`wairu council resume ID` recovers an interruption with the original prompt,
destination, scoped passages and retained ballots. An unconfirmed request
needs `--retry-unknown-at SEQUENCE` under the original owner. The request
keeps its original spending record. The authorized retry gets a separate
attempt receipt.

The installed CLI fixture compares all four methods on the same recorded
migration evidence and equal budget ceiling. It checks the independent
drafts, scoped citations, changed conclusions, unresolved blind round,
facilitator challenge and ledger receipts. It also cuts the coordinator
mid-synthesis and checks that the two original drafts are reused. The AVUI
terminal fixture stages a pinned self-critique draft and sends it on Enter.
Those runs use scripted provider responses. Comparative decision quality
needs the matched live migration, concurrency and API compatibility trials.
