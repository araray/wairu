# Council spending and usage

`wairu council usage ID` reads a recorded council in the current workspace.
`/council usage ID` opens the same view in AVUI and the REPL. `--round N`
selects one round. `--attempts` includes individual request receipts or
recorded request observations. All of these reads are local.

## Metered councils

Attempt ownership in the shared ledger binds the council, brief revision,
round, voting seat or facilitator, and host retry. Wairu groups those
receipts by participant and quoted route, and sums the council's own
amounts in nanoUSD. Each route row has a `route_source` of `ledger_quote`.
The state counts distinguish settled usage from held or released quotes.

| Field | Meaning |
|---|---|
| `settled` | Sum calculated from reported token usage at the quote's pinned tariff. Includes an overrun when a usage receipt exceeds its quote. |
| `held` | Reserved, started and unknown attempt ceilings still held in the ledger. |
| `unconfirmed_hold` | Portion of `held` attributable to started or unknown attempts. |
| `input_tokens`, `output_tokens`, `usage_samples` | Tokens and sample count from the usage receipts available for the selected scope. |
| `reasoning_tokens`, `reasoning_samples` | Provider-reported reasoning within those output tokens and the number of charges with that measurement. |
| `cached_input_tokens`, `cached_input_samples` | Provider-reported cache reads within those input tokens and the number of charges with that measurement. |
| `states` | Counts by current ledger state. A released reservation has no remaining hold. |

An interrupted request can still have a hold after a retry settles. The retry
occupies its own receipt, while both receipts remain linked to the same seat
and round. Provider invoices and discounts may use their own accounting.

Wairu joins optional provider counts to the recorded attempt ID, seat or
facilitator, route, brief revision, round and host retry. The metered totals
must equal the provider's input and output counts. Older replies can supply
the breakdown when one charge and its recorded route identify the request
unambiguously. The ledger remains the source of billable totals. A missing
measurement reduces coverage, while a measured zero counts as a sample.

Every new metered memo includes `spend` as observed when its closing round
sealed or when an operator ended a paused run. The existing `budget` field
shows the shared budget at the same observation. `council usage` projects the
current receipts and the journal cursor, so a later settlement can appear in
the usage view while the sealed memo still records the original liability.

## Councils without a budget

The usage view counts token quantities from recorded replies, including a
facilitator reply when present. A ballot carried forward references its
original response. A recorded start without a matching return is unconfirmed.
It adds to the coverage count and has no token observation. A later retry's
return applies to that retry alone. Currency fields are `null` for an
unmetered council. `--attempts` shows the round, participant, request number,
and journal sequence. It labels the requested route when the serving route
is unavailable. The aggregate `routes` array and each participant's `routes`
array use `recorded_reply` for an observed route and `unavailable` when the
record has no serving identity.

A completed request uses provider-reported counts from llmcore's terminal
observation when it matches the reply's serving route. The report shows
matching provider cache-read and reasoning counts separately. Known
reasoning tokens are part of `output_tokens`. `reasoning_samples` counts
the provider replies that measured them, including an explicit zero.
Older replies and
replies without matching evidence appear as stored counts with unverified
source. Metered totals identify their spending receipts as the source.

Qualification includes two councils sharing a real local ledger, a killed
synthesis, an authorized retry, a later settlement, an older unmetered
journal and the AVUI inspection command. Provider responses in these cases
come from local fixtures.

## Conversation usage

`/usage session` groups the open conversation's council receipts by serving
route. A new council opening records the Wairu conversation ID even when its
llmcore history later changes. Older records are attributed through a unique
history binding or the original conversation ID in the same workspace.
Archive destinations count as history bindings. The view uses a budgeted
council's ledger attempts, or its recorded voter and facilitator requests
when it has no budget. The unresolved count includes starts without a return.
The council subtotal appears separately from the shared workspace budget.
The conversation view shows the same token source, cache-read and reasoning
coverage.
