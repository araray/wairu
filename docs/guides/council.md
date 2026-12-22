# Make a decision that preserves dissent

[Documentation](../README.md) / Coordination / [Personas](personas.md) · [Swarm](swarm.md) · Council

**Beyond software** · [Host a library discussion, inspect two independent reports and interpret a real split-vote record](research-and-deliberation.md). [Try the voting lab](https://x-y.dev/projects/wairu/lab/).

Council answers a bounded decision question. A **seat** is a named route
with a role and evidence grants. A **ballot** records the seat's choice,
reasons and objections. A **seal** closes a stage so later work can refer to
a fixed record. The **memo** is advisory. The operator decides whether to
act, including when every seat agrees.

![How reports, read receipts, preview digests and ballots fit together](../diagrams/swarm-council-evidence.svg)

## 1. Choose how to decide

Count requests before buying extra deliberation. These are scheduled calls
for a complete plan without retries, extra evidence steps or audits.

| Plan | Seats | Calls | Use when |
|---|---:|---:|---|
| Ordinary vote, one round | N ≥ 2 | N | You want independent votes and can accept a tie |
| `--method single` | 1 | 1 | You want one recorded assessment |
| `--method self-critique` | 1 | 2 | You want the same model to challenge its sealed draft |
| `--method paired` | 2 | 3 | Two distinct models draft independently. The first synthesizes both drafts |
| `--method facilitated` | 2–16 + facilitator | 2N + 1 | A facilitator asks questions between two rounds |

![Independent drafts, critique and facilitator stages shown by their actual number of scheduled calls](../diagrams/council-methods.svg)

An ordinary three-seat vote costs three model calls per complete round.
Three voters plus a facilitator schedule seven calls for the fixed
facilitated method. For paired synthesis, grant both seats identical
passages in the same order. The facilitator can see common passages.
Read [decision methods](../COUNCIL_DECISION_METHODS.md) for limits,
stage failure and grants. Compare the preview with your budget.

## 2. Preview a decision

Continue in the [Swarm exercise](swarm.md) shell with `batch` and `reports`
set. Configure two distinct model routes. Previews resolve provider
configuration and can require credentials. They do not dispatch ballots.
Use a shell function to keep the question, options and evidence identical.

```sh
policy_council() {
  wairu council run \
    --question 'Should a CLI reject deny-all with an explicit allowlist, or keep the current precedence and document it? Consider existing CI wrappers.' \
    --option keep-and-document --option reject-combination \
    --seat reader=deepseek:deepseek-chat \
    --seat critic=openai:gpt-4o-mini \
    --seat-role critic=wairu/council/roles/skeptic \
    --swarm-evidence "$batch" --member 1 --member 2 "$@"
}
policy_council --preview-roster > "$reports/preview.json"
jq '{question, options, roster_preview, evidence_preview}' "$reports/preview.json"
```

To include a [published persona](personas.md), use its profile and add
`--seat-role "reader=$selector"` inside the function before previewing.
The selector uses the Council contract. It gives the seat no authority to
search the workspace.

| Inspect | What could change the decision |
|---|---|
| `roster_preview.seats` and `max_model_calls` | Aliases, effort, role versions, missing route diversity, number of rounds |
| `evidence_preview.swarm.members` | A failed reviewer, a stale generation or a summary that assumes the conclusion |
| The original source and tests | A statement about current behavior can be mistaken for a requirement |
| The two digests | A preview reviewed by somebody else or produced before editing the brief |

Here the seats receive selected worker reports. A report that mentions
line 2 is different from a grant of the actual text. To let a seat inspect
a saved passage, preview again with `--cite-read "reader=$batch/$read_id"`
and the appropriate source scope. Use [the evidence table](swarm-and-council.md#3-hand-swarm-evidence-to-the-council)
for anonymous findings, required ranges and commit-pinned citations.
Review each destination before sharing source with remote providers.

### Give a private seat a saved file read

In Classic or NEXT, use `/history files "notes/current policy.md" --line 12`
to find earlier numbered reads in the current conversation. The result
shows a `/history read` command that opens the original line and prints a
**Council source** selector. Without `--line`, the search shows the complete
saved ranges. Adjust the final `FIRST-LAST` in the preview command to
select narrower bounds. Use the printed selector for one seat.

```text
/council tool on PRESET --budget ID --consultation --cite-file-read reader=TURN#SEQUENCE:12-15
```

For a batch, put the original range number after the sequence, as in
`reader=TURN#SEQUENCE.2:12-15`. At approval, check the recipient,
historical revision and line bounds. The read can still be cited after
the file changes. The Council receipt links findings to the original
line and tool result.

## 3. Admit exactly the reviewed plan

The following step **contacts providers**. Proceed only after reading the
preview. Stop if either digest is missing or the preview failed.

```sh
roster=$(jq -er '.roster_preview.sha256' "$reports/preview.json") &&
evidence=$(jq -er '.evidence_preview.sha256' "$reports/preview.json") &&
policy_council --expect-roster "$roster" --expect-evidence "$evidence" \
  --record > "$reports/decision.json"
```

If the inputs drift, admission stops. Inspect the differences before
approving another preview. Automatically refreshing a rejected digest
would discard the point of reviewing it.

## 4. Read the dissent first

```sh
id=$(jq -er '.council_id' "$reports/decision.json")
wairu council show "$id"
wairu council ballots "$id" critic
wairu council usage "$id" --attempts
wairu council show "$id" --require-recommendation
```

For an ordinary vote, a recommendation requires a majority of **all**
seats and support from at least two distinct routes and provider-qualified
model identities. Two names that resolve to the same serving model can
leave a unanimous-looking vote unresolved.

![Three outcomes from three seats. A supporting pair must have distinct routes and model identities](../diagrams/council-quorum.svg)

| Three-seat record | Interpretation |
|---|---|
| Two distinct models favor documentation, one favors rejection | A majority. Preserve the objection and add a regression test for it |
| One each and an abstention | No majority. Ask what evidence would discriminate |
| Two supporters are aliases for the same model, third abstains | The count alone cannot establish independent model support |
| A required assessment failed in a fixed method | Inspect the incomplete stage before considering another request |

`--require-recommendation` makes unresolved, incomplete and owner-pending
outcomes exit 1. A preview can still exit 0. Preserve the memo even when a
CI gate fails. Compare the objections with the two
[regression tests](swarm.md#3-separate-delivery-from-correctness). “An invalid
combination should be obvious” is a design argument. “The CLI already
rejects this combination” is a factual claim you can disprove. Keep the
first in the memo and correct the second before relying on the outcome.

### How to act on the result

| If the Council returns… | Evidence to preserve | Next reversible action |
|---|---|---|
| `keep-and-document` | The example of a wrapper that supplies both flags | Draft the help text, run the two CLI tests and show the help to a new reader |
| `reject-combination` | The strongest argument against breaking existing automation | Propose a warning period and add a compatibility test before changing the parser |
| `unresolved` | One objection from each side | Ask an owner whether changing exit status is allowed in the next release |
| An invalid ballot or missing required assessment | Raw status and the affected seat’s reason | Inspect its constraints and recovery options before spending on another call |

## 5. Intervene at a boundary

For an ordinary multi-round run, include `--max-rounds 2
--review-between-rounds` at preview and admission. When the state is
`awaiting_owner`, use the current `boundary.seal_seq` and
`boundary.brief_revision`. Substituting a stale boundary should stop the
operation. A redirect opens new paid work.

```sh
seal=$(jq -er '.boundary.seal_seq' "$reports/decision.json")
rev=$(jq -er '.boundary.brief_revision' "$reports/decision.json")
wairu council review "$id" redirect --seal "$seal" --revision "$rev" \
  --question 'Which option preserves the current exit behavior for wrappers during a deprecation period?' \
  --reason 'The release must remain compatible for one minor version.' \
  --operation compatibility-window
```

Use `pass` for another round on the existing question or `end` to close
offline. Earlier objections retain their original question. Only the new
round contributes to a redirected recommendation. For an interrupted
provider request, inspect `council show` first. A retry pinned to the
current cursor and started request can still duplicate an earlier charge.
See [recovery and audit procedures](../../USAGE.md#resume-a-recorded-council).

If an independent Lite Council closes unresolved, use `/council retry-ballots ID --replace SEAT=INSTANCE:MODEL --preview` to inspect a selective retry.
The preview lists the retained votes, replacement routes and available corrections. Replace `--preview` with `--expect-retry CHILD_ID` to submit the same plan. Run it in the original conversation for a conversation-owned Council. Both Classic and NEXT can reopen the child with `/council resume CHILD_ID`.

## 6. Challenge or extend the decision

| Goal | First step |
|---|---|
| Audit one ballot against its sources | `wairu council audit "$id" critic --reviewer INSTANCE:MODEL --preview`. Read the scope before removing `--preview` |
| See how much a round cost | [Council usage](../COUNCIL_USAGE.md) separates attempts and recorded spending |
| Handle a request for missing material | [Evidence requests](../COUNCIL_EVIDENCE_REQUESTS.md) explain what can be granted and when |
| Ask a narrower follow-up | [Name a poll](../COUNCIL_POLLS.md) on the closed parent so the new electorate and decision remain traceable |
| Bring in a specialist for a later poll | [Appoint a workgroup](../COUNCIL_WORKGROUPS.md) and preview the changed roster |
| Share the conclusion | `wairu council memo "$id" --format json --shareable`. Inspect the export for sensitive prose before distributing |

[Coordination recipes](swarm-and-council.md) · [Command map](../reference/commands.md)
