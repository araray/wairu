# Run a review you can check

[Documentation](../README.md) / Coordination / [Personas](personas.md) · Swarm · [Council](council.md)

**Beyond software** · [Host a library discussion, inspect two independent reports and interpret a real split-vote record](research-and-deliberation.md). [Try the voting lab](https://x-y.dev/projects/wairu/lab/).

A Swarm gives each worker a separate assignment. Use one when you can
check several claims independently. For a single missing fact, a numbered
file read is often enough. For a disputed choice, collect the facts first
and [convene a Council](council.md) only if a decision remains.

## 1. Split the question

Take the **unfixed** two-line `quote.py` from [the discount exercise](verified-fix.md#1-reproduce-a-small-failure).
Work in that disposable directory. A useful split gives each reviewer a
different way to disprove a claim.

| Member | Assignment | Evidence to look for |
|---|---|---|
| 1 · reader | Calculate the charge for a concrete basket | The expression on line 2 and the value `12 × 3 − 2 = 34` |
| 2 · critic | Find an input that distinguishes the two contracts | A counterexample with quantity greater than one and a positive discount |

Both can use the same model. This tests different questions, with no
guarantee of independent errors. Neither assignment needs shell access.

## 2. Require the same source

The commands below use a POSIX shell and `jq`. Choose a tool-capable route
and use the same workspace, profile and data directory throughout. A run
contacts the provider and can incur charges. Use a private directory for
reports, which can include code and model answers.

```sh
reports=$(mktemp -d)
route=deepseek:deepseek-chat
wairu swarm roles
wairu swarm run \
  --task 'Compute the price for three units at 12 cents, with a discount of 2.' \
  --task 'Find a boundary case where the order discount and unit discount disagree.' \
  --model "$route" \
  --member-role 1=wairu/subagents/roles/explore \
  --member-role 2=wairu/subagents/roles/regression \
  --require-workspace-read quote.py:1-2 --require-complete \
  > "$reports/batch.json"
batch=$(jq -er '.batch_id' "$reports/batch.json")
jq '.members[] | {ordinal, state, agent_id, required_reads}' "$reports/batch.json"
```

Check the run's exit status before continuing. If a required member did
not finish, use the recovery section below. `--require-complete` gives
automation a way to reject partial delivery. The inclusive range applies
to each worker. A required read constrains what a worker must inspect.
It does **not** confine access to that range. Keep unrelated secrets out
of the workspace and inspect the role's allowed readers.

**Use your own specialist.** If you published the [compatibility persona](personas.md),
invoke every command with `--config "$profile"` before `swarm` or `council`.
Replace the second `--member-role` value with `"2=$selector"`. The number
is the one-based assignment position. The published selector identifies
a specific revision. Keep it with the report.

## 3. Separate delivery from correctness

```sh
wairu swarm status "$batch"
wairu swarm result "$batch" 1
wairu swarm result "$batch" 2
wairu swarm reads "$batch" --member 1 > "$reports/reads.json"
jq '.reads[] | {id, source, generation, first, last, delivery}' "$reports/reads.json"
read_id=$(jq -er '.reads[] | select(.source == "quote.py" and .delivery == "confirmed") | .id' \
  "$reports/reads.json" | head -n 1)
wairu swarm read "$batch" "$read_id" --member 1
wairu swarm timeline "$batch" --member 2
wairu swarm usage "$batch" --attempts
```

`result` is a human-readable, paged report. `reads` is a JSON page.
If the read is absent, follow `next_before` and check the member and
generation. A confirmed receipt shows that the material reached the
worker. Recompute the answer yourself. In the lab, `(12 − 2) × 3 = 30`
is the intended contract, while `12 × 3 − 2 = 34` describes the current
implementation. A report can state the second correctly and still miss
the bug. A one-item test would accept either formula.

In a local exercise using a scripted provider and the compatibility
persona, both members read lines 1–2. That took four model requests.
Previewing the two-seat Council added zero. Live models choose their own
tool sequences. Use `usage --attempts` for actual counts.

![One worker finishes in the first generation. Only the interrupted member resumes in the next generation](../diagrams/swarm-generations.svg)

## 4. Pick the next operation

| Situation | Action | Check afterward |
|---|---|---|
| A good report missed one edge case | `swarm follow AGENT_ID 'Try a discount greater than the unit price.'` | Compare its new evidence with the original report |
| Member 2 stopped | `swarm recovery BATCH --text` | Read the generation, last settled step and offered actions |
| Recovery permits a restart | `swarm resume BATCH --generation G --member 2` | Check the new generation. Keep member 1’s original report |
| A request has no known outcome | Inspect the timeline and usage before considering `--retry-unknown` | A second request may incur a second charge |
| Requirements changed | Launch a new batch | Keep the earlier batch ID with the earlier brief |
| Reviewers disagree on the contract | [Preview a Council](council.md#2-preview-a-decision) | Inspect the material each seat will receive |

Use `agent_id` from the member record for a follow-up. A batch ID selects
a group. A generation identifies a particular attempt within its history.
A read ID identifies delivered material. Save all four when publishing
a finding. Retained reads can describe an earlier file revision.

## 5. Scale the review deliberately

- **Many files, one question.** Use `--template 'Review {{item}}'` with
  repeated `--item`, or version a JSON manifest. Estimate cost per worker
  and cap the batch with a configured `--budget`.
- **Compare versions.** Use `--changes BASE..HEAD` and
  `--require-read head:quote.py:1-2`. Keep base and head observations
  separate. A workspace receipt cannot establish what a past commit held.
- **Long sessions.** In `[wairu.swarm_compaction]`,
  `recall_source_reads` can reopen historical source under current
  grants. `recall_search_hits` enables saved ranked hits for workers with a
  pinned keyword index. A fresh worker starts with its own history.
- **A reviewer should write.** Create a managed worktree assignment for
  that member. Specify required edit paths and a verifier profile. Review
  the diff, check the exact revision and land separately. A successful
  draft check does not merge a branch. [Writer setup and recovery](swarm-and-council.md#give-a-writer-source-at-admission)
  covers source grants, isolated checks and recovering a retained draft.

[Handoff options](swarm-and-council.md#3-hand-swarm-evidence-to-the-council) ·
[Command map](../reference/commands.md) · [Full usage guide](../../USAGE.md)
