# Run a review you can check

[Documentation](../README.md) / Coordination / [Personas](personas.md) · Swarm · [Council](council.md)

**Beyond software** · [Host a library discussion, inspect two independent reports and interpret a real split-vote record](research-and-deliberation.md). [Try the voting lab](https://x-y.dev/projects/wairu/lab/).

A Swarm gives each worker a separate assignment. Use one when you can
check several claims independently. For a single missing fact, a numbered
file read is often enough. For a disputed choice, collect the facts first
and [convene a Council](council.md) only if a decision remains.

## 1. Split the question

In the Wairu source checkout, imagine a proposed breaking change. Today
a CI wrapper can pass `--allowed-tools run_command` even when a particular
job adds `--permission-mode deny-all`. Should the CLI reject the pair?
Before debating the design, find out exactly what would break.

| Member | Assignment | A convincing report must show |
|---|---|---|
| 1 · explorer | Trace the order in which the two options are evaluated | The early return in [approval_policy.py](../../src/wairu/sessions/approval_policy.py) and how it affects gated tools |
| 2 · regression reviewer | Find existing compatibility promises | A [CLI test](../../tests/cli/test_headless.py) that supplies both flags, checks the process exit and checks the calls |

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
policy=src/wairu/sessions/approval_policy.py
first=$(awk '/^    def approves\(/ {print NR; exit}' "$policy")
last=$(awk '/^    async def __call__/ {print NR-1; exit}' "$policy")
printf 'Review %s lines %s through %s\n' "$policy" "$first" "$last"
sed -n "$first,$last p" "$policy"
wairu swarm roles
wairu swarm run \
  --task 'Trace deny-all and allowed tool precedence in HeadlessApprovalPolicy. Explain what readers can still do.' \
  --task 'Find CLI tests for the two options together in tests/cli/test_headless.py. Describe what changes if we reject the combination.' \
  --model "$route" \
  --member-role 1=wairu/subagents/roles/explore \
  --member-role 2=wairu/subagents/roles/regression \
  --require-workspace-read "$policy:$first-$last" --require-complete \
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
read_id=$(jq -er '.reads[] | select(.source == "src/wairu/sessions/approval_policy.py" and .delivery == "confirmed") | .id' \
  "$reports/reads.json" | head -n 1)
wairu swarm read "$batch" "$read_id" --member 1
wairu swarm timeline "$batch" --member 2
wairu swarm usage "$batch" --attempts
```

Use `--member N` and `--generation G` to compare a retry with its
original attempt. An unconfirmed hold stays on the generation that
incurred it. If a named instance uses its own pricing card, the usage
report groups the attempts by the saved adapter, instance, and model.
`--attempts --text` also shows the pricing namespace when it differs
from the adapter name.

`result` is a human-readable, paged report. `reads` is a JSON page.
If the read is absent, follow `next_before` and check the member and
generation. A confirmed receipt shows that the material reached the
worker. It cannot tell you whether the worker understood it. In particular,
the common obligation covers the policy source. Check that the second
reviewer also opened the test file it cites.

```sh
wairu swarm reads "$batch" --member 2
python -m pytest -q tests/cli/test_headless.py \
  -k 'deny_all_mode_overrides_allowed_tools or catalog_keeps_ungated_tools'
```

**What the reports should establish.** The gated command is denied even
when named. The CLI accepts the combination and the mocked invocation
completes without a shell call. Ungated readers remain eligible. Rejecting
the options at startup would change the exit behavior for an existing
wrapper even though neither version executes the shell.

**What the reports cannot establish.** A passing unit test does not tell
you how many downstream users rely on that combination. Ask the maintainer
for a sample of real invocations or plan a warning period. [Take that
trade-off to Council](council.md#2-preview-a-decision).

![One worker finishes in the first generation. Only the interrupted member resumes in the next generation](../diagrams/swarm-generations.svg)

## 4. Pick the next operation

| Situation | Action | Check afterward |
|---|---|---|
| A good report missed one edge case | `swarm follow AGENT_ID 'Show what this would do to the exit code of an existing wrapper.'` | Compare its new evidence with the original report |
| Member 2 stopped | `swarm recovery BATCH --text` | Read the generation, last settled step and offered actions |
| A worker finished before the coordinator exited | Run the `swarm resume … --settle --at …` command offered by recovery | The saved result appears at its original generation without a worker request |
| A checked Lite or Darwin writer finished and its delivery is pending | Use the settlement command from `/swarm recovery BATCH` in Classic or NEXT | Wairu opens the original transcript store, verifies the report and checked files, and publishes in the same generation. The worker needs no provider connection |
| One worker's saved result is blocked | Use `/swarm recovery BATCH --member N` for a finished sibling and run its offered settlement | The selected sibling publishes in place. The blocked member keeps its saved result and can settle after its transcript or checkout is restored |
| Every worker settled before a recorded Darwin parent stopped | Reopen the conversation and run `/resume-turn`, or run the settlement command from `swarm recovery BATCH` to save the report offline | The original tool call receives the same roster. Only the parent needs a model for its next response |
| A sampled file changed while the worker waited for a provider | Inspect `/swarm recovery BATCH`, restore the reported file revision and use the offered resume command | `/swarm usage BATCH --attempts` records the earlier request as unsent |
| Recovery permits a restart | `swarm resume BATCH --generation G --member 2` | Check the new generation. Keep member 1’s original report |
| A request has no known outcome | Inspect the timeline and usage before considering `--retry-unknown` | A second request may incur a second charge |
| Requirements changed | Launch a new batch | Keep the earlier batch ID with the earlier brief |
| Reviewers disagree on the contract | [Preview a Council](council.md#2-preview-a-decision) | Inspect the material each seat will receive |

Use `agent_id` from the member record for a follow-up. A batch ID selects
a group. A generation identifies a particular attempt within its history.
A read ID identifies delivered material. Save all four when publishing
a finding. Retained reads can describe an earlier file revision.

The JSON from `wairu swarm recovery BATCH` and `wairu swarm usage BATCH
--attempts` includes `source_refusal` when the scheduler saved the file
observation. It gives the worktree-relative path, observed state and
expected revision. An expected revision of `missing` is a recorded
absence. Classic and NEXT show the same path even after the coordinator
exits before it records the worker result.

To keep the current files, use the reviewed fresh-writer command when
recovery offers it. It starts the same assignment in a new session on
the reviewed checkout. Wairu checks the file fingerprint again at
admission. The original unsent attempt stays in the timeline. New work
can incur provider charges.

For a Swarm launched by a recorded turn, the settlement command publishes
finished workers locally. Reopen the original turn to continue the parent.
Darwin's ordinary resume also checks and publishes eligible saved worker
replies before continuing the parent. This uses the original generation.
A changed checked checkout holds that member's report while other
verified results can publish. The resume message names the member and
shows the settled count. If siblings still have unfinished work, refresh
recovery and select them using the new cursor.

When the current checkout should win, inspect just the saved checked
writer with `/swarm recovery BATCH --member N`. The offered `/swarm withhold`
command records that choice for the original parent. It keeps the
checkout and original verifier receipt, including when the worker's
turn closed before its report reached the roster. Use `/resume-turn`
to deliver the remaining reports.

## 5. Scale the review deliberately

- **Many files, one question.** Use `--template 'Review {{item}}'` with
  repeated `--item`, or version a JSON manifest. Estimate cost per worker
  and cap the batch with a configured `--budget`.
- **Compare versions.** Use `--changes BASE..HEAD` and
  `--require-read head:src/wairu/sessions/approval_policy.py:65-75`. Keep base and head observations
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
