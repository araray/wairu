# Six more hours · from a conversation to a decision

[Documentation](../README.md) / [Case files](../examples/library/README.md) / [Interactive lab](https://x-y.dev/projects/wairu/lab/)

A library can afford to investigate one six-hour extension. The director
favors Sunday. Staff suggest closing two hours later on three weekdays.
The only survey was conducted at the front desk. The goal is to reach
people who **cannot visit during current hours**.

That last sentence changes the discussion. Everyone who answered the survey
managed to get inside the building. What could the branch learn from those
answers, and what would it have to investigate elsewhere?

This case is fictional. Use it to practice three different kinds of work.
Each can stand on its own.

| When you need… | Start with | Keep |
|---|---|---|
| Better questions | [Invite participants](#1-let-the-specialists-question-the-brief) | The strongest challenge to the premise |
| Independently checked claims | [Run a Swarm](#2-give-two-workers-the-same-brief) | Each answer, its limitations and the source it actually used |
| A choice among alternatives | [Convene a Council](#4-put-one-decision-to-a-council) | The votes, objections and what would change the result |
| Information the brief lacks | [Research or measure](#6-collect-the-missing-evidence) | Primary sources or a plan to collect new data |

**No provider?** Open [the local HTML lab](../lab/index.html) in a browser
or use the [hosted version](https://x-y.dev/projects/wairu/lab/). Start
with “A majority”, then switch to “Two aliases”. Nobody changed their
mind. What changed was the number of different models behind the votes.

## Set up a case folder

From the Wairu checkout, use a POSIX shell with `jq`, Python and `wairu`
on `PATH`. The case files are deliberately short. Keep model responses and
private records outside the workspace given to the reviewers.

```sh
kit="$PWD/docs/examples/library"
case_dir=$(mktemp -d)
mkdir -p "$case_dir/work" "$case_dir/reports" "$case_dir/pack/spells/library"
cp "$kit/brief.txt" "$kit/question.txt" "$case_dir/work/"
cp "$kit"/roles/*.spell.md "$case_dir/pack/spells/library/"
reports="$case_dir/reports"
profile="$case_dir/profile.toml"
printf '[wairu.grimoire]\nuser_repo_path = "%s/pack"\n' "$case_dir" > "$profile"
cd "$case_dir/work"
cat -n brief.txt
```

The profile above is for the private persona pack. The Swarm, Council and
research steps below use your normal profile. Keep all Swarm and Council
commands in the same directory and under that same normal profile. Choose
configured routes you may send this brief to. Live calls can cost money.
None of these steps requires a Git repository.

## 1. Let the specialists question the brief

A **persona** defines instructions and an output contract. A
**participant** binds a persona to a name and route for this conversation.
A **seat** is a voter in a specific decision. A worker is responsible for
an assignment. One person can design all four without any implicit transfer
of permissions, conversation history or voting rights.

Start by inspecting the role text and previewing the draft bindings.
These operations are local.

```sh
for role in access staff methods; do
  cat "$kit/roles/$role.spell.md"
  wairu --config "$profile" persona preview "$kit/roles/$role.json"
done
```

Once satisfied, publish each definition locally. The three JSON receipts
contain the exact selectors. Keep the operation IDs in case a response is lost.

```sh
for role in access staff methods; do
  python -c 'import uuid; print(uuid.uuid4().hex)' > "$reports/$role.op"
  wairu --config "$profile" persona publish "$kit/roles/$role.json" \
    --operation "$(cat "$reports/$role.op")" > "$reports/$role.json"
  jq -r '.draft.display_name, .selector' "$reports/$role.json"
done
```

If your shell already has the operation files from an interrupted
publication, reuse the saved ID for that one draft. Running the entire
loop again creates new operation IDs.

For live discussion use a configured direct route and an existing budget.
`wairu --config "$profile" budget create --usd 2.00` creates an example
workspace spending limit. Check price support before using it. The example
profile needs access to your provider. Add the Grimoire setting to a copy
of your normal profile if it defines a custom endpoint.

Start `wairu --config "$profile" run --record-turns`. Replace each selector,
route and budget with a value you inspected. Paste one command at a time.

```text
/participants personas
/participants invite access ACCESS_SELECTOR --route INSTANCE:MODEL --budget BUDGET_ID
/participants invite staff STAFF_SELECTOR --route INSTANCE:MODEL --budget BUDGET_ID
/participants invite methods METHODS_SELECTOR --route INSTANCE:MODEL --budget BUDGET_ID
@access Our library asked current visitors about opening hours. Of 120 replies, 72 favor Sunday. Whose experience is missing?
@methods --reply-to REPLY_ID What conclusion does this sample actually support?
/participants discuss @access,@staff 2 We have six extra hours. Sunday or three late weekdays? Two staff must be present. What unknowns could reverse your preference?
/participants discussions
/participants discussion DISCUSSION_ID
```

Use the reply ID from the first answer for the second question. The
number `2` schedules two rounds of the bounded discussion. Revisit the
discussion by ID. Select one useful response with
`/participants use REPLY_ID Draft a neutral question for the branch manager.`
Keep the original reply with its author. A synthesis can lose the difference
between “we measured” and “we expect”.

**A good challenge** would ask how the branch will reach non-visitors.
**A weak challenge** would simply ask for a larger front-desk survey.
More responses from the same setting cannot establish what is missing.
Exit with `/quit` before the next shell commands.

These three roles support conversation only. A person who asks about
working conditions has no automatic right to read payroll files or vote.
[Design a persona with three contracts](personas.md) if you want that
same published identity to work in multiple settings.

## 2. Give two workers the same brief

Work from `work/`. Use a tool-capable route. Each worker gets an independent
question, the same eight lines and the obligation to read them. This run
uses a provider. Keep the complete JSON, even if the command exits nonzero.

```sh
wairu swarm run \
  --task 'Audit the survey sample in brief.txt. Calculate support and name one missing group.' \
  --task 'Audit staffing in brief.txt. Compute minimum staff-hours and name the unknown costs.' \
  --model deepseek:deepseek-chat \
  --require-workspace-read brief.txt:1-8 --require-complete \
  > "$reports/batch.json"
batch=$(jq -er '.batch_id' "$reports/batch.json")
jq '.members[] | {ordinal,state,agent_id}' "$reports/batch.json"
```

Use the **same route** if you want to compare assignments. Choose different
models for independent perspectives. Neither setup guarantees that a model
will question an assumption embedded in its prompt.

## 3. Check the source and the reasoning separately

```sh
for member in 1 2; do
  wairu swarm result "$batch" "$member"
  wairu swarm reads "$batch" --member "$member" \
    > "$reports/reads-$member.json"
  jq '.reads[] | {source,first,last,delivery,generation}' "$reports/reads-$member.json"
done
```

In the [controlled exercise](../examples/library/outcome.json), both
members completed and both read receipts showed `brief.txt`, lines 1–8,
`generation: 1` and `delivery: "confirmed"`. The reports made two claims.

| Worker | Check the claim yourself | Reject the overreach |
|---|---|---|
| Survey | `72 / 120 = 60%`. The 12 indifferent responses belong in the denominator. | “60% of residents prefer Sunday.” Nobody sampled all residents. |
| Staffing | `2 × 6 = 12` staff-hours. Three extensions also require at least `3 × 2 × 2 = 12`. | “Both options cost the same.” Premiums and opening or closing duties remain unknown. |

![Of 120 replies, 72 preferred Sunday, 36 evenings and 12 had no preference](../diagrams/survey.svg)

If the survey worker reports 67%, it probably used 108 as the denominator.
Ask it to label the population with `wairu swarm follow AGENT_ID
'Report both percentages and name the denominator for each.'` That is
new work, potentially billable. Keep the revised report separate and
check which generation will be included before previewing a vote.

If a worker never finished, inspect `wairu swarm recovery "$batch" --text`
and [recover that worker](swarm.md#4-pick-the-next-operation). Do not
silently treat a missing staffing report as evidence that costs are equal.

## 4. Put one decision to a Council

The branch has enough information to choose a proposal to **cost first**.
It lacks authority to fund the schedule. [Read the exact question](../examples/library/question.txt).
This distinction keeps the recommendation small enough to act on.

Define the command once. Use two configured voting routes. The names
`access` and `staff` label the seats. They do not attach the conversation
personas or share their earlier replies. This version supplies the two
reviewed reports to both voters. Use [scoped citations](swarm-and-council.md#3-hand-swarm-evidence-to-the-council)
if voters need the underlying passages.

```sh
hours_vote() {
  wairu council run --question-file question.txt \
    --option sunday --option evenings \
    --seat access=deepseek:deepseek-chat --seat staff=openai:gpt-4o-mini \
    --swarm-evidence "$batch" --member 1 --member 2 "$@"
}
hours_vote --preview-roster > "$reports/preview.json"
jq '{question,options,roster_preview,evidence_preview}' "$reports/preview.json"
```

The preview checks configuration without sending votes. Verify the roster
and the content of both reports. A digest pins the bytes you selected.
It cannot certify the truth of the reports. Keep the preview with the
decision. Now admit the reviewed plan only if the live calls are authorized.

```sh
roster=$(jq -er '.roster_preview.sha256' "$reports/preview.json") &&
evidence=$(jq -er '.evidence_preview.sha256' "$reports/preview.json") &&
hours_vote --expect-roster "$roster" --expect-evidence "$evidence" \
  --record > "$reports/decision.json"
```

A changed input can stop admission. Find what changed before taking a
fresh digest. Do not substitute the new digest into a previously approved
command without another review.

## 5. Read a split vote

```sh
id=$(jq -er '.council_id' "$reports/decision.json")
jq '{status,votes,recommendation}' "$reports/decision.json"
wairu council ballots "$id"
wairu council usage "$id" --attempts
wairu council show "$id" --require-recommendation
```

The controlled run used the installed CLI with a local scripted provider
and two fixture model routes. It made four worker requests, zero additional
requests for preview and two for ballots. It returned this exact subset.

```json
{"status":"unresolved","votes":{"evenings":1,"sunday":1},"recommendation":null}
```

The Sunday ballot favored testing demand outside the current timetable.
Its strongest objection was unknown premium pay. The evenings ballot
favored pricing a smaller extension first. It acknowledged current
visitors’ preference for Sunday. Both suggested counting first-time visits
and recording paid hours.

**That overlap is a useful result.** The two voters disagreed on the pilot
and agreed on the measurements. The ungated run completed with exit 0.
Reading the same decision offline with `--require-recommendation` returned
exit 1. Automation can preserve a valid deliberation and still stop an
action that requires agreement.

## 6. Collect the missing evidence

To ask a smaller question, preview a named poll on the closed decision.

```sh
wairu council poll "$id" measure \
  --question 'Which measurement should we collect first?' \
  --option new-visits --option staff-cost --preview
```

A poll can prioritize work. Actual labor costs come from the branch.
For methods used by other libraries, run a separate investigation with
configured research tools. This can make live model and search requests.

```sh
wairu research 'How do public libraries measure whether extended hours attract new visitors? Compare primary evaluations and identify limits.' \
  --depth shallow --max-iterations 5 \
  --output "$reports/hours.md" --evidence-output "$reports/evidence.json"
```

Open the cited study for each material claim. Record the observation
period, whether it counted people or visits, and what served as the
baseline. Compare weekly totals, first-time use and paid staff-hours.
Measure whether an apparent increase on Sunday displaced Friday visits.

| Bring back | Ask next |
|---|---|
| An actual staffing offer | Which option fits the approved cost ceiling? |
| Responses collected away from the branch | Did the ranking change outside the original sample? |
| A pilot attendance log | Did weekly reach increase or did visits move? |
| None of the above | Can the decision wait? Preserve the dissent and list what remains unknown. |

[Evidence requests](../COUNCIL_EVIDENCE_REQUESTS.md) · [Follow-up polls](../COUNCIL_POLLS.md) · [Workgroups](../COUNCIL_WORKGROUPS.md) · [Review metered usage](../COUNCIL_USAGE.md)
