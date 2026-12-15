# Give a reviewer a voice and a scope

[Documentation](../README.md) / Coordination / Personas · [Swarm](swarm.md) · [Council](council.md)

**Beyond software** · [Host a library discussion, inspect two independent reports and interpret a real split-vote record](research-and-deliberation.md). [Try the voting lab](https://x-y.dev/projects/wairu/lab/).

A maintainer wants to know if rejecting a pair of CLI flags breaks an
existing wrapper. In chat, the reviewer should suggest a test. In a Swarm, it should
inspect source. In Council, it should cast a ballot on the supplied evidence.
Use a versioned persona to connect these jobs while keeping their
instructions, permissions and outputs distinct.

![A versioned compatibility reviewer supplies different output contracts for conversation, Swarm and Council](../diagrams/persona-contracts.svg)

## Which kind of persona do I need?

| Need | Mechanism | What it controls |
|---|---|---|
| Change the main assistant for this session | `run --persona NAME` or `/persona use NAME` | A profile persona can set instructions, model tier and a tool allowlist |
| Use an existing specialist once | `--member-role` in Swarm or `--seat-role` in Council | A Grimoire role supplies an instruction and output contract for one place |
| Reuse the same reviewer in several settings | `persona:ID@SHA256` | A published revision binds a role per supported purpose |
| Ask a second voice a question in chat | `/participants invite` followed by `@name` | One invitation binds a persona, engine, route, budget and limits |

A display name confers no extra file access or permission to spend. Check
the effective tool list and model separately. For a profile-only persona,
start with [the reviewer TOML](customize.md#personas). Continue here for a
versioned specialist.

## 1. Inspect what is already installed

```sh
wairu persona list
wairu persona show wairu/council/roles/verifier
wairu swarm roles wairu/subagents/roles/regression
wairu council roles --personas
```

Read the instructions, output name, effects and source layer. A local pack
can override a built-in role. A reviewer that may read files in a Swarm
cannot use that permission while voting.

## 2. Build a three-mode persona locally

Run this from the Wairu source root in a POSIX shell. It uses a new private
directory outside the checkout. Keep the path printed on the last line.
These catalog operations do not contact a model.

```sh
reviewer_home=$(mktemp -d)
mkdir -p "$reviewer_home/pack/spells/release"
cp docs/examples/roles/compatibility.spell.md "$reviewer_home/pack/spells/release/"
cp docs/examples/roles/compatibility.json "$reviewer_home/"
profile="$reviewer_home/persona.toml"
printf '[wairu.grimoire]\nuser_repo_path = "%s/pack"\n' "$reviewer_home" > "$profile"
printf '%s\n' "$profile"
```

The [conversation spell](../examples/roles/compatibility.spell.md) declares
a literal SYSTEM instruction, an advice contract and no effects. The
[draft](../examples/roles/compatibility.json) combines it with two built-in
roles. This makes it possible to inspect the change in behavior as the
same identity moves between settings.

| Purpose in the draft | Bound role | Expected output |
|---|---|---|
| `conversation` | `release/compatibility` | `wairu.participant.advice.v1` |
| `swarm_worker` | `wairu/subagents/roles/regression` | `wairu.swarm.review.v1` |
| `council_vote` | `wairu/council/roles/verifier` | `wairu.council.ballot.v1` |

Preview the bindings. If they match the intended roles, publish locally.
Use the same operation ID only to repeat this exact write after a lost
reply. A different publication gets a new ID.

```sh
draft="$reviewer_home/compatibility.json"
wairu --config "$profile" persona preview "$draft"
operation=$(python -c 'import uuid; print(uuid.uuid4().hex)')
wairu --config "$profile" persona publish "$draft" --operation "$operation"
wairu --config "$profile" swarm roles
wairu --config "$profile" council roles --personas
```

Save `persona_id`, `revision`, `sha256` and the full `selector` from
publication. Look for **Compatibility reviewer** in both lists. If the
catalog is empty in a different terminal, check which profile it loaded.
The Swarm listing already includes applicable personas. Only the Council
command above takes `--personas`.

## 3. Give the persona one job

Keep the configured user pack in the **same profile** as the intended
providers. The sample profile points at a temporary pack. For regular use,
configure `[wairu.grimoire] user_repo_path` in your usual profile and
review the bindings there. Run the following from the target project,
with `selector` set to the exact value from publication. Live work uses the
selected routes and may incur charges.

```sh
selector='persona:ID@SHA256'
wairu --config "$profile" swarm run \
  --task 'Which CLI tests rely on deny-all overriding an explicit tool allowance?' \
  --member-role "1=$selector" --model INSTANCE:MODEL
```

For a Council seat, add `--seat-role "reader=$selector"` to a roster
containing `--seat reader=INSTANCE:MODEL`. Preview again before voting.
A role ID with no matching purpose, changed dependency pins or unavailable
required readers merits a new preview.

## 4. Invite the reviewer into a recorded conversation

Use a configured direct route and a workspace budget. Inspect a budget
with `wairu budget show BUDGET_ID`. Creating one with
`wairu budget create --usd 2.00` sets an example workspace limit.
Launch `wairu --config "$profile" run --record-turns` and use the actual selector
and budget ID at the prompt.

```text
/participants personas
/participants invite auditor persona:ID@SHA256 --route INSTANCE:MODEL --budget BUDGET_ID
/participants list
@auditor Our wrapper allows run_command and a job adds deny-all. Who could break if the CLI rejects the pair?
/participants history @auditor
```

The answer belongs to the invited participant. To bring it to the main
assistant, choose the reply ID explicitly.

```text
/participants use REPLY_ID Verify the proposed test against tests/cli/test_headless.py.
/participants suspend @auditor
/participants resume @auditor
/participants leave @auditor
```

Suspension keeps the slot, expiry, budget and remaining calls. Resuming
the invitation allows new questions. It leaves closed topics closed.
For a second opinion, invite a second persona under another name and use
`@other --reply-to REPLY_ID QUESTION` with a reply from this conversation.

### When two advisors disagree

With both invitations active, run a bounded discussion. The last example
requires `src/wairu/sessions/approval_policy.py` in the selected Git commit.

```text
/participants discuss @maintainer,@auditor 2 Which caller would see the largest change?
/participants discussions
/participants discussion DISCUSSION_ID
/participants discuss @maintainer,@auditor 2 --cite src/wairu/sessions/approval_policy.py:65-75 --source-ref HEAD -- What does this implementation guarantee?
```

Use `/participants use --with-sources REPLY_ID,OTHER_ID QUESTION` to carry
the original admitted excerpts into a recorded Lite turn. This gives the
main assistant source material to check. It still needs separate approval
for edits. Invited reviewers can also inspect a pending scoped patch in
AVUI with `/participants review @auditor`. Only add `--veto` if you want the
reviewer to be able to decline that exact pending proposal.

## 5. Change the reviewer without losing history

Inspect `persona show PERSONA_ID --revision 1`. Save its `draft` field,
edit the copy and preview it. Retain the mode pins to require the same
dependencies. If rebinding to changed roles, inspect the new dependencies
before publishing.

```sh
wairu --config "$profile" persona show PERSONA_ID --revision 1
wairu --config "$profile" persona preview revised.json
wairu --config "$profile" persona publish revised.json --id PERSONA_ID --expect CURRENT_SHA256
```

On a digest conflict, inspect the newer revision before editing again.
A replacement or retirement can block fresh admissions pinned to an old
revision. Existing receipts preserve the admitted identity. Use
`persona list --include-retired` to investigate historical records.

[Participant controls and limits](../../USAGE.md#invite-a-persona-into-the-conversation) · [Worker roles](../../USAGE.md#give-swarm-workers-different-review-roles) · [Council roles](../../USAGE.md#give-council-voters-different-roles)
