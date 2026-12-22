# Review with a Swarm, decide with a Council

[Documentation](../README.md) / [Build a persona](personas.md) → [Run a Swarm](swarm.md) → [Convene a Council](council.md)

**Beyond software** · [Host a library discussion, inspect two independent reports and interpret a real split-vote record](research-and-deliberation.md). [Try the voting lab](https://x-y.dev/projects/wairu/lab/).

> Swarm and Council are available in preview on `main`. Run
> `wairu swarm run --help` and `wairu council run --help` to check
> the options in your installed build before scripting them.

- A **swarm** runs independent reviewer workers in parallel. Each worker
  gets one assignment, reads the workspace with built-in readers (read-only
  unless you give it a managed worktree), and saves a report plus receipts of
  exactly what it read.
- A **council** sends one decision brief to several named seats (model
  routes), collects independent ballots, and seals a decision memo that keeps
  dissent. It can consume swarm findings and cited source passages as
  evidence.

![Swarm to Council evidence handoff: a swarm run produces worker reports and numbered read receipts in the journal; council run --preview-roster turns a selection of those findings and reads into an evidence packet with a digest; council run with --expect-evidence sends the pinned packet to independent seats; ballots are sealed into a decision memo that keeps dissent.](../diagrams/swarm-council-evidence.svg)

*In words:* run a swarm, inspect its results, preview a council with the
selected findings and reads, check the evidence digest, then run the council
pinned to that digest. Workers never vote, and seats only see what you granted.

## 1. Run a review swarm

```sh
wairu swarm run \
  --template 'Review {{item}} for regressions. Cite file and line ranges.' \
  --item src/parser.py --item src/formatter.py \
  --model INSTANCE:MODEL
```

Other ways to assign work: repeat `--task TEXT`, give a JSON `--manifest`, or
review Git changes with `--changes BASE..HEAD` / `--staged` / `--unstaged`.
Useful options: one `--model` per assignment, `--role ROLE_ID` or
`--member-role N=ROLE_ID`, `--budget ID`, `--stream`, `--member-timeout
SECONDS`, `--require-read SIDE:PATH:FIRST-LAST`.

For a fresh inline assignment, repeat `--require-workspace-read PATH:FIRST-LAST`
to require exact inclusive ranges of live workspace files. For
`--changes BASE..HEAD`, use `--require-read SIDE:PATH:FIRST-LAST` with
`base` or `head`. Read receipts confirm the source a worker inspected.
Check the worker's conclusions against that evidence before adopting them.

In a profile that uses literal Swarm compaction, set
`[wairu.swarm_compaction] required_read_excerpt_bytes` to keep verified
required lines in the worker's context under an explicit byte budget. The
host pins those lines to the source revision and read receipt, so a later
file edit leaves the saved evidence intact.

Use `--trace-dir DIR` to retain private worker context and HTTP metadata.
Give Wairu a new directory name under an existing parent and it creates
the directory with owner-only access. An existing directory must belong
to you and have mode `0700` on POSIX.

### Use different engines in one swarm

Create or choose a managed worktree, then assign it to a writer. Other
members can keep the default Lite engine.

```sh
wairu swarm run --model INSTANCE:MODEL \
  --task "Review the original parser and report any edge cases." \
  --task "Fix the parser in your assigned worktree and verify the change." \
  --worktree 2=ASSIGNMENT --member-engine 2=darwin
```

This launch uses a direct provider route with persistent session storage.
Set the phase limits in `[wairu.swarm_darwin]`. Use `swarm timeline BATCH
--member 2` to inspect model phases, approvals and edits. To reopen that
writer after an interruption, select its ordinal and the inspected
generation in `swarm resume`. The existing phase and edit receipts decide
which operations can continue. Shared workspace budgets currently use Lite.

![Branch a worktree, verify base and head, review and preview the fast-forward](../diagrams/worktree-delivery.svg)

### Give a writer source at admission

Use `--opening-source` to supply the numbered lines a managed writer
needs for its first edit.

```sh
wairu swarm run --model INSTANCE:MODEL \
  --task "Fix the parser and run the regression check." \
  --worktree 1=ASSIGNMENT --require-edit 1 --draft-check 1=@all \
  --opening-source '1=src/parser.py:34-62' \
  --opening-source '1=tests/test_parser.py:8-20'
```

Use one-based inclusive lines and repository-relative paths. Wairu
reads the original Git base of the assigned worktree and sends those
excerpts to the specified writer. Use `swarm assignment BATCH 1` to
inspect its saved evidence. If the worktree has a matching owned file,
its opening excerpt includes the full-file `expected_revision` for a
first edit. After a write or stale-revision rejection, read the current
revision. `swarm assignment BATCH 1 --json` lists all opening ranges and
their verified revisions in `opening_sources`. A resumed worker receives
the same evidence.
Select only source that may go to the writer's provider.

The same flag works with `/swarm launch`. Manifests use the
`member_opening_sources` array, with one selector string per range.

When you know the symbols or concepts, let the local keyword index
find their lines. Build an index for the repository or pin the
generation you already use.

```sh
wairu index build . --keyword-only --collection repository --foreground
wairu swarm run --model INSTANCE:MODEL \
  --task "Fix the parser and run the regression check." \
  --worktree 1=ASSIGNMENT --require-edit 1 --draft-check 1=@all \
  --code-index repository --opening-query '1=parse_record input format'
```

Use one opening query per writer. Wairu searches the pinned index
locally and checks each selected excerpt against the writer's Git base.
`swarm assignment` shows the generation and lines delivered. A query
with no current matches fails admission. Rebuild the index for the
assigned revision, change the query or pass an explicit range.
The same flag works with `/swarm launch`. Use
`member_opening_queries` in a JSON manifest.

### Require an evidence-backed answer

Use `--findings FILE` with exact required read ranges. For example, save
this contract as `findings.json` for a review of a pagination limit.

```json
{
  "correction_excerpt_bytes": 2048,
  "checks": [
    {
      "id": "page-limit",
      "question": "What is the default page limit? Return its decimal value.",
      "ranges": [1],
      "literal": "100"
    }
  ]
}
```

```sh
wairu swarm run --task "Review the pagination default." \
  --model INSTANCE:MODEL --require-workspace-read src/api.py:40-45 \
  --findings findings.json
```

Range numbers are one-based in the order you passed the required reads.
Use `--require-read` for base or head ranges in a committed Git review.
The worker cites an exact quotation on an absolute source line within a
permitted range. For a repeated quotation it can supply the zero-based
UTF-8 `byte_offset` on that line. Use `literal` when the answer must
appear verbatim in the quote. Use `expected_value` for an independently
computed answer such as the result of a function. For example, a question
asking for the default limit plus eight can use `"expected_value": 108`
in place of `literal`. Supported types are a JSON Boolean, a safe integer
or a nonblank single-line string of up to 512 characters. Wairu gives the
worker the answer type and keeps the expected answer in the recorded
contract. A check with neither field verifies the citation and records the
claim as advisory.

Wairu checks the answer using the same Semantiscan passage verifier as
Council. The worker can send a JSON object or a final JSON code block.
Wairu publishes the checked findings as its summary. When a check fails,
the next eligible iteration receives the failed checks and approved
excerpts from recorded reads. `correction_excerpt_bytes` controls those
excerpts. Direct buffered Lite reviewers with required findings get one
extra turn by default to correct a completed report that fails its
evidence checks. Wairu carries forward verified findings. The reviewer
keeps its original deadline and budget.

Use `--evidence-retry-turns 0` to grade within the ordinary iteration
limit, or pass a positive value to reserve that many turns for members
with required reads. The flag works with `wairu swarm run` and
`/swarm launch`. A manifest can set `required_evidence_retry_turns`
instead. In `[wairu.subagents]`, `default_checked_evidence_retry_turns`
sets the checked-review default. Setting `required_evidence_retry_turns`
overrides it for eligible reviewers with required reads. Wairu saves
the admitted allowance with the batch and reuses it after a restart.

Read `finding_evidence` in the member result or inspect the counts
with `wairu swarm timeline BATCH_ID --member 1`. An exact quote
with a wrong value counts as cited and leaves the check unverified. A
passing computed answer appears as `checked_value` in the report.

On a direct buffered vLLM Lite route with the native numbered reader
available, a checked reviewer starts by calling `read_file_lines`.
The reader uses the member's existing source grants. The model can
choose tools normally on subsequent requests. Set
`wairu.protocol.required_read_tool_opening = false` to change the
default, or set `"require_opening_read": false` in a member's findings
policy to opt out for an assignment. The policy is saved when the batch
is admitted. Other routes use the ordinary opening prompt.

When numbered tool pages complete a required source line, a new
recorded Lite reviewer can see the joined text before its first
report. Each excerpt uses that reviewer's own admitted source
revision and read receipts. The Swarm timeline shows the size of
the prepared evidence. Set `synthesis_excerpt_bytes` in a member's
findings policy to change the 2,048-byte allowance. Zero disables
the excerpts for that member.

When the worker gives the exact literal but quotes only part of it, Wairu
can expand the checked citation on the same verified source line. The
original quote must match exactly and fall inside one occurrence of the
literal. The report records the worker's quote and offset under
`citation_expansion` and preserves its reply in the journal. Set
`"expand_literal_citations": false` in a member's findings policy to
require the worker to quote the whole literal itself. Headless foreground
findings accept the same setting and require explicit opt-in.

When the worker already cited the required literal in a retained,
verified excerpt, the correction identifies the exact JSON `value`
to copy from that excerpt. A malformed report receives JSON repair
instructions and the parser location when available. Every corrected
report goes through the same checks. An interrupted correction resumes
with its saved instructions.

The command prints a JSON report including `batch_id`. Follow and read it:

```sh
wairu swarm list                         # recent batches (JSON)
wairu swarm status BATCH_ID              # every member's last committed state
wairu swarm watch BATCH_ID --json        # one JSON line per changed snapshot
wairu swarm result BATCH_ID 1            # worker 1's saved report, paged
wairu swarm reads BATCH_ID --help        # numbered file-read receipts
wairu swarm brief BATCH_ID               # synthesis prompt with exact receipts
wairu swarm usage BATCH_ID --text        # tokens, charges, worker tool activity
```

For a historical synthesis, `wairu swarm brief BATCH_ID --member 2@2
--read-bytes 4096` prints the selected report with confirmed archived
numbered reads and their revision and receipt. `/swarm brief` accepts
the same options and stages an editable draft in AVUI.

In the AVUI roster, `Shift+A` includes archived sources for the marked or
focused worker results. `a` stages a brief with worker reports. Configure the
source budget with `wairu.interactive.swarm_brief_read_bytes` (default 4096).
A zero value hides `Shift+A`. Worker reads labeled **Owner only** remain
available to inspect locally.

Usage shows recorded tool results and any rejected native tool proposals.
An inline repair admission means the worker opened a correction in the
same turn. Read the worker timeline to see how that correction ended.

The watch and attached roster distinguish succeeded, failed, denied,
reused and unconfirmed results. After a stopped worker closes, the last
tool group and any confirmed tool-loop stop remain inspectable. Use
`wairu trace loops --turn TURN_ID` for the rounds behind a stop. Tool
arguments, read text and private diagnostics stay in their original receipts.

From inside a conversation, `/swarm launch ...` takes the same arguments and
runs as a background job. In headless Lite and Darwin, `--swarm` exposes
`agent_swarm`. Use `--allowed-tools agent_swarm` to authorize the native call
from scripts. To recover a pending headless Darwin batch, start with
`wairu turn recovery TURN` and follow the command for its recorded boundary.

### Recover a swarm

```sh
wairu swarm recovery BATCH_ID --text     # what can be resumed, without starting workers
wairu swarm resume BATCH_ID --generation 1 --member 2
wairu swarm resume BATCH_ID --generation 1 --failed
wairu swarm stop BATCH_ID --member 2     # or --all
```

Add `--retry-unknown` only when you accept that an earlier request may
already have run (and been billed).

For a guarded Lite worker launched from the CLI or a conversation that
already received its Swarm result, the saved-reply check stops before
opening a generation if the selected reply is missing. The reviewed
resend command still applies while the batch cursor remains current.
For a conversation-owned batch, run that command in the original
conversation with its Swarm grant enabled.

If a worker finished with a rejected tool proposal, use `swarm recovery`
for its timeline and continuation command. Follow an available saved
conversation with a new instruction. A read-only worker can restart
under its original review grant when the report offers that option.

Run extra tests in a separate snapshot or with `worktree verify` after
committing the worker's draft. Test plugins can create files or empty
directories that change the managed checkout's seal. If the checkout
has changed, use `swarm recover-draft BATCH_ID MEMBER --worktree DIR` to
continue from the retained checked draft in a fresh assignment.

After a repair stops because the checkout changed, `/swarm recovery BATCH_ID`
in either REPL reports **Approved repair awaiting verification** if Wairu
could retain the approved file versions. Run the offered `recover-draft`
command with `--repair --worktree DIR` to open a clean assignment. The
original checkout, including staged changes, stays available. Run the
returned `verification_command` before submitting the recovered work.
Creation and verification use the existing receipts and local verifier.

When a verifier times out, recover the saved revision and run its checks
without another model request. Use `--run` to select the exact check
shown by `swarm recovery`. If the original deadline was too short, pin
a replacement profile in the new assignment.

```sh
wairu swarm recover-draft BATCH_ID MEMBER --run RUN_ID --worktree DIR --verifier-profile PROFILE.toml
wairu worktree verify-profile ASSIGNMENT --base TARGET_HEAD --head HEAD
```

Use `assignment`, `target_head` and `head` from the recovered worktree.
Omit `--verifier-profile` to keep the original profile. Review uses the
new verifier receipt and retains the original timeout as provenance.

To require particular files from a writer, repeat `--require-edit-path`.
In `swarm run`, prefix each path with the writer's position. In `swarm
follow`, give paths relative to the saved worktree. Every listed file must
have a settled native edit whose contents are still present at delivery.

```sh
wairu swarm run --task 'Fix the feed and add its regression' \
  --worktree 1=ASSIGNMENT --require-edit-path 1=feed.py \
  --require-edit-path 1=tests/test_feed.py
```

The classic and NEXT composers accept the same requirement on
`/swarm launch`. Use `/swarm follow WORKER "Edit the regression" --require-edit-path tests/test_feed.py`
for an existing writer. Quote worktree-relative paths that contain
spaces. Repeat the option for each required file. The job records these
paths with the assignment and requires a new confirmed edit during the
follow-up, even if that writer already changed the same file in its
previous assignment.

If the worker is missing a file, `swarm recovery` can supply a follow-up
command carrying the missing file requirement, such as
`--require-edit-path tests/test_feed.py`.

Use `swarm run --draft-check 1=@all` to require every command from
position 1's pinned verifier profile. Each runs in a fresh snapshot of
the same draft. The worker sees every outcome and the first failing
command's detailed diagnostic. Add `--check-base` to check the starting
commit as well. A named `--draft-check 1=NAME` selects just that command.

## 2. Consult a council

An ordinary vote takes a question, two or more options and at least two
uniquely named seats or a configured `--preset`. For one seat, consider
[single or self-critique](../COUNCIL_DECISION_METHODS.md).

```sh
wairu council run \
  --question-file decision.md \
  --option expand-first --option cutover \
  --seat analyst=INSTANCE_A:MODEL_A --seat 'reviewer=INSTANCE_B:MODEL_B?effort=low' \
  --record
```

The memo records every seat's vote, rationale, objections and token counts. A
recommendation needs a majority of the whole roster *and* support from at
least two distinct routes and model identities; ties stay unresolved.

Useful options: `--max-rounds N` (later rounds see sealed ballots),
`--facilitator ROUTE`, `--method single|self-critique|paired|facilitated`,
`--seat-role NAME=ROLE_ID`, `--budget ID`, `--seat-timeout SECONDS` (default
120), `--structured-ballots`, `--require-citations`.

Set Council and provider deadlines separately. A provider transport can
expire while the seat still has time. For a vLLM endpoint, adjust
`timeout` in the provider instance's profile along with `--seat-timeout`.

When a ballot is rejected for exceeding an output, explanation or
citation limit, the next scheduled round tells that seat privately what
to correct. It asks for a fresh, complete ballot under the original
limits. Use
`--no-prior-output-feedback` to turn off the guidance for a run, or set
`include_prior_output_feedback = false` under `[wairu.council]`.

New Councils share up to 512 UTF-8 bytes of each eligible explanation
with later voters in the same round and with the facilitator. Set
`--peer-ballot-field-bytes` and `--facilitator-ballot-field-bytes`
separately. Zero disables the corresponding per-field cap.

The previous round and current-round ballot excerpts share an
8,192-byte narrative allowance per request. The facilitator has the
same allowance for its own brief. Use `--shared-ballot-budget-bytes N`
or set `shared_ballot_budget_bytes = N` under `[wairu.council]` to
adjust it. Zero disables this shared allowance. The memo keeps complete
ballots and source citations, and the brief reports omitted bytes.

For an unguarded Council, Wairu excludes a reply when the provider
reports more tokens than the effective generation limit. It retains
the reply's usage and records the reason in the Council timeline.
For a route with measurable separate allowances, the check applies
to the answer and reasoning allowances individually. Use
`--no-enforce-output-budget` or `[wairu.council] enforce_output_budget = false`
if you need to accept replies from a provider with different token
accounting.

```sh
wairu council list
wairu council show COUNCIL_ID            # memo or partial seat receipts, no model call
wairu council memo COUNCIL_ID --help     # export Markdown or JSON
wairu council usage COUNCIL_ID
wairu council resume COUNCIL_ID          # finish an interrupted owner-reviewed round
```

### Let the assistant call Swarm and Council

A recorded Darwin turn can use both tools under the approval policy.
Supply a configured Council preset and a workspace budget ID for its
seats. The assistant passes a focused question with the relevant Swarm
findings. Each seat receives its own brief and uses its own route.

```sh
wairu --engine darwin --swarm --council-preset release --council-budget "$budget" \
  --allowed-tools agent_swarm,agent_council \
  --print 'Have reviewers inspect the release checks. Consult the Council on whether their findings block release.'
```

If the turn stops, use `wairu turn recovery TURN_ID` to find the next
command. A pending Council keeps its original brief and seat receipts.
Once its memo is sealed, `wairu --resume-turn TURN_ID` returns it to the
waiting assistant.

Use `--swarm-route 'INSTANCE:MODEL?effort=LEVEL'` to choose a different
route for the reviewers. Choose `--swarm-budget ID` to meter the
reviewers separately on a supported guarded route. The parent and
Council keep their own route and spending settings.

To give Darwin's reviewers a configured failover pool, use
`--swarm-route pool:NAME --swarm-budget ID`. The recovery command
keeps the original pool members and their destinations.

To have the assistant delegate a required file edit in a recorded
conversation, grant the checkout and name its file. Both the classic
and NEXT composers accept this command. Repeat the file flag for every
path the worker must change. Quote the whole value if a path contains
spaces.

```text
/swarm on --worktree ASSIGNMENT --require-edit-path ASSIGNMENT=feed.py --require-edit-path "ASSIGNMENT=regression check.py"
```

Then describe the task in chat and review the Swarm proposal. The file
requirements follow the worktree to whichever worker receives it.
The worker must deliver a verified edit to every file. An interrupted
turn keeps its original requirements. A new headless `--swarm` prompt
uses `--swarm-worktree ASSIGNMENT --swarm-require-edit-path ASSIGNMENT=feed.py`.

When a delegated writer finishes only part of its assignment,
keep the worktree and its required file grant. Ask the assistant to
continue the saved writer with the remaining files. Approve the
continuation in the same conversation. Wairu seals the earlier edits
for the repair and checks both the retained files and the new edits
before reporting completion.

Keep `--worker-engine darwin` in the grant for a saved Darwin writer.
Wairu continues it with its original engine and route. Set
`follow_history_bytes` in `[wairu.swarm_darwin]` to control how much
verified history the new assignment receives.

For a worker started through `/swarm launch` or `wairu swarm run`, use
`/swarm follow WORKER "Finish the remaining required edits" --finish-partial`
in either REPL. The CLI equivalent is `wairu swarm follow` with the same
arguments. Find the worker and the missing files with `/swarm recovery
BATCH`. Wairu keeps the original engine and check, protects the verified
files, and requires a new native edit for each missing file. The command
opens the exact saved checkout. If the checkout has changed, inspect it
before deciding how to proceed.

When a worker asks for a decision after verifying part of its draft,
the recovery report brings that decision back to you. In a recorded
conversation, answer in a new message before asking the assistant to
continue. For an operator worker, put the answer in the `--finish-partial`
instruction. The continued worker sees its original question and the
verified file changes.

If a recorded worker reaches the model's output limit after verifying
part of a named-file draft, recovery can offer the same saved-draft
continuation. Wairu preserves the earlier verified edits and treats the
capped reply as incomplete. A native edit proposal clipped by the
provider has no file effect. The recovery report still distinguishes a
settled cutoff from a reply whose outcome is unknown.

## 3. Hand swarm evidence to the council

Preview first. Nothing is sent to a model:

```sh
wairu council run --preview-roster \
  --question 'Does the evidence support the regression finding?' \
  --option supported --option needs-verification \
  --seat reader=INSTANCE_A:MODEL_A --seat skeptic=INSTANCE_B:MODEL_B \
  --swarm-evidence BATCH_ID --member 1 --member 2
```

The preview shows seats, prices, and an `evidence_preview` whose `sha256`
pins the exact packet. Run with the same flags plus both digests:

```sh
wairu council run ...same flags... \
  --expect-roster ROSTER_SHA256 --expect-evidence EVIDENCE_SHA256 --record
```

If the selection, a cited source, or the roster changed since the preview,
admission stops before any vote.

Evidence options:

| Option | Sends |
|---|---|
| `--swarm-evidence BATCH [--member N ...]` | Selected worker summaries and states to every seat. |
| `--blind-swarm --finding BATCH:MEMBER@GENERATION` | Selected findings under anonymous IDs, in a per-seat order. |
| `--cite SEAT=PATH:FIRST-LAST` | A line range from the selected Git commit (`--source-ref`) or, with `--source-workspace`, current bytes. |
| `--cite-read SEAT=BATCH/READ_ID` | A worker's confirmed file read, verified against Git or the workspace. |
| `--cite-required-reads SEAT=BATCH:MEMBER@GENERATION` | Only the checked ranges behind a required-read finding. |
| `--cite-finding SEAT=BATCH:MEMBER@GENERATION[#RESULT]/CHECK_ID` | The exact source quotation and its verified check, including a matching typed answer when present. |
| `--cite-index`, `--cite-search`, `--cite-receipt`, `--cite-json` | Indexed chunks, ranked search hits, code search receipts, JSON pointers. |

For a completed review with a required finding named `pagination-default`,
preview the quotation grant to the `reader` seat.

```sh
wairu council run --preview-roster --blind-swarm \
  --question 'Does the saved source establish the default page size?' \
  --option supported --option needs-verification \
  --seat reader=INSTANCE_A:MODEL_A --seat skeptic=INSTANCE_B:MODEL_B \
  --finding BATCH_ID:1@1 \
  --cite-finding reader=BATCH_ID:1@1/pagination-default \
  --source-workspace
```

Both seats receive the anonymous worker summary. The reader alone receives
the exact quotation and check details. A literal check verifies the quoted
text. An expected-value check verifies that the worker's typed answer
matches the value supplied by the operator. Use `--source-workspace` from the
same workspace at the recorded revision, or `--source-ref COMMIT` to check
the archived Git source. A citation in a returned ballot identifies the
granted passage by entry ID. The memo keeps the source provenance with
path, revision, byte range and digest.

## Related

- [USAGE: Consult a model council](../../USAGE.md#consult-a-model-council)
  and the swarm sections starting at
  [Run exact swarm assignments](../../USAGE.md#run-exact-swarm-assignments).
- Council design notes: [decision methods](../COUNCIL_DECISION_METHODS.md),
  [polls](../COUNCIL_POLLS.md), [workgroups](../COUNCIL_WORKGROUPS.md),
  [evidence requests](../COUNCIL_EVIDENCE_REQUESTS.md),
  [usage and spending](../COUNCIL_USAGE.md).
