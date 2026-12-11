# Council workgroups

An operator can appoint a focused electorate for later polls of a closed
council. An appointment is an ordered list of 2 to 16 voting seats with an
optional shared spending budget. Wairu records each revision in the private
journal for the current workspace.

| Command | Result |
|---|---|
| `workgroup PARENT NAME --member SEAT --invite NAME=PROVIDER/MODEL` | Appoint a group containing a parent voter and a new voter. Repeat the member and invite options as needed. |
| `workgroup PARENT NAME ... --expect-revision N` | Replace the complete electorate at revision N. |
| `workgroups PARENT [NAME] [--revision N]` | List current groups or inspect one revision. |
| `poll PARENT POLL --workgroup NAME … --preview` | Show the electorate, workgroup revision, budget, evidence grants and plan digest. |

Use `wairu council` from the CLI or `/council` in AVUI and the classic REPL.

## Appointment

`--member` selects an existing seat with its original route and Grimoire role.
The selected members appear in parent roster order. `--invite` appends a new
seat in declaration order. Its name must be unused in the parent council so
that its evidence grants are unambiguous. A voter can also use an explicitly
configured `NAME=pool:POOL`. `--seat-role SEAT=ID[@SHA256]` binds an eligible
Grimoire ballot role to an invited voter. Wairu resolves invitations against
llmcore's local route and model metadata before saving the appointment.

The initial budget defaults to the parent's budget. Use `--budget ID` on
the appointment to select another workspace budget. An edit retains the
previous budget when the flag is omitted. Pools and guarded transport require
a budget. Every poll uses the saved budget and the parent's seat timeout.
Budgeted invitations bind their destination revisions. The existing spend
ledger meters overlapping polls and retries against the same aggregate cap.
Appointment checks the route locally. Model calls begin at poll launch.

## Poll admission and recovery

Use either `--workgroup NAME` or `--voter`. The workgroup's current revision
supplies the full electorate, role bindings and budget. The named poll's plan
digest binds that revision and the parent seal. `--expect-plan` checks the
preview before launch. The opening transaction checks the workgroup again
before admitting the poll. A competing edit prevents stale admission.

`--reuse-evidence` copies original passage grants for selected parent seats.
An invited seat receives an empty grant from the reused packet. Use fresh
citations to explicitly grant evidence to an invited seat. A poll answering
a sealed evidence request must still include the original requesting seat
and give it a fresh passage grant.

After admission, the poll owns an immutable electorate. `show` and `resume`
use that saved electorate even if the group's current appointment changes.
The memo links the workgroup revision and preserves each ballot, including an
invited voter's dissent. Earlier polls read their electorate, grants, receipts
and recommendations from their own journal streams.
