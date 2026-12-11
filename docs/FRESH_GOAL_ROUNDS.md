# Fresh workers for verified goals

`goal run AT --fresh-rounds` enrolls a fresh guarded writer for each round of
a tracked goal. Use it with an accepted plan, an assigned worktree with a
verifier profile, a route, a workspace budget and a round cap. The same
command is available as `/goal run` in AVUI and ACP.

## Admission and handoff

The first run pins the plan acceptance, workspace, worktree ownership, tool
policy, provider route, session store, budget and maximum rounds. The
worktree begins clean at its original base. Candidate verification is part
of the fresh policy.

Each round opens a new worker session. The initial request contains the
accepted plan and assigned workspace. When checks fail, the following round
also receives a small host-generated handoff. It includes the previous round
number, exact candidate head and content digest, overall verifier state and
the ordered check names and states. The worker reads the current files using
the normal owned-worktree catalog. Raw verifier output and past conversations
stay in their original receipts.

The new worker's batch holds a reference to the previous worker's settled
checkpoint. Wairu verifies the exact head and content before native admission.
The opening transaction transfers the exclusive worktree claim from the
preceding batch and checks the recorded goal revision. Inspect each fresh
worker, its batch and its predecessor with `goal history`.

## Execution limits and recovery

`--deadline-seconds` sets the total wall-clock window. The default is five
minutes per enrolled round. Individual worker generations keep their
existing five-minute maximum inside that window. The deadline is recorded at
first admission and carried across pause and process recovery. Candidate
checks run within the remaining window and keep their own shorter timeouts
when applicable.

| Outcome | What the operator sees |
|---|---|
| `ready_for_review` | Candidate checks passed. Commit and verify the reviewed candidate to record goal completion. |
| `limit_reached` | The last eligible round settled and the configured round count was reached. |
| `blocked` | Candidate verification exposed an issue such as unchanged failing bytes or an unconfirmed verifier outcome. |
| `deadline_reached` | The execution window closed. The candidate and any outstanding spend remain available through their recorded receipts. |
| `pending` | A recorded worker needs recovery under the original policy. |

Use `goal run AT` with the current revision and original recorded session to
recover an interrupted run. Wairu reopens settled worker and verifier
receipts and keeps uncertain outcomes visible. The worker's completion text
is advisory. The reviewed, committed candidate and its exact verifier
receipts govern goal completion.
