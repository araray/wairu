# Council evidence requests

A voter can ask for a source or a verification result. An operator can attach
fresh evidence to the request through a named poll and see how that same
voter assessed it. `wairu council requests ID` returns JSON. `/council
requests ID` opens the human-readable view in AVUI and the classic REPL.

## Ballot contract

`--evidence-requests` enables protocol version 1 on a new council. New named
polls enable it by default. The opening freezes the version and the Grimoire
voter instructions. Resume uses that opening, including for councils created
before this protocol existed.

A ballot can include up to four distinct `evidence_requests`, including on an
abstention. Each entry has exactly three fields.

| Field | Value |
|---|---|
| `kind` | `source` or `verification` |
| `need` | The source or result the voter needs |
| `why` | How that evidence bears on the decision |

`need` and `why` accept printable text up to 512 UTF-8 bytes each and must
contain visible content. A request becomes addressable after the round seals.
Its ID binds the council, seat, round, seal, position and request content.
When a later round carries a ballot forward, the original request keeps its ID.

## Owner action

Once the parent closes, the operator opens a named poll with `--answer-request`
and one or more of `--cite`, `--cite-read`, `--cite-index` or `--cite-search`.
The operator can select a Git revision or a workspace snapshot where the
citation type supports it. At least one passage grant must name the requesting
seat, and that seat must be in the poll's frozen electorate. A fresh packet
and `--reuse-evidence` are mutually exclusive. The preview shows the linkage,
the passage scope and the plan digest. Use `--expect-plan` on launch to pin
the previewed plan.

Child admission verifies the cited parent seal in the same journal transaction
that opens the poll. The opening binds the original request, its exact passage
IDs and the packet digest. Wairu puts the request in the requesting seat's
brief. Other voters receive only their explicit grants. A failed source lookup
or rejected grant leaves the request in its existing state.

## Request states

| State | Meaning |
|---|---|
| `open` | The request is sealed and has no admitted answer poll. |
| `in_poll` | The latest linked poll is open. |
| `missing` | The poll closed without a matching recorded delivery on a valid ballot from the requesting seat. |
| `supplied` | The voter returned a valid ballot with the matching packet and passage IDs. It omitted the optional assessment. |
| `supported` | The voter recorded that the supplied passages addressed its request. |
| `still_missing` | The voter recorded that the supplied passages left its request unresolved. |

`supported` and `still_missing` report the requesting voter's judgment. The
operator can open another named poll with a different packet. The request view
shows all linked polls and uses the latest one for the current state. Previous
seals, memos and packet receipts remain available through the council journal.

Qualification covers the CLI and an AVUI terminal against a local scripted
provider. It exercises a failed citation, a wrong-seat grant, two successive
answer polls, their receipt links and isolation of the request and cited text
from the other voter.
