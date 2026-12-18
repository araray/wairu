# Named council follow-up polls

A closed advisory council can sponsor a single-round poll. The operator names
the poll, supplies a question and 2 to 12 distinct options, and can choose
2 to 16 voting seats from the parent's roster. Omit the seat selection to use
that roster within the same bound. The order follows the parent. An appointed
workgroup can extend the future electorate with new voters. Every voter
receives the common question independently. [Workgroup design](COUNCIL_WORKGROUPS.md)

| Command | Result |
|---|---|
| `wairu council poll PARENT NAME --question TEXT --option A --option B --preview` | Local preview with the child ID, voter routes, evidence grants, and plan digest |
| `wairu council poll PARENT NAME ...` | Open and run the named poll, or read the current state of the same admitted plan |
| `wairu council polls PARENT` | Up to 100 recent child IDs, plans, and open or closed state |
| `wairu council show CHILD` | Existing council memo or pending ballot receipts with the poll's parent anchor |
| `wairu council resume CHILD` | Recover or continue the same vote under the original owner scope |

The poll ID derives from the parent ID and normalized name. The plan digest
binds the question, options, selected seats and their order, original Grimoire
role digests, selected packet, budget, and response deadline. Launch checks
the parent memo and seal in the same journal transaction that admits the
child. Changes to the question, scope, or electorate require a different poll
name after admission. The ordinary council journal validates and resumes the
child. A settled ballot stays in place. An unconfirmed provider attempt needs
the normal exact retry authorization.

The poll resolves the selected configured routes and checks any identities
and pool membership preserved by the parent. A guarded poll also pins native
destination revisions through llmcore. An unbudgeted poll retains its pinned
configured instance and model identities. The default budget and guarded
stream discipline follow the parent. The preview reads journal state and
computes the plan without contacting a provider.

`--reuse-evidence` selects the source packet at the parent's sealed round.
Each voter keeps exactly its original passages and related source receipts.
The child applies the existing search-grant admission checks if the packet
contains ranked search results. When the parent required verified rationale
citations, the preview pins that requirement for the poll. Each retained
voter needs a passage and every counted ballot needs a verified rationale
citation. Any surviving requirements for particular passages still apply.
The poll uses the parent's citation format, including numbered lines
when the parent used `--line-citations`.
Parent ballot text stays in its memo. The child memo records the parent,
sealed revision, current ballots, dissent, and verification proposals.

Use the council citation options to supply a fresh packet. `--answer-request`
links the packet to a sealed request and requires an explicit grant for the
requesting voter. [Evidence request design](COUNCIL_EVIDENCE_REQUESTS.md)

Qualification spans a real terminal process cut before the second voter
returns. Recovery keeps the first voter, admits one authorized retry, and
shows the same memo from another local process. The evidence fixture gives
one excluded seat a private passage and confirms its absence from the
prepared child requests.
