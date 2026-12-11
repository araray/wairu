# Workspace skill pack review

`/skills review` groups the existing operator-visible skill catalog by exact
normalized name, shared name prefix, Grimoire namespace, and declared tags.
Each suggestion shows the matching rule and qualified source IDs. Similarity
suggestions leave grouping and publication to the operator.

| Command | Input | Result |
|---|---|---|
| `/skills review` | No arguments | Candidate groups from local metadata |
| `/skills draft NAME SKILL...` | A lowercase name and one to eight distinct skills or Grimoire `#section` selectors | Immutable draft and its SHA-256 revision |
| `/skills review DRAFT [ENTRY]` | Full draft revision and optional one-based entry number | Source receipts and conflicts, plus exact saved text for the selected entry |
| `/skills publish DRAFT ENTRY...` | Full draft revision and distinct accepted entry numbers | Immutable publication referencing that draft and those entries |
| `/skills packs` | No arguments | Twenty recent publications and twenty recent drafts in the workspace |
| `/skills show pack/NAME[@REVISION][#ENTRY]` | Current or pinned pack and optional entry | Published roster or one exact instruction block |
| `/skills use pack/NAME[@REVISION]#ENTRY REQUEST` | Current or pinned pack, one published entry, and a request | Normal foreground chat with the selected text and pinned provenance |

Wairu scopes draft and publication streams to the nearest Git workspace, or
the current directory outside Git. It reuses the private local session journal
and its atomic command receipt. The draft revision binds the version, name,
ordered source IDs and section IDs, scope and visibility, effective Grimoire
layer and version where applicable, source digest, instructions, and reported
same-name conflicts. For portable Agent Skills the source digest is over the
complete `SKILL.md` bytes. For a Grimoire source it is over the rendered
selection. Draft reads recompute the digest. Source files remain in place.

A publication binds the exact draft revision and sorted accepted entry numbers.
Repeating the same operation returns the same revision. Unselected entries
remain reviewable in their draft. Existing pack revisions stay usable after
new drafts, subsequent publication, or removal of the source skill. The short
pack name selects the latest workspace publication. Wairu resolves and records
the full pack ID, source digest, and instruction digest before the turn starts.

Drafts and packs store instruction text only. Supporting files retain their
original scope. Review shows recognized source authority declaration names so
the operator can spot context that the bundle will leave behind. Tool grants,
hooks, roles, models, and permissions remain controlled by the session. Neither
the model's `skill` catalog nor its executable tools gain an entry from
publication. An operator selects one published entry explicitly for a turn.

Classic REPL and AVUI share the draft, review, and publication operations.
AVUI runs a selected entry through the regular foreground turn lifecycle.
Qualification covers two source origins with the same name, a layered
Grimoire section, publication of a subset, a later version, workspace
isolation, and selection from the original version after the source changes.
