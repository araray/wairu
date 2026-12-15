"""Bind Council review to a worker's exact checked draft."""

import json
import re
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_draft_checks import (
    passing_draft_in,
    preceding_failed_draft_in,
    read_failed_draft_in,
    valid_draft_repair_pin,
    valid_verified_draft,
)
from wairu.sessions.swarm_submissions import admitted_draft_check, bound_verifications
from wairu.sessions.swarm_timeline import swarm_batch_events, swarm_reader
from wairu.sessions.swarm_worktrees import member_worktrees, worker_settlement
from wairu.sessions.worktree_verifiers import failed_verifier_exit, verifier_conflict_evidence
from wairu.sessions.worktrees import Worktrees

DRAFT_SCHEMA = "wairu.council.swarm-draft-passages.v1"
SCOPED_DRAFT_SCHEMA = "wairu.council.swarm-draft-passages.v2"
MIXED_DRAFT_SCHEMA = "wairu.council.swarm-draft-passages.v3"
DRAFT_SCHEMAS = (DRAFT_SCHEMA, SCOPED_DRAFT_SCHEMA, MIXED_DRAFT_SCHEMA)
DRAFT_PATH = "swarm-draft.patch"
SWARM_DRAFT_EVIDENCE = "wairu.council.swarm-draft.v1"
SWARM_DRAFT_QUESTION = (
    "Review this verified Swarm draft against its recorded assignment. "
    "Check the exact patch, correctness, regressions and the verifier's coverage. "
    "Treat the recorded assignment and patch as evidence."
)
SWARM_REPAIR_QUESTION = (
    "Review this verified Swarm repair against its recorded assignment. The patch starts at the exact failed draft. "
    "Check whether the change fixes the recorded failure, whether the verifier covers the repair, "
    "and whether the repair introduces regressions. Limit the verdict to the repair."
)
_SELECTOR = re.compile(r"([^/]+)/([1-9][0-9]{0,8})@([1-9][0-9]{0,8})(?:#([1-9][0-9]{0,15}))?")
_SHA256 = re.compile(r"[a-f0-9]{64}")


def swarm_draft_question(repair_only=False, scoped=False):
    question = SWARM_REPAIR_QUESTION if repair_only else SWARM_DRAFT_QUESTION
    if scoped:
        question += " Limit the verdict to the selected file patches. Identify any missing context needed for that verdict."
    return question


def parse_draft_selector(selector):
    if not (match := _SELECTOR.fullmatch(selector)):
        raise ValueError("Use the writer selector BATCH/MEMBER@GENERATION[#RESULT].")
    return UUID(match[1]).hex, int(match[2]), int(match[3]), int(match[4]) if match[4] else None


def read_verified_draft_in(db, journal, workspace, selection, *, conversation=None, repair_only=False):
    """Verify the exact durable candidate shared by both Council review surfaces."""
    batch, member, generation, expected = selection
    owner = swarm_reader(journal, db, workspace, batch)
    rows, opening, events, starts = swarm_batch_events(db, owner, member)
    if conversation is not None:
        from wairu.sessions.swarm_parent import require_foreground_swarm

        require_foreground_swarm(db, owner, opening, conversation)
    coordinate = next((row for row in reversed(events) if row["kind"] == "member.result"
                       and row["member"] == member and row["generation"] == generation), None)
    if (coordinate is None or coordinate["outcome"] != "completed"
            or expected is not None and coordinate["sequence"] != expected):
        raise ValueError("Choose a completed writer's exact result receipt.")
    receipt = coordinate["sequence"]
    bindings = member_worktrees(opening)
    source = admitted_draft_check(opening, member)
    binding = bindings[member - 1] if bindings else None
    start = starts.get((member, generation), {})
    result = rows[receipt - 1]["body"]["result"]
    verdict = result.get("verified_draft")
    if not binding or not source or "origin" not in start or not valid_verified_draft(verdict):
        raise ValueError("The selected writer has no passing draft verification.")
    checkpoint = worker_settlement(binding, result)
    before = db.execute("SELECT rowid FROM events WHERE stream=? AND seq=?", (batch, receipt)).fetchone()[0]
    if passing_draft_in(db, owner, member, start["origin"], source, before_event=before) != (checkpoint, verdict):
        raise ValueError("The saved writer result does not match its draft verifier.")
    draft = {
        "member": member, "generation": generation, "receipt": receipt,
        "worktree": binding["assignment"], "base": source["base"], "head": verdict["draft_commit"],
        "verification": verdict,
    }
    if repair_only:
        repair = _admitted_repair_base(db, owner, opening, draft)
        if repair is None:
            preceding = preceding_failed_draft_in(db, owner, member, start["origin"], source, verdict["run"])
            if preceding is None:
                raise ValueError("The selected writer has no recorded failed draft for repair review.")
            turn, failure, diagnostics = preceding
            repair = {
                "batch_id": batch, "member": member, "generation": generation,
                **_repair_check_metadata(turn, failure, diagnostics),
            }
        draft["repair_base"] = repair
    return draft, opening, owner, checkpoint, before


def attach_verified_diff(journal, workspace, draft, *, paths=()):
    worktrees = Worktrees(journal, Path(workspace))
    repair = draft.get("repair_base")
    revisions = draft["worktree"], draft["base"], draft["head"], draft["verification"]["run"]
    failure = repair["failure"] if repair else None
    if paths:
        diff, path_scope = worktrees.review_swarm_draft_files(*revisions, paths, failed_check=failure)
        draft["path_scope"] = path_scope
    else:
        diff = worktrees.review_swarm_draft(*revisions, failed_check=failure)
    if repair and not diff:
        raise ValueError("The verified repair has no textual changes to review.")
    draft.update(diff=diff, diff_sha256=sha256(diff.encode()).hexdigest())


def _admitted_repair_base(db, owner, opening, draft):
    """Resolve the sealed failed draft from the exact source of a writer continuation."""
    marker = opening.get("operator_submission", {})
    member = draft["member"]
    pin = bound_verifications(marker).get(str(member), {})
    if not (seal := pin.get("draft_failure")):
        return None
    predecessor = marker["source_pins"][member - 1]
    publisher = member_ref(predecessor["source_id"])
    source_batch, source_member = publisher
    source_owner = swarm_reader(owner.journal, db, owner.workspace, source_batch)
    rows, source_opening, events, _ = swarm_batch_events(db, source_owner, source_member)
    generation = predecessor["generation"]
    result = next((row for row in reversed(events) if row["kind"] == "member.result"
                   and row["member"] == source_member and row["generation"] == generation), None)
    source = admitted_draft_check(source_opening, source_member)
    if (source_owner.parent != owner.parent or not result
            or rows[result["sequence"] - 1]["body"]["result"].get("failed_draft") != seal
            or source != pin["verification"]
            or (source["assignment"], source["base"]) != (draft["worktree"], draft["base"])):
        raise ValueError("The repair source differs from the admitted failed writer result.")
    checked = read_failed_draft_in(db, owner.workspace, seal, source, publisher=publisher)
    return {
        "batch_id": source_batch, "member": source_member, "generation": generation,
        "result_receipt": result["sequence"],
        **_repair_check_metadata(seal["turn"], seal["failure"], checked["diagnostics"]),
    }


def _repair_check_metadata(turn, failure, diagnostics):
    return {
        "turn": turn, "failure": failure,
        "exit_code": diagnostics["exit_code"],
        **verifier_conflict_evidence(diagnostics),
        **{key: diagnostics[key] for key in ("counters", "checks") if key in diagnostics},
    }


def _load_swarm_draft(selection, journal, workspace, repair_only, *, conversation=None):
    workspace = str(Path(workspace or Path.cwd()).resolve())
    journal = journal if journal is not None else default_journal()
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            draft, opening, _, _, _ = read_verified_draft_in(
                db, journal, workspace, selection, repair_only=repair_only, conversation=conversation,
            )
    except (FileNotFoundError, UninitializedJournal):
        raise ValueError("No recorded Swarm journal in this workspace.") from None
    return workspace, journal, selection[0], opening, draft


def inspect_swarm_draft_files(selector, *, journal=None, workspace=None, repair_only=False):
    workspace, journal, batch, _, draft = _load_swarm_draft(parse_draft_selector(selector), journal, workspace, repair_only)
    worktrees = Worktrees(journal, Path(workspace))
    failure = draft.get("repair_base", {}).get("failure")
    paths = worktrees.swarm_draft_review_paths(
        draft["worktree"], draft["base"], draft["head"], draft["verification"]["run"], failed_check=failure,
    )
    return {"batch_id": batch, **draft, "paths": list(paths)}


def freeze_swarm_draft(selector, *, journal=None, workspace=None, repair_only=False, paths=()):
    from wairu.sessions.swarm_assignments import recorded_worker_prompt

    workspace, journal, batch, opening, draft = _load_swarm_draft(parse_draft_selector(selector), journal, workspace, repair_only)
    member = draft["member"]
    assignment = recorded_worker_prompt(opening, opening["items"][member - 1], member)
    draft.update(assignment=assignment, assignment_sha256=sha256(assignment.encode()).hexdigest())
    attach_verified_diff(journal, workspace, draft, paths=paths)
    provenance = "Recorded worker assignment, exact Git patch and passing native draft verifier."
    if repair_only:
        provenance = ("Recorded worker assignment and exact repair patch from the sealed failed native draft "
                      "to the passing native draft. The verdict applies to this repair.")
    if paths:
        provenance += " Only the selected file patches are in scope. The packet identifies the omitted changed paths."
    return {
        "schema": SWARM_DRAFT_EVIDENCE, "batch_id": batch, "through_seq": draft["receipt"], "members": [],
        "provenance": provenance,
        "draft": draft,
    }, opening.get("budget_id")


def verified_draft_metadata(draft):
    return {key: value for key, value in draft.items() if key not in {"diff", "assignment"}}


def format_draft_review(draft):
    repair = draft.get("repair_base")
    scope = draft.get("path_scope")
    if scope:
        label = "Selected files from the repair patch" if repair else "Selected files from the assignment patch"
    else:
        label = "Changes since the failed check" if repair else "Full assignment patch"
    lines = [
        f"Scope · {label}",
        f"Worker {draft['member']} · generation {draft['generation']} · result #{draft['receipt']}",
        f"Passing draft {draft['head']} · check {draft['verification']['check']} · run {draft['verification']['run']}",
    ]
    if repair:
        failure = repair["failure"]
        lines.append(f"Failed draft {failure['draft_commit']} · check {failure['check']} · run {failure['run']}")
    if scope:
        lines.extend(f"  Included · {json.dumps(path, ensure_ascii=True)}" for path in scope["selected"])
        lines.extend(f"  Omitted · {json.dumps(path, ensure_ascii=True)}" for path in scope["omitted"])
    lines.append(f"Patch SHA-256 · {draft['diff_sha256']}")
    return lines


def _draft_entry(text, commit):
    from wairu.sessions.council_sources import _file_entry, passage_type

    return _file_entry(passage_type()(DRAFT_PATH, commit, 0, len(text.encode()), text))


def freeze_foreground_draft(specs, seats, conversation, *, repair_only=False, paths=(), max_bytes=None):
    """Freeze each authorized patch from the same verified draft in the owner conversation."""
    if not conversation:
        raise ValueError("A verified draft grant requires its original conversation.")
    grants, selected = {seat: [] for seat in seats}, set()
    selection = None
    for spec in specs:
        seat, _, selector = spec.partition("=")
        candidate = parse_draft_selector(selector)
        if seat not in grants or seat in selected or candidate[-1] is None:
            raise ValueError("Choose each seat once with --cite-draft SEAT=BATCH/MEMBER@GENERATION#RESULT.")
        if selection is not None and selection != candidate:
            raise ValueError("Review one verified draft per private Council grant.")
        selected.add(seat)
        selection = candidate
    if selection is None:
        raise ValueError("Choose at least one private Council draft grant.")
    file_grants = _foreground_file_grants(paths, selected)
    workspace, journal, batch, _, draft = _load_swarm_draft(
        selection, None, None, repair_only, conversation=conversation,
    )
    draft.update(batch=batch, conversation_sha256=contract_digest({"conversation": conversation}))
    scoped = bool(paths or repair_only)
    entries, scopes, prepared = {}, {}, {}
    total_patch_bytes = 0
    for seat in grants:
        if seat not in selected:
            continue
        files = tuple(sorted(file_grants.get(seat, ())))
        if files not in prepared:
            review = dict(draft)
            attach_verified_diff(journal, workspace, review, paths=files)
            if not review["diff"]:
                raise ValueError("The verified candidate has no textual changes to review.")
            entry = _draft_entry(review["diff"], draft["head"])
            entry_id = entry["entry_id"]
            metadata = {"paths": review.get("path_scope"), "patch_sha256": review["diff_sha256"]}
            if entry_id not in entries:
                total_patch_bytes += entry["end"]
                if max_bytes is not None and total_patch_bytes > max_bytes:
                    raise ValueError("The private Council source packet exceeds its configured byte allowance.")
                entries[entry_id] = entry
                scopes[entry_id] = metadata
            elif scopes[entry_id] != metadata:
                # Selecting every changed file yields the identical full patch.
                prior = scopes[entry_id]["paths"]
                current = metadata["paths"]
                if (prior is not None and prior["omitted"]) or (current is not None and current["omitted"]):
                    raise ValueError("Two private draft scopes resolve to the same patch with different coverage.")
                scopes[entry_id]["paths"] = None
            prepared[files] = entry_id
        grants[seat] = [prepared[files]]
    packet = {
        "schema": SCOPED_DRAFT_SCHEMA if scoped else DRAFT_SCHEMA,
        "commit": draft["head"], "order": list(entries), "entries": entries, "seats": grants,
        "draft": {**draft, "patch_scopes": scopes} if scoped else draft,
    }
    return {**packet, "sha256": contract_digest(packet)}


def _foreground_file_grants(paths, selected):
    grants = {}
    for item in paths:
        if not isinstance(item, str):
            raise ValueError("Use --draft-path SEAT=PATH for a seat with an exact --cite-draft grant.")
        seat, separator, path = item.partition("=")
        if not separator or seat not in selected or not path:
            raise ValueError("Use --draft-path SEAT=PATH for a seat with an exact --cite-draft grant.")
        files = grants.setdefault(seat, set())
        if path in files:
            raise ValueError(f"Draft path {path!r} is repeated for seat {seat!r}.")
        files.add(path)
    return grants


def combine_foreground_draft_passages(draft_packet, files):
    """Add separately granted lines from the exact passing Git revision."""
    from wairu.sessions.council_sources import GIT_SCHEMA

    if (files["schema"] != GIT_SCHEMA or files["commit"] != draft_packet["commit"]
            or files["seats"].keys() != draft_packet["seats"].keys()
            or files["entries"].keys() & draft_packet["entries"].keys()):
        raise ValueError("Supporting Council passages must belong to the exact passing draft and its roster.")
    draft = dict(draft_packet["draft"])
    draft.setdefault("patch_scopes", {
        key: {"paths": None, "patch_sha256": value["content_sha256"]} for key, value in draft_packet["entries"].items()
    })
    packet = {
        "schema": MIXED_DRAFT_SCHEMA, "commit": draft_packet["commit"], "draft": draft,
        "order": [*draft_packet["order"], *files["order"]], "entries": {**draft_packet["entries"], **files["entries"]},
        "seats": {seat: [*keys, *files["seats"][seat]] for seat, keys in draft_packet["seats"].items()},
    }
    return {**packet, "sha256": contract_digest(packet)}


def _valid_path_scope(scope):
    if scope is None:
        return True
    if not isinstance(scope, dict) or scope.keys() != {"selected", "omitted"}:
        return False
    selected, omitted = scope["selected"], scope["omitted"]
    if not isinstance(selected, list) or not selected or not isinstance(omitted, list):
        return False
    paths = [*selected, *omitted]
    return all(isinstance(path, str) and bool(path) and "\0" not in path for path in paths) and len(set(paths)) == len(paths)


def _valid_private_repair_base(repair, head):
    fields = {"batch_id", "member", "generation", "turn", "failure", "exit_code"}
    return (
        isinstance(repair, dict)
        and fields <= repair.keys() <= fields | {"result_receipt", "checks", "counters", "test_summary_conflicts"}
        and all(isinstance(repair[key], str) and re.fullmatch(r"[a-f0-9]{32}", repair[key]) for key in ("batch_id", "turn"))
        and all(type(repair[key]) is int and repair[key] > 0 for key in ("member", "generation"))
        and ("result_receipt" not in repair or (type(repair["result_receipt"]) is int and repair["result_receipt"] > 0))
        and valid_draft_repair_pin(repair["failure"]) and len(repair["failure"]["draft_commit"]) == len(head)
        and failed_verifier_exit({**repair, "state": repair["failure"]["state"]})
    )


def require_foreground_draft_packet(packet, conversation):
    """Validate the sealed patch and worker identity again on replay."""
    draft = packet["draft"]
    mixed = packet["schema"] == MIXED_DRAFT_SCHEMA
    scoped = packet["schema"] in (SCOPED_DRAFT_SCHEMA, MIXED_DRAFT_SCHEMA)
    required = {"member", "generation", "receipt", "worktree", "base", "head", "verification", "batch", "conversation_sha256"}
    if scoped:
        required.add("patch_scopes")
    allowed = required | ({"repair_base"} if scoped else set())
    if (not isinstance(draft, dict) or not required <= draft.keys() <= allowed
        or not conversation or draft["conversation_sha256"] != contract_digest({"conversation": conversation})
        or any(type(draft[key]) is not int or draft[key] < 1 for key in ("member", "generation", "receipt"))
        or any(not isinstance(draft[key], str) or not re.fullmatch(r"[a-f0-9]{32}", draft[key])
               for key in ("batch", "worktree"))
        or not valid_verified_draft(draft["verification"])
        or draft["head"] != draft["verification"]["draft_commit"] or packet["commit"] != draft["head"]
        or not isinstance(draft["base"], str) or len(draft["base"]) != len(draft["head"])
        or not re.fullmatch(r"[a-f0-9]+", draft["base"])
        or (not scoped and len(packet["order"]) != 1)
        or ("repair_base" in draft and not _valid_private_repair_base(draft["repair_base"], draft["head"]))):
        raise ValueError("The verified draft differs from its private Council scope.")
    scopes = draft.get("patch_scopes", {})
    entries = packet["entries"]
    if scoped and (not isinstance(scopes, dict) or not scopes
                   or (mixed and not scopes.keys() < entries.keys())
                   or (not mixed and scopes.keys() != entries.keys())):
        raise ValueError("The private Council draft patch scopes differ from their passages.")
    patches = scopes.keys() if scoped else entries.keys()
    if any(len(patches & set(keys)) > 1 for keys in packet["seats"].values()):
        raise ValueError("Choose one verified patch per private Council seat.")
    for entry_id, entry in entries.items():
        if entry_id not in patches:
            _require_draft_supporting_passage(entry, entry_id, packet["commit"])
            continue
        text = entry.get("text")
        if (not isinstance(text, str) or not text or entry != _draft_entry(text, packet["commit"])
                or entry["entry_id"] != entry_id or not _SHA256.fullmatch(entry["content_sha256"])):
            raise ValueError("The private Council patch differs from its recorded passage.")
        if scoped:
            scope = scopes[entry_id]
            if (not isinstance(scope, dict) or scope.keys() != {"paths", "patch_sha256"}
                    or scope["patch_sha256"] != entry["content_sha256"] or not _valid_path_scope(scope["paths"])):
                raise ValueError("A private Council draft patch differs from its recorded file scope.")


def _require_draft_supporting_passage(entry, entry_id, commit):
    from wairu.sessions.council_sources import _file_entry, _relative_source, _restore

    source, revision = entry.get("source"), entry.get("revision")
    if (not isinstance(source, str) or not source.isprintable()
            or not isinstance(revision, str) or len(revision) != len(commit) or not re.fullmatch(r"[0-9a-f]+", revision)
            or "first_line" not in entry or "last_line" not in entry):
        raise ValueError("Invalid supporting passage in a private Council draft grant.")
    _relative_source(source)
    try:
        expected = _file_entry(_restore(entry))
    except (KeyError, TypeError, UnicodeError, ValueError) as exc:
        raise ValueError("Invalid supporting passage in a private Council draft grant.") from exc
    expected.update(first_line=entry["first_line"], last_line=entry["last_line"])
    if expected != entry or entry["entry_id"] != entry_id:
        raise ValueError("A supporting passage differs from its recorded file range.")


def granted_draft_patch(packet, allowed):
    """Return the patch granted to this recipient, including legacy patch-only packets."""
    draft = packet.get("draft")
    if draft is None:
        return None
    patch_keys = draft.get("patch_scopes", packet["entries"])
    return next((key for key in allowed if key in patch_keys and packet["entries"][key].get("origin") != "dialogue"), None)


def draft_passage_scope(draft, entry_id):
    """Project one grant without revealing omitted paths or other seats' grants."""
    scope = draft.get("patch_scopes", {}).get(entry_id)
    if scope is None:
        return {}
    return {
        "patch_sha256": scope["patch_sha256"],
        **({"selected_paths": paths["selected"], "omitted_changed_files": len(paths["omitted"])}
           if (paths := scope["paths"]) is not None else {}),
    }
