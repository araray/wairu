"""Durable read-only planning and versioned review for recorded coding sessions."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import replace
from difflib import unified_diff
from uuid import NAMESPACE_URL, uuid5

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import JournalConflict, UninitializedJournal, contract_digest
from wairu.sessions.worktree_verifiers import valid_check_name

PLAN_TURN_VERSION = 21
CRITERIA_PLAN_TURN_VERSION = 22
PLAN_TURN_VERSIONS = (PLAN_TURN_VERSION, CRITERIA_PLAN_TURN_VERSION)
_CATEGORY = "session-plan"
_ACTIVE = frozenset({"drafting", "review", "changes_requested"})
LOCAL_FILE_READS = frozenset({"list_dir", "glob", "grep", "read_file_lines", "read_file_ranges", "read_editor_lines"})
_MAX_PLAN = 16 * 1024
_MAX_FEEDBACK = 4096
_MAX_CRITERIA = 16
_MAX_CRITERION_DESCRIPTION = 512
_TERMINAL_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


async def _requires_plan_turn(**_arguments):
    raise ValueError("Submitting a plan requires its owning recorded planning turn")


SUBMIT_PLAN = ToolDefinition(
    "submit_plan",
    "Publish one complete Markdown plan for operator review. Begin with a level-one heading. "
    "Describe the scope, expected effects, implementation steps, and how to verify the result. "
    "Call this tool alone and wait for the operator after submitting.",
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["markdown"],
        "properties": {"markdown": {"type": "string", "maxLength": _MAX_PLAN}},
    },
    handler=_requires_plan_turn,
    exclusive=True,
)

_SUBMIT_PLAN_WITH_CRITERIA = replace(
    SUBMIT_PLAN,
    description=SUBMIT_PLAN.description + " Include acceptance criteria linked to named verifier checks when known.",
    parameters={
        **SUBMIT_PLAN.parameters,
        "properties": {
            **SUBMIT_PLAN.parameters["properties"],
            "criteria": {
                "type": "array", "minItems": 1, "maxItems": _MAX_CRITERIA,
                "description": "Acceptance criteria. Every listed check must provide evidence for its criterion.",
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["id", "description", "checks"],
                    "properties": {
                        "id": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,39}$"},
                        "description": {"type": "string", "maxLength": _MAX_CRITERION_DESCRIPTION},
                        "checks": {"type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True,
                                   "items": {"type": "string", "pattern": "^[a-z][a-z0-9_-]{0,39}$"}},
                    },
                },
            },
        },
    },
)


def plan_proposal_tool(version):
    return _SUBMIT_PLAN_WITH_CRITERIA if version == CRITERIA_PLAN_TURN_VERSION else SUBMIT_PLAN


def validate_plan_criteria(criteria):
    if not isinstance(criteria, list) or not 1 <= len(criteria) <= _MAX_CRITERIA:
        raise ValueError(f"Supply between 1 and {_MAX_CRITERIA} plan criteria")
    ids = set()
    for item in criteria:
        if not isinstance(item, dict) or set(item) != {"id", "description", "checks"}:
            raise ValueError("Each plan criterion needs an id, a description and named checks")
        identifier, description, checks = item["id"], item["description"], item["checks"]
        if not valid_check_name(identifier) or identifier in ids:
            raise ValueError("Plan criterion IDs must be distinct lowercase identifiers")
        ids.add(identifier)
        if (not isinstance(description, str) or not description or description != description.strip()
            or len(description.splitlines()) != 1 or len(description.encode()) > _MAX_CRITERION_DESCRIPTION
            or "\t" in description or _TERMINAL_CONTROL.search(description)):
            raise ValueError("Plan criteria need a one-line description up to 512 bytes")
        if (not isinstance(checks, list) or not 1 <= len(checks) <= 8
            or not all(valid_check_name(check) for check in checks) or len(set(checks)) != len(checks)):
            raise ValueError("Each plan criterion needs one to eight distinct verifier check names")


def _validate_council_source(source):
    hashes = ("memo_sha256", "seal_sha256")
    if (
        not isinstance(source, dict)
        or set(source) != {"id", "memo_seq", "memo_sha256", "seal_seq", "seal_sha256", "status", "recommendation", "option"}
        or not isinstance(source["id"], str) or not re.fullmatch(r"[a-f0-9]{32}", source["id"])
        or any(not isinstance(source[key], str) or not re.fullmatch(r"[a-f0-9]{64}", source[key]) for key in hashes)
        or any(type(source[key]) is not int for key in ("seal_seq", "memo_seq"))
        or not 1 <= source["seal_seq"] < source["memo_seq"]
        or source["status"] not in ("advisory", "unresolved")
        or not isinstance(source["option"], str) or not source["option"]
        or (source["recommendation"] is not None and not isinstance(source["recommendation"], str))
        or (source["status"] == "advisory") != (source["recommendation"] is not None)
    ):
        raise ValueError("Invalid council plan provenance")


def _proposal_payload(view):
    payload = {"markdown": view["markdown"]}
    if "criteria" in view:
        validate_plan_criteria(view["criteria"])
        payload["criteria"] = view["criteria"]
    if "council" in view:
        _validate_council_source(view["council"])
        payload["council"] = view["council"]
    return payload


def plan_document(view):
    markdown = view["markdown"]
    if not (criteria := view.get("criteria")):
        return markdown
    lines = ["## Acceptance criteria", ""]
    lines.extend(f"- {item['id']} · {item['description']} · checks {', '.join(item['checks'])}" for item in criteria)
    separator = "\n" if markdown.endswith("\n") else "\n\n"
    return markdown + separator + "\n".join(lines) + "\n"


def trusted_plan_read(definition):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.editor_line_reader import READ_EDITOR_TOOL, is_editor_line_reader

    if definition.name not in LOCAL_FILE_READS or definition.requires_approval:
        return False
    if definition.name == READ_EDITOR_TOOL:
        return definition.execution_target == "local" and is_editor_line_reader(definition)
    handler = definition.handler
    owner = getattr(handler, "__self__", None)
    return (
        type(owner) is FilesPlugin
        and getattr(owner, "worker_checkout", None) is None
        and getattr(handler, "__func__", None) is getattr(FilesPlugin, definition.name)
        and definition.execution_target != "remote"
    )


def _stream(workspace, session):
    return uuid5(NAMESPACE_URL, f"wairu:session-plan:{workspace}\0{session}").hex


def read_plan_in(db, workspace, session):
    row = db.execute(
        """SELECT streams.id, events.seq, events.body FROM streams
           JOIN events ON events.stream=streams.id AND events.seq=streams.tail
           WHERE streams.id=? AND streams.workspace=? AND streams.parent=? AND streams.category=?""",
        (_stream(workspace, session), workspace, session, _CATEGORY),
    ).fetchone()
    if row is None:
        return {"id": _stream(workspace, session), "at": 0, "state": "inactive"}
    view = {"id": row["id"], "at": row["seq"], **json.loads(row["body"])}
    revision = view.get("revision")
    if revision and revision != view["at"]:
        candidate = db.execute(
            "SELECT body FROM events WHERE stream=? AND seq=? AND kind='plan.proposed'", (row["id"], revision)
        ).fetchone()
        if candidate is None:
            raise JournalConflict("The reviewed plan revision is unavailable")
        proposal = json.loads(candidate["body"])
        if proposal["digest"] != view["digest"]:
            raise JournalConflict("The reviewed plan differs from its proposal")
        view.update({key: proposal[key] for key in ("markdown", "turn", "step", "call_id", "criteria", "council")
                     if key in proposal})
    if revision:
        try:
            digest = contract_digest(_proposal_payload(view))
        except ValueError as exc:
            raise JournalConflict("The recorded plan proposal is invalid") from exc
        if digest != view["digest"]:
            raise JournalConflict("The recorded plan content differs from its digest")
    return view


def accepted_criteria_in(db, workspace, session):
    current = read_plan_in(db, workspace, session)
    if current["state"] == "accepted" and "criteria" in current:
        return {key: current[key] for key in ("id", "at", "revision", "digest", "criteria")}
    return None


def read_plan(journal, workspace, session, *, diff=False, execution=False):
    try:
        with journal.transaction() as db:
            view = read_plan_in(db, workspace, session)
            if execution:
                view["execution"] = _execution_pin(db, workspace, session, view)
            if diff and (revision := view.get("revision")):
                previous = db.execute(
                    """SELECT body FROM events WHERE stream=? AND seq<?
                       AND kind IN ('plan.proposed', 'plan.entered', 'plan.discarded')
                       ORDER BY seq DESC LIMIT 1""",
                    (view["id"], revision),
                ).fetchone()
                if previous and (base := json.loads(previous["body"])).get("markdown"):
                    view["diff"] = "".join(unified_diff(
                        plan_document(base).splitlines(keepends=True), plan_document(view).splitlines(keepends=True),
                        fromfile=f"revision {base['revision']}", tofile=f"revision {revision}",
                    ))
            return view
    except (FileNotFoundError, UninitializedJournal):
        return {"id": _stream(workspace, session), "at": 0, "state": "inactive"}


def plan_pin(view):
    if view["state"] in _ACTIVE:
        return {"version": 1, "at": view["at"]}
    return None


def valid_pin(pin):
    return (
        type(pin) is dict and pin.keys() == {"version", "at"}
        and type(pin["version"]) is int and pin["version"] == 1 and type(pin["at"]) is int and pin["at"] > 0
    )


def _execution_pin(db, workspace, session, view):
    if view["state"] != "accepted":
        return None
    applied = db.execute(
        """SELECT 1 FROM streams JOIN events ON stream=streams.id AND seq=1
           WHERE workspace=? AND parent=? AND category='coding' AND events.kind='turn.opened'
             AND json_extract(body,'$.accepted_plan.at')=?
             AND NOT EXISTS (SELECT 1 FROM events WHERE stream=streams.id AND kind='turn.archived')
           LIMIT 1""",
        (workspace, session, view["at"]),
    ).fetchone()
    return None if applied else {key: view[key] for key in ("at", "revision", "digest")}


def valid_execution_pin(pin):
    return (
        type(pin) is dict and pin.keys() == {"at", "revision", "digest"}
        and type(pin["revision"]) is int and type(pin["at"]) is int and 0 < pin["revision"] < pin["at"]
        and type(pin["digest"]) is str and re.fullmatch(r"[a-f0-9]{64}", pin["digest"]) is not None
    )


def require_plan_pin(db, workspace, session, pin, execution):
    view = read_plan_in(db, workspace, session)
    if plan_pin(view) != pin or _execution_pin(db, workspace, session, view) != execution:
        raise JournalConflict("Plan mode changed during admission. Submit the prompt again.")
    if pin is not None:
        _protect_plan_mode(db)


def _protect_plan_mode(db):
    # Pre-plan writers can open ordinary turns in the same journal. The admission fence
    # also applies to those writers, before they can send a model request.
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS protect_session_plan_v2 BEFORE INSERT ON events
        WHEN NEW.kind='turn.opened' AND EXISTS (
            SELECT 1 FROM streams AS turn
            JOIN streams AS plan ON plan.workspace=turn.workspace AND plan.parent=turn.parent
            JOIN events AS latest ON latest.stream=plan.id AND latest.seq=plan.tail
            WHERE turn.id=NEW.stream AND turn.category='coding' AND plan.category='session-plan'
              AND json_extract(latest.body,'$.state') IN ('drafting','review','changes_requested')
              AND (coalesce(json_extract(NEW.body,'$.version'), 0) NOT IN (21,22)
                   OR json_extract(NEW.body,'$.plan_policy.version') IS NOT 1
                   OR json_extract(NEW.body,'$.plan_policy.at') IS NOT latest.seq)
        )
        BEGIN SELECT RAISE(ABORT,'An active plan requires a recorded read-only turn'); END
    """)
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS protect_planning_effects_v2 BEFORE INSERT ON events
        WHEN NEW.kind IN ('effect.started', 'session_hook.started') AND EXISTS (
            SELECT 1 FROM events WHERE stream=NEW.stream AND seq=1 AND kind='turn.opened'
                                  AND json_extract(body,'$.version') IN (21,22)
        )
        BEGIN SELECT RAISE(ABORT,'Planning turns cannot start workspace effects'); END
    """)
    db.execute("DROP TRIGGER IF EXISTS protect_session_plan")
    db.execute("DROP TRIGGER IF EXISTS protect_planning_effects")


def _append(journal, db, workspace, session, view, kind, body):
    return journal.append_in_transaction(
        db, stream=view["id"], workspace=workspace, parent=session, category=_CATEGORY,
        expected_tail=view["at"], command=f"{kind}/{view['at'] + 1}", kind=kind, body=body,
    )


def change_plan(journal, workspace, session, action, *, revision=None, digest=None, feedback=None):
    from wairu.sessions.coding_receipts import pending_interactive_in

    with journal.transaction(write=True) as db:
        view = read_plan_in(db, workspace, session)
        if pending := pending_interactive_in(db, workspace, session, include_darwin=True):
            raise JournalConflict(f"Resume recorded turn {pending} before changing the plan")
        if action == "on":
            if plan_pin(view):
                return view
            _protect_plan_mode(db)
            _append(journal, db, workspace, session, view, "plan.entered", {"state": "drafting"})
        elif action == "off":
            if view["state"] == "inactive":
                return view
            if not plan_pin(view):
                raise JournalConflict("This plan was already accepted. Use /plan show to review it.")
            discarded = {key: view[key] for key in ("at", "state", "revision", "digest") if key in view}
            _append(journal, db, workspace, session, view, "plan.discarded", {
                "state": "inactive", "discarded": discarded,
            })
        elif action in {"accept", "revise"}:
            same = view.get("revision") == revision and view.get("digest") == digest
            state = "accepted" if action == "accept" else "changes_requested"
            if same and view["state"] == state and view.get("feedback") == feedback:
                return view
            if not same or view["state"] != "review":
                raise JournalConflict("Plan review requires the current revision and digest. Use /plan show.")
            if action == "revise" and (
                not feedback or len(feedback.encode()) > _MAX_FEEDBACK or _TERMINAL_CONTROL.search(feedback)
            ):
                raise ValueError("Describe the requested changes in up to 4 KiB of text")
            body = {"state": state, "revision": revision, "digest": digest}
            if action == "revise":
                body["feedback"] = feedback
            _append(journal, db, workspace, session, view, "plan.reviewed", body)
        else:
            raise ValueError("Unknown plan decision")
        return read_plan_in(db, workspace, session)


def planning_instruction(view):
    chunks = [
        "Plan mode is active for this turn. Use local reads to investigate. "
        "Publish the complete plan with submit_plan before asking the operator to review it. "
        "Workspace effects are disabled until acceptance at a subsequent turn boundary.",
        "When the operator's verifier check names are known, link them to observable acceptance criteria. "
        "Keep each criterion ID stable across revisions.",
    ]
    if view.get("markdown"):
        chunks.extend(("", "Previous proposal:", plan_document(view)))
    if feedback := view.get("feedback"):
        chunks.extend(("", "Operator's requested changes:", feedback))
    return "\n".join(chunks)


def _submitted_proposal(args, *, criteria_allowed):
    allowed = {"markdown", "criteria"} if criteria_allowed else {"markdown"}
    if set(args) <= allowed and isinstance(markdown := args.get("markdown"), str):
        if re.match(r"^# [^\r\n]+", markdown) and len(markdown.encode()) <= _MAX_PLAN and not _TERMINAL_CONTROL.search(markdown):
            return _proposal_payload(args)
    raise ValueError("Submit up to 16 KiB of Markdown beginning with a level-one heading")


def publish_council_plan_in(journal, db, workspace, session, view, *, markdown, source, plan_at):
    """Publish a memo-derived proposal under the same read-only plan fence."""
    from wairu.sessions.coding_receipts import pending_interactive_in

    payload = _submitted_proposal({"markdown": markdown}, criteria_allowed=False)
    payload = _proposal_payload({**payload, "council": source})
    digest = contract_digest(payload)
    if view.get("digest") == digest:
        return view
    if plan_at is None and view.get("revision"):
        raise JournalConflict("The session already has a plan. Inspect it before replacing it with --plan-at CURSOR.")
    if plan_at is not None and plan_at != view["at"]:
        raise JournalConflict("The session plan changed. Use /plan show to inspect the current plan.")
    if pending := pending_interactive_in(db, workspace, session, include_darwin=True):
        raise JournalConflict(f"Resume recorded turn {pending} before changing the plan")
    _protect_plan_mode(db)
    body = {"state": "review", "revision": view["at"] + 1, "digest": digest, **payload}
    _append(journal, db, workspace, session, view, "plan.proposed", body)
    return read_plan_in(db, workspace, session)


async def record_plan_proposal(receipts, step, call):
    from wairu.sessions.coding_receipts import pending_interactive_in
    from wairu.sessions.turn_cancellation import require_no_cancel

    payload = _submitted_proposal(call["arguments"], criteria_allowed=receipts.session_profile == CRITERIA_PLAN_TURN_VERSION)
    journal, workspace, session = receipts.journal, receipts.workspace, receipts.parent
    view = await asyncio.to_thread(read_plan, journal, workspace, session)
    if view.get("turn") == receipts.id:
        raise ValueError("This turn already published its plan. The operator can request changes.")
    if plan_pin(view) != receipts.opened.get("plan_policy"):
        raise JournalConflict("Plan mode changed before proposal publication")
    if "council" in view:
        payload["council"] = view["council"]
    revision = view["at"] + 1
    address = {"revision": revision, "digest": contract_digest(payload)}
    body = {
        "state": "review", **address, **payload,
        "turn": receipts.id, "step": step, "call_id": call["id"],
    }

    def publish(db):
        require_no_cancel(db, workspace, receipts.id, "plan.proposed")
        if pending_interactive_in(db, workspace, session) != receipts.id:
            raise JournalConflict("The planning turn no longer owns the session")
        _append(journal, db, workspace, session, view, "plan.proposed", body)

    result = {"tool_name": SUBMIT_PLAN.name, "call_id": call["id"], "success": True, "result": address}
    await receipts.add_call(
        "tool.result", step, call["id"], result=result, executed=True, pending=None, before_insert=publish,
    )
    return result


async def plan_command(journal, workspace, session, arguments):
    """The terminal and ACP use the same operator-only commands."""
    action, *parts = (arguments.strip() or "show").split(maxsplit=3)
    if action == "show" and not parts:
        return await asyncio.to_thread(read_plan, journal, workspace, session, diff=True)
    if action in {"on", "off"} and not parts:
        return await asyncio.to_thread(change_plan, journal, workspace, session, action)
    if (action, len(parts)) in {("accept", 2), ("revise", 3)}:
        revision, digest = parts[:2]
        if re.fullmatch(r"[1-9][0-9]{0,17}", revision) and re.fullmatch(r"[a-f0-9]{64}", digest):
            return await asyncio.to_thread(
                change_plan, journal, workspace, session, action,
                revision=int(revision), digest=digest, feedback=parts[2] if len(parts) == 3 else None,
            )
    raise ValueError("Use /plan show, /plan on, /plan off, /plan accept REVISION DIGEST or /plan revise REVISION DIGEST FEEDBACK")


def format_plan(view):
    labels = {
        "inactive": "Planning is off. Use /plan on to start.", "drafting": "Plan mode is active. Send the task to investigate.",
        "review": "Plan ready for review.", "accepted": "Plan accepted. Your next prompt can request implementation.",
        "changes_requested": "Changes recorded. Send a prompt to continue revising the plan.",
    }
    lines = [labels[view["state"]]]
    if discarded := view.get("discarded"):
        if revision := discarded.get("revision"):
            lines.append(f"Discarded plan revision {revision} · {discarded['digest']}")
        else:
            lines.append("Left plan mode before a proposal was saved.")
    if revision := view.get("revision"):
        digest = view["digest"]
        lines.append(f"Plan revision {revision} · {digest}")
        if view["state"] == "review":
            lines.extend((f"/plan accept {revision} {digest}", f"/plan revise {revision} {digest} FEEDBACK"))
    if view.get("markdown"):
        lines.extend(("", plan_document(view)))
    if feedback := view.get("feedback"):
        lines.extend(("", "Requested changes", feedback))
    if diff := view.get("diff"):
        lines.extend(("", "Changes from previous revision", diff))
    return "\n".join(lines)


def plan_address(view):
    fields = ("id", "at", "state", "revision", "digest", "criteria", "council", "discarded")
    return {key: view[key] for key in fields if key in view}
