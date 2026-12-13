"""Receipt and authority shared by coding turns and their native program workflows."""

import json
import re
from uuid import UUID, uuid5

from wairu.sessions.journal import JournalConflict, contract_digest
from wairu.sessions.pool_input import coding_opening_version
from wairu.sessions.turn_cancellation import cancellation_requested_in

PROGRAM_TOOL = "run_program"
PROGRAM_TURN_VERSION = 18
HEADLESS_PROGRAM_TURN_VERSION = 19
ACP_PROGRAM_TURN_VERSION = 20
PROGRAM_WORKFLOW_VERSION = 13
ACP_PROGRAM_WORKFLOW_VERSION = 14
ACP_VERSIONED_PROGRAM_WORKFLOW_VERSION = 15
VERSIONED_PROGRAM_EDITOR = "versioned"
PROGRAM_EDITOR_MODES = ("buffer", "handoff", VERSIONED_PROGRAM_EDITOR)
EXIT_PROGRAM_APPROVAL_REQUIRED = 5
_ID = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
PROGRAM_TOOLS = frozenset({"files.patch_file", "files.read_file_lines"})


def _valid(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def valid_profile(profile):
    if not isinstance(profile, dict) or profile.keys() != {"host_sha256", "runtime", "bindings"}:
        return False
    runtime, bindings = profile["runtime"], profile["bindings"]
    pins = {"policy_sha256", "launcher_sha256", "interpreter_sha256", "loader_sha256"}
    return (
        _valid(_DIGEST, profile["host_sha256"]) and isinstance(runtime, dict)
        and runtime.keys() == {"profile"} | pins and runtime["profile"] == "linux-bwrap-cpython-v1"
        and all(_valid(_DIGEST, runtime[key]) for key in pins)
        and isinstance(bindings, list) and bool(bindings)
        and all(type(tool) is str and tool in PROGRAM_TOOLS for tool in bindings)
        and bindings == sorted(set(bindings))
    )


def owner_scope(turn_id, step, call):
    return {
        "turn": turn_id, "step": step, "call_id": call["id"],
        "arguments_sha256": contract_digest(call["arguments"]),
    }


def valid_owner(owner):
    return (
        isinstance(owner, dict) and owner.keys() == {"turn", "step", "call_id", "arguments_sha256"}
        and _valid(_ID, owner["turn"]) and type(owner["step"]) is int and owner["step"] >= 0
        and isinstance(owner["call_id"], str) and bool(owner["call_id"])
        and _valid(_DIGEST, owner["arguments_sha256"])
    )


def program_id(owner):
    return uuid5(UUID(owner["turn"]), f"program/{owner['step']}/{owner['call_id']}").hex


def program_effect(owner, plan_sha256):
    return {"workflow": program_id(owner), "owner": owner, "plan_sha256": plan_sha256}


def program_editor_mode(opening):
    if opening.get("task_profile_version", coding_opening_version(opening)) == ACP_PROGRAM_TURN_VERSION:
        return "handoff" if opening.get("editor_edit_handoff") else "buffer"
    return None


def program_editor_authority(mode):
    return "handoff" if mode == VERSIONED_PROGRAM_EDITOR else mode


def valid_effect(effect, owner):
    return (
        isinstance(effect, dict) and _valid(_DIGEST, effect.get("plan_sha256"))
        and effect == program_effect(owner, effect["plan_sha256"])
    )


def require_live_program(db, workspace, workflow, plan):
    """Check the exact live parent in the same transaction as child admission."""
    owner = plan["program_owner"]
    turn = owner["turn"]
    effect = program_effect(owner, plan["sha256"])
    key = f"{owner['step']}/{owner['call_id']}"
    row = db.execute(
        """SELECT e.body, opened.body AS opening
           FROM streams s JOIN events e ON e.stream=s.id
           JOIN events opened ON opened.stream=s.id AND opened.seq=1 AND opened.kind='turn.opened'
           WHERE s.workspace=? AND s.category='coding' AND s.id=?
             AND e.kind='effect.started' AND e.command=?
             AND NOT EXISTS (
               SELECT 1 FROM events f WHERE f.stream=s.id
                 AND (f.kind IN ('turn.closed','turn.cancelled','archive.requested','turn.archived')
                      OR f.command=?)
             )""",
        (workspace, turn, f"effect.started/{key}", f"tool.result/{key}"),
    ).fetchone()
    if (
        workflow != effect["workflow"] or row is None
        or json.loads(row["body"]).get("proof") != {"program": effect}
        or program_editor_mode(json.loads(row["opening"])) != program_editor_authority(plan.get("program_editor"))
        or cancellation_requested_in(db, workspace, turn)
    ):
        raise JournalConflict("The owning coding turn can no longer admit program calls")
