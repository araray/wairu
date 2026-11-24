"""Inspect and control recorded swarms from the ACP session that authorized them."""

import re
from collections import Counter
from uuid import uuid4

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_parent import coding_swarm_effects, recorded_swarm_tail
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import needs_replay_authority, parse_retry_options, retry_candidate

SWARM_CONTROL_METHODS = {"wairu/swarm/stop": "stop", "wairu/swarm/steer": "steer"}

TERMINAL_SWARM_ACTIONS = {
    "accept", "activate", "address", "board", "broadcast", "help", "lineage", "off",
    "on", "presets", "resume", "revoke-peer-group", "revoke-peer-wake", "revoke-peers",
    "roles", "steer-worker", "timeline", "tree", "wake-worker",
}
_BATCH_ID = re.compile(r"[a-f0-9]{32}")


def read_swarm_progress(journal, workspace, parent, effect, *, after=None):
    """Project only admitted batches, and skip unchanged journals during live reads."""
    if recorded_swarm_tail(journal, workspace, parent, effect, after=after) is None:
        return None
    roster = read_swarm(journal, workspace, effect["batch"])
    return {
        **{key: roster[key] for key in ("batch_id", "generation", "state", "through_seq")},
        "members": [
            {
                "ordinal": member["ordinal"], "state": member["state"],
                "generation": member.get("generation", 1),
                "item": "".join(char if char.isprintable() else " " for char in member["item"][:160]),
                "dispatch_unconfirmed": retry_candidate(member) and needs_replay_authority(member),
            }
            for member in roster["members"]
        ],
    }


def swarm_coordinator_present(journal, workspace, parent, batch):
    return batch["state"] == "open" and JournalWriter(
        journal, workspace, parent, "swarm", batch["batch_id"],
    ).claimed()


def inspect_turn_swarms(receipts, *, batch=None, pending=False):
    view = {"turn_id": receipts.id, "batches": []}
    for effect in coding_swarm_effects(receipts, pending=pending):
        if batch is not None and effect["batch"] != batch:
            continue
        snapshot = read_swarm_progress(
            receipts.journal, receipts.workspace, receipts.opened["llmcore_session_id"], effect,
        )
        if snapshot is not None:
            view["batches"].append(snapshot)
    if batch is not None and not view["batches"]:
        raise ValueError("No matching swarm admitted by this recorded turn")
    return view


def _session_swarm_turn(journal, workspace, session, turn_id, batch):
    if batch is not None:
        events = journal.events(workspace, "swarm", batch, limit=1)
        if not events or events[0]["kind"] != "batch.opened":
            raise ValueError("Unknown swarm for this editor session")
        turn_id = (events[0]["body"].get("parent_effect") or {}).get("turn")
        if not turn_id:
            raise ValueError("Unknown swarm for this editor session")
    if not turn_id:
        return None
    receipts = CodingReceipts(journal, workspace, turn_id, parent=session)
    receipts.load()
    if receipts.opened.get("parent_session") != session:
        raise ValueError("Unknown swarm for this editor session")
    return receipts


def inspect_session_swarms(journal, workspace, session, turn_id, batch):
    receipts = _session_swarm_turn(journal, workspace, session, turn_id, batch)
    if receipts is None:
        return {"turn_id": None, "batches": []}
    return inspect_turn_swarms(receipts, batch=batch)


def inspect_session_swarm_usage(journal, workspace, session, batch, **options):
    from wairu.sessions.swarm_usage import read_swarm_usage

    inspect_session_swarms(journal, workspace, session, None, batch)
    return read_swarm_usage(journal, workspace, batch, **options)


def control_member(journal, workspace, session, action, target):
    batch, ordinal, generation = target["batchId"], target["ordinal"], target["generation"]
    if not isinstance(batch, str) or not _BATCH_ID.fullmatch(batch):
        raise ValueError("Use the swarm batch ID shown in the worker row")
    if type(ordinal) is not int or not 1 <= ordinal <= 128 or type(generation) is not int or generation < 1:
        raise ValueError("Use the worker ordinal and positive generation shown in the worker row")
    receipts = _session_swarm_turn(journal, workspace, session, None, batch)
    effect = next((effect for effect in coding_swarm_effects(receipts) if effect["batch"] == batch), None)
    parent = receipts.opened["llmcore_session_id"]
    if effect is None or recorded_swarm_tail(journal, workspace, parent, effect) is None:
        raise ValueError("Unknown swarm for this editor session")

    result = {"batchId": batch, "ordinal": ordinal, "generation": generation}
    if action == "stop":
        receipt = request_member_stop(journal, workspace, batch, ordinal, generation)
        return {**result, "requestedAt": receipt["requested_at"]}
    receipt = submit_message(journal, workspace, parent, batch, ordinal, generation, target["messageId"], target["text"])
    return {**result, "messageId": receipt["message_id"], "sequence": receipt["sequence"]}


def parse_member_control(action, raw_args):
    if action == "steer":
        position, *text = re.split(r"\s+--\s+", raw_args, maxsplit=1)
        if not text or not text[0].strip():
            raise ValueError("Use /swarm steer BATCH --member N --generation G -- TEXT")
    else:
        position, text = raw_args, []
    tokens = position.split()
    if not tokens or not _BATCH_ID.fullmatch(tokens[0]):
        raise ValueError("Use the swarm batch ID shown in the worker row")
    options = parse_retry_options(tokens[1:])
    if set(options) != {"members", "generation"} or len(options["members"]) != 1:
        raise ValueError("Specify one --member N and its --generation G")
    target = {"batchId": tokens[0], "ordinal": options["members"][0], "generation": options["generation"]}
    if text:
        target.update(messageId=uuid4().hex, text=text[0])
    return target


def format_swarm_status(view):
    if view.get("unavailable"):
        return "The recorded swarm status could not be verified."
    if not view["batches"]:
        return "No admitted swarm in the latest recorded turn."
    lines = []
    for batch in view["batches"]:
        states = Counter(member["state"] for member in batch["members"])
        counts = ", ".join(f"{count} {state.replace('_', ' ')}" for state, count in sorted(states.items()))
        lines.append(f"Swarm {batch['batch_id']} · generation {batch['generation']} · {batch['state']} · {counts}")
        lines.extend(
            f"  {member['ordinal']} · {member['state'].replace('_', ' ')} · {member['item']}"
            for member in batch["members"]
        )
        if ordinals := [str(member["ordinal"]) for member in batch["members"] if member["dispatch_unconfirmed"]]:
            lines.append(f"Unconfirmed dispatch for members {', '.join(ordinals)}.")
    return "\n".join(lines)


def format_swarm_recovery(view, detail):
    lines = [detail, format_swarm_status(view)]
    for batch in view["batches"]:
        lines.append(f"Recover with `/swarm recover {batch['batch_id']} --generation {batch['generation']}`.")
    if any(member["dispatch_unconfirmed"] for batch in view["batches"] for member in batch["members"]):
        lines.append("Use `--retry-unknown` to authorize resending an unconfirmed worker request.")
    return "\n".join(lines)
