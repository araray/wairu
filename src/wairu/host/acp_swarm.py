"""Read recorded swarm state for the ACP session that authorized it."""

from collections import Counter

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.swarm_parent import coding_swarm_effects, recorded_swarm_result
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import needs_replay_authority, retry_candidate

TERMINAL_SWARM_ACTIONS = {
    "accept", "activate", "address", "board", "broadcast", "help", "lineage", "off",
    "on", "presets", "resume", "revoke-peer-group", "revoke-peer-wake", "revoke-peers",
    "roles", "steer", "steer-worker", "stop", "timeline", "tree", "wake-worker",
}


def inspect_turn_swarms(receipts, *, batch=None, pending=False):
    view = {"turn_id": receipts.id, "batches": []}
    for effect in coding_swarm_effects(receipts, pending=pending):
        batch_id = effect["batch"]
        if batch is not None and batch_id != batch:
            continue
        admitted, _ = recorded_swarm_result(
            receipts.journal, receipts.workspace, receipts.opened["llmcore_session_id"], effect,
        )
        if not admitted:
            continue
        roster = read_swarm(receipts.journal, receipts.workspace, batch_id)
        members = [
            {
                "ordinal": member["ordinal"], "state": member["state"],
                "item": "".join(char if char.isprintable() else " " for char in member["item"][:160]),
                "dispatch_unconfirmed": retry_candidate(member) and needs_replay_authority(member),
            }
            for member in roster["members"]
        ]
        view["batches"].append({
            **{key: roster[key] for key in ("batch_id", "generation", "state", "through_seq")},
            "members": members,
        })
    if batch is not None and not view["batches"]:
        raise ValueError("No matching swarm admitted by this recorded turn")
    return view


def inspect_session_swarms(journal, workspace, session, turn_id, batch):
    if batch is not None:
        events = journal.events(workspace, "swarm", batch, limit=1)
        if not events or events[0]["kind"] != "batch.opened":
            raise ValueError("Unknown swarm for this editor session")
        turn_id = (events[0]["body"].get("parent_effect") or {}).get("turn")
        if not turn_id:
            raise ValueError("Unknown swarm for this editor session")
    if not turn_id:
        return {"turn_id": None, "batches": []}
    receipts = CodingReceipts(journal, workspace, turn_id, parent=session)
    receipts.load()
    if receipts.opened.get("parent_session") != session:
        raise ValueError("Unknown swarm for this editor session")
    return inspect_turn_swarms(receipts, batch=batch)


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
