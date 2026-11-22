"""Read scoped wake and delivery receipts without projecting instruction text."""

from wairu.sessions.swarm_peer_wakes import actor_receipt
from wairu.sessions.swarm_wake import has_wakes

WAKE_HISTORY_SCHEMA = "wairu.swarm.wakes.v1"
PAGE_SIZE = 12
MAX_SEQUENCE = 2**63 - 1


def _delivery(db, row):
    message = db.execute(
        "SELECT 1 FROM swarm_messages WHERE seq=? AND batch=? AND member=1 AND origin=1",
        (row["message"], row["destination"]),
    ).fetchone()
    if message is None:
        return {"state": "unavailable"}
    latest = db.execute(
        """SELECT generation, delivered, json_extract(checkpoint,'$.budget_denied') AS budget_denied
           FROM swarm_deliveries WHERE message=? ORDER BY generation DESC LIMIT 1""",
        (row["message"],),
    ).fetchone()
    if latest is None:
        return {"state": "queued"}
    confirmed = db.execute(
        """SELECT MAX(generation) FROM swarm_deliveries
           WHERE message=? AND delivered=1 AND NOT coalesce(json_extract(checkpoint,'$.budget_denied'),0)""",
        (row["message"],),
    ).fetchone()[0]
    latest_state = "budget_denied" if latest["budget_denied"] else (
        "delivered" if latest["delivered"] else "unconfirmed"
    )
    return {
        "state": "delivered" if confirmed is not None else latest_state,
        "confirmed_generation": confirmed,
        "latest": {"generation": latest["generation"], "state": latest_state},
    }


def read_batch_wakes(journal, workspace, batch, *, before=None):
    """Order related receipts newest first in one read transaction."""
    if before is not None and (type(before) is not int or not 1 <= before <= MAX_SEQUENCE):
        raise ValueError("Invalid wake history cursor")
    with journal.transaction() as db:
        db.execute("BEGIN")
        scope = db.execute(
            "SELECT parent FROM streams WHERE workspace=? AND category='swarm' AND id=?",
            (workspace, batch),
        ).fetchone()
        if scope is None:
            raise ValueError("Unknown swarm in this workspace")
        history = {"schema": WAKE_HISTORY_SCHEMA, "batch_id": batch, "entries": [], "next_before": None}
        if not has_wakes(db):
            return history
        peers = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='swarm_peer_wakes'"
        ).fetchone()
        peer_join = "LEFT JOIN swarm_peer_wakes p ON p.wake=w.sequence" if peers else ""
        sender_filter = "OR p.sender_batch=?" if peers else ""
        rows = db.execute(
            f"""SELECT w.sequence,w.id,w.worker,w.source,w.member,w.generation,w.destination,w.message,
                       w.detail IS NOT NULL AS blocked
                FROM swarm_wakes w {peer_join}
                WHERE w.workspace=? AND w.parent=? AND w.sequence<=?
                  AND (w.source=? OR w.destination=? {sender_filter})
                ORDER BY w.sequence DESC LIMIT ?""",
            (workspace, scope["parent"], MAX_SEQUENCE if before is None else before - 1,
             batch, batch, *([batch] if peers else []), PAGE_SIZE + 1),
        ).fetchall()
        for row in rows[:PAGE_SIZE]:
            actor = actor_receipt(db, row["sequence"])
            direction = []
            if actor and actor["sender"]["batch_id"] == batch:
                direction.append("sender")
            if row["source"] == batch:
                direction.append("parked")
            if row["destination"] == batch:
                direction.append("activated")
            history["entries"].append({
                "id": row["id"], "sequence": row["sequence"], "direction": direction,
                "source": {"batch_id": row["source"], "member": row["member"],
                           "generation": row["generation"], "worker_id": row["worker"]},
                "state": "admitted" if row["destination"] else "blocked" if row["blocked"] else "queued",
                **actor,
                **({"destination": row["destination"], "message_sequence": row["message"],
                    "delivery": _delivery(db, row)} if row["destination"] else {}),
            })
        if len(rows) > PAGE_SIZE:
            history["next_before"] = rows[PAGE_SIZE - 1]["sequence"]
        return history


def format_batch_wakes(history):
    if not history["entries"]:
        return "No wake requests for this batch."
    lines = []
    for row in history["entries"]:
        source = row["source"]
        lines.append(f"Wake #{row['sequence']} · {row['state']} · {', '.join(row['direction'])}")
        lines.append(f"Request {row['id']}")
        if sender := row.get("sender"):
            lines.append(f"Peer {sender['batch_id']}/{sender['member']} · generation {sender['generation']}")
            if sender["worker_id"] != f"{sender['batch_id']}/{sender['member']}":
                lines.append(f"Sender identity {sender['worker_id']}")
            lines.append(f"Grant {row['grant_id']}")
        else:
            lines.append("Operator request")
        lines.append(f"Parked {source['batch_id']}/{source['member']} · generation {source['generation']}")
        if source["worker_id"] != f"{source['batch_id']}/{source['member']}":
            lines.append(f"Target identity {source['worker_id']}")
        if destination := row.get("destination"):
            delivery = row["delivery"]
            lines.append(f"Activated {destination} · inbox #{row['message_sequence']}")
            lines.append(f"Delivery {delivery['state'].replace('_', ' ')}")
            if latest := delivery.get("latest"):
                lines.append(f"Latest generation {latest['generation']} · {latest['state'].replace('_', ' ')}")
            if delivery.get("confirmed_generation") is not None:
                lines.append(f"Confirmed in generation {delivery['confirmed_generation']}")
        lines.append("")
    return "\n".join(lines).rstrip()
