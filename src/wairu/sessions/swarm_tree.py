"""Inspect the verified local review tree in one journal snapshot."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_completed_members import retained_member_positions_in
from wairu.sessions.swarm_continuations import continuation_records
from wairu.sessions.swarm_control import member_stops_in
from wairu.sessions.swarm_nested import (
    _batch_manifest,
    nested_parent_start,
    validate_nested_depth,
    validate_nested_limit,
)
from wairu.sessions.swarm_parent import coding_parent_start
from wairu.sessions.swarm_peer_groups import peer_tree
from wairu.sessions.swarm_peer_wakes import _actor, _provenance
from wairu.sessions.swarm_receipts import _nested_binding
from wairu.sessions.swarm_timeline import _batch_timeline, swarm_reader
from wairu.sessions.swarm_wake import has_wakes, recorded_wake_source
from wairu.sessions.swarm_wake_history import MAX_SEQUENCE, _delivery

SCHEMA = "wairu.swarm.tree.v1"
WAKE_PAGE_SIZE = 24


def _batch_node(db, receipt, manifest, parent):
    _nested_binding(manifest)
    rows = receipt.journal.replay_in(db, receipt.workspace, "swarm", receipt.id)
    count = len(manifest["items"])
    events, _ = _batch_timeline(rows, manifest, receipt.id)
    last = next(row for row in reversed(events) if row["kind"] in ("batch.opened", "batch.resumed", "batch.closed"))
    state = last.get("outcome", "open")
    generation, cursor = last["generation"], events[-1]["sequence"]
    retained = []
    if state == "open":
        saved = retained_member_positions_in(db, receipt.id, generation, cursor)
        if saved:
            stops = member_stops_in(db, receipt.workspace, receipt.id)
            retained = sorted(ordinal for ordinal in saved if (generation, ordinal) not in stops)
    return {
        "batch_id": receipt.id, "generation": generation, "state": state,
        "member_count": count, "through_sequence": cursor, "parent": parent,
        "depth": (parent.get("depth", 1) if parent else 0),
        **({"retained_members": retained} if retained else {}),
    }


def _ordered_nodes(root, children):
    yield root
    for child in children[root["batch_id"]]:
        yield from _ordered_nodes(child, children)


def _native_root(manifest):
    ancestry = manifest.get("wake_ancestry") or {}
    return ancestry["root_batch"] if ancestry.get("native_group") else None


def _native_wake(db, receipt, opening, root):
    wake = recorded_wake_source(db, receipt, opening)
    actor = _actor(db, wake["sequence"])
    parked = f"{wake['source']}/{wake['member']}"
    [source] = continuation_records(opening)
    edge = db.execute(
        """SELECT 1 FROM swarm_continuations WHERE source=? AND member=?
           AND destination=? AND position=1 AND agent=?""",
        (wake["source"], wake["member"], receipt.id, wake["worker"]),
    ).fetchone()
    seal = db.execute(
        "SELECT digest FROM events WHERE stream=? AND kind='member.result' AND command=?",
        (wake["source"], f"{wake['generation']}:result-{wake['member']}"),
    ).fetchone()
    if (actor is None or opening.get("peer_group") != actor["group_id"]
            or (source["source_id"], source["agent_id"], source["generation"]) != (parked, wake["worker"], wake["generation"])
            or not edge or seal is None or seal["digest"] != wake["seal"]
            or any(_batch_manifest(db, receipt, batch) is None or peer_tree(db, batch, actor["group_id"]) != root
                   for batch in (wake["source"], actor["sender_batch"]))):
        raise ValueError("The recorded peer wake differs from its approved tree or source")
    inbox = db.execute(
        """SELECT 1 FROM swarm_messages m JOIN swarm_cross_peer_messages p ON p.message=m.seq
           WHERE m.seq=? AND m.batch=? AND m.member=1 AND m.origin=1 AND p.invocation=?
           AND p.group_id=? AND p.sender_worker=? AND p.sender_batch=? AND p.sender_member=?
           AND p.sender_generation=? AND p.recipient_worker=?""",
        (wake["message"], receipt.id, actor["invocation"], actor["group_id"], actor["sender"], actor["sender_batch"],
         actor["sender_member"], actor["sender_generation"], wake["worker"]),
    ).fetchone()
    if inbox is None:
        raise ValueError("The peer wake inbox differs from the admitted sender receipt")
    return {
        "id": wake["id"], "sequence": wake["sequence"], "parked": parked,
        "source_generation": wake["generation"], "worker_id": wake["worker"],
        "message_sequence": wake["message"], "delivery": _delivery(db, wake), **_provenance(actor),
    }


def _wake_rows(db, receipt, *, before, limit=None):
    if not has_wakes(db):
        return []
    return db.execute(
        """SELECT s.id,e.body,w.sequence FROM events e JOIN streams s ON s.id=e.stream
           JOIN swarm_wakes w ON w.destination=s.id AND w.id=json_extract(e.body,'$.wake_request')
           WHERE s.workspace=? AND s.parent=? AND s.category='swarm' AND e.seq=1 AND e.kind='batch.opened'
             AND json_extract(e.body,'$.wake_ancestry.root_batch')=?
             AND json_type(e.body,'$.wake_ancestry.native_group')='text' AND w.sequence<=?
           ORDER BY w.sequence DESC LIMIT ?""",
        (receipt.workspace, receipt.parent, receipt.id, MAX_SEQUENCE if before is None else before - 1,
         WAKE_PAGE_SIZE + 1 if limit is None else limit),
    ).fetchall()


def _wake_node(db, root, row, *, proof=None):
    receipt = swarm_reader(root.journal, db, root.workspace, row["id"])
    opening = json.loads(row["body"])
    node = _batch_node(db, receipt, opening, None)
    node.update(depth=opening["wake_ancestry"]["depth"], wake=proof or _native_wake(db, receipt, opening, root.id))
    return node


def _wake_page(db, root, selected, opening, before):
    anchor = _native_wake(db, selected, opening, root.id) if _native_root(opening) else None
    include_selected = before is None and anchor is not None
    rows = _wake_rows(db, root, before=before)
    if include_selected and selected.id not in {row["id"] for row in rows[:WAKE_PAGE_SIZE]}:
        before = anchor["sequence"] + 1
        rows = _wake_rows(db, root, before=before)
    nodes = [_wake_node(db, root, row, proof=anchor if row["id"] == selected.id else None)
             for row in reversed(rows[:WAKE_PAGE_SIZE])]
    if include_selected and selected.id not in {node["batch_id"] for node in nodes}:
        raise ValueError("The selected peer wake is unavailable in this tree")
    next_before = rows[WAKE_PAGE_SIZE - 1]["sequence"] if len(rows) > WAKE_PAGE_SIZE else None
    return nodes, {"before": before, "next_before": next_before}


def swarm_tree_in(db, journal, workspace, batch, *, before=None, all_wakes=False):
    """Resolve the root, original delegations and recorded wake admissions in a caller-owned snapshot."""
    selected = swarm_reader(journal, db, workspace, batch)
    manifest = _batch_manifest(db, selected, batch)
    if manifest is None:
        raise ValueError("Swarm has no recorded opening")
    root_id = _native_root(manifest) or (manifest.get("parent_effect") or {}).get("root_batch", batch)
    root = swarm_reader(journal, db, workspace, root_id)
    root_manifest = _batch_manifest(db, root, root_id)
    if (root.parent != selected.parent or root_manifest is None
            or (root_manifest.get("parent_effect") or {}).get("root_batch")):
        raise ValueError("The recorded swarm root is unavailable")
    limit = root_manifest.get("nested_reviewers")
    depth = (validate_nested_depth(root_manifest.get("nested_depth", 1)) if limit is not None else 0)
    limit = validate_nested_limit(limit) if limit is not None else 0
    if limit:
        coding_parent_start(db, root, root_manifest["parent_effect"], opened=root_manifest)
    rows = db.execute(
        """SELECT s.id, e.body FROM events e JOIN streams s ON s.id=e.stream
           WHERE e.kind='batch.opened' AND e.seq=1 AND s.workspace=? AND s.parent=? AND s.category='swarm'
             AND json_extract(e.body,'$.parent_effect.root_batch')=?
           ORDER BY e.rowid LIMIT ?""",
        (workspace, root.parent, root_id, limit + 1),
    ).fetchall()
    children = defaultdict(list)
    used = 0
    for row in rows:
        child = swarm_reader(journal, db, workspace, row["id"])
        opening = json.loads(row["body"])
        parent = nested_parent_start(db, child, opening["parent_effect"])
        node = _batch_node(db, child, opening, parent)
        used += node["member_count"]
        children[parent.get("parent_batch", root_id)].append(node)
    if used > limit:
        raise ValueError("Recorded review tree exceeds its root allowance")
    nodes = list(_ordered_nodes(_batch_node(db, root, root_manifest, None), children))
    if len(nodes) != len(rows) + 1 or (not _native_root(manifest) and batch not in {node["batch_id"] for node in nodes}):
        raise ValueError("Recorded review tree has a missing ancestor")
    if all_wakes:
        nodes.extend(_wake_node(db, root, row) for row in reversed(_wake_rows(db, root, before=None, limit=-1)))
        wake_page = {"before": None, "next_before": None}
    else:
        wakes, wake_page = _wake_page(db, root, selected, manifest, before)
        nodes.extend(wakes)
    focus = batch if batch in {node["batch_id"] for node in nodes} else root_id
    if all_wakes and focus != batch:
        raise ValueError("The selected peer wake is unavailable in this tree")
    return {
        "schema": SCHEMA, "root_batch": root_id, "selected_batch": focus,
        "nested_limit": limit, "nested_used": used, "nested_depth": depth, "nodes": nodes,
        "wake_page": wake_page,
    }


def inspect_swarm_tree(journal, workspace, batch, *, before=None):
    if before is not None and (type(before) is not int or not 1 <= before <= MAX_SEQUENCE):
        raise ValueError("Invalid peer wake cursor")
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return swarm_tree_in(db, journal, workspace, batch, before=before)
    except sqlite3.Error as exc:
        raise ValueError("Recorded swarm tree is unavailable in this workspace") from exc


def inspect_local_swarm_tree(batch, *, before=None):
    return inspect_swarm_tree(default_journal(), str(Path.cwd().resolve()), batch, before=before)


def inspect_swarm_tree_command(args):
    parts = args.split()
    if len(parts) == 1:
        return inspect_local_swarm_tree(parts[0])
    if len(parts) == 3 and parts[1] == "--before" and parts[2].isascii() and parts[2].isdecimal():
        return inspect_local_swarm_tree(parts[0], before=int(parts[2]))
    raise ValueError("Usage: /swarm tree BATCH [--before SEQUENCE]")


def swarm_tree_title(report):
    title = f"Swarm tree · {len(report['nodes'])} batches"
    if report["nested_limit"]:
        title += f" · {report['nested_used']}/{report['nested_limit']} nested reviewers"
    return title


def format_swarm_tree_row(report, node):
    indent = "  " * node["depth"]
    selected = " · selected" if node["batch_id"] == report["selected_batch"] else ""
    short = node["batch_id"][:8]
    kind = "Peer wake" if "wake" in node else "Depth " + str(node["depth"])
    heading = f"{kind} · {short} · {node['state'].replace('_', ' ')} · generation {node['generation']}{selected}"
    count = node["member_count"]
    lines = [
        indent + heading,
        f"  Batch {node['batch_id']}",
        f"  {count} {'reviewer' if count == 1 else 'reviewers'} · journal through #{node['through_sequence']}",
    ]
    if retained := node.get("retained_members"):
        members = ", ".join(map(str, retained))
        lines.append(f"  Saved results awaiting publication · {'member' if len(retained) == 1 else 'members'} {members}")
    if parent := node["parent"]:
        lines.extend((
            f"  Parent {parent.get('parent_batch', parent['root_batch'])} · member {parent['member']}",
            f"  Worker turn {parent['turn_id']} · effect #{parent['start_sequence']}",
        ))
    if wake := node.get("wake"):
        sender = wake["sender"]
        lines.extend((
            f"  Reviewer {wake['worker_id']} · review depth {node['depth']}",
            f"  Parked at {wake['parked']} · generation {wake['source_generation']}",
            f"  Peer {sender['batch_id']}/{sender['member']} · generation {sender['generation']}",
            f"  Request {wake['id']} · inbox #{wake['message_sequence']} · {wake['delivery']['state'].replace('_', ' ')}",
        ))
    return "\n".join(lines)


def format_swarm_tree(report):
    lines = [swarm_tree_title(report), *(format_swarm_tree_row(report, node) for node in report["nodes"])]
    if cursor := report.get("wake_page", {}).get("next_before"):
        lines.append(f"Older activations · wairu swarm tree {report['root_batch']} --before {cursor} --text")
    return "\n".join(lines)
