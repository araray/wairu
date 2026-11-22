"""Inspect the verified local review tree in one journal snapshot."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_nested import (
    _batch_manifest,
    nested_parent_start,
    validate_nested_depth,
    validate_nested_limit,
)
from wairu.sessions.swarm_parent import coding_parent_start
from wairu.sessions.swarm_receipts import _nested_binding
from wairu.sessions.swarm_timeline import _batch_timeline, swarm_reader

SCHEMA = "wairu.swarm.tree.v1"


def _batch_node(db, receipt, manifest, parent):
    _nested_binding(manifest)
    rows = receipt.journal.replay_in(db, receipt.workspace, "swarm", receipt.id)
    count = len(manifest["items"])
    events, _ = _batch_timeline(rows, count, receipt.id)
    last = next(row for row in reversed(events) if row["kind"] in ("batch.opened", "batch.resumed", "batch.closed"))
    return {
        "batch_id": receipt.id, "generation": last["generation"], "state": last.get("outcome", "open"),
        "member_count": count, "through_sequence": events[-1]["sequence"], "parent": parent,
        "depth": (parent.get("depth", 1) if parent else 0),
    }


def _ordered_nodes(root, children):
    yield root
    for child in children[root["batch_id"]]:
        yield from _ordered_nodes(child, children)


def inspect_swarm_tree(journal, workspace, batch):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            selected = swarm_reader(journal, db, workspace, batch)
            manifest = _batch_manifest(db, selected, batch)
            if manifest is None:
                raise ValueError("Swarm has no recorded opening")
            root_id = (manifest.get("parent_effect") or {}).get("root_batch", batch)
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
            if len(nodes) != len(rows) + 1 or batch not in {node["batch_id"] for node in nodes}:
                raise ValueError("Recorded review tree has a missing ancestor")
            return {
                "schema": SCHEMA, "root_batch": root_id, "selected_batch": batch,
                "nested_limit": limit, "nested_used": used, "nested_depth": depth, "nodes": nodes,
            }
    except sqlite3.Error as exc:
        raise ValueError("Recorded swarm tree is unavailable in this workspace") from exc


def inspect_local_swarm_tree(batch):
    return inspect_swarm_tree(default_journal(), str(Path.cwd().resolve()), batch)


def inspect_swarm_tree_command(args):
    parts = args.split()
    if len(parts) != 1:
        raise ValueError("Usage: /swarm tree BATCH")
    return inspect_local_swarm_tree(parts[0])


def swarm_tree_title(report):
    title = f"Swarm tree · {len(report['nodes'])} batches"
    if report["nested_limit"]:
        title += f" · {report['nested_used']}/{report['nested_limit']} nested reviewers"
    return title


def format_swarm_tree_row(report, node):
    indent = "  " * node["depth"]
    selected = " · selected" if node["batch_id"] == report["selected_batch"] else ""
    short = node["batch_id"][:8]
    heading = f"Depth {node['depth']} · {short} · {node['state'].replace('_', ' ')} · generation {node['generation']}{selected}"
    count = node["member_count"]
    lines = [
        indent + heading,
        f"  Batch {node['batch_id']}",
        f"  {count} {'reviewer' if count == 1 else 'reviewers'} · journal through #{node['through_sequence']}",
    ]
    if parent := node["parent"]:
        lines.extend((
            f"  Parent {parent.get('parent_batch', parent['root_batch'])} · member {parent['member']}",
            f"  Worker turn {parent['turn_id']} · effect #{parent['start_sequence']}",
        ))
    return "\n".join(lines)


def format_swarm_tree(report):
    return "\n".join((swarm_tree_title(report), *(format_swarm_tree_row(report, node) for node in report["nodes"])))
