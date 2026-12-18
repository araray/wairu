"""Bound live search projections to original hits and dependency receipts."""

from dataclasses import dataclass, field

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.saved_search_reads import verified_search_excerpts
from wairu.sessions.search_source_retirement import native_workspace_search
from wairu.sessions.swarm_source_retirement import _object


@dataclass
class LiveSearchUpdate:
    sources: dict = field(default_factory=dict)
    markers: dict = field(default_factory=dict)
    edges: dict = field(default_factory=dict)
    positions: list = field(default_factory=list)
    hits: dict = field(default_factory=dict)
    current: set = field(default_factory=set)

    def apply(self, report):
        rows = list(report["results"])
        for rank, marker in self.markers.items():
            rows[rank - 1] = marker
        for rank, edges in self.edges.items():
            row = rows[rank - 1]
            if isinstance(row, dict) and isinstance(released := row.get("relationships"), list):
                rows[rank - 1] = {**row, "relationships": [edge for edge in released if edge not in edges],
                                  "dependency_evidence_superseded": True, "repeat_search": True}
        return {**report, "results": rows, "repeat_search": True}

    def quote(self, quote, envelope):
        report = _object(quote.get("text"))
        if isinstance(rows := report.get("results"), list) and len(rows) >= max(self.hits):
            return {**envelope, "text": json_line(self.apply(report))}
        cursors = []
        for rank, hit in self.hits.items():
            if marker := self.markers.get(rank):
                item = marker
            elif rank in self.current:
                item = {"file_path": hit["file_path"], "next_read": hit["next_read"]}
                if rank in self.edges:
                    item["dependency_evidence_superseded"] = True
            else:
                continue
            cursors.append({"rank": rank, **item})
        return {**envelope, "search_evidence_superseded": True, "repeat_search": True, "search_results": cursors}


def observe_live_search(checks, report, released):
    hits = dict(verified_search_excerpts(report, checks.root))
    return observe_verified_search(checks, hits, report.get("source_root", "."), released=released["results"])


def observe_verified_search(checks, hits, source_root, *, released=None):
    """Check admitted hits even if a recorded engine retained only their coordinates."""
    update = LiveSearchUpdate(hits=hits)
    for rank, hit in update.hits.items():
        path = hit["file_path"]
        observed = checks.revision("search_code", path)
        if observed == "unavailable":
            continue
        if observed != hit["file_revision"]:
            update.sources[path] = observed
            marker = {"file_path": path, "status": "superseded", "source_revision_superseded": True}
            if observed == "missing":
                marker["source_state"] = "missing"
            else:
                marker["read_current"] = {"path": str(checks.root / path), "expected_revision": observed}
            if hit.get("relationships"):
                marker["repeat_search"] = True
            update.markers[rank] = marker
            continue
        update.current.add(rank)
        row = hit if released is None else released[rank - 1]
        if not isinstance(row, dict) or not isinstance(edges := row.get("relationships"), list):
            continue
        for position, edge in enumerate(hit.get("relationships", ()), 1):
            if edge in edges and checks.edge_state(edge, path, source_root) in ("changed", "missing"):
                update.positions.append([rank, position])
                update.edges.setdefault(rank, []).append(edge)
    return update if update.sources or update.positions else None


def valid_live_search_edges(record, turn, step):
    if not isinstance(record, dict) or not record:
        return False
    results = {str(turn.result_sequences[key]): value["result"]["result"] for key, value in turn.results.items()
               if value["step"] < step and native_workspace_search(value)}
    for sequence, positions in record.items():
        if sequence not in results or not isinstance(positions, list) or not positions:
            return False
        hits = dict(verified_search_excerpts(results[sequence], turn.workspace))
        for pair in positions:
            if not isinstance(pair, list) or len(pair) != 2 or any(type(value) is not int for value in pair):
                return False
            rank, ordinal = pair
            edges = hits.get(rank, {}).get("relationships")
            if not isinstance(edges, list) or not 1 <= ordinal <= len(edges):
                return False
        if [tuple(pair) for pair in positions] != sorted(set(map(tuple, positions))):
            return False
    return True
