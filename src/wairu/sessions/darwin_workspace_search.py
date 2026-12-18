"""Save verified search coordinates and project them into a Darwin request."""

from wairu.sessions.code_search_receipt import MAX_SEARCH_RECEIPT_HITS
from wairu.sessions.handoff_summary import json_line
from wairu.sessions.saved_search_reads import verified_search_excerpts
from wairu.sessions.saved_text_reads import valid_saved_text_source

SEARCH = "search_code"
SEARCH_POLICY = "retire_workspace_search_sources"


def search_history_enabled(config, live_source_checks):
    enabled = config.get(SEARCH_POLICY, live_source_checks)
    if type(enabled) is not bool or (enabled and not live_source_checks):
        raise ValueError(f"[wairu.darwin].{SEARCH_POLICY} requires live source checks when enabled")
    return enabled


def _path(value):
    return valid_saved_text_source(value) and "\\" not in value and ":" not in value


def search_coordinates(report, root):
    source = report.get("source_root", ".")
    if report.get("status") != "success" or (source != "." and not _path(source)):
        return [], source
    return [
        {"rank": rank, "file_path": hit["file_path"], "file_revision": hit["file_revision"],
         "next_read": hit["next_read"], "relationships": hit.get("relationships", [])}
        for rank, hit in verified_search_excerpts(report, root)
    ], source


def validate_search_coordinates(cursors, source, root):
    from wairu.sessions.darwin_source_history import _valid_cursor

    if len(cursors) > MAX_SEARCH_RECEIPT_HITS or (source != "." and not _path(source)):
        raise ValueError("Invalid Darwin workspace search coordinates")
    previous = 0
    for hit in cursors:
        if (not isinstance(hit, dict) or hit.keys() != {"rank", "file_path", "file_revision", "next_read", "relationships"}
                or type(rank := hit["rank"]) is not int or not previous < rank <= MAX_SEARCH_RECEIPT_HITS
                or not _path(path := hit["file_path"]) or not isinstance(cursor := hit["next_read"], dict)
                or not _valid_cursor({"column_offset": 0, **cursor})
                or cursor["path"] != str(root / path) or hit["file_revision"] != cursor["expected_revision"]
                or not isinstance(edges := hit["relationships"], list) or len(edges) > MAX_SEARCH_RECEIPT_HITS
                or any(not _search_edge(edge, path, root) for edge in edges)):
            raise ValueError("Invalid Darwin workspace search coordinates")
        previous = rank


def _search_edge(edge, path, root):
    from wairu.sessions.darwin_source_history import _valid_grep_cursor

    return (isinstance(edge, dict) and edge.get("kind") in ("imports", "includes") and edge.get("importer") == path
            and _path(target := edge.get("imported"))
            and _valid_grep_cursor({"path": str(root / target), "expected_revision": edge.get("imported_revision")}, root)
            and ("resolution" not in edge or isinstance(edge["resolution"], dict)))


def render_search_update(update, report, bound):
    if report is not None and len(rendered := json_line(update.apply(report))) <= bound:
        return rendered
    fallback = update.quote({}, {})
    for row in fallback["search_results"]:
        rank = row["rank"]
        if rank in update.current and (edges := update.hits[rank]["relationships"]):
            row["relationships"] = [edge for edge in edges if edge not in update.edges.get(rank, ())]
    if len(rendered := json_line(fallback)) <= bound:
        return rendered
    rows = fallback["search_results"]
    summary = {**fallback, "search_results": [], "omitted_hit_coordinates": True}
    remaining = bound - len(json_line(summary))
    if remaining < 0:
        return json_line({"search_evidence_superseded": True, "repeat_search": True})
    selected = summary["search_results"]
    for row in sorted(rows, key=lambda hit: hit["rank"] not in update.markers and hit["rank"] not in update.edges):
        size = len(json_line(row)) + bool(selected)
        if size <= remaining:
            selected.append(row)
            remaining -= size
    selected.sort(key=lambda hit: hit["rank"])
    return json_line(summary)
