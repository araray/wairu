"""Bounded working-tree checks for verified model summary citations."""

import json
import re
from pathlib import Path
from threading import Event

from wairu.plugins.cpp_compile_database import parse_compilation_reference
from wairu.plugins.cpp_includes import CPP_COMPILE_RESOLUTION, cpp_resolution_is_current
from wairu.plugins.ecmascript_imports import relative_resolution_is_current
from wairu.plugins.lexical_search import snapshot_text
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import supports_nofollow_reads
from wairu.sessions.saved_search_reads import verified_search_excerpts
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.search_source_retirement import native_search_feedback, recorded_edge_candidates
from wairu.sessions.swarm_source_retirement import (
    native_numbered_feedback,
    native_whole_file_feedback,
)

_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_DEFAULT_LIMITS = {"bytes": 8 * 1024 * 1024, "paths": 64}
LIVE_STATES = ("current", "changed", "missing", "unavailable")


def valid_live_limits(limits):
    return (isinstance(limits, dict) and limits.keys() == _DEFAULT_LIMITS.keys()
            and all(type(value) is int and value > 0 for value in limits.values()))


def live_limits(settings, *, scope="summary", section="wairu.compaction"):
    limits = {key: (settings or {}).get(f"{scope}_live_max_{key}", default) for key, default in _DEFAULT_LIMITS.items()}
    if any(type(value) is not int or value < 0 for value in limits.values()):
        raise ValueError(f"{section} {scope} live limits must be nonnegative integers")
    return limits if all(limits.values()) else None


def _relative_path(value):
    return valid_saved_text_source(value) and "\\" not in value and ":" not in value


def _revision(value):
    return isinstance(value, str) and _REVISION.fullmatch(value)


def valid_live_observation(value):
    if (not isinstance(value, dict) or value.keys() - {"position", "state", "read_current"}
            or type(value.get("position")) is not int or value["position"] <= 0
            or value.get("state") not in LIVE_STATES):
        return False
    if "read_current" not in value:
        return True
    cursor = value["read_current"]
    return (value["state"] == "changed" and isinstance(cursor, dict)
            and cursor.keys() == {"path", "expected_revision"}
            and _relative_path(cursor["path"]) and _revision(cursor["expected_revision"]))


def cursor_matches_observation(root, cursor, result):
    path, revision = cursor["path"], cursor["expected_revision"]
    if source := result.get("local_text_observation"):
        return source["path"] == path and _revision(source["revision"]) and source["revision"] != revision
    payload = result.get("result")
    if not isinstance(payload, dict):
        return False
    if result.get("workspace_search") is True:
        return any(hit["file_path"] == path and hit["file_revision"] != revision
                   for _, hit in verified_search_excerpts(payload, root))
    pages = payload.get("results", ()) if result.get("compact_range_feedback") is True else [payload]
    return any(isinstance(page, dict) and page.get("path") == str(root / path)
               and _revision(page.get("revision")) and page["revision"] != revision for page in pages)


class LiveSourceChecks:
    def __init__(self, root, limits, allowed):
        self.root = Path(root)
        self.allowed = allowed
        self.remaining_bytes = limits["bytes"]
        self.max_paths = limits["paths"]
        self.paths = set()
        self.revisions = {}
        self.stop = Event()
        self.nofollow = supports_nofollow_reads()

    def _admit(self, tool, path):
        if not self.nofollow or not _relative_path(path) or (path not in self.paths and len(self.paths) >= self.max_paths):
            return False
        self.paths.add(path)
        return self.allowed(tool, path)

    def _reserve(self, size):
        self.remaining_bytes -= size

    def revision(self, tool, path):
        if not self._admit(tool, path):
            return "unavailable"
        if path not in self.revisions:
            observed = "unavailable"
            if self.remaining_bytes:
                try:
                    data = snapshot_text(self.root / path, self.remaining_bytes - 1, self.stop, reserve=self._reserve)
                    observed = byte_revision(data)
                except FileNotFoundError:
                    observed = "missing"
                except (OSError, ValueError):
                    pass
            self.revisions[path] = observed
        return self.revisions[path]

    def state(self, tool, path, expected):
        observed = self.revision(tool, path)
        if observed in ("missing", "unavailable"):
            return observed
        return "current" if observed == expected else "changed"

    def edge_state(self, edge, importer, source_root="."):
        tool = "search_code"
        if (not isinstance(edge, dict) or edge.get("importer") != importer
                or not _relative_path(path := edge.get("imported")) or not _revision(revision := edge.get("imported_revision"))):
            return "unavailable"
        state = self.state(tool, path, revision)
        if state != "current" or "resolution" not in edge:
            return state
        resolution = edge["resolution"]
        candidates = recorded_edge_candidates(edge, Path(importer), Path(path))
        if not candidates or not all(self._admit(tool, candidate.as_posix()) for candidate in candidates):
            return "unavailable"
        if source_root != "." and not _relative_path(source_root):
            return "unavailable"
        roots = [self.root / source_root]
        if edge["kind"] == "includes":
            if resolution.get("policy") == CPP_COMPILE_RESOLUTION:
                reference = parse_compilation_reference(resolution.get("compilation"))
                if reference is None:
                    return "unavailable"
                database, expected, _ = reference
                state = self.state(tool, database.as_posix(), expected)
                if state != "current":
                    return state
            # The bounded snapshot already checked the recorded compilation database bytes.
            current = cpp_resolution_is_current(self.root, edge, roots, check_compilation=False)
        else:
            current = relative_resolution_is_current(self.root, edge, roots)
        return "current" if current else "changed"


class LiveSummarySources(LiveSourceChecks):
    def __init__(self, root, limits, allowed, opened):
        super().__init__(root, limits, allowed)
        self.opened = opened

    def _numbered_checks(self, tool, pages):
        for page in pages:
            if not isinstance(page, dict) or not _revision(revision := page.get("revision")):
                continue
            path = page.get("path")
            if isinstance(path, str) and (target := Path(path)).is_relative_to(self.root):
                relative = target.relative_to(self.root).as_posix()
                yield relative, self.state(tool, relative, revision)

    def _search_checks(self, report, released):
        for rank, hit in verified_search_excerpts(report, self.root):
            path = hit["file_path"]
            yield path, self.state("search_code", path, hit["file_revision"])
            row = released["results"][rank - 1]
            if isinstance(row, dict):
                for edge in row.get("relationships") or ():
                    if edge in (hit.get("relationships") or ()):
                        yield None, self.edge_state(edge, path, report.get("source_root", "."))

    def _observation(self, sequence, checks):
        observed = list(checks)
        states = {state for _, state in observed}
        state = next((state for state in LIVE_STATES[1:] if state in states), "current")
        result = {"position": sequence, "state": state}
        if state == "changed" and len(observed) == 1 and (path := observed[0][0]) is not None:
            result["read_current"] = {"path": path, "expected_revision": self.revisions[path]}
        return result if states else None

    def observe(self, origin, messages):
        if self.opened.get("whole_file_source_history"):
            for message, source, sequence in native_whole_file_feedback(origin, messages):
                if _revision(revision := source["revision"]):
                    path = source["path"]
                    yield message.id, self._observation(sequence, [(path, self.state("read_file", path, revision))])
        if self.opened.get("search_source_history"):
            for message, report, released, sequence in native_search_feedback(origin, messages):
                if record := self._observation(sequence, self._search_checks(report, released)):
                    yield message.id, record
        for message, tool, sequence in native_numbered_feedback(origin, messages):
            payload = json.loads(message.content)
            pages = payload["results"] if tool == "read_file_ranges" else [payload]
            if record := self._observation(sequence, self._numbered_checks(tool, pages)):
                yield message.id, record
