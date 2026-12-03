"""Give Git reviewers numbered reads from their admitted commit pair."""

import hashlib
import re
from pathlib import Path

from wairu.plugins.base import ToolDefinition
from wairu.plugins.line_reader import snapshot_line_page
from wairu.sessions.managed_source import read_committed_blob
from wairu.sessions.session_plans import trusted_plan_read

REVIEW_FILE_READER = "read_review_file"
REVIEW_SOURCE_RECEIPTS = 1
_OID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_FILE_LIMIT = 1024 * 1024
_PAGE_CHARACTERS = 8192
_MAX_CURSOR = 2**31 - 1


def valid_review_commits(value):
    return (
        isinstance(value, dict) and set(value) == {"base", "head"}
        and all(isinstance(oid, str) and _OID.fullmatch(oid) for oid in value.values())
        and len(value["base"]) == len(value["head"])
    )


def reviewed_commits(opened):
    if "review_source_receipts" in opened and (
        type(opened["review_source_receipts"]) is not int
        or opened["review_source_receipts"] != REVIEW_SOURCE_RECEIPTS
        or "review_commits" not in opened
    ):
        raise ValueError("Invalid committed source receipt policy")
    if "review_commits" not in opened:
        return None
    commits = opened["review_commits"]
    if (
        not valid_review_commits(commits) or not opened.get("operator_submission")
        or not (opened.get("worker_checkpoint") or opened.get("worker_transport"))
        or any(field in opened for field in ("worktree_binding", "nested_binding", "wake_ancestry"))
    ):
        raise ValueError("Invalid recorded Git review commits")
    return commits


def valid_committed_source(source, commits):
    if not isinstance(source, dict) or source.keys() != {"side", "commit", "blob"}:
        return False
    side, commit, blob = (source.get(field) for field in ("side", "commit", "blob"))
    return (
        side in ("base", "head") and commit == commits[side]
        and isinstance(blob, str) and bool(_OID.fullmatch(blob)) and len(blob) == len(commit)
    )


def bind_review_files(workspace, scoped, commits):
    reader = next((definition for definition, source in scoped
                   if source is None and definition.name == "read_file_lines" and trusted_plan_read(definition)), None)
    if reader is None:
        return None
    roots = tuple(Path(path) for path in reader.handler.__self__.allowed_dirs)
    if not roots:
        return None
    return ReviewFileReader(Path(workspace), roots, commits)


class ReviewFileReader:
    def __init__(self, workspace, roots, commits):
        self.workspace = workspace
        self.roots = roots
        self.commits = commits

    def definition(self):
        return ToolDefinition(
            name=REVIEW_FILE_READER,
            description=(
                f"Read numbered lines from the frozen Git comparison. Head {self.commits['head']}, "
                f"base {self.commits['base']}. Use this for claims about the reviewed commits. "
                "Pass a workspace-relative path and reuse next_read for a clipped page."
            ),
            parameters={
                "type": "object", "additionalProperties": False, "required": ["path"],
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 4096},
                    "side": {"type": "string", "enum": ["base", "head"], "default": "head"},
                    "offset": {"type": "integer", "minimum": 1, "maximum": _MAX_CURSOR, "default": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 100},
                    "column_offset": {"type": "integer", "minimum": 0, "maximum": _MAX_CURSOR, "default": 0},
                    "expected_revision": {"type": "string", "pattern": "^sha256:[a-f0-9]{64}$"},
                },
            },
            handler=self.read, risk_level="low", idempotent=True, requires_approval=False, execution_target="local",
            rune_id="wairu/swarm/read_review_file",
        )

    async def snapshot(self, path, side):
        from llmcore.agents.sandbox.managed_workspace import workspace_path

        path = workspace_path(path)
        if not any((self.workspace / path).is_relative_to(root) for root in self.roots):
            raise ValueError("The committed path is outside the workspace reader grants.")
        commit, blob, data = await read_committed_blob(self.workspace, self.commits[side], path, max_bytes=_FILE_LIMIT)
        if commit != self.commits[side] or b"\0" in data:
            raise ValueError("The review requires a regular text file from the selected commit.")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("The committed file is not UTF-8 text.") from exc
        revision = "sha256:" + hashlib.sha256(data).hexdigest()
        return path, {"commit": commit, "blob": blob, "side": side}, revision, text.splitlines()

    async def read(self, path: str, side: str = "head", offset: int = 1, limit: int = 100,
                   column_offset: int = 0, expected_revision: str = "") -> dict:
        if (
            not isinstance(side, str) or side not in self.commits
            or type(offset) is not int or not 1 <= offset <= _MAX_CURSOR
            or type(limit) is not int or not 1 <= limit <= 200
            or type(column_offset) is not int or not 0 <= column_offset <= _MAX_CURSOR
        ):
            return {"error": "Choose base or head and valid numbered line coordinates."}
        if not isinstance(path, str) or not 1 <= len(path) <= 4096:
            return {"error": "Choose a workspace-relative file path."}
        if not isinstance(expected_revision, str) or (expected_revision and not _REVISION.fullmatch(expected_revision)):
            return {"error": "Use the revision from a previous committed read."}
        try:
            path, source, revision, lines = await self.snapshot(path, side)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        if expected_revision and revision != expected_revision:
            return {"error": "The requested revision does not match the committed file."}
        page = snapshot_line_page(Path(path), lines, revision, offset, limit, column_offset, _PAGE_CHARACTERS)
        if cursor := page.get("next_read"):
            cursor["side"] = side
        return {**page, **source}


def is_review_file_reader(definition):
    handler = definition.handler
    return (definition.name == REVIEW_FILE_READER and type(getattr(handler, "__self__", None)) is ReviewFileReader
            and getattr(handler, "__func__", None) is ReviewFileReader.read)
