"""Resolve repository-local OpenSpec artifact graphs without invoking OpenSpec."""

from __future__ import annotations

import hashlib
import re
from fnmatch import fnmatchcase
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import yaml

from wairu.specflow import SpecError

_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_GLOB = frozenset("*?[")
_SPECIAL_GLOB = re.compile(r"[{}]|[?*@+!]\(")


def relative_schema_path(value, *, pattern=False):
    if (not isinstance(value, str) or not value or value.startswith("/") or "\\" in value or ":" in value
            or not value.isprintable() or any(part in ("", ".", "..") for part in value.split("/"))):
        return False
    return not _SPECIAL_GLOB.search(value) and (pattern or not (_GLOB & set(value)))


def matches_output(path, pattern):
    """Match POSIX path segments, including a zero-or-more-directory globstar."""
    parts = path.parts
    positions = {0}
    for segment in pattern.split("/"):
        if not positions:
            return False
        if segment == "**":
            positions = set(range(min(positions), len(parts) + 1))
        else:
            positions = {pos + 1 for pos in positions if pos < len(parts) and fnmatchcase(parts[pos], segment)}
    return len(parts) in positions


def _artifact_rows(project, schema, path):
    artifacts = schema.get("artifacts") if isinstance(schema, dict) else None
    if (not isinstance(artifacts, list) or not 1 <= len(artifacts) <= project.settings.max_items
            or type(schema.get("version")) is not int or schema["version"] < 1):
        raise SpecError("invalid_schema", f"Invalid version or artifact list in {path.as_posix()}.")
    rows = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise SpecError("invalid_schema", "Each OpenSpec artifact must be a mapping.")
        identity = artifact.get("id")
        output = artifact.get("generates")
        template = artifact.get("template")
        dependencies = artifact.get("requires", [])
        if (not isinstance(identity, str) or not _NAME.fullmatch(identity) or identity in rows
                or not relative_schema_path(output, pattern=True) or not relative_schema_path(template)
                or not isinstance(dependencies, list) or not all(isinstance(dep, str) for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)
                or not all(isinstance(artifact.get(key, ""), str) for key in ("description", "instruction"))):
            raise SpecError("invalid_schema", "An OpenSpec artifact has an invalid ID, output, template or dependency.")
        rows[identity] = {"id": identity, "output": output, "requires": dependencies,
                          "template": (path.parent / "templates" / template).as_posix(),
                          "description": artifact.get("description", ""), "instruction": artifact.get("instruction", "")}
    if any(dep not in rows for row in rows.values() for dep in row["requires"]):
        raise SpecError("invalid_schema", "An OpenSpec artifact requires an unknown artifact.")
    try:
        TopologicalSorter({identity: row["requires"] for identity, row in rows.items()}).prepare()
    except CycleError as exc:
        raise SpecError("invalid_schema", "OpenSpec artifact dependencies contain a cycle.") from exc
    return rows


def _change_files(project, item):
    remaining = [item]
    files = []
    count = 0
    while remaining:
        directory = remaining.pop()
        children = project.directories(directory)
        names = project._entries(directory, directories=False)
        count += len(children) + len(names)
        if count > project.settings.max_items:
            raise SpecError("item_limit", f"{item.as_posix()} exceeds the configured entry limit.")
        remaining.extend(directory / child for child in reversed(children))
        files.extend(directory / name for name in names)
    return sorted(files)


def artifact_graph(project, item, name):
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise SpecError("invalid_schema", "Use a repository-local OpenSpec schema name.")
    path = Path("openspec", "schemas", name, "schema.yaml")
    raw = project.read(path)
    if raw is None:
        return None
    try:
        schema = yaml.safe_load(raw)
    except (ValueError, RecursionError, yaml.YAMLError) as exc:
        raise SpecError("invalid_schema", f"Could not parse {path.as_posix()}.") from exc
    if not isinstance(schema, dict) or schema.get("name") != name:
        raise SpecError("invalid_schema", "The OpenSpec schema name must match its local directory.")
    rows = _artifact_rows(project, schema, path)
    files = _change_files(project, item) if any(_GLOB & set(row["output"]) for row in rows.values()) else []
    done = set()
    for row in rows.values():
        if _GLOB & set(row["output"]):
            candidates = [candidate for candidate in files if matches_output(candidate.relative_to(item), row["output"])]
        else:
            candidates = [item / row["output"]]
        outputs = []
        for candidate in candidates:
            if (data := project.read(candidate)) is not None:
                outputs.append({"path": candidate.as_posix(), "bytes": len(data),
                                "sha256": hashlib.sha256(data).hexdigest()})
        row["files"] = outputs
        if outputs:
            done.add(row["id"])
    for row in rows.values():
        row["status"] = ("done" if row["id"] in done else "ready" if done.issuperset(row["requires"]) else "blocked")
    return {"name": name, "version": schema["version"], "path": path.as_posix(),
            "sha256": hashlib.sha256(raw).hexdigest(), "artifacts": list(rows.values())}
