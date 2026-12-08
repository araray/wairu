"""Inspect the upstream files that define a specification workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import yaml

from wairu.workspace_instructions import (
    instruction_scope,
    open_directory_chain,
    read_regular_prefix,
)

FRAMEWORKS = ("openspec", "speckit")
BASELINES = {"openspec": "2.3.0", "speckit": "1.4.8"}
OPEN_SPEC_ARTIFACTS = ("proposal.md", "design.md", "tasks.md")
SPEC_KIT_ARTIFACTS = ("spec.md", "plan.md", "tasks.md", "research.md", "data-model.md", "quickstart.md")
TASK_MARK = re.compile(r"^\s*[-+*]\s+\[([ xX])\]\s")
FENCE = re.compile(r"^\s{0,3}([`~])\1{2,}")


class SpecError(ValueError):
    def __init__(self, code: str, message: str, *, candidates=()):
        super().__init__(message)
        self.code = code
        self.candidates = list(candidates)

    def record(self) -> dict:
        return {"schema": "wairu.spec.error/v1", "code": self.code, "message": str(self),
                **({"candidates": self.candidates} if self.candidates else {})}


@dataclass(frozen=True)
class SpecSettings:
    enabled: bool = True
    max_file_bytes: int = 131_072
    max_items: int = 256
    aliases: bool = True
    verification_max_paths: int = 4096
    verification_max_bytes: int = 67_108_864
    verification_scan_seconds: int = 10
    require_complete_tasks: bool = False
    swarm_assignment_max_bytes: int = 12_288
    swarm_total_max_bytes: int = 262_144
    bulk_archive_max_bytes: int = 67_108_864

    @classmethod
    def from_config(cls, config) -> SpecSettings:
        section = config.get("wairu", config).get("spec_workflows", {})
        if not isinstance(section, dict):
            raise SpecError("invalid_config", "Set wairu.spec_workflows to a configuration table.")
        items = section.get("max_items", cls.max_items)
        file_bytes = section.get("max_file_bytes", cls.max_file_bytes)
        verification = tuple(section.get(key, getattr(cls, key)) for key in (
            "verification_max_paths", "verification_max_bytes", "verification_scan_seconds",
        ))
        swarm = tuple(section.get(key, getattr(cls, key)) for key in (
            "swarm_assignment_max_bytes", "swarm_total_max_bytes",
        ))
        bulk_bytes = section.get("bulk_archive_max_bytes", cls.bulk_archive_max_bytes)
        if any(type(value) is not int or value < 1 for value in (items, file_bytes, *verification, *swarm, bulk_bytes)):
            raise SpecError("invalid_config", "Set positive integer spec workflow read limits.")
        complete_tasks = section.get("require_complete_tasks", cls.require_complete_tasks)
        if type(complete_tasks) is not bool:
            raise SpecError("invalid_config", "Set wairu.spec_workflows.require_complete_tasks to a boolean.")
        return cls(section.get("enabled", True) is True, file_bytes, items, section.get("aliases", True) is True,
                   *verification, complete_tasks, *swarm, bulk_bytes)


def _relative(root: Path, raw: str | Path) -> Path:
    candidate = Path(raw)
    if ".." in candidate.parts:
        raise SpecError("outside_project", "Choose a direct path inside the project.")
    if candidate.is_absolute():
        try:
            return candidate.relative_to(root)
        except ValueError:
            raise SpecError("outside_project", "Choose a path inside the project.") from None
    return candidate


def parse_metadata(path: Path, raw: bytes | None) -> dict:
    if raw is None:
        return {}
    try:
        value = json.loads(raw) if path.suffix == ".json" else yaml.safe_load(raw)
    except (ValueError, yaml.YAMLError, RecursionError) as exc:
        raise SpecError("invalid_metadata", f"Could not parse {path.as_posix()}.") from exc
    if value is None and path.suffix != ".json":
        return {}
    if not isinstance(value, dict):
        raise SpecError("invalid_metadata", f"{path.as_posix()} must contain a mapping.")
    return value


@dataclass(frozen=True)
class SpecProject:
    framework: str
    root: Path
    settings: SpecSettings

    @contextmanager
    def _directory(self, path: Path):
        relative = _relative(self.root, path)
        chain = [self.root.joinpath(*relative.parts[:depth]) for depth in range(len(relative.parts) + 1)]
        if any(directory.is_symlink() for directory in chain):
            raise SpecError("linked_artifact", f"Use a regular project directory for {relative.as_posix()}.")
        with ExitStack() as resources:
            handle = open_directory_chain(self.root, tuple(chain), resources)[-1]
            yield chain[-1], handle

    def read(self, path: Path) -> bytes | None:
        relative = _relative(self.root, path)
        try:
            with self._directory(relative.parent) as (directory, handle):
                data, clipped = read_regular_prefix(directory, relative.name, handle, self.settings.max_file_bytes)
        except FileNotFoundError:
            return None
        except SpecError:
            raise
        except (OSError, ValueError) as exc:
            raise SpecError("unreadable_artifact", f"Cannot read {relative.as_posix()} as a regular UTF-8 file.") from exc
        if clipped:
            raise SpecError("artifact_limit", f"{relative.as_posix()} exceeds the configured file limit.")
        return data

    def directories(self, path: Path) -> list[str]:
        return self._entries(path, directories=True)

    def _entries(self, path: Path, *, directories: bool) -> list[str]:
        relative = _relative(self.root, path)
        try:
            with self._directory(relative) as (directory, handle):
                with os.scandir(handle if handle is not None else directory) as entries:
                    retained = list(islice(entries, self.settings.max_items + 1))
                    if len(retained) > self.settings.max_items:
                        raise SpecError("item_limit", f"{relative.as_posix()} exceeds the configured entry limit.")
                    return sorted(entry.name for entry in retained if (
                        entry.is_dir(follow_symlinks=False) if directories else entry.is_file(follow_symlinks=False)
                    ))
        except (FileNotFoundError, NotADirectoryError):
            return []
        except OSError as exc:
            raise SpecError("unreadable_artifact", f"Cannot inspect {relative.as_posix()}.") from exc

    def metadata(self, path: Path) -> dict:
        return parse_metadata(path, self.read(path))

    def item_paths(self, *, archived: bool = False) -> list[Path]:
        if self.framework == "speckit":
            return [Path("specs", name) for name in self.directories(Path("specs"))
                    if self.read(Path("specs", name, "spec.md")) is not None]
        directory = Path("openspec/changes") / ("archive" if archived else "")
        return [directory / name for name in self.directories(directory) if name != "archive"]

    def _feature_pointer(self) -> str | None:
        configured = os.environ.get("SPECIFY_FEATURE_DIRECTORY")
        if not configured:
            configured = self.metadata(Path(".specify/feature.json")).get("feature_directory")
        if configured is not None and (not isinstance(configured, str) or not configured.strip()):
            raise SpecError("invalid_selector", "Spec Kit feature_directory must be a project path.")
        return configured

    def select_item(self, selector: str | None, *, archived: bool = False) -> Path:
        path_pointer = False
        if self.framework == "speckit" and selector is None:
            selector = self._feature_pointer()
            if selector is None:
                raise SpecError("missing_item", "Choose a Spec Kit feature explicitly.",
                                candidates=[path.name for path in self.item_paths()])
            path_pointer = True
        if self.framework == "speckit" and selector and (path_pointer or "/" in selector or Path(selector).is_absolute()):
            path = _relative(self.root, selector)
            if path == Path(".") or self.read(path / "spec.md") is None:
                raise SpecError("stale_selector", f"No Spec Kit feature spec found in {path.as_posix()}.")
            return path
        paths = self.item_paths(archived=archived)
        matches = [path for path in paths if path.name == selector]
        if not matches and selector and self.framework == "speckit":
            matches = [path for path in paths if path.name.startswith(selector + "-")]
        if selector is None:
            matches = paths
        if len(matches) == 1:
            return matches[0]
        code = "ambiguous_item" if len(matches) > 1 else "missing_item"
        raise SpecError(code, f"Choose one {self.framework} item.", candidates=[path.name for path in matches or paths])

    def compatibility(self, item: Path | None = None) -> dict:
        if self.framework == "speckit":
            metadata = self.metadata(Path(".specify/init-options.json"))
            version = metadata.get("version") or metadata.get("specify_version")
            return {"baseline": BASELINES[self.framework],
                    "version": version if isinstance(version, str) else None, "unsupported": []}
        project = self.metadata(Path("openspec/config.yaml"))
        local = self.metadata(item / ".openspec.yaml") if item else {}
        schema = local.get("schema", project.get("schema", "spec-driven"))
        unsupported = [f"openspec/config.yaml#{key}" for key in ("store", "lifecycle", "planningHome") if project.get(key)]
        if schema != "spec-driven" or self.read(Path("openspec/schemas/spec-driven/schema.yaml")) is not None:
            unsupported.append("schema")
        return {"baseline": BASELINES[self.framework], "version": None,
                "schema_name": schema if isinstance(schema, str) else None, "unsupported": unsupported}

    def inventory(self, path: Path) -> dict:
        metadata = self.compatibility(path)
        graph = None
        if self.framework == "openspec" and "schema" in metadata["unsupported"]:
            from wairu.spec_openspec_schema import artifact_graph

            graph = artifact_graph(self, path, metadata["schema_name"])
            if graph:
                metadata["unsupported"].remove("schema")
        names = OPEN_SPEC_ARTIFACTS if self.framework == "openspec" else SPEC_KIT_ARTIFACTS
        paths = [path / name for name in names]
        trackers = set()
        if graph:
            trackers = {Path(row["path"]) for row in graph["apply"]["tracking_files"]}
            paths = sorted(trackers | {Path(row["path"]) for artifact in graph["artifacts"] for row in artifact["files"]})
        elif self.framework == "openspec":
            paths.extend(path / "specs" / name / "spec.md" for name in self.directories(path / "specs"))
        else:
            for directory in ("contracts", "checklists"):
                children = path / directory
                paths.extend(children / name for name in self._entries(children, directories=False))
        artifacts, issues, tasks = [], [], None
        for source in paths:
            try:
                data = self.read(source)
            except SpecError as exc:
                issues.append({"code": exc.code, "path": source.as_posix(), "message": str(exc)})
                continue
            if data is None:
                continue
            artifacts.append({"path": source.as_posix(), "bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()})
            if (source in trackers if graph else source.name == "tasks.md"):
                try:
                    counts = task_counts(data.decode("utf-8"))
                except UnicodeDecodeError:
                    issues.append({"code": "invalid_tracker", "path": source.as_posix()})
                else:
                    if tasks is None:
                        tasks = counts
                    else:
                        tasks = {key: tasks[key] + counts[key] for key in tasks}
            if re.search(rb"^(?:<{7}|>{7})(?:[ \t]|$)", data, re.MULTILINE):
                issues.append({"code": "conflict_markers", "path": source.as_posix()})
        result = {"id": path.name, "path": path.as_posix(), "artifacts": artifacts,
                  "tasks": tasks, "issues": issues, **metadata}
        if graph:
            result["artifact_graph"] = graph
            result["planning_complete"] = all(row["status"] in {"done", "skipped"} for row in graph["artifacts"])
            apply = graph["apply"]
            apply["state"] = ("blocked" if apply["missing"] or (apply["tracks"] and not (tasks or {}).get("total"))
                              else "all_done" if tasks and tasks["completed"] == tasks["total"] else "ready")
        elif self.framework == "openspec":
            observed = {Path(artifact["path"]).name for artifact in artifacts}
            result["planning_complete"] = set(OPEN_SPEC_ARTIFACTS).issubset(observed) and (
                "spec.md" in observed or self.metadata(path / ".openspec.yaml").get("skip_specs") is True
            )
        return result


def task_entries(text: str):
    """Yield each stock checklist row's line, mark and label outside code fences."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        if marker := FENCE.match(line):
            char = marker.group(1)
            if fence == char:
                fence = None
            elif fence is None:
                fence = char
        elif fence is None and (mark := TASK_MARK.match(line)):
            yield number, mark.group(1).lower() == "x", line[mark.end():].strip()


def task_counts(text: str) -> dict:
    total = completed = 0
    for _, checked, _ in task_entries(text):
        total += 1
        completed += checked
    return {"total": total, "completed": completed, "remaining": total - completed}


def discover(cwd: Path, settings: SpecSettings, framework: str | None = None) -> list[SpecProject]:
    if not settings.enabled:
        raise SpecError("disabled", "Spec workflows are disabled by configuration.")
    if framework is not None and framework not in FRAMEWORKS:
        raise SpecError("unknown_framework", "Choose openspec or speckit.")
    _, chain = instruction_scope(cwd)
    projects = []
    for root in reversed(chain):
        if framework in (None, "openspec"):
            marker = root / "openspec"
            if not marker.is_symlink() and marker.is_dir() and any(
                (marker / name).exists() for name in ("config.yaml", "changes", "specs", "project.md", "AGENTS.md")
            ):
                projects.append(SpecProject("openspec", root, settings))
        if framework in (None, "speckit"):
            marker = root / ".specify"
            if not marker.is_symlink() and marker.is_dir():
                projects.append(SpecProject("speckit", root, settings))
    return projects


def resolve_project(cwd: Path, settings: SpecSettings, framework: str) -> SpecProject:
    projects = discover(cwd, settings, framework)
    if not projects:
        raise SpecError("not_detected", f"No {framework} project found in the current workspace.")
    return projects[0]


def status(cwd: Path, settings: SpecSettings, framework: str | None = None, *,
           archived: bool = False, include_items: bool = True) -> dict:
    from wairu.spec_verification import attach_verifications

    projects = []
    for project in discover(cwd, settings, framework):
        row = {"framework": project.framework, "root": str(project.root), "issues": [], "items": [],
               "active_item": None}
        try:
            row.update(project.compatibility())
            if include_items:
                for path in project.item_paths(archived=archived):
                    try:
                        row["items"].append(project.inventory(path))
                    except SpecError as exc:
                        row["issues"].append({"path": path.as_posix(), "code": exc.code, "message": str(exc)})
                if "schema" in row["unsupported"] and any(
                    item.get("artifact_graph") and item["schema_name"] == row["schema_name"] for item in row["items"]
                ):
                    row["unsupported"].remove("schema")
                if not archived:
                    try:
                        row["active_item"] = project.select_item(None).as_posix()
                    except SpecError as exc:
                        if exc.code not in {"missing_item", "ambiguous_item"}:
                            row["issues"].append(exc.record())
        except SpecError as exc:
            row["issues"].append(exc.record())
        if include_items and not archived:
            attach_verifications(row)
        projects.append(row)
    return {"schema": "wairu.spec.status/v1", "projects": projects}


def inspect_item(cwd: Path, settings: SpecSettings, framework: str, selector: str | None, *,
                 archived: bool = False) -> dict:
    from wairu.spec_verification import attach_verifications

    project = resolve_project(cwd, settings, framework)
    path = project.select_item(selector, archived=archived)
    result = {"schema": "wairu.spec.item/v1", "framework": framework, "root": str(project.root),
              "active_item": path.as_posix(), "items": [project.inventory(path)]}
    if not archived:
        attach_verifications(result)
    return result


def initialize(cwd: Path, settings: SpecSettings, framework: str) -> dict:
    """Create the stock workflow marker with the existing revision guard."""
    from wairu.plugins.patch_files import StalePatchTarget, write_revision

    root = cwd.resolve(strict=True)
    snapshot = discover(root, settings, framework)
    existing = next((project for project in snapshot if project.root == root), None)
    markers = {
        "openspec": ("openspec/config.yaml", "schema: spec-driven\n"),
        "speckit": (".specify/memory/constitution.md", "# Project Constitution\n\n## Principles\n"),
    }
    if existing is not None:
        return {"schema": "wairu.spec.init/v1", "framework": framework, "root": str(root), "created": []}
    name, content = markers[framework]
    try:
        write_revision(root / name, content.encode("utf-8"), "absent", create_parents=True)
    except StalePatchTarget as exc:
        raise SpecError("revision_conflict", f"Recheck {name} before initializing the project.") from exc
    return {"schema": "wairu.spec.init/v1", "framework": framework, "root": str(root), "created": [name]}


def emit_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=True, sort_keys=True, indent=2)


def display_status(snapshot: dict) -> str:
    from wairu.sessions.required_check import required_check_summary

    lines = []
    for project in snapshot["projects"]:
        lines.append(f"{project['framework']} · {project['root']}")
        if active := project.get("active_item"):
            lines.append(f"  Selected · {active}")
        for issue in project.get("issues", ()):
            lines.append(f"  {issue['code']} · {issue.get('message', issue.get('path', ''))}")
        for item in project.get("items", ()):
            tasks = item["tasks"]
            detail = f" · {tasks['completed']}/{tasks['total']} tasks" if tasks else ""
            lines.append(f"  {item['id']}{detail}")
            if graph := item.get("artifact_graph"):
                states = " · ".join(f"{row['id']} {row['status']}" for row in graph["artifacts"])
                lines.append(f"    Schema {graph['name']}@{graph['version']} · {states}")
                missing = ", ".join(graph["apply"]["missing"])
                tail = f" · missing {missing}" if missing else ""
                lines.append(f"    Apply · {graph['apply']['state'].replace('_', ' ')}{tail}")
            if check := item.get("verification"):
                lines.append(f"    Last verifier · {required_check_summary(check)} · turn {check['turn_id']}")
                task_completion = check.get("task_completion")
                if task_completion and task_completion["required"] and task_completion["status"] != "complete":
                    state = task_completion["status"].replace("_", " ")
                    lines.append(f"    Required checklist at turn close · {state}.")
                if check.get("tasks_revision") == "changed":
                    tracked = "Tracking files" if "task_paths" in check else "tasks.md"
                    lines.append(f"    {tracked} changed after the recorded check.")
                message = {
                    "changed": "Verifier inputs changed after the recorded check.",
                    "changed_during_check": "Verifier inputs changed during the recorded check.",
                    "unavailable": "Could not verify input freshness. Use --check-path for a bounded file selection.",
                }.get(check.get("inputs_revision"))
                if message:
                    lines.append(f"    {message}")
                if check.get("checked_tasks_unverified"):
                    lines.append("    Checked tasks lack a passing receipt for the current verified inputs."
                                 if "inputs_revision" in check else
                                 "    Checked tasks lack a passing receipt for this tasks.md revision.")
            lines.extend(f"    {artifact['path']}" for artifact in item["artifacts"])
            lines.extend(f"    {issue['code']} · {issue.get('message', issue.get('path', ''))}" for issue in item["issues"])
            if item["unsupported"]:
                lines.append("    Unsupported configuration · " + " · ".join(item["unsupported"]))
    return "\n".join(lines) if lines else "No OpenSpec or Spec Kit project detected."
