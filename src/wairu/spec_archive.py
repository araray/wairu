"""Review and apply an archive using an explicitly selected OpenSpec CLI."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from wairu.sessions.journal import contract_digest
from wairu.specflow import BASELINES, SpecError, SpecSettings, resolve_project


def _digest(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


def _program(executable: str | None) -> Path:
    found = shutil.which(executable or "openspec")
    if found is None:
        raise SpecError("delegate_missing", "Choose an installed OpenSpec CLI with --upstream.")
    return Path(found).resolve()


def _invoke(command: list[str], root: Path, timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, cwd=root, env={**os.environ, "OPENSPEC_TELEMETRY": "0"},
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SpecError("delegate_unconfirmed", "The OpenSpec CLI did not return a complete result. Inspect project status.") from exc


def _pinned_program(executable: str | None, root: Path, timeout: int) -> Path:
    path = _program(executable)
    version = _invoke([str(path), "--version"], root, timeout)
    if version.returncode or version.stdout.decode("utf-8", errors="replace").strip() != BASELINES["openspec"]:
        raise SpecError("delegate_version", f"Use OpenSpec {BASELINES['openspec']} for this integration.")
    return path


def validate_with_openspec(cwd: Path, settings: SpecSettings, change: str | None, *,
                           executable: str, timeout: int = 45) -> dict:
    project = resolve_project(cwd, settings, "openspec")
    item = project.select_item(change)
    if problems := project.compatibility(item)["unsupported"]:
        raise SpecError("unsupported_config", "Use the stock repository-local OpenSpec profile.",
                        candidates=problems)
    cli = _pinned_program(executable, project.root, timeout)
    result = _invoke([str(cli), "validate", "--type", "change", "--strict", "--json", "--", item.name],
                     project.root, timeout)
    try:
        upstream = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpecError("invalid_delegate_result", "OpenSpec returned no structured validator result.") from exc
    if not isinstance(upstream, dict):
        raise SpecError("invalid_delegate_result", "OpenSpec returned no structured validator result.")
    return {"schema": "wairu.spec.validation/v1", "framework": "openspec", "root": str(project.root),
            "item": item.as_posix(), "validator": f"openspec/{BASELINES['openspec']}",
            "valid": result.returncode == 0, "upstream": upstream}


def _change_files(project, item: Path) -> dict[str, str]:
    paths = [item]
    files = {}
    visited = 0
    while paths:
        path = paths.pop()
        with project._directory(path) as (directory, handle):
            with os.scandir(handle if handle is not None else directory) as entries:
                for entry in entries:
                    visited += 1
                    if visited > project.settings.max_items:
                        raise SpecError("item_limit", "The archive change tree exceeds the configured entry limit.")
                    source = path / entry.name
                    kind = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISDIR(kind):
                        paths.append(source)
                    elif stat.S_ISREG(kind):
                        data = project.read(source)
                        if data is None:
                            raise SpecError("revision_conflict", "The archive input changed during inspection.")
                        files[source.as_posix()] = _digest(data)
                    else:
                        raise SpecError("unreadable_artifact", f"Archive requires a regular change tree at {source}.")
    return files


def archive(cwd: Path, settings: SpecSettings, change: str, *, executable: str | None = None,
            skip_specs: bool = False, apply: str | None = None, timeout: int = 45) -> dict:
    project = resolve_project(cwd, settings, "openspec")
    item = project.select_item(change)
    if problems := project.compatibility(item)["unsupported"]:
        raise SpecError("unsupported_config", "Use the stock repository-local OpenSpec profile.",
                        candidates=problems)
    archive_root = Path("openspec/changes/archive")
    try:
        with project._directory(archive_root):
            pass
    except FileNotFoundError:
        pass
    dated = datetime.now(timezone.utc).date().isoformat()
    destination = archive_root / f"{dated}-{item.name}"
    if (project.root / destination).exists() or (project.root / destination).is_symlink():
        raise SpecError("archive_exists", f"{destination.as_posix()} already exists.")
    executable_path = _pinned_program(executable, project.root, timeout)
    targets = {}
    if not skip_specs:
        for name in project.directories(item / "specs"):
            target = Path("openspec/specs") / name / "spec.md"
            targets[target.as_posix()] = _digest(project.read(target))
    command = [str(executable_path), "archive", "--yes", "--json"]
    if skip_specs:
        command.append("--skip-specs")
    command.extend(("--", item.name))
    with executable_path.open("rb") as program:
        program_revision = hashlib.file_digest(program, "sha256").hexdigest()
    preview = {"root": str(project.root), "item": item.as_posix(), "argv": command,
               "upstream_version": BASELINES["openspec"], "targets": targets,
               "destination": destination.as_posix(), "program_revision": program_revision,
               "change_files": _change_files(project, item),
               "project_config": _digest(project.read(Path("openspec/config.yaml"))),
               "tasks": project.inventory(item)["tasks"]}
    revision = contract_digest(preview)
    record = {"schema": "wairu.spec.archive/v1", "plan": preview, "sha256": revision}
    if apply is None:
        return {**record, "state": "ready"}
    if apply != revision:
        raise SpecError("revision_conflict", "The archive preview changed. Review it again.")
    result = _invoke(command, project.root, timeout)
    try:
        payload = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpecError("delegate_unconfirmed", "Inspect current specs and archive state before retrying.") from exc
    if not isinstance(payload, dict):
        raise SpecError("delegate_unconfirmed", "Inspect current specs and archive state before retrying.")
    return {**record, "state": "archived" if result.returncode == 0 and payload.get("archive") else "check_upstream",
            "upstream": payload}


def sync(cwd: Path, settings: SpecSettings, change: str, *, executable: str | None = None,
         apply: str | None = None, timeout: int = 45) -> dict:
    """Calculate the upstream spec merge in a private copy, retaining the live change."""
    from wairu.plugins.patch_files import (
        MAX_FILES,
        PreparedFile,
        apply_prepared_files,
        open_canonical_directory,
    )

    baseline = archive(cwd, settings, change, executable=executable, timeout=timeout)
    project = resolve_project(cwd, settings, "openspec")
    snapshot = baseline["plan"]
    stock_cli = snapshot["argv"][0]
    targets = snapshot["targets"]
    sources = {**snapshot["change_files"], **targets, "openspec/config.yaml": snapshot["project_config"]}
    before = {}
    with TemporaryDirectory(prefix="wairu-spec-sync-") as temporary:
        private = Path(temporary)
        for name, expected in sources.items():
            data = project.read(Path(name))
            if _digest(data) != expected:
                raise SpecError("revision_conflict", f"Sync input changed at {name}.")
            if data is not None:
                target = private / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if name in targets:
                before[name] = data
        staged = archive(private, settings, change, executable=stock_cli, timeout=timeout)
        forecast = archive(private, settings, change, executable=stock_cli, apply=staged["sha256"], timeout=timeout)
        if forecast["state"] != "archived":
            raise SpecError("sync_preview_failed", "OpenSpec refused the isolated merge. Run upstream validation on the change.")
        staged_project = resolve_project(private, settings, "openspec")
        after = {name: staged_project.read(Path(name)) for name in targets}
    paths = [name for name in targets if before[name] != after[name]]
    if len(paths) > MAX_FILES:
        raise SpecError("item_limit", "This sync exceeds the native patch file-count limit.")
    effects = [{"path": name, "before": _digest(before[name]), "after": _digest(after[name])} for name in paths]
    preview = {"root": str(project.root), "item": snapshot["item"], "archive_preview": baseline["sha256"],
               "specs": effects}
    revision = contract_digest(preview)
    record = {"schema": "wairu.spec.sync/v1", "plan": preview, "sha256": revision}
    if apply is None:
        return {**record, "state": "ready"}
    if apply != revision:
        raise SpecError("revision_conflict", "The sync preview changed. Review it again.")
    if not paths:
        return {**record, "state": "synced", "files": []}
    plan = []
    for name in paths:
        path = project.root / name
        if before[name] is None:
            with open_canonical_directory(path.parent, create=True):
                pass
        mode = stat.S_IMODE(path.stat(follow_symlinks=False).st_mode) if before[name] is not None else None
        plan.append(PreparedFile(path, before[name], after[name], mode))

    def exact_target(raw: str, *, write: bool = True) -> Path:
        target = Path(raw)
        if target.relative_to(project.root).as_posix() not in paths or target.resolve() != target:
            raise SpecError("revision_conflict", f"The sync target changed at {raw}.")
        return target

    result = apply_prepared_files(tuple(plan), revision[:32], exact_target, Event())
    return {**record, **result, "state": "synced" if result["status"] == "applied" else "check_patch"}


def bulk_archive(cwd: Path, settings: SpecSettings, changes: list[str], *, executable: str | None = None,
                 apply: str | None = None, timeout: int = 45) -> dict:
    project = resolve_project(cwd, settings, "openspec")
    selected = list(dict.fromkeys(changes)) or [path.name for path in project.item_paths()]
    if not selected:
        raise SpecError("missing_item", "No active OpenSpec changes are available to archive.")
    previews = [archive(cwd, settings, change, executable=executable, timeout=timeout) for change in selected]
    targets = Counter(path for preview in previews for path in preview["plan"]["targets"])
    overlaps = sorted(path for path, count in targets.items() if count > 1)
    plans = [preview["plan"] for preview in previews]
    revision = contract_digest(plans)
    record = {"schema": "wairu.spec.bulk-archive/v1", "plans": plans, "overlaps": overlaps, "sha256": revision}
    if apply is None:
        return {**record, "state": "ready" if not overlaps else "overlap"}
    if overlaps:
        raise SpecError("overlapping_specs", "Choose an explicit sequence of individual archives for the overlapping specifications.",
                        candidates=overlaps)
    if apply != revision:
        raise SpecError("revision_conflict", "The bulk archive preview changed. Review it again.")
    receipts = []
    for change, preview in zip(selected, previews, strict=True):
        try:
            receipt = archive(cwd, settings, change, executable=executable, apply=preview["sha256"], timeout=timeout)
        except (SpecError, ValueError, OSError) as exc:
            receipts.append({"state": "check_upstream", "change": change, "error": str(exc)})
            return {**record, "state": "check_upstream", "receipts": receipts}
        receipts.append(receipt)
        if receipt["state"] != "archived":
            return {**record, "state": "check_upstream", "receipts": receipts}
    return {**record, "state": "archived", "receipts": receipts}
