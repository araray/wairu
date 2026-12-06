"""Review stock OpenSpec merges and publish them in the selected workspace."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from base64 import b64decode, b64encode
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from wairu.plugins.patch_files import (
    MAX_BYTES, MAX_FILES, PreparedFile, apply_prepared_files, inspect_patch_files, open_canonical_directory,
)
from wairu.sessions.journal import UninitializedJournal, contract_digest, default_journal
from wairu.sessions.patch_undo import PatchUndo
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


_SYNC_CATEGORY = "spec-sync"
_SYNC_PREPARED = "spec.sync_prepared"
_SYNC_SETTLED = "spec.sync_settled"


def _sync_events(journal, workspace, stream):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE workspace=? AND category=? AND id=?",
                          (workspace, _SYNC_CATEGORY, stream)).fetchone():
                return list(journal.replay_in(db, workspace, _SYNC_CATEGORY, stream))
    except (FileNotFoundError, UninitializedJournal):
        pass
    return []


def _sync_target(name):
    path = Path(name)
    if (len(path.parts) != 4 or path.parts[:2] != ("openspec", "specs") or path.name != "spec.md"
            or path.parts[2] == ".." or path.as_posix() != name):
        raise SpecError("invalid_sync", f"Invalid canonical spec path: {name}.")
    return path


def _sync_images(edits):
    return [{
        "before": b64encode(edit.before).decode("ascii") if edit.before is not None else None,
        "after": b64encode(edit.after).decode("ascii") if edit.after is not None else None,
        "mode": edit.mode, "installed_mode": edit.post_mode if edit.after is not None else None,
    } for edit in edits]


def _load_sync_images(project, effects, images):
    if len(effects) != len(images) or len(effects) > MAX_FILES:
        raise SpecError("invalid_sync", "The retained sync has an invalid image count.")
    edits = []
    size = 0
    for effect, image in zip(effects, images, strict=True):
        path = project.root / _sync_target(effect["path"])
        before, after = (b64decode(image[key], validate=True) if image[key] is not None else None
                         for key in ("before", "after"))
        mode, installed = image["mode"], image["installed_mode"]
        size += len(before or b"") + len(after or b"")
        if (size > MAX_BYTES or before == after or (_digest(before), _digest(after)) != (effect["before"], effect["after"])
                or any((value is not None if data is None else type(value) is not int or not 0 <= value <= 0o7777)
                       for value, data in ((mode, before), (installed, after)))):
            raise SpecError("invalid_sync", "The retained sync image differs from the approved change.")
        edits.append(PreparedFile(path, before, after, mode, installed_mode=installed))
    return tuple(edits)


def _check_sync_inputs(project, basis, effects):
    if (_change_files(project, Path(basis["item"])) != basis["change_files"]
            or _digest(project.read(Path("openspec/config.yaml"))) != basis["project_config"]):
        raise SpecError("revision_conflict", "The approved sync's change artifacts or configuration changed.")
    for name in basis["targets"].keys() - {effect["path"] for effect in effects}:
        if _digest(project.read(_sync_target(name))) != basis["targets"][name]:
            raise SpecError("revision_conflict", f"An unchanged canonical spec changed at {name}.")


def _apply_sync(project, journal, stream, record, basis, edits, *, resume):
    plan = record["plan"]
    workspace = str(project.root)

    def save(sequence, kind, body):
        journal.append(stream=stream, workspace=workspace, parent=plan["item"], category=_SYNC_CATEGORY,
                       expected_tail=sequence, command=kind, kind=kind, body=body)

    def resolve(raw, *, write=True):
        target = Path(raw)
        if target not in paths or target.resolve() != target:
            raise SpecError("revision_conflict", f"The sync target changed at {raw}.")
        return target

    def staged(images):
        _check_sync_inputs(project, basis, plan["specs"])
        if not resume:
            save(0, _SYNC_PREPARED, {"record": record, "basis": basis, "images": _sync_images(images)})

    _check_sync_inputs(project, basis, plan["specs"])
    paths = {edit.path for edit in edits}
    for edit in edits:
        if edit.before is None:
            with open_canonical_directory(edit.path.parent, create=True):
                pass
    # A crash can leave matching stages before the preparation receipt.
    # Clean those up without adopting any post-image on fresh admission.
    if not resume:
        inspect_patch_files([edit.receipt() for edit in edits], stream, resolve)
    result = apply_prepared_files(edits, stream, resolve, Event(), on_staged=staged, resume=resume)
    if result["status"] != "applied":
        return {**record, **result, "state": "check_patch"}
    _check_sync_inputs(project, basis, plan["specs"])
    settled = {**result, "state": "synced"}
    save(1, _SYNC_SETTLED, settled)
    return {**record, **settled}


def _resume_sync(project, journal, stream, saved, change, apply):
    if len(saved) not in (1, 2) or saved[0]["kind"] != _SYNC_PREPARED:
        raise SpecError("invalid_sync", "The retained sync has an invalid state.")
    body = saved[0]["body"]
    record, basis = body["record"], body["basis"]
    plan = record["plan"]
    if (record["sha256"] != apply or contract_digest(plan) != apply or plan["root"] != str(project.root)
            or plan["item"] != (Path("openspec/changes") / change).as_posix()
            or contract_digest(basis) != plan["archive_preview"]):
        raise SpecError("invalid_sync", "This sync digest belongs to a different change or workspace.")
    if len(saved) == 2:
        if saved[1]["kind"] != _SYNC_SETTLED or saved[1]["body"].get("state") != "synced":
            raise SpecError("invalid_sync", "The retained sync has an invalid settlement.")
        return {**record, **saved[1]["body"]}
    edits = _load_sync_images(project, plan["specs"], body["images"])
    return _apply_sync(project, journal, stream, record, basis, edits, resume=True)


def _preview_sync(cwd, settings, change, *, executable, timeout):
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
    if sum(len(before[name] or b"") + len(after[name] or b"") for name in paths) > MAX_BYTES:
        raise SpecError("artifact_limit", "This sync exceeds the native patch byte limit.")
    effects = [{"path": name, "before": _digest(before[name]), "after": _digest(after[name])} for name in sorted(paths)]
    preview = {"root": str(project.root), "item": snapshot["item"], "archive_preview": baseline["sha256"],
               "specs": effects}
    revision = contract_digest(preview)
    record = {"schema": "wairu.spec.sync/v1", "plan": preview, "sha256": revision}
    return record, snapshot, before, after


def sync(cwd: Path, settings: SpecSettings, change: str, *, executable: str | None = None,
         apply: str | None = None, timeout: int = 45) -> dict:
    """Preview a stock merge or settle the retained approval in its original workspace."""
    if apply is None:
        record, _, _, _ = _preview_sync(cwd, settings, change, executable=executable, timeout=timeout)
        return {**record, "state": "ready"}
    if not re.fullmatch(r"[0-9a-f]{64}", apply):
        raise SpecError("invalid_sync", "Use the exact SHA-256 from the sync preview.")
    project = resolve_project(cwd, settings, "openspec")
    journal = default_journal()
    workspace = str(project.root)
    stream = contract_digest({"spec_sync": apply})[:32]
    forecast = None
    if not _sync_events(journal, workspace, stream):
        forecast = _preview_sync(cwd, settings, change, executable=executable, timeout=timeout)
    with PatchUndo(journal, project.root).claim():
        if saved := _sync_events(journal, workspace, stream):
            return _resume_sync(project, journal, stream, saved, change, apply)
        if forecast is None:
            raise SpecError("invalid_sync", "The retained sync is no longer available in this workspace.")
        record, basis, before, after = forecast
        if apply != record["sha256"]:
            raise SpecError("revision_conflict", "The sync preview changed. Review it again.")
        edits = []
        for effect in record["plan"]["specs"]:
            name = effect["path"]
            path = project.root / _sync_target(name)
            mode = stat.S_IMODE(path.stat(follow_symlinks=False).st_mode) if before[name] is not None else None
            edits.append(PreparedFile(path, before[name], after[name], mode))
        return _apply_sync(project, journal, stream, record, basis, tuple(edits), resume=False)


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
