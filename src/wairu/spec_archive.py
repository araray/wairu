"""Review OpenSpec merges and publish them in the selected workspace."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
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
from wairu.spec_archive_move import directory_identity, move_directory
from wairu.specflow import BASELINES, SpecError, SpecSettings, parse_metadata, resolve_project


_CONFIG = Path("openspec/config.yaml")
_SPECS = Path("openspec/specs")
_SCHEMAS = Path("openspec/schemas")
_STOCK_SCHEMA = _SCHEMAS / "spec-driven/schema.yaml"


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
    snapshot = _capture_inputs(project, item)
    cli = _pinned_program(executable, project.root, timeout)
    with TemporaryDirectory(prefix="wairu-spec-validate-") as temporary:
        private = Path(temporary)
        _stage_inputs(project, snapshot, private)
        result = _invoke([str(cli), "validate", "--type", "change", "--strict", "--json", "--", item.name],
                         private, timeout)
    try:
        upstream = json.loads(result.stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpecError("invalid_delegate_result", "OpenSpec returned no structured validator result.") from exc
    if not isinstance(upstream, dict):
        raise SpecError("invalid_delegate_result", "OpenSpec returned no structured validator result.")
    root = upstream.get("root")
    if isinstance(root, dict) and root.get("path") == str(private):
        root["path"] = str(project.root)
    return {"schema": "wairu.spec.validation/v1", "framework": "openspec", "root": str(project.root),
            "item": item.as_posix(), "validator": f"openspec/{BASELINES['openspec']}",
            "valid": result.returncode == 0, "upstream": upstream}


def _tree(project, root: Path) -> tuple[dict[str, str], list[str]]:
    paths = [root]
    files = {}
    directories = []
    visited = 0
    while paths:
        path = paths.pop()
        with project._directory(path) as (directory, handle):
            with os.scandir(handle if handle is not None else directory) as entries:
                for entry in entries:
                    visited += 1
                    if visited > project.settings.max_items:
                        raise SpecError("item_limit", f"{root} exceeds the configured tree entry limit.")
                    source = path / entry.name
                    kind = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISDIR(kind):
                        paths.append(source)
                        directories.append(source.relative_to(root).as_posix())
                    elif stat.S_ISREG(kind):
                        data = project.read(source)
                        if data is None:
                            raise SpecError("revision_conflict", f"{source} changed during inspection.")
                        files[source.as_posix()] = _digest(data)
                    else:
                        raise SpecError("unreadable_artifact", f"OpenSpec requires a regular tree at {source}.")
    return files, sorted(directories)


def _capture_inputs(project, item: Path, *, skip_specs=False):
    files, directories = _tree(project, item)
    config = project.read(_CONFIG)
    metadata_path = item / ".openspec.yaml"
    local = project.read(metadata_path)
    if _digest(local) != files.get(metadata_path.as_posix()):
        raise SpecError("revision_conflict", f"{metadata_path} changed during inspection.")
    metadata = parse_metadata(_CONFIG, config)
    schema_name = parse_metadata(metadata_path, local).get("schema", metadata.get("schema", "spec-driven"))
    inventory = project.inventory(item)
    if inventory["schema_name"] != schema_name:
        raise SpecError("revision_conflict", "The selected OpenSpec schema changed during inspection.")
    if problems := inventory["unsupported"]:
        raise SpecError("unsupported_config", "Use a stock or repository-local OpenSpec schema and store.",
                        candidates=problems)
    graph = inventory.get("artifact_graph")
    schema_tree = None
    if graph:
        schema_file = Path(graph["path"])
        schema_files, schema_dirs = _tree(project, schema_file.parent)
        if schema_files.get(graph["path"]) != graph["sha256"]:
            raise SpecError("revision_conflict", "The selected OpenSpec schema changed during inspection.")
        schema_tree = {"name": graph["name"], "path": graph["path"], "files": schema_files, "dirs": schema_dirs}
    targets = {}
    if not skip_specs:
        # Match the pinned CLI's recursive discovery. A root spec.md and dot entries are ignored.
        base = item / "specs"
        for name in sorted(files):
            path = Path(name)
            if path.name != "spec.md" or not path.is_relative_to(base):
                continue
            tail = path.relative_to(base)
            if len(tail.parts) < 2 or any(part.startswith(".") for part in tail.parts):
                continue
            target = _sync_target((_SPECS / tail).as_posix())
            targets[target.as_posix()] = _digest(project.read(target))
    snapshot = {"item": item.as_posix(), "targets": targets, "change_files": files,
                "change_dirs": directories, "project_config": _digest(config),
                "schema_tree": schema_tree, "tasks": inventory["tasks"]}
    _check_merge_inputs(project, snapshot, ())
    return snapshot


def _archive_basis(project, change, *, executable, skip_specs, timeout):
    item = project.select_item(change)
    snapshot = _capture_inputs(project, item, skip_specs=skip_specs)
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
    command = [str(executable_path), "archive", "--yes", "--json"]
    if skip_specs:
        command.append("--skip-specs")
    command.extend(("--", item.name))
    with executable_path.open("rb") as program:
        program_revision = hashlib.file_digest(program, "sha256").hexdigest()
    return {**snapshot, "root": str(project.root), "argv": command,
            "upstream_version": BASELINES["openspec"], "destination": destination.as_posix(),
            "program_revision": program_revision}


def _merge_events(journal, workspace, stream, category):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE workspace=? AND category=? AND id=?",
                          (workspace, category, stream)).fetchone():
                return list(journal.replay_in(db, workspace, category, stream))
    except (FileNotFoundError, UninitializedJournal):
        pass
    return []


def _sync_target(name):
    path = Path(name)
    if (len(path.parts) < 4 or path.parts[:2] != _SPECS.parts or path.name != "spec.md"
            or any(part.startswith(".") for part in path.parts[2:]) or path.as_posix() != name):
        raise SpecError("invalid_sync", f"Invalid canonical spec path: {name}.")
    return path


def _sync_images(edits):
    return [{
        "before": b64encode(edit.before).decode("ascii") if edit.before is not None else None,
        "after": b64encode(edit.after).decode("ascii") if edit.after is not None else None,
        "mode": edit.mode, "installed_mode": edit.post_mode if edit.after is not None else None,
    } for edit in edits]


def _load_sync_images(project, effects, images, *, unstaged=False):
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
        modes = [(mode, before)]
        if not (unstaged and before is None and installed is None):
            modes.append((installed, after))
        if (size > MAX_BYTES or before == after or (_digest(before), _digest(after)) != (effect["before"], effect["after"])
                or any((value is not None if data is None else type(value) is not int or not 0 <= value <= 0o7777)
                       for value, data in modes)):
            raise SpecError("invalid_sync", "The retained sync image differs from the approved change.")
        edits.append(PreparedFile(path, before, after, mode, installed_mode=installed))
    return tuple(edits)


def _check_merge_inputs(project, basis, effects, *, archive_plan=None):
    item = Path(basis["item"])
    observed = item
    if archive_plan is not None:
        destination = Path(basis["destination"])
        if os.path.lexists(project.root / destination):
            if os.path.lexists(project.root / item):
                raise SpecError("archive_exists", f"{destination} already exists.")
            observed = destination
        with project._directory(observed) as (directory, handle):
            if directory_identity(directory, handle) != archive_plan["change_identity"]:
                raise SpecError("archive_path_changed", "The approved change directory was replaced.")
    observed_files, directories = _tree(project, observed)
    files = {(item / Path(name).relative_to(observed)).as_posix(): digest for name, digest in observed_files.items()}
    if (files != basis["change_files"] or ("change_dirs" in basis and directories != basis["change_dirs"])
            or _digest(project.read(_CONFIG)) != basis["project_config"]):
        raise SpecError("revision_conflict", "The approved change artifacts or configuration changed.")
    if "schema_tree" in basis:
        schema = basis["schema_tree"]
        if schema is None:
            schema_changed = project.read(_STOCK_SCHEMA) is not None
        else:
            try:
                schema_changed = _tree(project, Path(schema["path"]).parent) != (schema["files"], schema["dirs"])
            except FileNotFoundError:
                schema_changed = True
        if schema_changed:
            raise SpecError("revision_conflict", "The approved OpenSpec schema tree changed.")
    for name in basis["targets"].keys() - {effect["path"] for effect in effects}:
        if _digest(project.read(_sync_target(name))) != basis["targets"][name]:
            raise SpecError("revision_conflict", f"An unchanged canonical spec changed at {name}.")
    return observed != item


def _apply_merge(project, journal, stream, record, basis, edits, *, mode, resume):
    plan = record["plan"]
    workspace = str(project.root)

    def save(sequence, kind, body):
        journal.append(stream=stream, workspace=workspace, parent=plan["item"], category=f"spec-{mode}",
                       expected_tail=sequence, command=kind, kind=kind, body=body)

    def resolve(raw, *, write=True):
        target = Path(raw)
        if target not in paths or target.resolve() != target:
            raise SpecError("revision_conflict", f"The sync target changed at {raw}.")
        return target

    def check():
        return _check_merge_inputs(project, basis, plan["specs"], archive_plan=plan if mode == "archive" else None)

    def staged(images):
        if check():
            raise SpecError("archive_path_changed", "The change moved while staging the approved specs.")
        if not resume:
            save(0, f"spec.{mode}_prepared", {"record": record, "basis": basis, "images": _sync_images(images)})

    def require_installed():
        if any(row["state"] != "after" for row in inspect_patch_files(manifest, None, resolve)):
            raise SpecError("archive_path_changed", "A canonical spec no longer matches the approved archive result.")

    moved = check()
    paths = {edit.path for edit in edits}
    manifest = [edit.receipt() for edit in edits]
    if moved:
        if not resume:
            raise SpecError("archive_path_changed", "The change moved before archive admission.")
        rows = inspect_patch_files(manifest, stream, resolve)
        if any(row["state"] != "after" for row in rows):
            raise SpecError("archive_path_changed", "The archived change has a canonical spec outside the approved result.")
        result = {"status": "applied", "files": rows}
    else:
        for edit in edits:
            if edit.before is None:
                with open_canonical_directory(edit.path.parent, create=True):
                    pass
        # A crash can leave stages before preparation. A new admission
        # clears matching stages without adopting any live post-image.
        if not resume:
            inspect_patch_files(manifest, stream, resolve)
        result = apply_prepared_files(edits, stream, resolve, Event(), on_staged=staged, resume=resume)
    if result["status"] != "applied":
        return {**record, **result, "state": "check_patch"}
    if mode == "archive" and not moved:
        def check_before_move():
            if check():
                raise SpecError("archive_path_changed", "The approved change moved before archive publication.")
            require_installed()

        source = project.root / basis["item"]
        destination = project.root / basis["destination"]
        move_directory(source, destination, plan["change_identity"], check_before_move)
        require_installed()
    if check() != (mode == "archive"):
        raise SpecError("archive_path_changed", "The approved archive destination could not be confirmed.")
    settled = {**result, "state": "archived" if mode == "archive" else "synced"}
    save(1, f"spec.{mode}_settled", settled)
    return {**record, **settled}


def _resume_merge(project, journal, stream, saved, change, apply, mode, *, skip_specs):
    if len(saved) not in (1, 2) or saved[0]["kind"] != f"spec.{mode}_prepared":
        raise SpecError("invalid_merge", f"The retained {mode} has an invalid state.")
    body = saved[0]["body"]
    record, basis = body["record"], body["basis"]
    plan = record["plan"]
    if (record["sha256"] != apply or contract_digest(plan) != apply or plan["root"] != str(project.root)
            or plan["item"] != (Path("openspec/changes") / change).as_posix()
            or contract_digest(basis) != plan["archive_preview"]):
        raise SpecError("invalid_merge", f"This {mode} digest belongs to a different change or workspace.")
    if skip_specs and "--skip-specs" not in basis["argv"]:
        raise SpecError("invalid_merge", "This archive digest includes canonical spec edits. Review a separate --skip-specs preview.")
    if len(saved) == 2:
        state = "archived" if mode == "archive" else "synced"
        if saved[1]["kind"] != f"spec.{mode}_settled" or saved[1]["body"].get("state") != state:
            raise SpecError("invalid_merge", f"The retained {mode} has an invalid settlement.")
        return {**record, **saved[1]["body"]}
    edits = _load_sync_images(project, plan["specs"], body["images"])
    return _apply_merge(project, journal, stream, record, basis, edits, mode=mode, resume=True)


def _stage_inputs(project, snapshot, private):
    _check_merge_inputs(project, snapshot, ())
    targets = snapshot["targets"]
    sources = {**snapshot["change_files"], **targets, _CONFIG.as_posix(): snapshot["project_config"]}
    (private / _SPECS).mkdir(parents=True)
    root = private / snapshot["item"]
    root.mkdir(parents=True)
    for name in snapshot["change_dirs"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    if schema := snapshot["schema_tree"]:
        sources.update(schema["files"])
        root = private / Path(schema["path"]).parent
        for name in schema["dirs"]:
            (root / name).mkdir(parents=True, exist_ok=True)
    before = {}
    for name, expected in sources.items():
        data = project.read(Path(name))
        if _digest(data) != expected:
            raise SpecError("revision_conflict", f"OpenSpec input changed at {name}.")
        if data is not None:
            target = private / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if name in targets:
            before[name] = data
    return before


def _forecast_merge(project, snapshot, timeout):
    targets = snapshot["targets"]
    with TemporaryDirectory(prefix="wairu-spec-merge-") as temporary:
        private = Path(temporary)
        before = _stage_inputs(project, snapshot, private)
        with Path(snapshot["argv"][0]).open("rb") as program:
            if hashlib.file_digest(program, "sha256").hexdigest() != snapshot["program_revision"]:
                raise SpecError("revision_conflict", "The OpenSpec executable changed while preparing the merge.")
        result = _invoke(snapshot["argv"], private, timeout)
        try:
            payload = json.loads(result.stdout)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SpecError("delegate_unconfirmed", "OpenSpec returned no complete isolated merge result.") from exc
        if result.returncode or not isinstance(payload, dict) or not payload.get("archive"):
            raise SpecError("merge_preview_failed", "OpenSpec refused the isolated merge. Run upstream validation on the change.")
        staged_project = resolve_project(private, project.settings, "openspec")
        observed, _ = _tree(staged_project, _SPECS)
        if unexpected := observed.keys() - targets.keys():
            raise SpecError("unexpected_merge_target", "OpenSpec wrote an undeclared canonical file.",
                            candidates=sorted(unexpected))
        after = {name: staged_project.read(Path(name)) for name in targets}
    paths = [name for name in targets if before[name] != after[name]]
    if len(paths) > MAX_FILES:
        raise SpecError("item_limit", "This merge exceeds the native patch file-count limit.")
    if sum(len(before[name] or b"") + len(after[name] or b"") for name in paths) > MAX_BYTES:
        raise SpecError("artifact_limit", "This merge exceeds the native patch byte limit.")
    effects = [{"path": name, "before": _digest(before[name]), "after": _digest(after[name])} for name in sorted(paths)]
    return effects, {name: before[name] for name in paths}, {name: after[name] for name in paths}, payload


def _preview_merge(project, change, *, executable, skip_specs, timeout, mode):
    snapshot = _archive_basis(project, change, executable=executable, skip_specs=skip_specs, timeout=timeout)
    effects, before, after, payload = _forecast_merge(project, snapshot, timeout)
    preview = {"root": str(project.root), "item": snapshot["item"], "archive_preview": contract_digest(snapshot),
               "specs": effects}
    if schema := snapshot["schema_tree"]:
        preview["schema_name"] = schema["name"]
    if mode == "archive":
        with project._directory(Path(snapshot["item"])) as (directory, handle):
            identity = directory_identity(directory, handle)
        preview = {**snapshot, **preview, "change_identity": identity}
    record = {"schema": f"wairu.spec.{mode}/v1", "plan": preview, "sha256": contract_digest(preview)}
    if mode == "archive":
        upstream_archive = payload["archive"] if isinstance(payload["archive"], dict) else {}
        destination = Path(snapshot["destination"])
        record["upstream"] = {
            "archive": {"archivedAs": destination.name, "change": change,
                        "path": str(project.root / destination),
                        "specsUpdated": upstream_archive.get("specsUpdated", bool(effects)) is True},
            "root": {"path": str(project.root), "source": "nearest"},
        }
    return record, snapshot, before, after


def _forecast_images(project, record, before, after):
    edits = []
    for effect in record["plan"]["specs"]:
        name = effect["path"]
        path = project.root / _sync_target(name)
        mode = stat.S_IMODE(path.stat(follow_symlinks=False).st_mode) if before[name] is not None else None
        edits.append(PreparedFile(path, before[name], after[name], mode))
    return tuple(edits)


def _merge(cwd, settings, change, *, executable, skip_specs, apply, timeout, mode):
    project = resolve_project(cwd, settings, "openspec")
    if apply is None:
        record, _, _, _ = _preview_merge(project, change, executable=executable, skip_specs=skip_specs,
                                         timeout=timeout, mode=mode)
        return {**record, "state": "ready"}
    if not re.fullmatch(r"[0-9a-f]{64}", apply):
        raise SpecError("invalid_merge", f"Use the exact SHA-256 from the {mode} preview.")
    journal = default_journal()
    workspace = str(project.root)
    category = f"spec-{mode}"
    stream = contract_digest({f"spec_{mode}": apply})[:32]
    forecast = None
    if not _merge_events(journal, workspace, stream, category):
        forecast = _preview_merge(project, change, executable=executable, skip_specs=skip_specs,
                                  timeout=timeout, mode=mode)
    with PatchUndo(journal, project.root).claim():
        if saved := _merge_events(journal, workspace, stream, category):
            return _resume_merge(project, journal, stream, saved, change, apply, mode, skip_specs=skip_specs)
        if forecast is None:
            raise SpecError("invalid_merge", f"The retained {mode} is no longer available in this workspace.")
        record, basis, before, after = forecast
        if apply != record["sha256"]:
            raise SpecError("revision_conflict", f"The {mode} preview changed. Review it again.")
        edits = _forecast_images(project, record, before, after)
        return _apply_merge(project, journal, stream, record, basis, edits, mode=mode, resume=False)


def sync(cwd: Path, settings: SpecSettings, change: str, *, executable: str | None = None,
         apply: str | None = None, timeout: int = 45) -> dict:
    """Preview a stock merge or settle the original sync approval."""
    return _merge(cwd, settings, change, executable=executable, skip_specs=False, apply=apply, timeout=timeout, mode="sync")


def archive(cwd: Path, settings: SpecSettings, change: str, *, executable: str | None = None,
            skip_specs: bool = False, apply: str | None = None, timeout: int = 45) -> dict:
    """Publish an approved stock merge followed by a recoverable archive move."""
    return _merge(cwd, settings, change, executable=executable, skip_specs=skip_specs, apply=apply,
                  timeout=timeout, mode="archive")


_BULK_CATEGORY = "spec-bulk-archive"
_BULK_PREPARED = "spec.bulk_archive_prepared"
_BULK_MEMBER = "spec.bulk_archive_member"
_BULK_SETTLED = "spec.bulk_archive_settled"


def _bulk_preview(plans):
    targets = Counter(path for plan in plans for path in plan["targets"])
    overlaps = sorted(path for path, count in targets.items() if count > 1)
    return {"schema": "wairu.spec.bulk-archive/v1", "plans": plans, "overlaps": overlaps,
            "sha256": contract_digest(plans)}


def _bulk_unoverlapped(record):
    if record["overlaps"]:
        raise SpecError("overlapping_specs", "Choose an explicit sequence of individual archives for the overlapping specifications.",
                        candidates=record["overlaps"])


def _bulk_append(db, journal, workspace, stream, sequence, kind, body):
    return journal.append_in_transaction(db, stream=stream, workspace=workspace, parent=workspace,
                                         category=_BULK_CATEGORY, expected_tail=sequence,
                                         command=f"{kind}/{sequence}", kind=kind, body=body)


def _prepare_bulk(project, journal, workspace, stream, record, forecasts):
    members = []
    for child, basis, before, after in forecasts:
        if _check_merge_inputs(project, basis, child["plan"]["specs"], archive_plan=child["plan"]):
            raise SpecError("archive_path_changed", "A bulk archive member moved before admission.")
        for name, value in before.items():
            if project.read(_sync_target(name)) != value:
                raise SpecError("revision_conflict", f"A bulk archive input changed at {name}.")
        images = _sync_images(_forecast_images(project, child, before, after))
        members.append({"record": child, "basis": basis, "images": images})
    with journal.transaction(write=True) as db:
        sequence = _bulk_append(db, journal, workspace, stream, 0, _BULK_PREPARED, record)
        for member in members:
            sequence = _bulk_append(db, journal, workspace, stream, sequence, _BULK_MEMBER, member)


def _run_bulk(project, journal, workspace, stream, saved, requested, apply):
    if not saved or saved[0]["kind"] != _BULK_PREPARED:
        raise SpecError("invalid_merge", "The retained bulk archive opening is unavailable.")
    record = saved[0]["body"]
    plans = record["plans"]
    selected = [Path(plan["item"]).name for plan in plans]
    if (record != _bulk_preview(plans) or record["sha256"] != apply or not selected
            or (requested and selected != requested) or any(plan["root"] != workspace for plan in plans)):
        raise SpecError("invalid_merge", "This bulk digest belongs to a different workspace or change selection.")
    _bulk_unoverlapped(record)
    tail = len(plans) + 1
    complete = len(saved) == tail + 1 and saved[-1]["kind"] == _BULK_SETTLED
    members = saved[1:tail]
    if (len(members) != len(plans) or (not complete and len(saved) != tail)
            or any(row["kind"] != _BULK_MEMBER or row["body"]["record"]["plan"] != plan
                   or contract_digest(row["body"]["basis"]) != plan["archive_preview"]
                   for row, plan in zip(members, plans, strict=True))):
        raise SpecError("invalid_merge", "The retained bulk archive has an invalid member list.")

    receipts = []
    for change, row in zip(selected, members, strict=True):
        child, basis = row["body"]["record"], row["body"]["basis"]
        digest = contract_digest(child["plan"])
        if child["sha256"] != digest:
            raise SpecError("invalid_merge", "A retained archive differs from its approved plan.")
        child_stream = contract_digest({"spec_archive": digest})[:32]
        try:
            previous = _merge_events(journal, workspace, child_stream, "spec-archive")
            if complete and (len(previous) != 2 or previous[-1]["kind"] != "spec.archive_settled"):
                raise SpecError("invalid_merge", "The settled bulk archive is missing a child receipt.")
            if previous:
                receipt = _resume_merge(project, journal, child_stream, previous, change, digest, "archive", skip_specs=False)
            else:
                edits = _load_sync_images(project, child["plan"]["specs"], row["body"]["images"], unstaged=True)
                receipt = _apply_merge(project, journal, child_stream, child, basis, edits, mode="archive", resume=False)
        except (SpecError, OSError, ValueError, sqlite3.Error) as exc:
            receipt = {"state": "check_upstream", "change": change, "error": str(exc)}
        receipts.append(receipt)
        if receipt["state"] != "archived":
            return {**record, "state": "check_upstream", "receipts": receipts}
    if not complete:
        with journal.transaction(write=True) as db:
            _bulk_append(db, journal, workspace, stream, tail, _BULK_SETTLED, {})
    return {**record, "state": "archived", "receipts": receipts}


def _bulk_forecasts(project, selected, executable, timeout, retain):
    plans, forecasts = [], []
    total = 0
    for change in selected:
        forecast = _preview_merge(project, change, executable=executable, skip_specs=False, timeout=timeout, mode="archive")
        child, _, before, after = forecast
        total += sum(len(data or b"") for images in (before, after) for data in images.values())
        if total > project.settings.bulk_archive_max_bytes:
            raise SpecError("artifact_limit", "The bulk archive exceeds wairu.spec_workflows.bulk_archive_max_bytes.")
        plans.append(child["plan"])
        if retain:
            forecasts.append(forecast)
    return _bulk_preview(plans), forecasts


def bulk_archive(cwd: Path, settings: SpecSettings, changes: list[str], *, executable: str | None = None,
                 apply: str | None = None, timeout: int = 45) -> dict:
    project = resolve_project(cwd, settings, "openspec")
    workspace = str(project.root)
    requested = list(dict.fromkeys(changes))
    journal = default_journal() if apply is not None else None
    if apply is not None and not re.fullmatch(r"[0-9a-f]{64}", apply):
        raise SpecError("invalid_merge", "Use the exact SHA-256 from the bulk archive preview.")
    stream = contract_digest({"spec_bulk_archive": apply})[:32]
    if journal is not None and _merge_events(journal, workspace, stream, _BULK_CATEGORY):
        with PatchUndo(journal, project.root).claim():
            saved = _merge_events(journal, workspace, stream, _BULK_CATEGORY)
            return _run_bulk(project, journal, workspace, stream, saved, requested, apply)
    selected = requested or [path.name for path in project.item_paths()]
    if not selected:
        raise SpecError("missing_item", "No active OpenSpec changes are available to archive.")
    record, forecasts = _bulk_forecasts(project, selected, executable, timeout, retain=apply is not None)
    if apply is None:
        return {**record, "state": "overlap" if record["overlaps"] else "ready"}
    _bulk_unoverlapped(record)
    if apply != record["sha256"]:
        raise SpecError("revision_conflict", "The bulk archive preview changed. Review it again.")
    with PatchUndo(journal, project.root).claim():
        if not (saved := _merge_events(journal, workspace, stream, _BULK_CATEGORY)):
            _prepare_bulk(project, journal, workspace, stream, record, forecasts)
            saved = _merge_events(journal, workspace, stream, _BULK_CATEGORY)
        return _run_bulk(project, journal, workspace, stream, saved, requested, apply)
