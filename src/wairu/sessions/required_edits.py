"""Require exact paths to have settled native file changes in a coding turn."""

import json
import re
from pathlib import Path, PurePosixPath

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.plugins.patch_files import MAX_FILES, PATCH_FILES, inspect_patch_files
from wairu.plugins.text_edits import valid_line_replacement

EXIT_REQUIRED_EDIT_MISSING = 11
REQUIRED_EDIT_VERSION = 1
REQUIRED_EDIT_CHECK_INPUTS_VERSION = 2
REQUIRED_EDIT_CHECK_GUIDANCE_VERSION = 3
REQUIRED_EDIT_VERIFIER_VERSIONS = (REQUIRED_EDIT_CHECK_INPUTS_VERSION, REQUIRED_EDIT_CHECK_GUIDANCE_VERSION)
NATIVE_EDIT_TOOLS = frozenset({"patch_file", "edit_file", "write_file", PATCH_FILES})
READ_EDIT_RECOVERY = "edit.read_recovery"
READ_EDIT_REFRESHED = "edit.read_recovery.refreshed"
LAST_EDIT_SOURCE_BYTES = "last_required_edit_source_bytes"
LAST_EDIT_REFRESH_BYTES = "last_required_edit_refresh_bytes"
LAST_EDIT_WHOLE_FILE_READS = "last_required_edit_whole_file_reads"
LAST_EDIT_GROUP_LIMIT = "last_required_edit_group_limit"
LAST_EDIT_GROUP_REQUEST_LOCAL = "last_required_edit_group_request_local"
LAST_EDIT_GROUP_RETRY = "last_required_edit_group_retry"
LAST_EDIT_BEFORE_VERIFIER = "last_edit_before_verifier"
LAST_EDIT_GROUP_BEFORE_VERIFIER = "last_edit_group_before_verifier"


def revisioned_file_read_fields(protocol, *, named_edits: bool) -> dict[str, bool]:
    enabled = (protocol or {}).get("revisioned_file_reads", named_edits)
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol].revisioned_file_reads must be a boolean.")
    return {"revisioned_file_reads": True} if enabled else {}


def read_edit_recovery_fields(protocol):
    enabled = protocol.get("focus_required_edit_after_repeated_reads", False) if isinstance(protocol, dict) else False
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol] focus_required_edit_after_repeated_reads must be true or false.")
    return {"focus_required_edit_after_repeated_reads": True} if enabled else {}


def valid_last_edit_source_bytes(value):
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    return type(value) is int and 0 < value <= MAX_GUIDANCE_BYTES


def valid_last_edit_group_limit(value):
    return type(value) is int and 1 <= value <= MAX_FILES


def valid_last_edit_refresh_bytes(value):
    return type(value) is int and 0 <= value <= 64 * 1024 * 1024


def last_edit_recovery_fields(protocol, *, reserves_check, rounds):
    settings = protocol or {}
    limit = settings.get(LAST_EDIT_SOURCE_BYTES, 0)
    if not valid_last_edit_source_bytes(limit) and not (type(limit) is int and limit == 0):
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_SOURCE_BYTES} must be a valid source byte limit or zero.")
    group_limit = settings.get(LAST_EDIT_GROUP_LIMIT, 1)
    if not valid_last_edit_group_limit(group_limit):
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_GROUP_LIMIT} must be an integer from 1 to {MAX_FILES}.")
    group_request_local = settings.get(LAST_EDIT_GROUP_REQUEST_LOCAL, True)
    if type(group_request_local) is not bool:
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_GROUP_REQUEST_LOCAL} must be a boolean.")
    group_retry = settings.get(LAST_EDIT_GROUP_RETRY, True)
    if type(group_retry) is not bool:
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_GROUP_RETRY} must be a boolean.")
    whole_file_reads = settings.get(LAST_EDIT_WHOLE_FILE_READS, True)
    if type(whole_file_reads) is not bool:
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_WHOLE_FILE_READS} must be a boolean.")
    refresh_bytes = settings.get(LAST_EDIT_REFRESH_BYTES, 0)
    if not valid_last_edit_refresh_bytes(refresh_bytes):
        raise ValueError(f"[wairu.protocol].{LAST_EDIT_REFRESH_BYTES} must be between 0 and 67108864.")
    if not limit or not reserves_check or rounds < 3:
        return {}
    fields = {LAST_EDIT_SOURCE_BYTES: limit}
    if refresh_bytes:
        fields[LAST_EDIT_REFRESH_BYTES] = refresh_bytes
    if whole_file_reads:
        fields[LAST_EDIT_WHOLE_FILE_READS] = True
    if group_limit > 1:
        fields[LAST_EDIT_GROUP_LIMIT] = group_limit
        if group_retry:
            fields[LAST_EDIT_GROUP_RETRY] = True
        if group_request_local:
            fields[LAST_EDIT_GROUP_REQUEST_LOCAL] = True
    return fields


def _valid_edit_path(path):
    return (
        isinstance(path, str) and path.isprintable() and path not in {"", "."}
        and "\\" not in path and not PurePosixPath(path).is_absolute()
        and PurePosixPath(path).as_posix() == path
        and not {".git", ".wairu", ".."} & set(PurePosixPath(path).parts)
    )


def valid_edit_paths(paths):
    return (isinstance(paths, list) and 1 <= len(paths) <= MAX_FILES
            and all(map(_valid_edit_path, paths)) and len(set(paths)) == len(paths))


def prepare_edit_paths(workspace, paths):
    root = Path(workspace).resolve()
    selected = []
    for item in paths:
        path = (root / item).resolve()
        if not path.is_relative_to(root) or path.is_dir():
            raise ValueError("--require-edit needs a file path within the current workspace")
        selected.append(path.relative_to(root).as_posix())
    if not valid_edit_paths(selected):
        raise ValueError(f"--require-edit needs 1 to {MAX_FILES} distinct workspace file paths")
    return selected


def native_edit_images(turn, *, through_step=None):
    """Yield the approved postimages covered by successful native tool receipts."""
    for key in sorted(turn.results, key=turn.result_sequences.__getitem__):
        row = turn.results[key]
        if through_step is not None and row["step"] > through_step:
            continue
        for image, size in approved_native_images(row, turn.approvals.get(key), turn.effects.get(key)):
            yield image, turn.result_sequences[key], size


def approved_native_images(row, approval, effect):
    result = row["result"]
    name = result.get("tool_name")
    if (row.get("executed") is not True or result.get("success") is not True or name not in NATIVE_EDIT_TOOLS
            or (approval or {}).get("approved") is not True):
        return
    proof = (effect or {}).get("proof") or {}
    payload = result.get("result")
    if not isinstance(payload, dict) or payload.get("error") or payload.get("failed"):
        return
    if name == PATCH_FILES:
        if "patch_files" in proof and payload.get("status") == "applied":
            for image in proof["patch_files"]["files"]:
                yield image, None
    elif ({"path", "before", "after"} <= proof.keys() and not proof.get("failed_edits")
          and payload.get("revision") == proof["after"]):
        yield proof, payload.get("size")


def net_native_edits(root, paths, images):
    wanted = {Path(root) / path: path for path in paths}
    initial = {}
    current = {}
    for image, receipt, size in images:
        if (path := wanted.get(Path(image["path"]))) is not None:
            before, after = image["before"], image["after"]
            if before != after:
                if after == initial.setdefault(path, before):
                    current.pop(path, None)
                else:
                    current[path] = (image, receipt, size)
    return {path: current[path] for path in paths if path in current}


def _net_edits(turn, paths):
    return net_native_edits(turn.workspace, paths, native_edit_images(turn))


def inspect_native_edits(net_edits):
    manifest = [{"mode": None, **image} for image, _, _ in net_edits.values()]
    # Single-file writes may exceed the patch batch byte limit. Their native
    # result supplies the approved postimage size for this read.
    sizes = {image["path"]: size for image, _, size in net_edits.values() if type(size) is int and size >= 0}
    return inspect_patch_files(manifest, None, lambda path, *, write: Path(path).resolve(), size_limits=sizes)


def _report(paths, net_edits, observations=()):
    unconfirmed = [row["path"] for row in observations if row["state"] != "after"]
    edits = [{"path": path, "result_sequence": seq} for path, (_, seq, _) in net_edits.items() if path not in unconfirmed]
    missing = [path for path in paths if path not in net_edits or path in unconfirmed]
    return {"status": "missing" if missing else "passed", "edits": edits, "missing": missing,
            **({"unconfirmed": unconfirmed} if unconfirmed else {})}


def required_edits_report(turn, *, through_step=None):
    if through_step is None and turn.closed is not None:
        return turn.closed.get("required_edits")
    if paths := turn.opened.get("required_edit_paths"):
        edits = net_native_edits(turn.workspace, paths, native_edit_images(turn, through_step=through_step))
        return _report(paths, edits)
    return None


def read_edit_recovery_target(turn, previous_step):
    """Pin a missing path to the exact revision in the settled local read."""
    report = required_edits_report(turn, through_step=previous_step)
    missing = {str(Path(turn.workspace) / path): path for path in report["missing"]} if report else {}
    candidates = {}
    for call in turn.steps[previous_step]["calls"]:
        if call["name"] not in {"read_file_lines", "read_file_ranges"}:
            continue
        key = turn.call_key(previous_step, call["id"])
        result = turn.results[key]["result"]["result"]
        if not isinstance(result, dict):
            continue
        rows = result.get("results") if call["name"] == "read_file_ranges" else [result]
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str):
                continue
            revision = row.get("revision")
            if (path := missing.get(row.get("path"))) and row.get("lines") and isinstance(revision, str):
                if re.fullmatch(r"sha256:[a-f0-9]{64}", revision):
                    candidates[path, revision] = turn.result_sequences[key]
    if len(candidates) == 1:
        [(path, revision)] = candidates
        return {"path": path, "revision": revision, "result_sequence": candidates[path, revision]}
    return None


def _saved_last_edit_rows(turn, step, path, result_sequence):
    absolute = str(Path(turn.workspace) / path)
    for key in reversed(turn.results):
        saved = turn.results[key]
        sequence = turn.result_sequences[key]
        if (saved["step"] >= step or (result_sequence is not None and sequence != result_sequence)
                or saved.get("executed") is not True):
            continue
        proof = turn.effects.get(key, {}).get("proof") or {}
        result = saved["result"]
        data = result.get("result")
        if result.get("success") is not True or not isinstance(data, dict):
            continue
        if (turn.opened.get(LAST_EDIT_WHOLE_FILE_READS) and "local_whole_file_read" in proof
                and result.get("local_text_edit_source") == path):
            return sequence, data["revision"], 1, data["content"].splitlines(), "read_file"
        if proof != {"local_read": True}:
            continue
        if result.get("tool_name") == "read_file_lines":
            pages = [data]
        elif result.get("tool_name") == "read_file_ranges" and isinstance(data.get("results"), list):
            pages = data["results"]
        else:
            continue
        for page in reversed(pages):
            if not isinstance(page, dict) or page.get("path") != absolute:
                continue
            revision = page.get("revision")
            if not isinstance(revision, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision):
                continue
            if (complete := complete_numbered_rows(page)) is None:
                continue
            first, rows = complete
            return sequence, revision, first, [row.partition("|")[2] for row in rows], result["tool_name"]
    return None


def last_edit_source(turn, step, path, limit, *, result_sequence=None, refreshed=None):
    """Recover complete rows from the settled read or its admitted refresh."""
    if saved := _saved_last_edit_rows(turn, step, path, result_sequence):
        sequence, revision, first, rows, _ = saved
        if refreshed:
            revision, rows = refreshed["revision"], refreshed["lines"]
        return _last_edit_excerpt(path, revision, sequence, rows, first, limit)
    return None


def _last_edit_excerpt(path, revision, sequence, rows, first, limit):
    excerpt = []
    for line, text in enumerate(rows, first):
        item = json.dumps({"line": line, "text": text}, ensure_ascii=False)
        cost = len(item.encode("utf-8")) + 1
        if cost > limit:
            break
        excerpt.append(item)
        limit -= cost
    if excerpt:
        return {"path": path, "revision": revision, "result_sequence": sequence}, "\n".join(excerpt)
    return None


def last_edit_group_source(turn, step, paths, limit, *, refreshed=None):
    """Budget source for every missing file before admitting one grouped patch."""
    targets, excerpts = [], []
    for index, path in enumerate(paths):
        # The exact revision has a fixed encoded length. Reserve its header
        # before choosing the complete rows for this file.
        heading = {"path": path, "expected_revision": "sha256:" + "0" * 64}
        share = limit // (len(paths) - index) - len(json.dumps(heading, ensure_ascii=False).encode("utf-8")) - 1
        current = (refreshed or {}).get(path)
        if share <= 0 or not (source := last_edit_source(turn, step, path, share, refreshed=current)):
            return None
        target, excerpt = source
        heading["expected_revision"] = target["revision"]
        block = json.dumps(heading, ensure_ascii=False) + "\n" + excerpt
        limit -= len(block.encode("utf-8")) + 1
        targets.append(target)
        excerpts.append(block)
    return targets, "\n".join(excerpts)


def read_recovery_editor(reservation):
    return PATCH_FILES if reservation.get("reason") == LAST_EDIT_GROUP_BEFORE_VERIFIER else "patch_file"


def read_recovery_targets(reservation):
    return reservation["targets"] if read_recovery_editor(reservation) == PATCH_FILES else [reservation]


def refreshed_edit_reservation(reservation, sources):
    if not sources:
        return reservation
    revisions = {row["path"]: row["revision"] for row in sources}

    def update(target):
        return {**target, "revision": revisions.get(target["path"], target["revision"])}

    if "targets" in reservation:
        return {**reservation, "targets": [update(target) for target in reservation["targets"]]}
    return update(reservation)


def can_refresh_reserved_edit(turn, step):
    reservation = turn.read_edit_recovery
    return bool(
        reservation and turn.opened.get(LAST_EDIT_REFRESH_BYTES) and turn.read_edit_refresh is None
        and reservation.get("reason") in {LAST_EDIT_BEFORE_VERIFIER, LAST_EDIT_GROUP_BEFORE_VERIFIER}
        and type(step) is int and step == reservation["step"] == max(turn.steps, default=-1) + 1
        and (turn.provider_attempt or {}).get("step", -1) < step and turn.inflight is None
        and not (turn.closed or turn.cancelled or turn.paused or turn.archived or turn.has_step_input(step))
    )


def _refresh_source_body(reservation, sources):
    return {"step": reservation["step"], "reservation_sequence": reservation["sequence"], "sources": sources}


def _refresh_read_rows(turn, target):
    return _saved_last_edit_rows(turn, turn.read_edit_recovery["step"], target["path"], target["result_sequence"])


def valid_reserved_edit_refresh(turn, body):
    if not can_refresh_reserved_edit(turn, body.get("step")):
        return False
    reservation = turn.read_edit_recovery
    sources = body.get("sources")
    if (not isinstance(sources, list) or not sources or body != _refresh_source_body(reservation, sources)
            or type(body["reservation_sequence"]) is not int):
        return False
    targets = {target["path"]: target for target in read_recovery_targets(reservation)}
    refreshed = {}
    limit = turn.opened[LAST_EDIT_SOURCE_BYTES]
    for row in sources:
        if (not isinstance(row, dict) or row.keys() != {"path", "revision", "lines"}
                or not isinstance(path := row["path"], str) or path not in targets or path in refreshed
                or not isinstance(revision := row["revision"], str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", revision)
                or revision == targets[path]["revision"] or not isinstance(lines := row["lines"], list) or not lines
                or any(type(line) is not str or "\0" in line or (line and line.splitlines() != [line]) for line in lines)):
            return False
        saved = _refresh_read_rows(turn, targets[path])
        if saved is None or len(lines) > len(saved[3]):
            return False
        excerpt = _last_edit_excerpt(path, revision, saved[0], lines, saved[2], limit)
        if not excerpt or len(excerpt[1].split("\n")) != len(lines):
            return False
        limit -= len(excerpt[1].encode("utf-8")) + 1
        refreshed[path] = row
    if "targets" in reservation:
        return last_edit_group_source(turn, reservation["step"], targets, turn.opened[LAST_EDIT_SOURCE_BYTES],
                                      refreshed=refreshed) is not None
    return True


def capture_reserved_edit_refresh(turn, changed, read_limit):
    """Snapshot only the admitted paths and previously observed row coordinates."""
    from itertools import islice
    from threading import Event

    from wairu.plugins.lexical_search import display_lines, snapshot_text
    from wairu.plugins.text_edits import byte_revision, decode_editable
    from wairu.sessions.session_redaction import redact_known_secrets

    root = Path(turn.workspace)
    remaining_scan = turn.opened[LAST_EDIT_REFRESH_BYTES]
    remaining_source = turn.opened[LAST_EDIT_SOURCE_BYTES]
    sources = []
    for target in changed:
        path = target["path"]
        saved = _refresh_read_rows(turn, target)
        if saved is None or not (limit := read_limit(root, saved[4], path)):
            return None
        sequence, prior, first, original, _ = saved
        try:
            data = snapshot_text(root / path, remaining_scan, Event())
            decode_editable(data)
        except (OSError, ValueError):
            return None
        remaining_scan -= len(data)
        revision = byte_revision(data)
        if revision == prior:
            return None
        excerpt = _last_edit_excerpt(path, revision, sequence,
                                     islice(display_lines(data), first - 1, first - 1 + len(original)),
                                     first,
                                     min(remaining_source // (len(changed) - len(sources)), limit))
        if not excerpt:
            return None
        lines = [json.loads(item)["text"] for item in excerpt[1].split("\n")]
        if (text := "\n".join(lines)) != redact_known_secrets(text):
            return None
        remaining_source -= len(excerpt[1].encode("utf-8")) + 1
        sources.append({"path": path, "revision": revision, "lines": lines})
    body = _refresh_source_body(turn.read_edit_recovery, sources)
    return body if valid_reserved_edit_refresh(turn, body) else None


def matches_read_edit_recovery_call(call, target, *, line_edits=False):
    args = call["arguments"]
    if read_recovery_editor(target) == PATCH_FILES:
        return call["name"] == PATCH_FILES and _matches_reserved_patch_group(
            args, target["targets"], line_edits=line_edits,
        )
    return (call["name"] == "patch_file" and args.get("path") == target["path"]
            and args.get("expected_revision") == target["revision"]
            and isinstance(args.get("old_string"), str) and bool(args["old_string"]))


def _matches_reserved_patch_group(args, targets, *, line_edits):
    files = args.get("files")
    if set(args) != {"files"} or not isinstance(files, list) or len(files) != len(targets):
        return False
    outstanding = {target["path"]: target["revision"] for target in targets}
    for file in files:
        if (not isinstance(file, dict) or not isinstance(path := file.get("path"), str)
                or path not in outstanding or file.get("expected_revision") != outstanding.pop(path)):
            return False
        if line_edits and file.keys() == {"path", "expected_revision", "line_edits"}:
            ranges = file["line_edits"]
            if not isinstance(ranges, list) or not 1 <= len(ranges) <= MAX_FILES or not all(
                isinstance(edit, dict) and edit.keys() == {"start_line", "end_line", "lines"}
                and type(edit["start_line"]) is int and type(edit["end_line"]) is int
                and 1 <= edit["start_line"] <= edit["end_line"] and valid_line_replacement(edit["lines"])
                for edit in ranges
            ):
                return False
            continue
        if file.keys() != {"path", "expected_revision", "edits"}:
            return False
        edits = file["edits"]
        if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_FILES or not all(
            isinstance(edit, dict) and edit.keys() == {"old", "new"} and isinstance(edit["old"], str)
            and edit["old"] and isinstance(edit["new"], str) for edit in edits
        ):
            return False
    return not outstanding


def required_edit_completion(turn):
    """Compare the current files to the settled edit postimages before closure."""
    if not (paths := turn.opened.get("required_edit_paths")):
        return {}
    net_edits = _net_edits(turn, paths)
    if "required_edit_version" not in turn.opened:
        return {"required_edits": _report(paths, net_edits)}
    return observed_edit_completion(paths, net_edits)


def observed_edit_completion(paths, net_edits):
    observations = observe_edit_images(net_edits)
    return {"required_edits": _report(paths, net_edits, observations), "required_edit_observations": observations}


def observe_edit_images(net_edits):
    images = inspect_native_edits(net_edits)
    return [{"path": path, "result_sequence": seq, "state": image["state"]}
            for (path, (_, seq, _)), image in zip(net_edits.items(), images, strict=True)]


def _valid_edit_observations(net_edits, observations):
    if not isinstance(observations, list) or len(observations) != len(net_edits):
        return False
    for (path, (_, seq, _)), row in zip(net_edits.items(), observations, strict=True):
        if (not isinstance(row, dict) or row.keys() != {"path", "result_sequence", "state"}
                or row["path"] != path or type(row["result_sequence"]) is not int or row["result_sequence"] != seq
                or row["state"] not in ("before", "after", "diverged")):
            return False
    return True


def checkpoint_edit_readiness(turn, paths, *, observe: bool, recorded=None) -> list[dict] | None:
    """Recognize current, settled native postimages for the checkpoint's paths."""
    if not paths or "required_edit_version" not in turn.opened:
        return None
    net_edits = _net_edits(turn, paths)
    if len(net_edits) != len(paths):
        return None
    observed = observe_edit_images(net_edits) if observe else recorded
    if _valid_edit_observations(net_edits, observed) and all(row["state"] == "after" for row in observed):
        return observed
    return None


def repair_checkpoint_edit_readiness(turn, step, *, observe, recorded):
    """Bind an early repair check to the settled postimages of the preceding tool group."""
    effects = []
    for call in turn.steps.get(step - 1, {}).get("calls", ()):
        key = turn.call_key(step - 1, call["id"])
        row = turn.results[key]
        for image, size in approved_native_images(row, turn.approvals.get(key), turn.effects.get(key)):
            if image["before"] != image["after"]:
                effects.append((image, turn.result_sequences[key], size))
    images = latest_workspace_edit_images(turn.workspace, sorted(effects, key=lambda row: row[1]))
    if not images or len(images) > MAX_FILES:
        return None
    observations = observe_edit_images(images) if observe else recorded
    if _valid_edit_observations(images, observations) and all(row["state"] == "after" for row in observations):
        return observations
    return None


def valid_required_edit_completion(turn, body):
    """Rebuild the completion verdict from receipts and the saved observations."""
    if "required_edit_version" not in turn.opened:
        return "required_edit_observations" not in body and body.get("required_edits") == required_edits_report(turn)
    paths = turn.opened["required_edit_paths"]
    net_edits = _net_edits(turn, paths)
    return valid_observed_edit_completion(paths, net_edits, body)


def valid_observed_edit_completion(paths, net_edits, body):
    observations = body.get("required_edit_observations")
    return (_valid_edit_observations(net_edits, observations)
            and body.get("required_edits") == _report(paths, net_edits, observations))


def observes_verifier_edits(turn, kind, body):
    """Bind the required check to the approved edits it could have verified."""
    if (not turn.opened.get("observe_required_check_edits")
            and turn.opened.get("required_edit_version") not in REQUIRED_EDIT_VERIFIER_VERSIONS):
        return False
    step = body.get("step")
    if kind == "tool.result":
        if "shell_completion" not in body:
            return False
        key = turn.call_key(step, body["result"]["call_id"])
        return "required_edit_inputs" in turn.effects.get(key, {})
    if kind != "effect.started":
        return False

    from wairu.sessions.required_check import matches_required_check_call

    wire_id = body["call_id"]
    key = turn.call_key(step, wire_id)
    if turn.approvals.get(key, {}).get("approved") is not True or not any(
        call["id"] == wire_id and matches_required_check_call(turn, step, call)
        for call in turn.steps.get(step, {}).get("calls", ())
    ):
        return False
    return bool(turn.opened.get("required_edit_paths") or verifier_edit_images(turn))


def verifier_edit_images(turn):
    """Select declared edits, or all latest approved native workspace images."""
    if paths := turn.opened.get("required_edit_paths"):
        return _net_edits(turn, paths)
    return latest_workspace_edit_images(turn.workspace, native_edit_images(turn))


def latest_workspace_edit_images(workspace, receipts):
    """Index the latest approved image per workspace path in receipt order."""
    root = Path(workspace)
    images = {}
    for image, sequence, size in receipts:
        path = Path(image["path"])
        if path.is_relative_to(root) and _valid_edit_path(relative := path.relative_to(root).as_posix()):
            images[relative] = image, sequence, size
    return images


def observe_verifier_edits(turn):
    return observe_edit_images(verifier_edit_images(turn))


def verifier_edit_plan(turn):
    """Freeze just the file images and result sequences the supervisor must observe."""
    return verifier_edit_plan_for_images(verifier_edit_images(turn))


def verifier_edit_plan_for_images(net_edits):
    return [
        {"path": path, "result_sequence": sequence, "before": image["before"], "after": image["after"],
         "mode": image.get("mode"), "post_mode": image.get("post_mode", image.get("mode")),
         "size": size if type(size) is int and size >= 0 else None}
        for path, (image, sequence, size) in net_edits.items()
    ]


def valid_supervisor_edit_observations(plan, pair, digest):
    images = {row["path"]: (None, row["result_sequence"], None) for row in plan}
    return (
        isinstance(pair, dict) and pair.keys() == {"plan_sha256", "before", "after"}
        and pair["plan_sha256"] == digest
        and all(_valid_edit_observations(images, pair[phase]) for phase in ("before", "after"))
    )


def observe_verifier_edit_plan(workspace, plan):
    """Observe a queued verifier's images without consulting the current turn."""
    root = Path(workspace)
    fields = {"path", "result_sequence", "before", "after", "mode", "post_mode", "size"}
    if not isinstance(plan, list) or any(
        not isinstance(row, dict) or row.keys() != fields for row in plan
    ):
        raise ValueError("Invalid approved verifier edit plan")
    paths = [row["path"] for row in plan]
    if not all(map(_valid_edit_path, paths)) or len(set(paths)) != len(paths):
        raise ValueError("Invalid approved verifier edit paths")
    edits = {}
    for row in plan:
        path, sequence = row["path"], row["result_sequence"]
        target = root / path
        revisions = (row["before"], row["after"])
        numeric_limits = (row["mode"], row["post_mode"], row["size"])
        if (not target.is_relative_to(root) or type(sequence) is not int or sequence <= 0
                or any(type(value) is not str or (value != "absent" and not re.fullmatch(r"sha256:[a-f0-9]{64}", value))
                       for value in revisions)
                or any(value is not None and (type(value) is not int or value < 0) for value in numeric_limits)):
            raise ValueError("Invalid approved verifier edit image")
        edits[path] = ({**row, "path": str(target)}, sequence, row["size"])
    return observe_edit_images(edits)


def validate_verifier_edit_observation(turn, kind, body):
    if observes_verifier_edits(turn, kind, body):
        net_edits = verifier_edit_images(turn)
        if not _valid_edit_observations(net_edits, body.get("required_edit_inputs")):
            raise ValueError("Invalid required edit observations for a verifier")
        if kind == "tool.result":
            key = turn.call_key(body["step"], body["result"]["call_id"])
            proof = turn.effects[key].get("proof") or {}
            if "verifier_edit_plan_sha256" in proof:
                pair = body.get("supervisor_edit_inputs")
                if not valid_supervisor_edit_observations(
                    verifier_edit_plan_for_images(net_edits), pair, proof["verifier_edit_plan_sha256"],
                ):
                    raise ValueError("A supervised verifier requires both execution-time edit observations")
                return
    elif "required_edit_inputs" in body:
        raise ValueError("Required edit observations need an admitted verifier")
    if "supervisor_edit_inputs" in body:
        raise ValueError("Supervisor edit observations need a bound verifier job")


def final_check_edit_images(turn, report):
    """Use the same native images as the passing verifier when closing the turn."""
    if not turn.opened.get("observe_required_check_edits") or not report or report["status"] != "passed":
        return {}
    sequence = report["result_sequence"]
    if not any(
        turn.result_sequences[key] == sequence and "required_edit_inputs" in row for key, row in turn.results.items()
    ):
        return {}
    return verifier_edit_images(turn)


def observe_final_check_edits(turn, report):
    images = final_check_edit_images(turn, report)
    return observe_edit_images(images) if images else None


def validate_final_check_edits(turn, report, observations):
    check = validate_final_verifier_edits(report, final_check_edit_images(turn, report), observations)
    if observations and (summary := getattr(turn, "check_summary_inputs", None)):
        # The answer can describe an earlier snapshot, including after an authorized resend.
        reconfirmed = [row["path"] for prior, row in zip(summary, observations, strict=True)
                       if prior["state"] != "after" and row["state"] == "after"]
        if reconfirmed:
            return {**check, "reconfirmed_edit_inputs": reconfirmed}
    return check


def validate_final_verifier_edits(report, images, observations):
    if not images and observations is None:
        return report
    if not images or not _valid_edit_observations(images, observations):
        raise ValueError("The closing verifier observations differ from its native edit receipts")
    paths = [row["path"] for row in observations if row["state"] != "after"]
    if paths:
        return {**report, "status": "superseded", "unconfirmed_edit_inputs": paths}
    return report


def edit_requirement(paths):
    return (
        f"This turn requires a settled native file edit on each of these workspace paths {json.dumps(paths)}. "
        "Use the native file tools and wait for the edit result. Run any required verifier after applying the edits."
    )


def edit_reminder(paths):
    return (
        f"Continue the task. The host has no settled net edit for {json.dumps(paths)}. "
        "Use the available native tools to edit the remaining files and obtain the normal approval result before answering."
    )


def edit_reminder_paths(turn, step, previous):
    if (not 1 <= step < turn.ordinary_tool_round_limit or turn.edit_reminder_step not in (None, step)
            or turn.tool_stall or previous["calls"] or previous.get("tool_round_rejected")
            or previous.get("tool_rejection")
            or (previous.get("stream_finish_reason") or previous.get("buffered_finish_reason")) not in (None, "stop")):
        return []
    report = required_edits_report(turn)
    return report["missing"] if report else []


def required_edit_notice(report):
    if report["status"] == "missing":
        if unconfirmed := report.get("unconfirmed"):
            return ("Required edit no longer confirmed · " + json.dumps(unconfirmed, ensure_ascii=True)
                    + " · All unmet paths · " + json.dumps(report["missing"], ensure_ascii=True))
        return "Required edits missing · " + json.dumps(report["missing"], ensure_ascii=True)
    return f"Required edits recorded · {len(report['edits'])}"
