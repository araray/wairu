"""Freeze a discovered roster and project native per-file workflow calls."""

import asyncio
import json
import re
from pathlib import Path
from uuid import UUID, uuid5

from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import supports_nofollow_reads
from wairu.sessions.journal import contract_digest
from wairu.sessions.tool_outcomes import tool_outcome_ok
from wairu.sessions.workflow_artifacts import read_workflow_source
from wairu.sessions.workflow_discovery import (
    MAX_ROSTER_BYTES,
    is_roster_path,
    roster_provenance,
    roster_revisions,
)
from wairu.sessions.workflow_plan import MAX_MAPPED_ITEMS, READ

MAX_COLLECTION_BYTES = 256 * 1024
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_UNAVAILABLE = "mapped_source_unavailable"
_GIT_DRIFT = "mapped_revision_differs_from_git_head"
_INDEX_DRIFT = "mapped_revision_differs_from_ranked_search"


def workflow_call_id(run_id, step_id):
    return uuid5(UUID(run_id), step_id).hex


def _roster(step, outcomes):
    source = step["for_each"]["step"]
    record = outcomes[source]
    roster = record.get("outputs", {}).get("files")
    origin = roster_provenance(record)
    if (
        record["state"] != "succeeded" or not isinstance(roster, list)
        or len(roster) > MAX_MAPPED_ITEMS or not all(is_roster_path(item) for item in roster)
        or len(roster) != len(set(roster)) or sum(len(item.encode()) for item in roster) > MAX_ROSTER_BYTES
        or ("index" not in origin and roster != sorted(roster))
    ):
        raise ValueError("Mapped workflow requires a complete, ordered discovery roster")
    binding = {"step": source, "call_id": record["call_id"], "sha256": contract_digest(roster), **origin}
    pins = roster_revisions(record)
    if pins is not None and list(pins) != roster:
        raise ValueError("The mapped file list differs from its verified roster")
    return binding, roster, pins or {}


def freeze_items(host, step, outcomes):
    source, roster, pins = _roster(step, outcomes)
    drift = _INDEX_DRIFT if "index" in source else _GIT_DRIFT
    if roster and not supports_nofollow_reads():
        raise ValueError("Mapped workflow files require filesystem support for no-follow opens")
    items = []
    for item in roster:
        target = host.root / item
        try:
            if str(target) != host.target(str(target)):
                raise ValueError("A discovered file changed its resolved path")
            revision = byte_revision(read_workflow_source(target))
        except (OSError, ValueError, RuntimeError):
            items.append({"path": item, "error": _UNAVAILABLE})
        else:
            if item in pins and revision != pins[item]:
                items.append({"path": item, "error": drift})
                continue
            items.append({"path": item, "revision": revision})
    return {"source": source, "items": items}


def _valid_item(item, path, expected, drift):
    return isinstance(item, dict) and item.get("path") == path and (
        (set(item) == {"path", "revision"} and isinstance(item["revision"], str) and _REVISION.fullmatch(item["revision"])
         and (expected is None or item["revision"] == expected))
        or item == {"path": path, "error": _UNAVAILABLE}
        or (expected is not None and item == {"path": path, "error": drift})
    )


def expand_map(run_id, step, outcomes, body):
    """Adopt the one expansion receipt and initialize its ordered child records."""
    sid = step["id"]
    source, roster, pins = _roster(step, outcomes)
    drift = _INDEX_DRIFT if "index" in source else _GIT_DRIFT
    manifest = body.get("expansion")
    if (
        outcomes[sid]["state"] != "pending" or body.get("state") != "running"
        or body.get("call_id") != workflow_call_id(run_id, sid)
        or not isinstance(manifest, dict) or manifest.get("source") != source
        or not isinstance(items := manifest.get("items"), list) or len(items) != len(roster)
        or not all(_valid_item(item, path, pins.get(path), drift) for item, path in zip(items, roster, strict=True))
    ):
        raise ValueError("Invalid workflow expansion receipt")
    outcomes[sid].update(state="running", call_id=body["call_id"], expansion=manifest)
    for ordinal, item in enumerate(items, 1):
        binding = {"bound_revision": item["revision"]} if "revision" in item else {"map_error": item["error"]}
        outcomes[f"{sid}:{ordinal}"] = {
            "state": "pending", "map_step": sid, "ordinal": ordinal, "path": item["path"], **binding,
            **({"item_budget_nusd": step["item_budget_nusd"]} if "item_budget_nusd" in step else {}),
        }


def mapped_ids(step, record):
    return [f"{step}:{ordinal}" for ordinal, _ in enumerate(record["expansion"]["items"], 1)]


def child_plan(step, identifier, record):
    arguments = dict(step["arguments"])
    if "item_budget_nusd" in step:
        del arguments["evidence"]
    else:
        arguments.update(path=record["path"], expected_revision=record.get("bound_revision", ""))
    return {
        "id": identifier, "tool": step["tool"], "needs": [], "when": True,
        "arguments": arguments,
        "exports": step["exports"],
    }


def model_item(path, revision, cap):
    return {"path": path, "revision": revision, "max_spend_nusd": cap}


def require_item_revision(host, target, revision):
    if host.target(target) != target or byte_revision(read_workflow_source(Path(target))) != revision:
        raise ValueError("The mapped evidence revision changed")


async def quote_model_item(host, target, item):
    if host.definition(READ).requires_approval:
        raise ValueError("Mapped evidence requires the native file reader")
    await asyncio.to_thread(require_item_revision, host, target, item["revision"])
    # A complete nonempty line requires at least one character of the read cap.
    read = host.prepare(READ, {
        "path": target, "expected_revision": item["revision"], "limit": host.files.max_read_size,
    })
    result = await host.invoke(READ, read["arguments"])
    payload = result.get("result") or {}
    if not tool_outcome_ok(host.definition(READ).name, result):
        raise ValueError(result.get("error") or payload.get("error") or "mapped_evidence_read_failed")
    if (
        payload.get("path") != target or payload.get("revision") != item["revision"]
        or payload.get("truncated") is not False or payload.get("total_lines") != len(payload["lines"])
    ):
        raise ValueError("Mapped evidence requires a complete bounded read of the frozen revision")
    return json.dumps(
        {"path": item["path"], "revision": item["revision"],
         "text": "\n".join(row.partition("|")[2] for row in payload["lines"])},
        ensure_ascii=False, separators=(",", ":"),
    )


def validate_child_event(run_id, workspace, kind, body, record):
    if {"map_step", "ordinal", "path", "bound_revision", "map_error", "item_budget_nusd"}.intersection(body):
        raise ValueError("A mapped child receipt cannot change its item binding")
    cap = record.get("item_budget_nusd")
    if kind == "step.evidence_started":
        if (
            cap is None or record["state"] != "pending" or not record.get("bound_revision")
            or record.get("evidence_started") or body.get("evidence_started") is not True
            or body.keys() - {"step", "evidence_started", "search_grant"}
        ):
            raise ValueError("Invalid mapped evidence admission")
        return
    if "evidence_started" in body:
        raise ValueError("A mapped child receipt cannot change its evidence admission")
    if kind in ("step.approval_requested", "step.started"):
        request = body.get("request")
        args = request.get("arguments") if isinstance(request, dict) else None
        if (
            body.get("call_id") != workflow_call_id(run_id, body["step"])
            or not isinstance(args, dict) or not record.get("bound_revision")
        ):
            raise ValueError("Mapped child request differs from its frozen file and revision")
        if cap is not None:
            if (
                not record.get("evidence_started")
                or request.get("item") != model_item(record["path"], record["bound_revision"], cap)
                or (kind == "step.started" and (record["state"], record.get("request")) != ("approved", request))
            ):
                raise ValueError("Mapped model request differs from its frozen item or approval")
        elif (
            args.get("expected_revision") != record["bound_revision"]
            or args.get("path") != str(Path(workspace) / record["path"])
        ):
            raise ValueError("Mapped child request differs from its frozen file and revision")


def collect_results(step, children):
    if any(record["state"] != "succeeded" for _, record in children):
        return {"state": "failed", "reason": "mapped_items_incomplete"}
    rows = [
        {"step": sid, "path": record["path"], "call_id": record["call_id"], "outputs": record["outputs"]}
        for sid, record in children
    ]
    selected = step["collect"]
    outputs = {key: value for key, value in (("count", len(rows)), ("items", rows)) if key in selected}
    if "text" in selected:
        outputs["text"] = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    if len(json.dumps(outputs, ensure_ascii=False, separators=(",", ":")).encode()) > MAX_COLLECTION_BYTES:
        return {"state": "failed", "reason": "mapped_output_too_large"}
    return {"state": "succeeded", "outputs": outputs}


def artifact_scope(step, record):
    if parent := record.get("map_step"):
        return {"step": step, "map_step": parent, "item": record["path"]}
    return {"step": step}
