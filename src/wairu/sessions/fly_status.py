"""Inspect the local Fly checkpoint without starting its runtime."""

import json
import os
import re
import sqlite3
import stat
from datetime import datetime
from pathlib import Path

from wairu.config import fly_checkpoint_path
from wairu.sessions.darwin_attempts import FLY_ATTEMPTS, read_fly_attempts
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint, fly_checkpoint_lease
from wairu.sessions.usage import format_estimated_cost, format_reported_fees, nonnegative_usd

_MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


def read_fly_checkpoint_report(config_path: Path | None = None) -> dict:
    report = {"schema": "wairu.fly.status.v1", "status": "unavailable", "owner": "unknown"}
    try:
        path = fly_checkpoint_path(config_path)
        workspace = str(Path.cwd().resolve())
    except (OSError, RuntimeError, ValueError):
        return report

    missing = False
    try:
        with open(path, "rb", opener=_open_nonblocking) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return report
            content = stream.read(_MAX_CHECKPOINT_BYTES + 1)
        if len(content) > _MAX_CHECKPOINT_BYTES:
            return {**report, "status": "too_large"}
        checkpoint = json.loads(content)
    except FileNotFoundError:
        missing = True
        checkpoint = None
    except OSError:
        return report
    except (ValueError, RecursionError):
        return {**report, "status": "invalid"}

    try:
        report["owner"] = "active" if fly_checkpoint_lease(path).claimed() else "idle"
    except (OSError, RuntimeError, sqlite3.Error):
        pass

    if missing:
        return {**report, "status": "missing"}
    try:
        return {**report, **_checkpoint_summary(checkpoint, workspace, report["owner"])}
    except (ValueError, TypeError):
        return {**report, "status": "invalid"}


def _open_nonblocking(path, flags):
    return os.open(path, flags | os.O_NONBLOCK)


def _checkpoint_summary(state: dict, workspace: str, owner: str) -> dict:
    if not isinstance(state, dict) or not isinstance(extra := state.get("extra", {}), dict):
        raise ValueError("Invalid Fly checkpoint")
    session_id = state.get("session_id", "")
    iteration = _counter(state.get("iteration", 0))
    if not isinstance(session_id, str):
        raise ValueError("Invalid Fly session")
    if iteration == 0 and not session_id:
        return {"status": "missing"}
    scope = _checkpoint_scope(extra)
    if scope is None:
        return {"status": "workspace_unverified"}
    if scope != workspace:
        return {"status": "other_workspace"}

    saved_attempts = read_fly_attempts(extra, workspace, session_id)
    effect, history, recovered = DarwinEffectCheckpoint(None, Path(workspace), session_id).read_receipts(extra)
    phase = _label(state.get("phase"))
    summary = {
        "status": "saved",
        "engine": _label(extra.get("execution_engine")),
        "iteration": iteration,
        "phase": phase,
        "updated_at": _timestamp(state.get("updated_at")),
        "stop_reason": _label(extra.get("stop_reason")) if phase in ("stopped", "completion_ready") else None,
        "total_tokens_used": _counter(state.get("total_tokens_used", 0)),
        "budget_cost_usd": nonnegative_usd(state.get("total_cost_usd", 0)),
        "effects": {
            "current": _effect_summary(effect) if effect is not None else None,
            "archived_count": len(history),
            "recovered_count": len(recovered),
        },
    }
    if saved_attempts is not None:
        summary["model_attempts"] = {
            "started": saved_attempts["started"],
            "without_usage": saved_attempts["unmetered"],
            "recent": [_attempt_summary(row, owner) for row in saved_attempts["recent"]],
        }
    return summary


def _checkpoint_scope(extra: dict) -> str | None:
    if "checkpoint_workspace" in extra:
        scope = extra["checkpoint_workspace"]
        if not isinstance(scope, str) or not Path(scope).is_absolute():
            raise ValueError("Invalid Fly workspace binding")
        return scope
    # Older Darwin checkpoints bind their individual receipts to the workspace.
    for key in (FLY_ATTEMPTS, "darwin_effect"):
        if isinstance(record := extra.get(key), dict) and isinstance(scope := record.get("workspace"), str):
            return scope
    for key in ("darwin_effect_history", "darwin_recovered_effects"):
        if isinstance(records := extra.get(key), list) and records:
            first = records[0]
            if isinstance(first, dict) and isinstance(scope := first.get("workspace"), str):
                return scope
    return None


def _counter(value) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Invalid Fly counter")
    return value


def _label(value) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9-]{0,63}", value) else None


def _timestamp(value) -> str | None:
    if isinstance(value, str) and len(value) <= 64:
        try:
            return datetime.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return None


def _effect_summary(receipt: dict) -> dict:
    evidence = receipt.get("evidence", {})
    public_fields = ("exit_code", "timed_out", "post_image_observed", "failed_edits")
    return {
        "id": str(receipt["id"]),
        "tool": str(receipt["tool"]),
        "state": receipt["state"],
        **{key: evidence[key] for key in public_fields if key in evidence},
    }


def _attempt_summary(receipt: dict, owner: str) -> dict:
    row = dict(receipt)
    if row["outcome"] == "started" and owner == "idle":
        row["outcome"] = "unconfirmed"
    if "cost" in row:
        row["estimated_cost_usd"] = row.pop("cost")
    return row


def fly_checkpoint_rows(report: dict) -> list[tuple[str, str]]:
    status = {
        "saved": "Checkpoint saved",
        "missing": "No Fly checkpoint yet",
        "workspace_unverified": "Legacy checkpoint without a verified workspace",
        "other_workspace": "Checkpoint belongs to another workspace",
        "invalid": "Could not validate the Fly checkpoint",
        "too_large": "Checkpoint exceeds the 16 MiB inspection limit",
        "unavailable": "Could not read the Fly checkpoint",
    }
    rows = [("Fly", status[report["status"]]), ("Checkpoint writer", report["owner"])]
    if report["status"] != "saved":
        return rows
    details = (("Engine", "engine"), ("Phase", "phase"), ("Updated", "updated_at"),
               ("Stop reason", "stop_reason"))
    for label, key in details:
        if report[key] is not None:
            rows.append((label, report[key]))
    rows += [("Iteration", str(report["iteration"])), ("Saved tokens", f"{report['total_tokens_used']:,}")]
    if (cost := report["budget_cost_usd"]) is not None:
        rows.append(("Saved budget usage", f"${cost:.9f} USD"))
    if attempts := report.get("model_attempts"):
        counts = f"{attempts['started']:,} started · {attempts['without_usage']:,} without usage"
        rows.append(("Model attempts", counts))
        if recent := attempts["recent"]:
            latest = recent[-1]
            target = latest.get("configured_instance") or latest.get("provider")
            attempt_details = [f"#{latest['number']}", latest["outcome"]]
            if route := ":".join(value for value in (target, latest.get("model")) if value):
                attempt_details.append(route)
            rows.append(("Latest model attempt", " · ".join(attempt_details)))
            fees = [row["reported_cost_usd"] for row in recent if "reported_cost_usd" in row]
            estimates = [row["estimated_cost_usd"] for row in recent if "estimated_cost_usd" in row]
            if amount := format_reported_fees(sum(fees), len(fees), len(recent)):
                rows.append(("Recent provider fees", amount))
            if amount := format_estimated_cost(sum(estimates), len(estimates), len(recent)):
                rows.append(("Recent catalog estimates", amount))
    effects = report["effects"]
    if effects["archived_count"] or effects["recovered_count"]:
        counts = f"{effects['archived_count']:,} archived · {effects['recovered_count']:,} recovered"
        rows.append(("Tool history", counts))
    if effect := effects["current"]:
        effect_status = f"{effect['tool']} · {effect['state']} · {effect['id']}"
        if "exit_code" in effect:
            effect_status += f" · exit {effect['exit_code']}"
        if effect.get("timed_out"):
            effect_status += " · timed out"
        rows.append(("Latest tool effect", effect_status))
        if report["owner"] == "idle" and effect["state"] in ("started", "unknown"):
            rows.append(("Recovery", "Effect outcome unconfirmed. Inspect the workspace before resuming."))
    return rows
