"""Inspect the local Fly checkpoint without starting its runtime."""

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from wairu.config import fly_checkpoint_paths
from wairu.sessions.darwin_attempts import read_fly_attempts
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint, fly_checkpoint_lease
from wairu.sessions.fly_checkpoint import (
    FlyCheckpointTooLarge,
    FlyDarwinRoute,
    fly_checkpoint_workspace,
    read_fly_checkpoint,
    select_fly_checkpoint,
)
from wairu.sessions.research_context import RESEARCH_CONTEXT_LIMIT
from wairu.sessions.research_delivery import RESEARCH_DELIVERY_PHASE
from wairu.sessions.research_run import describe_lite_planning_context, read_lite_research_plan
from wairu.sessions.usage import format_estimated_cost, format_reported_fees, nonnegative_usd


def read_fly_checkpoint_report(config_path: Path | None = None) -> dict:
    report = {"schema": "wairu.fly.status.v1", "status": "unavailable", "owner": "unknown"}
    try:
        workspace_path = Path.cwd().resolve()
        workspace = str(workspace_path)
        primary, legacy = fly_checkpoint_paths(config_path, workspace_path)
        path = select_fly_checkpoint(primary, legacy, workspace)
    except (OSError, RuntimeError, ValueError):
        return report

    missing = False
    try:
        checkpoint = read_fly_checkpoint(path)
    except FileNotFoundError:
        missing = True
        checkpoint = None
    except OSError:
        return report
    except FlyCheckpointTooLarge:
        return {**report, "status": "too_large"}
    except (ValueError, RecursionError):
        return {**report, "status": "invalid"}

    try:
        active = fly_checkpoint_lease(primary).claimed()
        if path != primary and not active:
            active = fly_checkpoint_lease(path).claimed()
        report["owner"] = "active" if active else "idle"
    except (OSError, RuntimeError, sqlite3.Error):
        pass

    if missing:
        return {**report, "status": "missing"}
    try:
        return {**report, **_checkpoint_summary(checkpoint, workspace, report["owner"])}
    except (ValueError, TypeError):
        return {**report, "status": "invalid"}


def _checkpoint_summary(state: dict, workspace: str, owner: str) -> dict:
    extra = state.get("extra", {})
    session_id = state.get("session_id", "")
    iteration = state.get("iteration", 0)
    if iteration == 0 and not session_id:
        return {"status": "missing"}
    scope = fly_checkpoint_workspace(extra)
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
        "stop_reason": _label(extra.get("stop_reason"))
        if phase in ("stopped", "completion_ready", RESEARCH_DELIVERY_PHASE) else None,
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
    if (route := FlyDarwinRoute.from_extra(extra)) is not None:
        summary["route"] = {"provider": route.provider, "model": route.model}
    if (plan := read_lite_research_plan(extra, session_id)) is not None and "context" in plan:
        summary["research_planning_context"] = plan["context"]
    if summary["stop_reason"] == RESEARCH_CONTEXT_LIMIT:
        limit = extra.get(RESEARCH_CONTEXT_LIMIT)
        if not isinstance(limit, dict) or limit.keys() != {"input_tokens", "input_limit"}:
            raise ValueError("Invalid research context limit")
        summary[RESEARCH_CONTEXT_LIMIT] = {key: _counter(value) for key, value in limit.items()}
    return summary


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
    if route := report.get("route"):
        rows.append(("Saved route", f"{route['provider']}:{route['model']}"))
    rows += [("Iteration", str(report["iteration"])), ("Saved tokens", f"{report['total_tokens_used']:,}")]
    if (cost := report["budget_cost_usd"]) is not None:
        rows.append(("Saved budget usage", f"${cost:.9f} USD"))
    if context := report.get("research_planning_context"):
        rows.append(("Research planning", describe_lite_planning_context(context)))
    if limit := report.get(RESEARCH_CONTEXT_LIMIT):
        rows.append(("Required research prompt", f"{limit['input_tokens']:,} estimated input tokens · "
                      f"{limit['input_limit']:,} available"))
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
