"""Run an explicitly authorized verified goal from the command line."""

import asyncio
import json
import sqlite3
from functools import partial
from pathlib import Path

import typer


def goal_run_command(context, journal, session, revision, rounds, route, budget, verify_rounds, *,
                     fresh_rounds=False, deadline_seconds=None, trace_dir=None, trace_http_bodies=None):
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.coding_archive import session_store_client
    from wairu.sessions.goal_runner import goal_model_client, run_verified_goal
    from wairu.sessions.trace_capture import operator_worker_capture
    from wairu.sessions.verified_goals import _revision, goal_view

    connect = partial(goal_model_client, context.get("config_path"))
    config = context.get("early_config", {})
    try:
        capture = operator_worker_capture(trace_dir, trace_http_bodies)
        response = asyncio.run(run_verified_goal(
            connect, journal, str(Path.cwd().resolve()), session, _revision(revision),
            limit=rounds, route=route, budget=budget, config=config, verify_rounds=verify_rounds,
            fresh_rounds=fresh_rounds, deadline_seconds=deadline_seconds, worker_capture=capture,
            open_sessions=partial(session_store_client, context.get("config_path")),
        ))
    except LLMCoreError as exc:
        raise typer.BadParameter("The goal worker model client could not be initialized or recovered") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps({**response, "goal": goal_view(response["goal"])}, ensure_ascii=False))
    if response["outcome"] in {"failed", "pending", "blocked", "deadline_reached"}:
        raise typer.Exit(1)
