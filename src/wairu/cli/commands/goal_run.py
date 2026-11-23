"""Run an explicitly authorized verified goal from the command line."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import typer


def goal_run_command(context, journal, session, revision, rounds, route, budget):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.print_cmd import _create_llmcore
    from wairu.sessions.goal_runner import run_verified_goal
    from wairu.sessions.verified_goals import _revision

    @asynccontextmanager
    async def connect(instance, model):
        client = await _create_llmcore(context.get("config_path"), instance, model)
        try:
            yield client
        finally:
            await client.close()

    config = context.get("early_config", {}).get("wairu", {}).get("plugins", {})
    try:
        response = asyncio.run(run_verified_goal(
            connect, journal, str(Path.cwd().resolve()), session, _revision(revision),
            limit=rounds, route=route, budget=budget, config=config,
        ))
    except LLMCoreError as exc:
        raise typer.BadParameter("The goal worker model client could not be initialized or recovered") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(response, ensure_ascii=False))
    if response["outcome"] in {"failed", "pending"}:
        raise typer.Exit(1)
