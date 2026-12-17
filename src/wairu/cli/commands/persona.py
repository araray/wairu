"""Inspect and publish coordination personas in Wairu's configured Grimoire layer."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer

from wairu.sessions.coordination_roles import persona_catalog

app = typer.Typer(help="Browse built-in roles and manage versioned user personas.")
DraftPath = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Persona draft JSON file.")]
Operation = Annotated[str | None, typer.Option("--operation", help="Reuse this ID after an interrupted write.")]


def _runtime(ctx, *, writable=False):
    from wairu.config.resolver import resolve_config
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime

    settings = resolve_config((ctx.obj or {}).get("config_path"), scope="runtime").values
    return build_grimoire_runtime(settings.get("wairu", {}).get("grimoire"), validate=False,
                                   overlay_writable=writable)


def _record(row):
    return {**row.model_dump(mode="json", by_alias=True), "sha256": row.sha256,
            "selector": f"persona:{row.persona_id}@{row.sha256}"}


def _run(action, *args, **kwargs):
    from grimoire.exceptions import GrimoireError

    try:
        result = action(*args, **kwargs)
    except (GrimoireError, OSError, ValueError, sqlite3.Error) as exc:
        detail = f"{exc.code} · {exc}" if getattr(exc, "code", None) else str(exc)
        raise typer.BadParameter(detail) from exc
    typer.echo(json.dumps(result, indent=2, ensure_ascii=True))


def _draft(path):
    from grimoire.personas import PersonaDraft

    return PersonaDraft.model_validate_json(path.read_bytes())


@app.command("list")
def list_personas(ctx: typer.Context, include_retired: bool = typer.Option(False, "--include-retired")):
    """List the effective role packs and persona records without opening a model."""
    def read():
        runtime = _runtime(ctx)
        catalog = persona_catalog(runtime, optional=True)
        return {
            "roles": [asdict(row) for row in runtime.grimoire.list_roles()],
            "personas": [_record(row) for row in catalog.list_personas(include_retired=include_retired)]
            if catalog is not None else [],
        }

    _run(read)


@app.command()
def show(ctx: typer.Context, selector: str, revision: int | None = typer.Option(None, "--revision", min=1)):
    """Inspect one role or a current or historical persona revision."""
    def read():
        runtime = _runtime(ctx)
        identity, _, digest = selector.partition("@")
        if "/" in identity:
            if revision is not None:
                raise ValueError("Use a role digest for a role or --revision for a persona")
            return asdict(runtime.grimoire.bind_role(identity, expected_sha256=digest or None))
        row = persona_catalog(runtime).get_persona(identity.removeprefix("persona:"), revision=revision)
        if digest and row.sha256 != digest:
            raise ValueError("The selected persona revision differs from the requested digest")
        return _record(row)

    _run(read)


@app.command()
def preview(ctx: typer.Context, draft: DraftPath):
    """Validate a persona draft and resolve its role pins before publishing."""
    _run(lambda: persona_catalog(_runtime(ctx)).preview_persona(
        _draft(draft),
    ).model_dump(mode="json"))


def _write(ctx, draft, operation, *, persona_id, expect, retire=False):
    catalog = persona_catalog(_runtime(ctx, writable=True))
    return _record(catalog.publish_persona(
        _draft(draft) if draft is not None else None,
        persona_id=persona_id.removeprefix("persona:") if persona_id else None, expected_sha256=expect,
        operation_id=operation or uuid4().hex, retire=retire,
    ))


@app.command()
def publish(ctx: typer.Context, draft: DraftPath,
            persona_id: Annotated[str | None, typer.Option("--id", help="Existing persona to revise.")] = None,
            expect: Annotated[str | None, typer.Option("--expect", help="Current revision digest to replace.")] = None,
            operation: Operation = None):
    """Create a persona or publish a revision to the configured user catalog."""
    _run(_write, ctx, draft, operation, persona_id=persona_id, expect=expect)


@app.command()
def retire(ctx: typer.Context, persona_id: str,
           expect: Annotated[str, typer.Option("--expect", help="Current revision digest to retire.")],
           operation: Operation = None):
    """Retire a persona from fresh admission while retaining its revisions."""
    _run(_write, ctx, None, operation, persona_id=persona_id, expect=expect, retire=True)
