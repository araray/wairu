"""Build, inspect and search the current checkout's verified code index."""

import asyncio
import json
from pathlib import Path

import typer

index_app = typer.Typer(help="Build and search the workspace code index.")


def _report(operation):
    try:
        result = operation()
    except (OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    except Exception as exc:
        typer.echo(f"Code index operation failed ({type(exc).__name__}).", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))
    if result.get("status", "success") != "success":
        raise typer.Exit(1)


@index_app.command("build")
def build(
    ctx: typer.Context,
    target: str = typer.Argument(
        "", help="Directory in this checkout. Defaults to the configured target."
    ),
    collection: str = typer.Option("", "--collection"),
    foreground: bool = typer.Option(
        False, "--foreground", help="Wait for the build and print its result."
    ),
    keyword_only: bool = typer.Option(
        False, "--keyword-only", help="Build a local BM25 generation without embeddings or vector storage."
    ),
    timeout: int = typer.Option(
        1800, "--timeout", min=1, max=86400, help="Background time limit in seconds."
    ),
    session: str = typer.Option(
        "local", "--session", help="Conversation that can see this build in /jobs."
    ),
):
    """Build a new generation. The default is a persistent background job."""
    from wairu.sessions.code_index_job import (
        prepare_index_request,
        run_index_build,
        start_index_job,
    )

    def launch():
        request = prepare_index_request(
            (ctx.obj or {}).get("config_path"), target, collection, keyword_only=keyword_only,
        )
        if foreground:
            return asyncio.run(run_index_build(request))
        return start_index_job(request, owner=session, timeout=timeout)

    _report(launch)


@index_app.command("search")
def search(
    ctx: typer.Context,
    query: str,
    collection: str = typer.Option("", "--collection"),
    strategy: str = typer.Option(
        "", "--strategy", help="Auto finds qualified C++ declarations, live identifiers and configured language server results. "
        "Dependency questions use live import graphs. Other queries use hybrid ranking with a live keyword fallback. "
        "Use local for automatic search without embeddings, live-keyword to rank current lines, "
        "or regex to match a regular expression in current files."
    ),
    path: str = typer.Option("", "--path", help="Checkout-relative file or directory for live lexical, regex, or C++ symbol search."),
    top_k: int = typer.Option(0, "--top", min=0, max=50),
    generation: str | None = typer.Option(None, "--generation", help="Search an exact retained generation. Defaults to sparse."),
    receipt: Path | None = typer.Option(None, "--receipt", help="Save the verified results to a new private file."),
):
    """Find live text and dependencies or search verified chunks from the published index."""
    from wairu.sessions.code_index_job import run_index_search

    _report(
        lambda: asyncio.run(
            run_index_search(
                (ctx.obj or {}).get("config_path"),
                query,
                collection=collection,
                strategy=strategy,
                top_k=top_k,
                receipt=receipt,
                generation=generation,
                path=path,
            )
        )
    )


@index_app.command("list")
def list_indexes(
    ctx: typer.Context,
    collection: str = typer.Option("", "--collection"),
    before: int | None = typer.Option(None, "--before", min=1, help="Continue from the reported next_before sequence."),
    limit: int = typer.Option(20, "--limit", min=1, max=100, help="Generations per page."),
):
    """List active and retained code index generations in this checkout."""
    from wairu.sessions.code_index_job import run_index_list

    _report(lambda: run_index_list((ctx.obj or {}).get("config_path"), collection=collection, before=before, limit=limit))


@index_app.command("verify")
def verify(
    receipt: Path = typer.Argument(help="Portable code-search receipt."),
    expect: str = typer.Option("", "--expect", help="SHA-256 printed by the original search."),
    checkout: Path | None = typer.Option(None, "--checkout", help="Compare source revisions in this checkout."),
):
    """Verify and reopen a saved search receipt without loading an index."""
    from wairu.sessions.code_search_receipt import verify_code_search_receipt

    _report(lambda: verify_code_search_receipt(receipt, expect=expect, source_root=checkout))


@index_app.command("prune")
def prune(
    ctx: typer.Context,
    collection: str = typer.Option("", "--collection"),
    keep: int = typer.Option(
        2, "--keep", min=1, help="Keep this many recent generations, including the active one."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview the generations eligible for removal."
    ),
    discard_closed_swarm_retries: bool = typer.Option(
        False, "--discard-closed-swarm-retries",
        help="Allow removal of old indexes needed only for retrying closed swarms.",
    ),
    discard_saved_swarm_followups: bool = typer.Option(
        False, "--discard-saved-swarm-followups",
        help="Allow removal of old indexes needed by saved reviewers for follow-ups.",
    ),
):
    """Remove older index data for the current checkout and collection."""
    from wairu.sessions.code_index_job import run_index_prune

    _report(
        lambda: asyncio.run(
            run_index_prune(
                (ctx.obj or {}).get("config_path"),
                collection=collection,
                keep=keep,
                dry_run=dry_run,
                discard_closed_swarm_retries=discard_closed_swarm_retries,
                discard_saved_swarm_followups=discard_saved_swarm_followups,
            )
        )
    )
