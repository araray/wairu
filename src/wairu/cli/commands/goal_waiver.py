"""Sign, export and independently verify goal waiver decisions."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Annotated

import typer

from wairu.sessions.goal_waiver_signatures import read_signers, verify_waiver
from wairu.sessions.journal import default_journal
from wairu.sessions.verified_goals import (
    export_signed_waiver,
    record_signed_waiver,
    require_waiver_signatures,
)

app = typer.Typer(help="Require, sign, export or verify portable goal waivers.")
Session = Annotated[str, typer.Option(help="Recorded session in this workspace.")]
Revision = Annotated[int, typer.Option(min=1, help="Current goal revision from goal status.")]
Principal = Annotated[str, typer.Option(help="Exact OpenSSH signer principal.")]
Signers = Annotated[Path, typer.Option(exists=True, dir_okay=False, help="Operator-trusted OpenSSH allowed signers file.")]


def _emit(operation, *args):
    try:
        result = operation(*args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=False))


@app.command()
def require(session: Session, at: Revision, principal: Principal, allowed_signers: Signers):
    """Pin a trusted signer for subsequent waiver decisions on this goal."""
    _emit(
        lambda: require_waiver_signatures(
            default_journal(), str(Path.cwd().resolve()), session, at, principal, read_signers(allowed_signers),
        ),
    )


@app.command()
def sign(
    check: str,
    reason: str,
    session: Session,
    at: Revision,
    principal: Principal,
    allowed_signers: Signers,
    key: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="OpenSSH signing key or agent-backed public key.")],
):
    """Sign the observed non-passing check and record the verified operator waiver."""
    _emit(
        lambda: record_signed_waiver(
            default_journal(), str(Path.cwd().resolve()), session, at, check, reason,
            key=key, principal=principal, signers=read_signers(allowed_signers),
        ),
    )


@app.command()
def export(
    revision: Annotated[int, typer.Argument(min=1, help="Waiver decision revision from goal history.")],
    session: Session,
):
    """Write the original signed decision to stdout as portable JSON."""
    _emit(export_signed_waiver, default_journal(), str(Path.cwd().resolve()), session, revision)


@app.command()
def verify(
    proof: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    principal: Principal,
    allowed_signers: Signers,
):
    """Validate a portable decision against an independently supplied trust file."""
    _emit(lambda: verify_waiver(proof, read_signers(allowed_signers), principal))
