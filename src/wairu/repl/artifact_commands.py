"""Read retained workspace artifacts from the terminal."""

import asyncio
from pathlib import Path
from uuid import UUID

from wairu.host.artifact_access import ArtifactAccess, format_artifact_page, visible_artifact_text
from wairu.sessions.journal import default_journal
from wairu.sessions.produced_artifacts import PRODUCED_KINDS, produced_catalog_page

_USAGE = (f"Use /artifacts [{'|'.join(PRODUCED_KINDS)}] [--before CURSOR] or "
          "/artifacts KIND CATALOG [ARTIFACT [OFFSET]].")


def parse_artifact_command(args):
    fields = args.split()
    kind = fields.pop(0).casefold() if fields and fields[0].casefold() in PRODUCED_KINDS else None
    if not fields:
        return kind, None, None, None, 0
    if fields[0] == "--before" and len(fields) == 2:
        return kind, _number(fields[1]), None, None, 0
    if kind is None or len(fields) > 3:
        raise ValueError(_USAGE)
    try:
        catalog = UUID(fields[0]).hex
        artifact = UUID(fields[1]).hex if len(fields) > 1 else None
    except ValueError:
        raise ValueError(_USAGE) from None
    return kind, None, catalog, artifact, _number(fields[2]) if len(fields) == 3 else 0


def _number(text):
    if len(text) > 19 or not text.isascii() or not text.isdecimal() or int(text) > 2**63 - 1:
        raise ValueError(_USAGE)
    return int(text)


def catalog_label(row):
    name = " ".join(visible_artifact_text(row["label"] or row["kind"]).split())
    published = row["published_at"][:19].replace("T", " ")
    count = row["count"]
    return f"{row['kind'].title()} · {name[:56]} · {count} {'artifact' if count == 1 else 'artifacts'} · {published}"


async def artifact_command_report(kind, before, catalog, artifact, offset):
    workspace = str(Path.cwd().resolve())
    if catalog is None:
        page = await asyncio.to_thread(produced_catalog_page, default_journal(), workspace, kind=kind, before=before)
        lines = ["Retained workspace artifacts"]
        lines.extend(f"{catalog_label(row)}\n  /artifacts {row['kind']} {row['catalog_id']}" for row in page["catalogs"])
        if not page["catalogs"]:
            lines.append("No saved catalogs on this page.")
        if page["next_before"] is not None:
            command = f"/artifacts {kind}" if kind else "/artifacts"
            lines.append(f"Older catalogs · {command} --before {page['next_before']}")
        return "\n".join(lines)

    access = ArtifactAccess(workspace, kind, catalog)
    command = f"/artifacts {kind} {catalog}"
    if artifact is None:
        page = await access.catalog()
        lines = [f"Retained {kind} artifacts · {catalog}"]
        for row in page["artifacts"]:
            label = visible_artifact_text(row.get("label") or "Artifact")
            lines.append(f"{label} · {row['state']} · {row['retained_bytes']:,} bytes\n  {command} {row['artifact_id']}")
        if page["next_after"] is not None:
            lines.append(f"wairu artifact list {kind} {catalog} --after {page['next_after']} · More artifacts")
        return "\n".join(lines)
    page, data = await access.open(artifact, offset=offset)
    record = page["artifact"]
    text, end = format_artifact_page(record, data, offset, page["end"])
    lines = [f"Verified bytes [{offset}, {end}) of {record['retained_bytes']:,} · {artifact}", text]
    if end < record["retained_bytes"]:
        lines.append(f"{command} {artifact} {end} · Next bytes")
    return "\n".join(lines)
