"""Read a bounded live Git diff for the local terminal."""

import argparse
import asyncio
import json
import shlex
from functools import partial
from pathlib import Path

from wairu.git_environment import GitOutputLimit, read_git_output
from wairu.sessions.turn_diff import select_edit_page
from wairu.sessions.workflow_discovery import is_roster_path

_GIT_DIFF = (
    "diff", "--patch", "--no-ext-diff", "--no-textconv", "--no-color", "--relative",
    "--no-renames", "--submodule=short", "--ignore-submodules=none",
)
_PATCH_LIMIT = 384 * 1024
_PATH_LIMIT = 64 * 1024
_USAGE = "Use /diff workspace [--staged|--unstaged] [--path PATH] [--operation N] [--page N]."


async def workspace_diff_command(arguments):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    layer = parser.add_mutually_exclusive_group()
    layer.add_argument("--staged", action="store_true")
    layer.add_argument("--unstaged", action="store_true")
    options = _diff_options(parser, arguments, _USAGE)

    layers = []
    if not options.unstaged:
        layers.append(("Staged changes", (*_GIT_DIFF, "--cached"), _PATCH_LIMIT))
    if not options.staged:
        layers.extend((
            ("Unstaged changes", _GIT_DIFF, _PATCH_LIMIT),
            ("Untracked files", ("ls-files", "--others", "--exclude-standard", "-z"), _PATH_LIMIT),
        ))
    workspace, paths = Path.cwd().resolve(), options.path or ["."]
    sections = []
    for label, command, limit in layers:
        try:
            data = await read_git_output(workspace, *command, "--", *paths, limit=limit)
        except GitOutputLimit:
            text = f"This section exceeds {limit // 1024} KiB. Narrow the view with --path."
        else:
            text = _section_text(data, files_only=command[0] == "ls-files")
        if text:
            sections.append(({"operation": len(sections) + 1, "state": label, "label": label}, text))

    command = ["/diff", "workspace"]
    if options.staged or options.unstaged:
        command.append("--staged" if options.staged else "--unstaged")
    command.extend(f"--path={path}" for path in options.path)
    read = partial(_workspace_diff_page, sections, shlex.join(command))
    return read(operation=options.operation, page=options.page), read


def _diff_options(parser, arguments, usage):
    parser.add_argument("--path", action="append", default=[])
    parser.add_argument("--operation", type=int)
    parser.add_argument("--page", type=int, default=1)
    try:
        options, unknown = parser.parse_known_args(shlex.split(arguments))
    except (argparse.ArgumentError, ValueError):
        raise ValueError(usage) from None
    if unknown or len(options.path) > 32:
        raise ValueError(usage)
    if any(path != "." and not (is_roster_path(path) and path.isprintable()) for path in options.path):
        raise ValueError("Use literal paths relative to this workspace with --path.")
    return options


async def worktree_diff_command(arguments):
    """Read the candidate and pin both commit IDs for subsequent pages."""
    from wairu.sessions.journal import default_journal
    from wairu.sessions.tower import Tower
    from wairu.sessions.tower_landing import landing_progress
    from wairu.sessions.worktrees import Worktrees

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("assignment", nargs="?")
    parser.add_argument("--base")
    parser.add_argument("--head")
    usage = "Use /worktree diff ID [--base SHA --head SHA] [--path PATH] [--operation N] [--page N]."
    options = _diff_options(parser, arguments, usage)
    if not options.assignment or (options.base is None) != (options.head is None):
        raise ValueError(usage)
    manager = await asyncio.to_thread(Worktrees, default_journal(), Path.cwd())
    progress = await asyncio.to_thread(landing_progress, Tower(manager), assignment=options.assignment)
    pending = progress.get(options.assignment, {})
    recovery = (pending.get("state") == "pending" and "artifact" not in pending
                and (options.base is None or (options.base, options.head) == (pending["base"], pending["head"])))
    if recovery:
        base, head = pending["base"], pending["head"]
    else:
        candidate = await asyncio.to_thread(manager.show, options.assignment)
        base, head = candidate["target_head"], candidate["head"]
        if candidate["state"] != "ready" or not base or not head:
            raise ValueError("The assignment needs a ready checkout and a local target branch.")
        if options.base is not None and (base, head) != (options.base, options.head):
            raise ValueError("The worktree or target commit changed. Open /worktree diff again for the new pair.")
        if candidate["dirty"]:
            raise ValueError("Commit the worktree changes before reviewing the candidate.")
    command = ["/worktree", "diff", options.assignment, "--base", base, "--head", head]
    command.extend(f"--path={path}" for path in options.path)
    try:
        data = await read_git_output(manager.origin, *_GIT_DIFF, base, head, "--", *options.path, limit=_PATCH_LIMIT)
    except GitOutputLimit as exc:
        raise ValueError(f"The diff exceeds {_PATCH_LIMIT // 1024} KiB. Narrow the view with --path.") from exc
    label = f"{base[:12]} → {head[:12]}"
    sections = [({"operation": 1, "state": "committed", "label": label}, _section_text(data, files_only=False))] if data else []
    read = partial(_workspace_diff_page, sections, shlex.join(command), candidate=(base, head),
                   assignment=options.assignment, landing_pending=recovery)
    return read(operation=options.operation, page=options.page), read


def _section_text(data, *, files_only):
    if files_only:
        return "\n".join(json.dumps(path.decode("utf-8", errors="backslashreplace"))
                         for path in data.split(b"\0") if path)
    text = data.decode("utf-8", errors="backslashreplace")
    return "".join(char if char.isprintable() or char in "\n\t" else f"\\u{ord(char):04x}" for char in text)


def _workspace_diff_page(sections, command, *, operation=None, page=1, candidate=None, assignment=None, landing_pending=False):
    selection = 1 if operation is None and sections else operation
    selected = select_edit_page(sections, selection, page)
    return {"operations": [meta for meta, _ in sections], "selected": selected, "command": command,
            **({"candidate": candidate, "assignment": assignment} if candidate is not None else {}),
            **({"landing_pending": True} if landing_pending else {})}


def format_workspace_diff(report, *, inventory=True):
    candidate = report.get("candidate")
    if report.get("landing_pending"):
        title = "Saved worktree candidate · integration pending"
    else:
        title = "Committed worktree diff" if candidate else "Workspace Git changes"
    if (selected := report["selected"]) is None:
        if report.get("landing_pending"):
            return f"{title}\nBase {candidate[0]}\nHead {candidate[1]}\nNo changes in the selected paths."
        return "No changes between the selected commits." if candidate else "No Git changes in the selected workspace scope."
    lines = [title]
    if candidate:
        lines.extend((f"Base {candidate[0]}", f"Head {candidate[1]}"))
    if inventory:
        lines.extend(f"{row['operation']}. {row['label']}" for row in report["operations"])
    lines.extend((f"{selected['label']} · page {selected['page']}/{selected['page_count']}",
                  selected["reviewed_diff"].rstrip("\n")))
    if selected["page"] < selected["page_count"] and inventory:
        lines.append(f"Next page · {report['command']} --operation {selected['operation']} --page {selected['page'] + 1}")
    return "\n".join(lines)
