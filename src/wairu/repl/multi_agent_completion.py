"""Local completions for council and swarm roster commands."""

import re
import shlex
from functools import lru_cache
from pathlib import Path
from uuid import UUID

_NAME = re.compile(r"[\w.-]{1,64}")
_BATCH_ID = re.compile(r"[a-f0-9]{32}")
_BATCH_PREFIX = re.compile(r"[a-f0-9]{0,32}")
_WORKER_PREFIX = re.compile(r"(?:[a-f0-9]{0,32}|[a-f0-9]{32}/[0-9]{0,3})")
_SWARM_BATCH_ACTIONS = {"assignment", "brief", "compare", "diff", "result", "status", "timeline", "tree", "usage", "watch"}
_INDEX_PREFIX = re.compile(r"(?:[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}(?:@[a-fA-F0-9]{0,32})?)?")


@lru_cache(maxsize=2)
def _council_options(action):
    from typer.main import get_command

    from wairu.cli.commands.council import app

    return {
        flag: (0 if parameter.is_flag else parameter.nargs, parameter.multiple, parameter.help or "")
        for parameter in get_command(app).commands[action].params
        for flag in (*parameter.opts, *parameter.secondary_opts)
        if flag.startswith("--") and not parameter.hidden
    }


def _preset_options(session, command):
    from wairu.config.resolver import resolve_config

    path = getattr(session, "config_path", None)
    if command == "swarm":
        from wairu.sessions.swarm_presets import swarm_preset_names

        config = resolve_config(path, scope="runtime", workspace=Path.cwd().resolve()).values
        section = config.get("wairu", {}).get("swarm", {})
        return [(name, "Configured swarm preset") for name in swarm_preset_names(section)]
    from wairu.sessions.council_presets import council_presets_for_profile, preset_names

    section = resolve_config(path).values.get("wairu", {}).get("council", {})
    names = preset_names(council_presets_for_profile(path, section))
    return [(name, "Saved or configured council roster") for name in names if _NAME.fullmatch(name)]


def _scan_options(tokens, fields):
    used, pending, remaining = {}, None, 0
    for token in tokens:
        if remaining:
            if remaining == fields[pending][0]:
                used[pending].append(token)
            remaining -= 1
            continue
        flag, equals, _ = token.partition("=")
        if flag not in fields:
            return None
        count, repeated, _ = fields[flag]
        if (flag in used and not repeated) or (equals and count != 1):
            return None
        used.setdefault(flag, [])
        pending, remaining = flag, count - bool(equals)
    return used, pending if remaining else None, remaining


def _saved_reviewer_options(session, fragment, excluded=()):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_follow_up import saved_reviewer_page
    from wairu.sessions.swarm_view import clip_swarm_text

    prefix = fragment.lower()
    owner = getattr(session, "session_id", None)
    if not owner or not _WORKER_PREFIX.fullmatch(prefix):
        return []
    jobs = ProcessJobs(default_journal(), Path.cwd(), owner)
    rows = saved_reviewer_page(jobs, worker_prefix=prefix)["reviewers"]
    options = []
    for row in rows:
        worker = row.pin["agent_id"]
        if worker not in excluded:
            label = " ".join(row.item.split())
            hint = " · ".join(part for part in (f"g{row.pin['generation']}", row.route, label) if part)
            options.append((worker, clip_swarm_text(hint, 120)))
    return options


def _value_options(session, command, flag, fragment):
    if flag == "--reuse":
        return _saved_swarm_options("reuse", [], fragment)
    if flag == "--roster-from":
        return [("latest", "Reuse the last closed council in this conversation")]
    if command == "council" and flag == "--swarm-evidence":
        return _saved_swarm_options("council", [], fragment)
    if flag == "--budget":
        from wairu.repl.usage_stats import budget_id_completions

        return budget_id_completions(fragment)
    if flag == "--code-index":
        from wairu.repl.swarm_launch import list_operator_indexes

        config = getattr(session, "_config", None)
        if not isinstance(config, dict) or not _INDEX_PREFIX.fullmatch(fragment):
            return []
        report = list_operator_indexes(config, Path.cwd().resolve(), prefix=fragment)
        return [
            (f"{row['collection']}@{row['generation']}", "Active keyword index" if row["active"] else "Retained keyword index")
            for row in report["generations"]
        ]
    if flag == "--preset":
        return _preset_options(session, command)
    if command == "swarm" and flag in {"--role", "--member-role"}:
        from wairu.sessions.swarm_roles import worker_catalog

        label = ""
        if flag == "--member-role":
            position, sep, _ = fragment.partition("=")
            if not sep or not re.fullmatch(r"[1-9][0-9]{0,2}", position):
                return []
            label = position + sep
        try:
            roles = worker_catalog(getattr(session, "_grimoire_runtime", None))
        except ValueError:
            return []
        return [(label + row["id"], row.get("name") or "Grimoire review role") for row in roles]
    if flag == "--method":
        from wairu.sessions.council_decision import METHODS

        return [(method, "Council decision method") for method in METHODS]
    if flag == "--order":
        return [(order, "Order of council ballots") for order in ("concurrent", "fixed", "facilitator")]
    if flag == "--knowledge":
        return [(value, "Ballots visible to the seat") for value in ("previous-round", "latest")]
    if flag not in {"--route", "--model", "--facilitator", "--seat", "--replace"}:
        return []
    from wairu.repl.route_completion import worker_route_completions

    label = ""
    if flag in {"--seat", "--replace"}:
        name, sep, fragment = fragment.partition("=")
        if not sep or not re.fullmatch(r"[\w.-]+", name):
            return []
        label = name + sep
    return [(label + value, hint) for value, hint in worker_route_completions(session, fragment)
            if flag != "--replace" or not value.startswith("pool:")]


def _saved_swarm_options(action, completed, fragment):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_view import (
        SWARM_BATCH_PAGE_SIZE,
        parse_worker_result_selector,
        read_swarm_batch_page,
        read_swarm_member_labels,
        swarm_batch_label,
    )

    workspace = str(Path.cwd().resolve())
    if not completed:
        options = [("history", "Browse saved rosters in this workspace")] if action == "watch" else []
        if _BATCH_PREFIX.fullmatch(prefix := fragment.lower()):
            rows = read_swarm_batch_page(default_journal(), workspace, prefix=prefix)
            options.extend((row["id"], swarm_batch_label(row)) for row in rows[:SWARM_BATCH_PAGE_SIZE]
                           if _BATCH_ID.fullmatch(row["id"]) and (action != "reuse" or row["settled"]))
        return options
    if action == "brief":
        try:
            batch = UUID(completed[0]).hex
        except ValueError:
            return []
        if len(completed) % 2:
            options = [("--member", "Choose a worker or a saved generation")]
            if "--focus" not in completed[1::2]:
                options.append(("--focus", "Set the question for synthesis"))
            if "--read-bytes" not in completed[1::2]:
                options.append(("--read-bytes", "Include archived sources within a byte budget"))
            return options
        if completed[-1] == "--member" and re.fullmatch(r"[0-9]{0,3}", fragment):
            selected = {value for option, value in zip(completed[1::2], completed[2::2], strict=False)
                        if option == "--member"}
            return [(ordinal, label) for ordinal, label in read_swarm_member_labels(
                default_journal(), workspace, batch, fragment,
            ) if ordinal not in selected]
        return []
    if action == "compare" and len(completed) == 2 and fragment and "previous".startswith(fragment.casefold()):
        return [("previous", "Exact predecessor of the continued worker")]
    if (action in {"assignment", "compare", "diff", "result"}
            and (len(completed) == 1 or (action == "compare" and len(completed) == 2))
            and re.fullmatch(r"[0-9]{0,3}", fragment)):
        batch, *members = completed
        try:
            batch = UUID(batch).hex
            excluded = parse_worker_result_selector(members[0]) if members else None
        except ValueError:
            return []
        return [
            (ordinal, assignment)
            for ordinal, assignment in read_swarm_member_labels(default_journal(), workspace, batch, fragment)
            if (int(ordinal), None) != excluded
        ]
    return []


def multi_agent_completions(session, command, suffix):
    stem, space, fragment = suffix.rpartition(" ")
    if not space or any(char in fragment for char in "\"'\\"):
        return []
    try:
        tokens = shlex.split(stem)
    except ValueError:
        return []  # Still editing a quoted argument.
    if not tokens:
        return []
    action, *completed = tokens
    if action == "presets":
        options = _preset_options(session, command) if not completed or (command == "council" and completed == ["--forget"]) else []
    elif command == "swarm" and action in _SWARM_BATCH_ACTIONS:
        options = _saved_swarm_options(action, completed, fragment)
    elif command == "swarm" and action == "list":
        if completed == ["--before"]:
            options = _saved_swarm_options(action, [], fragment)
        else:
            options = [("--before", "List batches older than this batch")] if not completed else []
    elif command == "swarm" and action == "follow":
        if not completed:
            options = [("--before", "List older saved reviewers"), *_saved_reviewer_options(session, fragment)]
        elif len(completed) >= 2 and not completed[0].startswith("--"):
            from wairu.repl.swarm_launch import FOLLOW_OPTIONS

            parsed = _scan_options(completed[2:], FOLLOW_OPTIONS)
            if parsed is None or parsed[1] is not None:
                return []
            used = parsed[0]
            options = [(name, hint) for name, (_, repeated, hint) in sorted(FOLLOW_OPTIONS.items())
                       if repeated or name not in used]
        else:
            options = []
    elif command == "swarm" and action == "on":
        if completed[-1:] == ["--route"]:
            options = _value_options(session, command, "--route", fragment)
        elif completed[-1:] == ["--require-edit-path"]:
            options = []
        else:
            options = [("--require-edit-path", "Require a verified edit as ASSIGNMENT=PATH"),
                       ("--require-reads", "Require numbered source evidence for every fresh reviewer"),
                       ("--route", "Grant a configured worker route")]
    elif (command, action) in {("swarm", "launch"), ("council", "run"), ("council", "ask"), ("council", "retry-ballots")}:
        if command == "swarm":
            from wairu.repl.swarm_launch import LAUNCH_OPTIONS

            fields = LAUNCH_OPTIONS
        elif action == "ask":
            from wairu.repl.council_draft import DRAFT_OPTIONS

            fields = DRAFT_OPTIONS
        else:
            fields = _council_options(action)
        if action == "retry-ballots":
            if not completed or completed[0].startswith("--"):
                return []
            completed = completed[1:]
        parsed = _scan_options(completed, fields)
        if parsed is None:
            return []
        used, pending, remaining = parsed
        flag, equals, value = fragment.partition("=")
        if command == "swarm" and "--continue-worker" in used:
            pinned = {"--budget", "--code-index"}
            fields = {name: spec for name, spec in fields.items() if name not in pinned}
            if pending in pinned:
                return []
        if pending == "--continue-worker":
            options = _saved_reviewer_options(session, fragment, used[pending]) if remaining == 2 else []
        elif pending is not None:
            options = _value_options(session, command, pending, fragment)
        elif equals and fields.get(flag, (0,))[0] == 1 and (flag not in used or fields[flag][1]):
            options = [(f"{flag}={option}", hint) for option, hint in _value_options(session, command, flag, value)]
        else:
            options = [(name, hint) for name, (_, repeated, hint) in sorted(fields.items()) if repeated or name not in used]
    else:
        return []
    return [(stem + space + value, hint) for value, hint in options if value.casefold().startswith(fragment.casefold())]
