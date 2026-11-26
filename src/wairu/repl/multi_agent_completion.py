"""Local completions for council and swarm roster commands."""

import re
import shlex
from functools import lru_cache
from pathlib import Path

_NAME = re.compile(r"[\w.-]{1,64}")


@lru_cache(maxsize=1)
def _council_run_options():
    from typer.main import get_command

    from wairu.cli.commands.council import app

    return {
        flag: (0 if parameter.is_flag else parameter.nargs, parameter.multiple, parameter.help or "")
        for parameter in get_command(app).commands["run"].params
        for flag in getattr(parameter, "opts", ())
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
    used, pending, remaining = set(), None, 0
    for token in tokens:
        if remaining:
            remaining -= 1
            continue
        flag, equals, _ = token.partition("=")
        if flag not in fields:
            return None
        count, repeated, _ = fields[flag]
        if (flag in used and not repeated) or (equals and count != 1):
            return None
        used.add(flag)
        pending, remaining = flag, count - bool(equals)
    return used, pending if remaining else None


def _value_options(session, command, flag, fragment):
    if flag == "--preset":
        return _preset_options(session, command)
    if flag == "--method":
        from wairu.sessions.council_decision import METHODS

        return [(method, "Council decision method") for method in METHODS]
    if flag == "--order":
        return [(order, "Order of council ballots") for order in ("concurrent", "fixed", "facilitator")]
    if flag == "--knowledge":
        return [(value, "Ballots visible to the seat") for value in ("previous-round", "latest")]
    if flag not in {"--model", "--facilitator", "--seat"}:
        return []
    from wairu.repl.route_completion import worker_route_completions

    label = ""
    if flag == "--seat":
        name, sep, fragment = fragment.partition("=")
        if not sep or not re.fullmatch(r"[\w.-]+", name):
            return []
        label = name + sep
    return [(label + value, hint) for value, hint in worker_route_completions(session, fragment)]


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
    elif (command, action) == ("swarm", "watch"):
        options = [] if completed else [("history", "Browse saved rosters in this workspace")]
    elif (command, action) in {("swarm", "launch"), ("council", "run")}:
        if command == "swarm":
            from wairu.repl.swarm_launch import LAUNCH_OPTIONS

            fields = LAUNCH_OPTIONS
        else:
            fields = _council_run_options()
        parsed = _scan_options(completed, fields)
        if parsed is None:
            return []
        used, pending = parsed
        flag, equals, value = fragment.partition("=")
        if pending is not None:
            options = _value_options(session, command, pending, fragment)
        elif equals and fields.get(flag, (0,))[0] == 1 and (flag not in used or fields[flag][1]):
            options = [(f"{flag}={option}", hint) for option, hint in _value_options(session, command, flag, value)]
        else:
            options = [(name, hint) for name, (_, repeated, hint) in sorted(fields.items()) if repeated or name not in used]
    else:
        return []
    return [(stem + space + value, hint) for value, hint in options if value.casefold().startswith(fragment.casefold())]
