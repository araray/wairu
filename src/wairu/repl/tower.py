"""Shared terminal syntax and reports for the repository Tower."""

import argparse
import shlex
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.tower import Tower
from wairu.sessions.worktrees import Worktrees


def is_tower_inspection(command: str) -> bool:
    parts = command.split(maxsplit=1)
    return len(parts) == 1 or parts[1].lower() in {"status", "teardown"}


def tower_report(args: str, *, stop=None) -> str:
    parts = shlex.split(args)
    action, *rest = parts or ["status"]
    tower = Tower(Worktrees(default_journal(), Path.cwd()))
    if action.lower() == "status" and not rest:
        return _status(tower.status())
    if action.lower() in {"on", "off"} and not rest:
        return _status(tower.set_mode(action.lower() == "on"))
    if action.lower() == "base" and len(rest) == 1:
        return _status(tower.set_mode(True, rest[0]))
    if action.lower() == "assign":
        return _assignment(_create_assignment(tower, rest))
    if action.lower() == "enroll" and len(rest) == 1:
        return _assignment(tower.enroll(rest[0]))
    if action.lower() == "teardown":
        if not rest:
            return _teardown(tower.preview_teardown())
        if len(rest) == 2 and rest[0] == "--apply":
            return _outcome(tower.apply_teardown(rest[1], stop=stop))
    elif action.lower() not in {"status", "on", "off", "base", "assign", "enroll"} and not rest and not action.startswith("-"):
        return _status(tower.set_mode(True, action))
    raise ValueError("Use /help tower for command arguments.")


def _create_assignment(tower, args):
    from wairu.sessions.worktree_verifiers import read_profile

    parser = argparse.ArgumentParser(prog="/tower assign", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--owns", action="append", default=[])
    parser.add_argument("--require-verification", action="store_true")
    parser.add_argument("--verifier-profile", type=Path)
    try:
        options, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if options.path is None or unknown:
        raise ValueError("Use /tower assign PATH [--owns PATH] [--require-verification | --verifier-profile FILE].")
    profile = read_profile(options.verifier_profile) if options.verifier_profile else None
    return tower.assign(options.path, options.owns, require_verification=options.require_verification, profile=profile)


def _display_ref(value):
    return value.removeprefix("refs/heads/")


def _assignment(row):
    return (f"Assignment {row['assignment']} · {row['state']}\n"
            f"Target {_display_ref(row['target'])} · checkout {row['path']}\n"
            f"Owns {', '.join(row['owned_paths'])}")


def _status(state):
    lines = ["Tower on" if state["enabled"] else "Tower off"]
    if state["base"]:
        lines.append(f"Base {_display_ref(state['base'])} · {state['head'] or 'local branch missing'}")
        if state["head"] != state["anchored_head"]:
            lines.append(f"Anchored at {state['anchored_head']}")
    if not state["assignments"]:
        lines.append("No enrolled worktree assignments.")
    for row in state["assignments"]:
        if row["state"] == "unavailable":
            lines.append(f"Assignment {row['assignment']} · {row['reason']}")
            continue
        revision = row["target_head"], row["head"]
        details = ["dirty"] if row["dirty"] else []
        if reviews := row.get("reviews"):
            last = reviews[-1]
            details.append(f"review {last['decision']}" if (last["base"], last["head"]) == revision else "review stale")
        if row.get("require_verification"):
            rounds = [run for run in row.get("verification_rounds", [])
                      if (run["base"], run["head"]) == revision and run["state"] != "superseded"]
            checks = [run for run in row.get("verifications", []) if (run["base"], run["head"]) == revision]
            if rounds:
                details.append(f"verifier profile {rounds[-1]['state']}")
            elif checks and not row.get("verification_profile"):
                details.append(f"latest check {checks[-1]['state']}")
            else:
                details.append("verification required")
        if row.get("reviews") and any(
            published["review_seq"] == row["reviews"][-1]["seq"]
            and (published["base"], published["head"]) == revision for published in row["prepared"]
        ):
            details.append("handoff prepared")
        if owner := row["owner"]:
            details.append(f"swarm {owner['batch']} member {owner['member']}")
        lines.extend(("", _assignment(row)))
        if details:
            lines.append(" · ".join(details))
    return "\n".join(lines)


def _teardown(preview):
    proposal = preview["proposal"]
    lines = [f"Tower teardown · {_display_ref(proposal['base'])}"]
    for item in proposal["checkouts"]:
        lines.append(f"Eligible {item['assignment']} · {item['path']}")
        lines.append(f"  Head {item['head']} · revision {item['at']}")
    for item in preview["skipped"]:
        lines.append(f"Keep {item['assignment']} · {item['reason']}")
    if preview["digest"]:
        lines.extend(("", f"/tower teardown --apply {preview['digest']}"))
    else:
        lines.append("No eligible checkouts to retire.")
    return "\n".join(lines)


def _outcome(result):
    if result["base"] is None:
        return "Tower teardown cancelled before admission."
    lines = [f"Tower teardown · {_display_ref(result['base'])}"]
    for item in result["outcomes"]:
        label = "Retired" if item["state"] == "retired" else "Retained"
        lines.append(f"{label} {item['assignment']} · {item.get('ref') or item['reason']}")
    if result["remaining"]:
        lines.append(f"Stopped with {result['remaining']} checkouts remaining. Resume the reviewed set with the same command.")
    return "\n".join(lines)
