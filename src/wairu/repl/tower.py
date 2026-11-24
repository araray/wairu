"""Shared terminal syntax and reports for the repository Tower."""

import argparse
import asyncio
import shlex
from pathlib import Path

from wairu.sessions.journal import default_journal
from wairu.sessions.tower import Tower
from wairu.sessions.worktrees import Worktrees


def is_tower_inspection(command: str) -> bool:
    try:
        _, *parts = shlex.split(command)
    except ValueError:
        return False
    if len(parts) == 2 and parts[0].casefold() in {"batch", "launch"}:
        return True
    return not parts or (len(parts) == 1 and parts[0].casefold() in {"status", "teardown"})


def is_tower_runner(command: str) -> bool:
    parts = command.casefold().split(maxsplit=2)
    return len(parts) >= 2 and (parts[1] == "resume" or (parts[1] == "launch" and not is_tower_inspection(command)))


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
    if action.lower() == "launch" and len(rest) == 1:
        from wairu.sessions.tower_missions import preview_launch

        return _launch_preview(rest[0], preview_launch(tower, Path(rest[0])))
    if action.lower() == "batch" and len(rest) == 1:
        from wairu.sessions.tower_missions import batch_status

        return _batch(*batch_status(tower, rest[0]))
    if action.lower() == "stop" and len(rest) == 3:
        from wairu.sessions.swarm_control import request_member_stop
        from wairu.sessions.tower_missions import launch_record

        batch, member, generation = rest
        if not all(value.isascii() and value.isdecimal() and int(value) > 0 for value in (member, generation)):
            raise ValueError("Use /tower stop BATCH MEMBER GENERATION")
        plan = launch_record(tower, batch)
        request_member_stop(tower.journal, plan["workspace"], batch, int(member), int(generation))
        return f"Tower stop requested for member {member} in generation {generation}."
    if action.lower() == "teardown":
        if not rest:
            return _teardown(tower.preview_teardown())
        if len(rest) == 2 and rest[0] == "--apply":
            return _outcome(tower.apply_teardown(rest[1], stop=stop))
    elif (action.lower() not in {"status", "on", "off", "base", "assign", "enroll", "launch", "batch", "resume", "stop"}
          and not rest and not action.startswith("-")):
        return _status(tower.set_mode(True, action))
    raise ValueError("Use /help tower for command arguments.")


async def run_tower(args: str, config_path, notify) -> str:
    from wairu.sessions.tower_missions import launch, resume

    action, *rest = shlex.split(args)
    tower = Tower(await asyncio.to_thread(Worktrees, default_journal(), Path.cwd()))
    if action.casefold() == "launch":
        if len(rest) != 3 or rest[1] != "--apply":
            raise ValueError("Use /tower launch FILE --apply DIGEST")
        return _batch(*await launch(tower, Path(rest[0]), rest[2], config_path, notify))
    parser = argparse.ArgumentParser(prog="/tower resume", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("batch", nargs="?")
    parser.add_argument("--generation", type=int)
    parser.add_argument("--member", type=int, action="append")
    parser.add_argument("--retry-unknown", action="store_true")
    try:
        opts, extras = parser.parse_known_args(rest)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if extras or not opts.batch or not opts.generation or opts.generation < 1 or any(n < 1 for n in opts.member or []):
        raise ValueError("Use /tower resume BATCH --generation G [--member N] [--retry-unknown]")
    return _batch(*await resume(tower, opts.batch, opts.generation, opts.member, opts.retry_unknown, config_path, notify))


def _launch_preview(path, submission):
    plan = submission.tower_plan
    lines = [f"Tower launch · {_display_ref(plan['base'])} · {plan['head']}",
             f"Batch {submission.batch} · budget {plan['budget']}"]
    for ordinal, (mission, binding) in enumerate(zip(plan["missions"], plan["worktrees"], strict=True), 1):
        lines.extend(("", f"{ordinal}. {mission['id']} · {mission['route']}",
                      f"Assignment {binding['assignment']} · {binding['path']}",
                      f"Owns {', '.join(binding['owned_paths'])}", mission["objective"]))
    lines.extend(("", f"/tower launch {shlex.quote(path)} --apply {submission.sha256}"))
    return "\n".join(lines)


def _batch(plan, roster):
    lines = [f"Tower batch {roster['batch_id']} · {roster['state']} · generation {roster['generation']}"]
    for mission, worker in zip(plan["missions"], roster["members"], strict=True):
        lines.append(f"{worker['ordinal']}. {mission['id']} · {worker['state']} · {mission['route']}")
        result = worker.get("result", {})
        if result.get("worktree_checkpoint"):
            lines.append(f"  Checkout ready for inspection · {worker['worktree']['path']}")
        if detail := result.get("error") or result.get("summary"):
            lines.append(f"  {detail}")
    return "\n".join(lines)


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
