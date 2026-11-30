"""One schedule command grammar and report for owner and attached terminals."""

import asyncio
import shlex
from pathlib import Path
from uuid import UUID, uuid4

from wairu.host.job_access import plain_output
from wairu.sessions.journal import default_journal
from wairu.sessions.schedule_rules import ACTIONS, KINDS, TIMING_FIELDS, format_due

SCHEDULE_OPTIONS = ("list", "show", "history", "notifications", *ACTIONS)
SCHEDULE_HELP = (
    "Inspect or control a workspace schedule.\n"
    "/schedule [list] [worktree|workflow] [--before ID]\n"
    "/schedule show KIND ID\n"
    "/schedule history KIND ID [--after SEQ] [--through SEQ]\n"
    "/schedule notifications ID\n"
    "/schedule pause|resume|delete KIND ID REVISION\n"
    "/schedule edit KIND ID REVISION TIMING OPTIONS\n"
    "Timing options include --at, --every, --local-time, --weekday, --timezone, --cron and --rrule."
)


def _uuid(value):
    try:
        return UUID(value).hex
    except ValueError as exc:
        raise ValueError("Choose the schedule ID shown in /schedule list") from exc


def _number(value, minimum=0):
    if len(value) > 19 or not value.isascii() or not value.isdecimal() or not minimum <= int(value) < 2**63:
        raise ValueError("Choose a valid schedule revision, cursor or interval")
    return int(value)


def _options(words, allowed):
    result = {}
    if len(words) % 2:
        raise ValueError(SCHEDULE_HELP)
    for flag, value in zip(words[::2], words[1::2], strict=True):
        key = flag[2:].replace("-", "_")
        if not flag.startswith("--") or key not in allowed or key in result:
            raise ValueError(SCHEDULE_HELP)
        result[key] = value
    return result


def parse_schedule_command(args):
    words = shlex.split(args)
    action = words.pop(0) if words and words[0] in SCHEDULE_OPTIONS else "list"
    if action == "list":
        kind = words.pop(0) if words and words[0] in KINDS else None
        fields = _options(words, ("before",))
        return action, {"kind": kind, **({"before": _uuid(fields["before"])} if fields else {})}
    if action == "notifications" and len(words) == 1:
        return action, {"schedule": _uuid(words[0])}
    if len(words) < 2 or words[0] not in KINDS:
        raise ValueError(SCHEDULE_HELP)
    kind, identifier, *rest = words
    scope = {"kind": kind, "schedule": _uuid(identifier)}
    if action == "show" and not rest:
        return action, scope
    if action == "history":
        fields = _options(rest, ("after", "through"))
        return action, {**scope, **{key: _number(value) for key, value in fields.items()}}
    if action in ACTIONS and rest:
        revision = _number(rest[0], 1)
        if action == "edit":
            timing = _options(rest[1:], TIMING_FIELDS)
            if "every" in timing:
                timing["every"] = _number(timing["every"], 1)
            return "change", {**scope, "revision": revision, "action": action, "timing": timing}
        if len(rest) == 1:
            return "change", {**scope, "revision": revision, "action": action}
    raise ValueError(SCHEDULE_HELP)


def _heading(row):
    return f"{row['kind'].title()} {row['id']} · {row['state']} · revision {row['revision']}"


def _detail(row):
    lines = [_heading(row)]
    target = row["target"]
    if row["kind"] == "worktree":
        lines.append(f"Assignment {target['assignment']} · base {target['base']} · candidate {target['head']}")
    else:
        notice = "enabled" if row["notifications"]["enabled"] else "off"
        lines.append(f"Ritual {plain_output(str(target['ritual']))} · plan {target['plan_sha256']}")
        lines.append(f"Approval lifetime {target['approval_ttl_seconds']}s · notifications {notice}")
    rule = " · ".join(f"{key.replace('_', ' ')} {plain_output(str(value))}" for key, value in row["rule"].items())
    lines.append(f"Timing · {rule}")
    lines.append("Next UTC · " + (", ".join(row["next_occurrences"]) or "no upcoming occurrence"))
    lines.append(f"Journal #{row['through_seq']} · coalesced {row['coalesced']} · overlap skipped {row['overlap_skipped']}")
    if row.get("suspension"):
        lines.append(f"Suspended · {row['suspension']}")
    if occurrence := row.get("last_occurrence"):
        claimed = "claimed" if occurrence["claimed"] else "unclaimed"
        state = f" · {occurrence['state']}" if occurrence["state"] else ""
        lines.append(f"Last occurrence {occurrence['id']} · {format_due(occurrence['due_utc'])} · "
                     f"revision {occurrence['revision']} · {claimed}\n"
                     f"  Receipt #{occurrence['through_seq']} · {occurrence['receipt']}{state}")
    return "\n".join(lines)


def format_schedule_view(operation, view, params):
    if operation == "list":
        lines = ["Workspace schedules"]
        for row in view["schedules"]:
            due = row["next_occurrences"]
            subject = row["target"]["ritual"] if row["kind"] == "workflow" else row["target"]["assignment"]
            lines.append(f"{_heading(row)} · {due[0] if due else 'no upcoming occurrence'}")
            lines.append(f"  {plain_output(str(subject))}")
        if not view["schedules"]:
            lines.append("No schedules on this page.")
        if cursor := view["next_before"]:
            kind = f" {params['kind']}" if params.get("kind") else ""
            lines.append(f"Older schedules · /schedule list{kind} --before {cursor}")
        return "\n".join(lines)
    if operation == "history":
        lines = [f"Schedule history through #{view['through_seq']}"]
        lines.extend(f"#{event['seq']} · {event['event']} · {event['state']} · revision {event['revision']}"
                     for event in view["events"])
        if cursor := view["next_after"]:
            lines.append(f"More history · /schedule history {view['kind']} {view['id']} "
                         f"--after {cursor} --through {view['through_seq']}")
        return "\n".join(lines)
    if operation == "notifications":
        lines = ["Scheduled workflow notifications"]
        lines.extend(f"{row['run_id']} · {row['state']} · {row['attempts']} attempts" for row in view["notifications"])
        if not view["notifications"]:
            lines.append("No notification receipts.")
        return "\n".join(lines)
    if operation == "change":
        return _detail(view["schedule"]) + f"\nCommand receipt {view['command_id']}"
    return _detail(view)


async def local_schedule_command(args):
    from wairu.sessions.schedule_access import ScheduleAccess

    operation, params = parse_schedule_command(args)
    if operation == "change":
        params["command_id"] = uuid4().hex
    access = ScheduleAccess(default_journal(), str(Path.cwd().resolve()))
    view = await asyncio.to_thread(getattr(access, operation), **params)
    return format_schedule_view(operation, view, params)
