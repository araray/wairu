"""Shared terminal syntax and reports for the repository Tower."""

import argparse
import asyncio
import re
import shlex
from pathlib import Path
from uuid import uuid4

from wairu.sessions.journal import default_journal
from wairu.sessions.tower import Tower
from wairu.sessions.worktrees import Worktrees


def is_tower_inspection(command: str) -> bool:
    try:
        _, *parts = shlex.split(command)
    except ValueError:
        return False
    if len(parts) == 2 and parts[0].casefold() in {"batch", "graph", "land", "launch", "plan", "rebase"}:
        return True
    if len(parts) == 3 and parts[0].casefold() in {"land", "review", "survey"}:
        return True
    if len(parts) >= 3 and parts[0].casefold() == "artifact":
        return len(parts) == 3 or parts[3] in {"--manifest", "--show"}
    if parts and parts[0].casefold() in {"messages", "timeline"}:
        return True
    if parts and parts[0].casefold() == "batches":
        return True
    draft = [part.casefold() for part in parts[:2]]
    if (len(parts) == 3 and draft == ["draft", "show"]) or (len(parts) == 2 and draft == ["draft", "list"]):
        return True
    if draft[:1] == ["findings"]:
        return (len(parts) == 1 or draft[1] in {"list", "show"}
                or (draft[1] == "resolve" and len(parts) == 5 and parts[3] == "--plan"))
    return not parts or (len(parts) == 1 and parts[0].casefold() in {"graph", "status", "teardown"})


def is_tower_runner(command: str) -> bool:
    parts = command.casefold().split(maxsplit=2)
    if len(parts) < 2:
        return False
    if parts[1] == "draft":
        subcommand = parts[2].split(maxsplit=1)[0] if len(parts) == 3 else ""
        return subcommand not in {"show", "list", "apply"}
    if parts[1] == "findings" and len(parts) == 3:
        return parts[2].split(maxsplit=1)[0] == "council"
    if parts[1] == "artifact" and len(parts) == 3:
        return parts[2].split(maxsplit=3)[2:3] == ["--revise"]
    if parts[1] == "assign" and len(parts) == 3:
        try:
            return any(word.partition("=")[0] in {"--reviewer-preset", "--review-budget"}
                       for word in shlex.split(parts[2]))
        except ValueError:
            return False
    return parts[1] in {"resume", "run"} or (parts[1] in {"launch", "review"} and not is_tower_inspection(command))


def tower_report(args: str, *, stop=None) -> str:
    leading = args.split(maxsplit=1)
    if leading and (action := leading[0].casefold()) in {"send", "broadcast"}:
        return _send_instruction(Tower(Worktrees(default_journal(), Path.cwd())), action,
                                 leading[1] if len(leading) == 2 else "", stop)
    if leading and leading[0].casefold() == "timeline":
        from wairu.sessions.swarm_timeline import format_swarm_timeline
        from wairu.sessions.tower_timeline import inspect_tower_timeline_command

        return format_swarm_timeline(inspect_tower_timeline_command(leading[1] if len(leading) == 2 else ""))
    parts = shlex.split(args)
    action, *rest = parts or ["status"]
    tower = Tower(Worktrees(default_journal(), Path.cwd()))
    if action.lower() == "status" and not rest:
        from wairu.sessions.tower_dashboard import batch_page

        state = tower.status()
        batches = batch_page(tower, dashboard_base=state["base"])
        return f"{_status(state)}\n\n{_batch_overview(batches, dashboard=True)}"
    if action.lower() in {"on", "off"} and not rest:
        return _status(tower.set_mode(action.lower() == "on"))
    if action.lower() == "base" and len(rest) == 1:
        return _status(tower.set_mode(True, rest[0]))
    if action.lower() == "assign":
        return _assignment(_create_assignment(tower, _assignment_request(rest)))
    if action.lower() == "enroll" and len(rest) == 1:
        return _assignment(tower.enroll(rest[0]))
    if action.lower() == "launch" and len(rest) == 1:
        from wairu.sessions.tower_missions import preview_launch

        return _launch_preview(tower, rest[0], preview_launch(tower, Path(rest[0])))
    if action.lower() == "batch" and len(rest) == 1:
        from wairu.sessions.tower_missions import batch_status

        return _batch(*batch_status(tower, rest[0]))
    if action.lower() == "batches":
        from wairu.sessions.tower_dashboard import batch_history_args, batch_page

        return _batch_overview(batch_page(tower, before=batch_history_args(rest)))
    if action.lower() == "commit":
        from wairu.sessions.tower_commits import commit_member

        if len(rest) != 2:
            raise ValueError("Use /tower commit BATCH MEMBER")
        batch, member = rest
        result = commit_member(tower, batch, _review_member(member), stop=stop)
        return (f"Tower committed {result['head']} · {len(result['paths'])} path(s)\n"
                f"Assignment {result['assignment']} · checkout {result['checkout']}")
    if action.lower() == "messages":
        return _message_report(tower, rest)
    if action.lower() == "review" and len(rest) == 2:
        from wairu.sessions.tower_reviews import preview_review

        batch, member = rest
        return _review_preview(*preview_review(tower, batch, _review_member(member)))
    if action.lower() == "survey":
        if len(rest) != 2:
            raise ValueError("Use /tower survey BATCH MEMBER")
        return _survey_report(tower, rest[0], _review_member(rest[1]))
    if action.lower() == "land":
        return _land_command(tower, rest, stop)
    if action.lower() == "rebase":
        return rebase_report(tower, rest, stop)
    if action.lower() == "artifact":
        return _artifact_command(tower, rest, stop)
    if action.lower() in {"graph", "plan"}:
        return _plan_command(tower, action.lower(), rest, stop)
    if action.lower() == "draft":
        return _draft_command(tower, rest, stop)
    if action.lower() == "findings":
        return _findings_command(tower, rest, stop)
    if action.lower() == "pause":
        from wairu.sessions.tower_plans import set_paused

        if len(rest) != 1:
            raise ValueError("Use /tower pause PLAN")
        view = set_paused(tower, rest[0])
        return f"Paused Tower plan {view['id']}."
    if action.lower() == "stop" and len(rest) == 3:
        from wairu.sessions.swarm_control import request_member_stop
        from wairu.sessions.tower_missions import launch_record

        batch, member, generation = rest
        if not all(value.isascii() and value.isdecimal() and int(value) > 0 for value in (member, generation)):
            raise ValueError("Use /tower stop BATCH MEMBER GENERATION")
        plan = launch_record(tower, batch)
        request_member_stop(tower.journal, plan["workspace"], batch, int(member), int(generation))
        return f"Tower stop requested for member {member} in generation {generation}."
    if action.lower() == "revoke-peers":
        from wairu.sessions.swarm_peers import revoke_peers
        from wairu.sessions.swarm_submissions import operator_parent
        from wairu.sessions.tower_missions import launch_record

        if len(rest) != 2 or not rest[1].isascii() or not rest[1].isdecimal() or int(rest[1]) < 1:
            raise ValueError("Use /tower revoke-peers BATCH GENERATION")
        batch, generation = rest
        workspace = launch_record(tower, batch)["workspace"]
        revoke_peers(tower.journal, workspace, operator_parent(workspace), batch, int(generation))
        return f"Tower peer observations revoked for batch {batch}. Queued observations remain available."
    if action.lower() == "teardown":
        if not rest:
            return _teardown(tower.preview_teardown())
        if len(rest) == 2 and rest[0] == "--apply":
            return _outcome(tower.apply_teardown(rest[1], stop=stop))
    elif (action.lower() not in {"status", "on", "off", "base", "assign", "enroll", "launch", "batch", "resume", "run", "stop", "review"}
          and not rest and not action.startswith("-")):
        return _status(tower.set_mode(True, action))
    raise ValueError("Use /help tower for command arguments.")


async def run_tower(args: str, config_path, notify) -> str:
    from wairu.sessions.tower_missions import launch, resume

    tower = Tower(await asyncio.to_thread(Worktrees, default_journal(), Path.cwd()))
    leading, *payload = args.split(maxsplit=1)
    if leading.casefold() == "draft":
        return await _run_draft(tower, payload[0] if payload else "", config_path, notify)
    action, *rest = shlex.split(args)
    if action.casefold() == "findings" and rest and rest[0].casefold() == "council":
        return await _run_finding_council(tower, rest[1:], config_path, notify)
    if action.casefold() == "run":
        from wairu.sessions.tower_plans import run_plan

        if not rest or rest[1:] not in ([], ["--watch"]):
            raise ValueError("Use /tower run PLAN [--watch]")
        return _plan_status(await run_plan(tower, rest[0], config_path, notify, watch=len(rest) == 2))
    if action.casefold() == "assign":
        return _assignment(await _assign_reviewed(tower, rest, config_path))
    if action.casefold() == "launch":
        if len(rest) != 3 or rest[1] != "--apply":
            raise ValueError("Use /tower launch FILE --apply DIGEST")
        return _batch(*await launch(tower, Path(rest[0]), rest[2], config_path, notify))
    if action.casefold() == "review":
        from wairu.sessions.tower_reviews import run_review

        if len(rest) != 4 or rest[2] != "--apply":
            raise ValueError("Use /tower review BATCH MEMBER --apply DIGEST")
        batch, member, _, digest = rest
        return _review_result(await run_review(tower, batch, _review_member(member), digest, config_path, notify))
    if action.casefold() == "artifact":
        from wairu.sessions.tower_artifact_revision import revise_artifact

        if len(rest) != 4 or rest[2] != "--revise":
            raise ValueError("Use /tower artifact BATCH MEMBER --revise DIGEST")
        batch, member, _, digest = rest
        return _batch(*await revise_artifact(tower, batch, _review_member(member), digest, config_path, notify))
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


def _launch_preview(tower, path, submission):
    plan = submission.tower_plan
    lines = [f"Tower launch · {_display_ref(plan['base'])} · {plan['head']}",
             f"Batch {submission.batch} · budget {plan['budget']}"]
    if plan.get("peer_messages") and len(plan["missions"]) > 1:
        lines.append("Peer observations enabled between running missions in this batch")
    for ordinal, (mission, binding) in enumerate(zip(plan["missions"], plan["worktrees"], strict=True), 1):
        lines.extend(("", f"{ordinal}. {mission['id']} · {mission['route']}"))
        if binding:
            lines.extend((f"Assignment {binding['assignment']} · {binding['path']}",
                          f"Owns {', '.join(binding['owned_paths'])}"))
            if mission.get("auto_commit"):
                lines.append("Automatically commit the settled worker files")
            if mission.get("auto_review"):
                lines.append("Automatically run pinned checks and council review for this build")
                reservation = tower.worktrees._events(binding["assignment"])[0]["body"]
                lines.extend(_profile_lines(reservation["verification_profile"], reservation["reviewer_profile"]))
        else:
            lines.append(f"Survey scope {', '.join(mission['scope'])}")
        lines.append(mission["objective"])
        if mission.get("kind") == "artifact":
            lines.append("Owner artifact acceptance")
            if keys := mission.get("deliverables"):
                lines.append(f"Key deliverables {', '.join(keys)}")
    lines.extend(("", f"/tower launch {shlex.quote(path)} --apply {submission.sha256}"))
    return "\n".join(lines)


def _batch(plan, roster):
    from wairu.sessions.tower_auto_commit import describe_commit
    from wairu.sessions.tower_auto_review import ACTIVE_REVIEW_STATES, describe_review

    lines = [f"Tower batch {roster['batch_id']} · {roster['state']} · generation {roster['generation']}"]
    if revision := plan.get("artifact_revision"):
        source, ordinal = revision["source"]
        lines.append(f"Artifact revision of batch {source} member {ordinal} · rejected commit {revision['head']}")
    if roster.get("peer_messages"):
        state = "revoked" if roster.get("peer_messages_revoked") else "enabled"
        lines.append(f"Peer observations {state}")
        if state == "enabled" and roster["state"] == "open":
            lines.append(f"/tower revoke-peers {roster['batch_id']} {roster['generation']}")
    for mission, worker in zip(plan["missions"], roster["members"], strict=True):
        lines.append(f"{worker['ordinal']}. {mission['id']} · {worker['state']} · {mission['route']}")
        result = worker.get("result", {})
        commit = worker.get("auto_commit")
        review = worker.get("auto_review")
        if result.get("worktree_checkpoint"):
            lines.append(f"  Checkout ready for inspection · {worker['worktree']['path']}")
            if not commit and not worker.get("continued_as"):
                lines.append(f"  Commit settled files · /tower commit {roster['batch_id']} {worker['ordinal']}")
        if commit:
            lines.append(f"  {describe_commit(commit)}")
        if review:
            lines.append(f"  {describe_review(review)}")
            if review.get("recommendation") == "approve":
                lines.append(f"  /tower land {worker['worktree']['assignment']}")
        if ((commit and commit["state"] != "committed")
                or (review and review["state"] in ACTIVE_REVIEW_STATES | {"blocked"})):
            lines.append(f"  /tower resume {roster['batch_id']} --generation {roster['generation']} --member {worker['ordinal']}")
        if detail := result.get("error") or result.get("summary"):
            lines.append(f"  {detail}")
        if mission.get("kind") == "survey" and worker["state"] == "completed":
            lines.append(f"  /tower survey {roster['batch_id']} {worker['ordinal']}")
        if mission.get("kind") == "artifact" and worker["state"] == "completed":
            lines.append(f"  /tower artifact {roster['batch_id']} {worker['ordinal']}")
        if handoff := worker.get("worktree", {}).get("handoff"):
            lines.append(f"  Handoff {handoff['id']} · {handoff['state']}")
        if messages := worker.get("messages"):
            lines.append(f"  {len(messages)} inbox receipt(s) · /tower messages {roster['batch_id']} {mission['id']}")
        if outgoing := worker.get("sent_messages"):
            lines.append(f"  {len(outgoing)} peer observation(s) sent")
    if plan.get("findings"):
        lines.extend(("", f"/tower findings list --batch {roster['batch_id']}"))
    lines.append(f"/tower timeline {roster['batch_id']}")
    return "\n".join(lines)


def _batch_overview(page, *, dashboard=False):
    from wairu.sessions.tower_dashboard import batch_heading, batch_totals

    if not page["batches"]:
        return "No Tower batches on this base." if dashboard else "No Tower batches on this page."
    lines = ["Tower activity" if dashboard else "Tower batch history"]
    for batch in page["batches"]:
        lines.extend(("", batch_heading(batch), *batch_totals(batch), f"/tower batch {batch['id']}"))
        resumes = [member["action"] for member in batch["members"]
                   if (member["action"] or "").startswith("/tower resume ")]
        if resumes:
            lines.extend((f"Resume from {batch['workspace']}", *resumes))
    if dashboard:
        lines.extend(("", "/tower batches · Browse all bases and earlier batches"))
    elif page["next"]:
        lines.extend(("", f"/tower batches --before {page['next']}"))
    return "\n".join(lines)


def _mission_member(plan, mission):
    for member, item in enumerate(plan["missions"], 1):
        if item["id"] == mission:
            return member
    names = ", ".join(item["id"] for item in plan["missions"])
    raise ValueError(f"Choose a mission from this batch: {names}")


def _send_instruction(tower, action, args, stop):
    from wairu.sessions.swarm_broadcast import broadcast_message, format_broadcast, read_broadcast
    from wairu.sessions.swarm_inbox import submit_message
    from wairu.sessions.swarm_submissions import operator_parent
    from wairu.sessions.tower_missions import launch_record

    address, divider, text = args.partition(" -- ")
    fields = shlex.split(address)
    required = 3 if action == "send" else 2
    if not divider or (len(fields) != required and (len(fields) != required + 2 or fields[-2] != "--id")):
        mission = " MISSION" if action == "send" else ""
        raise ValueError(f"Use /tower {action} BATCH{mission} GENERATION [--id ID] -- INSTRUCTION")
    batch, generation = fields[0], fields[required - 1]
    if not generation.isascii() or not generation.isdecimal() or int(generation) < 1:
        raise ValueError("Use the positive generation from /tower batch BATCH")
    generation = int(generation)
    plan = launch_record(tower, batch)
    scope = (tower.journal, plan["workspace"], operator_parent(plan["workspace"]), batch)
    identifier = fields[-1] if len(fields) > required else uuid4().hex
    if stop is not None and stop.is_set():
        raise ValueError("Tower instruction cancelled before submission")
    if action == "broadcast":
        broadcast_message(*scope, generation, identifier, text)
        receipt = read_broadcast(*scope, identifier)
        return f"{format_broadcast(receipt)}\n/tower messages {batch} --broadcast {identifier}"
    mission = fields[1]
    member = _mission_member(plan, mission)
    receipt = submit_message(*scope, member, generation, identifier, text)
    return (f"Tower message {identifier} · accepted for {mission} · generation {receipt['generation']}\n"
            f"/tower messages {batch} {mission} --id {identifier}")


def _message_report(tower, args):
    from wairu.sessions.swarm_broadcast import format_broadcast, read_broadcast
    from wairu.sessions.swarm_inbox import validate_message_id
    from wairu.sessions.swarm_submissions import operator_parent
    from wairu.sessions.tower_missions import batch_status, launch_record

    if len(args) == 3 and args[1] == "--broadcast":
        batch, _, identifier = args
        plan = launch_record(tower, batch)
        workspace = plan["workspace"]
        receipt = read_broadcast(tower.journal, workspace, operator_parent(workspace), batch, identifier)
        lines = [f"{format_broadcast(receipt)} · generation {receipt['generation']}"]
        for row in receipt["recipients"]:
            mission = plan["missions"][row["member"] - 1]["id"]
            detail = f" · {row['reason']}" if row.get("reason") else f" · message {row['message_id']}"
            lines.append(f"{mission} · {row['state'].replace('_', ' ')}{detail}")
        return "\n".join(lines)
    identifier = None
    if len(args) >= 3 and args[-2] == "--id":
        identifier = args[-1]
        validate_message_id(identifier)
        args = args[:-2]
    if not 1 <= len(args) <= 2 or (len(args) == 2 and args[1].startswith("--")):
        raise ValueError("Use /tower messages BATCH [MISSION] [--id ID] or /tower messages BATCH --broadcast ID")
    plan, roster = batch_status(tower, args[0])
    member = _mission_member(plan, args[1]) if len(args) == 2 else None
    receipts = [(mission["id"], receipt) for mission, row in zip(plan["missions"], roster["members"], strict=True)
                if member is None or row["ordinal"] == member for receipt in row.get("messages", [])
                if identifier is None or receipt["message_id"] == identifier]
    if identifier is not None and not receipts:
        raise ValueError("No matching Tower message at this address")
    if not receipts:
        return "No Tower messages at this address."
    receipts.sort(key=lambda entry: entry[1]["sequence"], reverse=True)
    lines = [f"Tower messages · {len(receipts)} receipt(s)"]
    for mission, row in receipts[:20]:
        state = row["state"].replace("_", " ")
        generation = row["generation"]
        attempt = next((pin for pin in reversed(row["attempts"]) if pin["state"] == row["state"]), None)
        detail = f" · attempt in generation {attempt['generation']}" if attempt and attempt["generation"] != generation else ""
        source = row.get("source", {})
        if source.get("kind") == "peer" and "batch_id" not in source:
            detail += f" · from {plan['missions'][source['member'] - 1]['id']}"
        lines.append(f"{mission} · {row['message_id']} · {state} · generation {generation}{detail}")
    if len(receipts) > 20:
        lines.append("Showing the 20 most recent. Use a mission name or --id ID to narrow the view.")
    return "\n".join(lines)


def _survey_report(tower, batch, member):
    from wairu.sessions.tower_missions import batch_status
    from wairu.sessions.tower_surveys import survey_report

    plan, roster = batch_status(tower, batch)
    if member > len(roster["members"]):
        raise ValueError("Choose a survey member from /tower batch BATCH")
    row = roster["members"][member - 1]
    settled = survey_report(plan, batch, row) if row["state"] == "completed" else None
    if settled is None:
        raise ValueError("This member does not have a completed survey report")
    pin, report = settled
    return "\n".join((
        f"Tower survey {report['mission']} · batch {batch} · member {member} · generation {pin['generation']}",
        f"Git {report['head']} · {', '.join(report['scope'])}",
        f"Report SHA-256 {pin['sha256']}", "", report["summary"],
    ))


def _review_member(value):
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError("Choose a member ordinal from /tower batch BATCH")
    return int(value)


def _review_preview(proposal, digest):
    source, pins = proposal["source"], proposal["pins"]
    touched = proposal["touched_paths"]
    return "\n".join([
        f"Tower review · member {source['member']} · generation {source['generation']}",
        f"Assignment {pins['assignment']}", f"Base {_display_ref(proposal['target'])} · {pins['base']}",
        f"Head {pins['head']}", f"Changes {', '.join(proposal['paths'])}",
        *([f"Replayed worker submission from {proposal['rebase']['before']}"] if "rebase" in proposal else []),
        *([f"Paths touched in history {', '.join(touched)}"] if touched != proposal["paths"] else []),
        f"Checks {', '.join(proposal['checks'])}",
        f"Council {proposal['preset']} · budget {proposal['budget']}", "",
        f"/tower review {source['batch']} {source['member']} --apply {digest}",
    ])


def _review_result(job):
    lines = [f"Tower handoff {job['id']} · {job['state']}"]
    if verification := job.get("verification"):
        lines.extend(f"  {check['name']} · {check['state']}" for check in verification["checks"])
    if council := job.get("council"):
        lines.append(f"  Council {council['id']} · {council['recommendation'] or council['status']}")
    elif block := job.get("block"):
        lines.append(f"  Council {block['council']} · review blocked")
    return "\n".join(lines)


def rebase_report(tower, args, stop, *, standalone=False):
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.tower_rebase import apply_rebase, preview_rebase, rebase_command

    label = "Worktree" if standalone else "Tower"
    if len(args) == 1:
        proposal, pending = preview_rebase(tower, args[0], standalone=standalone)
        digest = contract_digest(proposal)
        command = rebase_command(proposal)
        return "\n".join([
            f"{label} rebase {'pending' if pending else 'preview'} · {args[0]}",
            f"Checkout {proposal['checkout']}", f"Current commit {proposal['head']}",
            f"Replay from {proposal['base']} onto {_display_ref(proposal['target'])} · {proposal['onto']}",
            f"{'Assignment' if standalone else 'Mission'} changes {', '.join(proposal['paths']) or 'no net changes'}", "",
            f"{command} --apply {digest}", *([f"{command} --abort {digest}"] if pending else []),
        ])
    if len(args) == 3 and args[1] in {"--apply", "--abort"}:
        result = apply_rebase(tower, args[0], args[2], abort=args[1] == "--abort", stop=stop, standalone=standalone)
        if result["state"] == "conflict":
            paths = "\n".join(f"  {path}" for path in result["paths"])
            return f"{label} rebase blocked by conflicts\n{paths}\nThe assignment is still at {result['proposal']['head']}."
        if result["state"] == "aborted":
            return "\n".join(filter(None, (f"{label} rebase aborted.", result.get("reason"))))
        next_review = (f"Diff · /worktree diff {args[0]} --base {result['onto']} --head {result['head']}"
                       if standalone else "Review the new commit before integration.")
        return (f"Rebased assignment to {result['head']}\nTarget {result['onto']}\n"
                f"Original commit retained at {result['retained']}\n{next_review}")
    raise ValueError(f"Use /{label.lower()} rebase ASSIGNMENT [--apply DIGEST | --abort DIGEST]")


def _findings_command(tower, args, stop):
    from wairu.sessions.tower_findings import (
        FINDING_STATES,
        list_findings,
        preview_plan_resolution,
        show_finding,
        triage_finding,
    )

    class FindingParser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError(f"{message}. See /help tower.")

    parser = FindingParser(prog="/tower findings", add_help=False, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", add_help=False, allow_abbrev=False)
    listing.add_argument("--state", choices=FINDING_STATES)
    listing.add_argument("--assignment")
    listing.add_argument("--batch")
    listing.add_argument("--before")
    listing.add_argument("--limit", type=int, default=30)
    for action in ("show", "route", "resolve", "dismiss"):
        sub = actions.add_parser(action, add_help=False, allow_abbrev=False)
        sub.add_argument("id")
        if action != "show":
            if action == "route":
                sub.add_argument("target", metavar="ASSIGNMENT")
            if action == "resolve":
                sub.add_argument("target", metavar="COMMIT", nargs="?")
                sub.add_argument("--plan")
                sub.add_argument("--apply")
            sub.add_argument("--at", type=int, required=action != "resolve")
            sub.add_argument("--reason", required=action == "dismiss")
    options = vars(parser.parse_args(args or ["list"]))
    action = options.pop("action")
    if action == "list":
        rows, cursor = list_findings(tower, **options)
        lines = [f"{row['id']} · {row['state']} · {row['severity']} · {row['title']}" for row in rows]
        if cursor:
            filters = "".join(f" --{key} {shlex.quote(str(value))}" for key, value in options.items()
                              if key != "before" and value is not None)
            lines.extend(("", f"/tower findings list{filters} --before {cursor}"))
        return "\n".join(lines) or "No matching Tower findings."
    identifier = options.pop("id")
    if action == "show":
        from wairu.sessions.tower_finding_councils import finding_councils
        from wairu.sessions.tower_plans import plans_for_finding

        current = show_finding(tower, identifier)
        display = [_finding(current)]
        for plan in plans_for_finding(tower, identifier):
            display.append(f"Plan {plan['id']} · finding revision {plan['revision']} · {', '.join(plan['missions'])}")
        for advice in finding_councils(tower, identifier, revision=current["revision"]):
            council = advice["binding"]
            display.append(f"Council {council['council']} · finding revision {council['revision']} · {advice['freshness']}")
        return "\n".join(display)
    revision = options.pop("at")
    if action == "resolve" and (plan := options.get("plan")) is not None and revision is None and all(
        options[key] is None for key in ("target", "apply", "reason")
    ):
        return _finding_resolution_preview(preview_plan_resolution(tower, identifier, plan))
    return _finding(triage_finding(tower, identifier, revision, action, stop=stop, **options))


def _finding(row):
    origin = row["source"]
    lines = [
        f"Tower finding {row['id']} · {row['state']} · revision {row['revision']}",
        f"{row['severity']} · {row['kind']} · {row['title']}",
        f"Mission {origin['mission']} · batch {origin['batch']} · member {origin['member']} · generation {origin['generation']}",
        f"Source assignment {origin['assignment']} · turn {origin['turn']} · step {origin['step']} · call {origin['call']}",
        f"Base {_display_ref(origin['target'])} · {origin['head']}",
    ]
    if evidence := row["evidence"]:
        location = f"{evidence['path']}:{evidence['line']}" if "line" in evidence else evidence["path"]
        scope = "within reporting scope" if evidence["within_assignment"] else "outside reporting scope"
        lines.append(f"Evidence {location} · {scope} · blob {evidence['blob']}")
        if "line_sha256" in evidence:
            lines.append(f"Line SHA-256 {evidence['line_sha256']}")
    lines.extend(("", row["details"]))
    if suggestion := row["suggestion"]:
        lines.extend(("", "Suggested follow-up", suggestion))
    if assignment := row["assignment"]:
        lines.append(f"Routed assignment {assignment}")
    if proof := row.get("resolution"):
        lines.append(f"Resolution commit {proof['commit']} · target at decision {proof['target_head']}")
        if plan := proof.get("plan"):
            missions = ", ".join(mission["id"] for mission in plan["missions"])
            lines.append(f"Resolution plan {plan['id']} · finding revision {plan['finding_revision']} · {missions}")
    if reason := row.get("reason"):
        lines.extend(("", "Triage reason", reason))
    return "\n".join(lines)


def _finding_resolution_preview(view):
    plan = view["plan"]
    lines = [f"Resolve finding {view['finding']} · revision {view['revision']}",
             f"Plan {plan['id']} · selected finding revision {plan['finding_revision']}",
             f"Resolution commit {view['commit']} · current target {view['target_head']}"]
    for mission in plan["missions"]:
        proof = mission["proof"]
        state = "survey complete" if mission["kind"] == "survey" else "landed"
        lines.append(f"{mission['id']} · {state} · {proof['head']} · {proof.get('ref', proof.get('sha256'))}")
    lines.append(f"\n/tower findings resolve {view['finding']} --plan {plan['id']} --at {view['revision']} "
                 f'--apply {view["sha256"]} --reason "YOUR REASON"')
    return "\n".join(lines)


async def _run_finding_council(tower, args, config_path, notify):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.council import format_memo
    from wairu.cli.main import _load_toml_config
    from wairu.sessions.tower_finding_councils import preview_council, run_council

    parser = argparse.ArgumentParser(prog="/tower findings council", add_help=False, allow_abbrev=False,
                                     exit_on_error=False)
    parser.add_argument("finding", nargs="?")
    for flag in ("preset", "budget", "apply"):
        parser.add_argument(f"--{flag}")
    parser.add_argument("--retry-unknown-at", type=int)
    try:
        opts, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    retry = opts.retry_unknown_at
    if unknown or not opts.finding or not opts.preset or (retry is not None and (not opts.apply or retry < 1)):
        raise ValueError("Use /tower findings council FINDING --preset PRESET [--budget ID] [--apply DIGEST]")
    settings = (await asyncio.to_thread(_load_toml_config, config_path)).get("wairu", {})
    try:
        if opts.apply:
            result = await run_council(tower, opts.finding, opts.preset, opts.budget, opts.apply,
                                       config_path, settings, notify, retry=retry)
            return format_memo(result)
        view = await preview_council(tower, opts.finding, opts.preset, opts.budget, config_path, settings)
    except LLMCoreError as exc:
        raise ValueError("The finding council's model client could not be initialized or recovered") from exc
    return _finding_council_preview(view)


def _finding_council_preview(view):
    from wairu.sessions.council import Seat

    plan, binding = view["plan"], view["binding"]
    evidence, roster = plan["evidence"], plan["roster"]
    original, comparison = evidence["original"], evidence["comparison"]
    lines = [
        f"Finding council preview · revision {binding['revision']}",
        evidence["finding"]["title"],
        f"Original {original['commit']}",
        f"Comparison {comparison['commit']} · {comparison['status']}",
        f"Preset {plan['selector']} · {roster['rounds']} rounds · budget {roster['budget_id']}",
        f"First-round seats receive independent briefs · one-attempt ceiling {roster['one_attempt_total_nusd']} nUSD",
    ]
    for row in roster["seats"]:
        fields = Seat.__dataclass_fields__
        seat = Seat.from_record({key: value for key, value in row.items() if key in fields})
        lines.append(f"  {seat.name} · {seat.route_spec}")
    if original.get("path"):
        position = f"{original['path']}:{original['line']}" if "line" in original else original["path"]
        lines.append(f"Git evidence {position} · blob {original['blob']}")
        if excerpt := comparison.get("line_at_same_position"):
            lines.append(f"Comparison line {excerpt['line']} · {excerpt['text']}")
    command = f"/tower findings council {binding['finding']} --preset {shlex.quote(plan['selector'])}"
    if plan["budget_option"]:
        command += f" --budget {shlex.quote(plan['budget_option'])}"
    lines.extend(("", f"Digest {binding['sha256']}", f"{command} --apply {binding['sha256']}"))
    return "\n".join(lines)


def _plan_command(tower, action, args, stop):
    from wairu.sessions.tower_plans import admit_plan, list_plans, plan_status, preview_plan

    if action == "graph":
        if not args:
            return "\n".join(f"{row['id']} · {_display_ref(row['target'])} · {row['missions']} missions"
                             for row in list_plans(tower)) or "No reviewed Tower plans."
        if len(args) == 1:
            return _plan_status(plan_status(tower, args[0]))
        raise ValueError("Use /tower graph [PLAN]")
    if len(args) == 1:
        identifier, plan, digest = preview_plan(tower, Path(args[0]))
        return _render_plan(plan, identifier, f"/tower plan {shlex.quote(args[0])} --apply {digest}")
    if len(args) == 3 and args[1] == "--apply":
        if stop is not None and stop.is_set():
            raise ValueError("Tower plan admission cancelled")
        return _plan_status(admit_plan(tower, Path(args[0]), args[2]))
    raise ValueError("Use /tower plan FILE [--apply DIGEST]")


def _render_plan(plan, identifier, apply):
    lines = [f"Tower plan · {_display_ref(plan['target'])} · {plan['anchor']}",
             f"Plan {identifier} · budget {plan['budget']}"]
    if plan.get("peer_messages"):
        lines.append("Peer observations enabled between running missions in each wave")
    lines.extend(_plan_findings(plan))
    for mission in plan["missions"]:
        lines.extend(("", f"{mission['id']} · {mission['route']}", mission["objective"]))
        if mission.get("kind") == "survey":
            lines.append(f"Survey scope {', '.join(mission['scope'])}")
        else:
            lines.append(f"Checkout {mission['path']} · owns {', '.join(mission['owns'])}")
            if mission.get("auto_commit"):
                lines.append("Automatically commit the settled worker files")
            if mission.get("auto_review"):
                lines.append("Automatically run pinned checks and council review for this build")
            if mission.get("auto_rebase"):
                lines.append("Automatically rebase committed work when the plan target advances")
        if mission.get("kind") == "artifact":
            lines.append("Owner artifact acceptance")
            if keys := mission.get("deliverables"):
                lines.append(f"Key deliverables {', '.join(keys)}")
        if mission["depends"]:
            lines.append(f"After {', '.join(mission['depends'])}")
        if attached := mission.get("findings"):
            lines.append(f"Findings {', '.join(attached)}")
        lines.extend(_profile_lines(mission.get("verification"), mission.get("reviewers")))
    lines.extend(("", apply))
    return "\n".join(lines)


def _profile_lines(verifier, council):
    if verifier:
        yield f"Checks {', '.join(check['name'] for check in verifier['checks'])}"
    if council:
        yield f"Council {council['preset']['name']} · budget {council['budget']}"


def _draft_command(tower, args, stop):
    from wairu.sessions.tower_drafts import accept_draft, draft_status, list_drafts

    subcommand = args[0].casefold() if args else ""
    if len(args) == 1 and subcommand == "list":
        return "\n".join(f"{row['id']} · {row['state']} · {_display_ref(row['target'])}"
                         for row in list_drafts(tower)) or "No Tower drafts."
    if len(args) == 2 and subcommand == "show":
        return _render_draft(draft_status(tower, args[1]))
    if len(args) == 3 and subcommand == "apply":
        if stop is not None and stop.is_set():
            raise ValueError("Tower draft approval cancelled")
        return _plan_status(accept_draft(tower, args[1], args[2]))
    raise ValueError("Use /tower draft list, show DRAFT, or apply DRAFT DIGEST")


async def _run_draft(tower, payload, config_path, notify):
    from wairu.sessions.tower_drafts import generate_draft, resume_draft

    if payload.casefold().split(maxsplit=1)[:1] == ["resume"]:
        parts = payload.split()
        if len(parts) != 2:
            raise ValueError("Use /tower draft resume DRAFT")
        return _render_draft(await resume_draft(tower, parts[1], config_path, notify))

    for separator in re.finditer(r"(?<!\S)--\s+", payload):
        try:
            options_text = shlex.split(payload[:separator.start()])
        except ValueError:
            continue
        objective = payload[separator.end():].strip()
        break
    else:
        raise ValueError("Use /tower draft --route INSTANCE:MODEL --budget ID -- OBJECTIVE")
    parser = argparse.ArgumentParser(prog="/tower draft", add_help=False, allow_abbrev=False, exit_on_error=False)
    for flag in ("route", "worker-route", "survey-route", "budget", "root", "verifier-profile", "review-profile-from"):
        parser.add_argument(f"--{flag}")
    parser.add_argument("--owns", action="append", default=[])
    parser.add_argument("--reads", action="append", default=[])
    parser.add_argument("--kind", action="append", choices=("build", "survey", "artifact"), default=[])
    parser.add_argument("--evidence", action="append", default=[])
    parser.add_argument("--finding", action="append", default=[])
    parser.add_argument("--peer-messages", action="store_true")
    parser.add_argument("--auto-commit", action="store_true")
    parser.add_argument("--auto-review", action="store_true")
    parser.add_argument("--auto-rebase", action="store_true")
    try:
        options, extras = parser.parse_known_args(options_text)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if extras or not objective or not options.route or not options.budget:
        raise ValueError("Use /tower draft --route INSTANCE:MODEL --budget ID -- OBJECTIVE")
    profile = {key: value for key, value in {"verifier_profile": options.verifier_profile,
                                             "review_profile_from": options.review_profile_from}.items() if value is not None}
    draft = await generate_draft(tower, config_path, notify, objective=objective.strip(), route=options.route,
                                 worker_route=options.worker_route, budget=options.budget, root=options.root,
                                 owns=options.owns, reads=options.reads, kinds=options.kind,
                                 survey_route=options.survey_route, evidence=options.evidence, profile=profile,
                                 findings=options.finding, peer_messages=options.peer_messages,
                                 auto_commit=options.auto_commit, auto_review=options.auto_review,
                                 auto_rebase=options.auto_rebase)
    return _render_draft(draft)


def _render_draft(view):
    identifier, state = view["id"], view["state"]
    lines = [f"Tower draft {identifier} · {state}"]
    if service := view.get("service"):
        lines.append(f"{service['instance']}:{service['model']} · {service['prompt_tokens']} input tokens · "
                     f"{service['completion_tokens']} output tokens")
    if view.get("recovery") == "saved_completion":
        lines.append("Recovered the saved provider response.")
    if state == "drafted":
        lines.append(_render_plan(view["plan"], view["plan_id"], f"/tower draft apply {identifier} {view['sha256']}"))
    if reason := view.get("reason"):
        lines.append(reason)
    if state in {"pending", "unconfirmed", "failed"}:
        lines.append(f"/tower draft resume {identifier}")
    return "\n".join(lines)


def _plan_status(view):
    from wairu.sessions.tower_auto_commit import describe_commit
    from wairu.sessions.tower_auto_review import describe_review

    state = "complete" if view["complete"] else "open" if view["active"] else "paused"
    lines = [f"Tower plan {view['id']} · {state} · {_display_ref(view['target'])}"]
    if view.get("peer_messages"):
        lines.append("Peer observations enabled within each wave")
    lines.extend(_plan_findings(view))
    for row in view["missions"]:
        entry = f"{row['id']} · {row['state']}"
        if row.get("blocked_by"):
            entry += f" · needs {', '.join(row['blocked_by'])}"
        if row.get("batch"):
            entry += f" · batch {row['batch']} member {row['member']}"
        if row.get("revised_from"):
            entry += " · artifact revision"
        lines.append(entry)
        if attached := row.get("findings"):
            lines.append(f"  Findings {', '.join(attached)}")
        if commit := row.get("commit"):
            lines.append(f"  {describe_commit(commit)}")
        if review := row.get("review"):
            lines.append(f"  {describe_review(review)}")
            if review.get("recommendation") == "approve" and row["state"] == "awaiting review" and not row.get("rebase"):
                lines.append(f"  /tower land {row['assignment']}")
        if rebase := row.get("rebase"):
            lines.extend(_plan_rebase_lines(row, rebase))
        if row["state"] in {"awaiting acceptance", "changes requested"}:
            lines.append(f"  /tower artifact {row['batch']} {row['member']}")
        if row["state"] == "revision awaiting commit":
            lines.append(f"  Commit the revised deliverables in {row['path']}")
    return "\n".join(lines)


def _plan_rebase_lines(row, rebase):
    state = rebase["state"]
    command = f"/tower rebase {row['assignment']}"
    if state == "rebased":
        yield f"  Automatically rebased onto {rebase['onto']} · {rebase['head']}"
        if row["state"] == "awaiting review":
            if row.get("reviewers"):
                yield f"  Fresh review · /tower review {row['batch']} {row['member']}"
            else:
                yield "  Fresh worktree review required"
    elif state == "conflict":
        yield f"  Automatic rebase conflicts · {', '.join(rebase['paths'])}"
        yield f"  {command}"
    elif state == "stale":
        yield "  The target or assignment moved during automatic rebase"
        yield f"  {command} --abort {rebase['digest']}"
    elif state == "manual":
        yield f"  Manual rebase pending · {command}"
    else:
        yield f"  Automatic rebase {state} · {command}"


def _plan_findings(plan):
    lines = []
    for identifier, snapshot in plan.get("findings", {}).items():
        report = snapshot["report"]
        source = f"  Source {report['source']['head']}"
        if evidence := report["evidence"]:
            source += f" · {evidence['path']}" + (f":{evidence['line']}" if "line" in evidence else "")
        lines.extend((f"Finding {identifier} · revision {report['revision']} · {report['title']}",
                      f"{source} · {snapshot['file_status']}"))
    return lines


def _land_command(tower, args, stop):
    from wairu.sessions.tower_landing import apply_landing, integration_command, preview_landing
    from wairu.sessions.tower_reviewed_landing import HANDOFF_REVIEW

    usage = "Use /tower land ASSIGNMENT [REVIEW] [--apply DIGEST | --abort DIGEST]"
    if not args:
        raise ValueError(usage)
    assignment, *action = args
    review = HANDOFF_REVIEW
    if action and not action[0].startswith("--"):
        sequence = action.pop(0)
        if not sequence.isascii() or not sequence.isdecimal() or int(sequence) < 1:
            raise ValueError(usage)
        review = int(sequence)
    if not action:
        plan, digest = preview_landing(tower, assignment, review)
        lines = [f"Tower integration · {_display_ref(plan['target'])}", f"Checkout {plan['checkout']}",
                 f"Base {plan['base']}", f"Reviewed commit {plan['head']}", f"Changes {', '.join(plan['paths'])}"]
        if handoff := plan.get("handoff"):
            source = handoff["source"]
            lines.extend((f"Worker {source['batch']}/{source['member']} · generation {source['generation']}",
                          f"Handoff {handoff['id']}",
                          *(f"Check {check['name']} · {check['state']} · #{check['seq']}" for check in handoff["checks"]),
                          f"Council recommends approval · /council show {handoff['council']['id']}",
                          "Apply to approve and integrate this exact commit."))
        return "\n".join([*lines, "", integration_command(plan, digest)])
    if len(action) != 2 or action[0] not in {"--apply", "--abort"}:
        raise ValueError(usage)
    flag, digest = action
    result = apply_landing(tower, assignment, review, digest, abort=flag == "--abort", stop=stop)
    if result["state"] == "aborted":
        if reason := result.get("reason"):
            return f"Tower integration released. Inspect the current target checkout.\n{reason}"
        return "Tower integration aborted."
    evidence = f"Handoff {result['handoff']['id']}" if "handoff" in result else f"Review {review}"
    return (f"Integrated {result['head']} into {_display_ref(result['target'])}\n"
            f"{evidence} · assignment {assignment}")


def _artifact_command(tower, args, stop):
    from wairu.sessions.tower_artifacts import (
        ARTIFACT_REVIEW,
        artifact_member,
        changes_requested,
        preview_file,
        request_changes,
    )
    from wairu.sessions.tower_landing import apply_landing, landing_progress, preview_artifact

    if len(args) < 2:
        raise ValueError("Use /help tower for artifact commands")
    batch, member, *operation = args
    member = _review_member(member)
    assignment = artifact_member(tower, batch, member)
    command = f"/tower artifact {batch} {member}"
    if not operation:
        landing = landing_progress(tower).get(assignment, {})
        state, selected = None, None
        if landing and (landing["state"] == "pending" or landing["head"] == tower.worktrees._ref(
            f"refs/heads/wairu/assignments/{assignment}",
        )):
            state, selected = landing["state"], landing["digest"]
        plan, digest = preview_artifact(tower, assignment, selected)
        decision = changes_requested(tower, assignment, plan["head"])
        return _artifact_preview(plan, digest, command, state, decision)
    flag, *params = operation
    if flag == "--manifest" and (len(params) == 1 or (
        len(params) == 3 and params[1] == "--offset" and params[2].isascii() and params[2].isdecimal()
    )):
        plan, digest = preview_artifact(tower, assignment, params[0])
        return _artifact_manifest(plan, digest, command, int(params[2]) if len(params) == 3 else 0)
    if flag == "--show" and len(params) == 2:
        plan, _ = preview_artifact(tower, assignment, params[0])
        file = preview_file(tower, plan, params[1])
        return (f"{file['path']} · {file['size']} bytes · blob {file['oid']}\nGit {file['head']}\n\n"
                + (file["text"] or "Inline preview is available for text files up to 16 KiB."))
    if flag in {"--accept", "--abort"} and len(params) == 1:
        result = apply_landing(tower, assignment, ARTIFACT_REVIEW, params[0], abort=flag == "--abort", stop=stop)
        if result["state"] == "aborted":
            return "\n".join(filter(None, ("Tower artifact integration aborted.", result.get("reason"))))
        return f"Accepted and integrated {result['head']} into {_display_ref(result['target'])}"
    if flag == "--changes-requested" and len(params) == 3 and params[1] == "--reason":
        decision = request_changes(tower, assignment, params[0], params[2], stop=stop)
        return f"Changes requested for {decision['head']}\n{decision['reason']}\n{command} --revise {params[0]}"
    raise ValueError("Use /help tower for artifact commands")


def _artifact_preview(plan, digest, command, state, decision):
    artifact = plan["artifact"]
    keys = artifact["key_paths"]
    lines = [
        f"Tower artifact {artifact['mission']} · {_display_ref(plan['target'])}",
        f"Base {plan['base']}", f"Deliverable commit {plan['head']}", f"Digest {digest}",
        f"Key deliverables · {len(keys)} of {len(plan['entries'])} changed paths",
        *(f"  {path} · blob {plan['entries'][path]['head'][1]}" for path in keys),
    ]
    if artifact["verifications"]:
        lines.append("Verification receipts " + ", ".join(map(str, artifact["verifications"])))
    lines.extend(("", f"{command} --manifest {digest}", f"{command} --show {digest} {shlex.quote(keys[0])}"))
    if state == "integrated":
        lines.append("Accepted and integrated.")
    elif decision:
        lines.extend(("", "Changes requested", decision["reason"], f"{command} --revise {digest}"))
    else:
        lines.append(f"{command} --accept {digest}")
        if state == "pending":
            lines.append(f"{command} --abort {digest}")
        else:
            lines.append(f'{command} --changes-requested {digest} --reason "Requested revisions"')
    return "\n".join(lines)


def _artifact_manifest(plan, digest, command, offset):
    entries = sorted(plan["entries"].items())
    if offset >= len(entries):
        raise ValueError("Manifest offset is outside the committed result")
    lines = [f"Changed files · {len(entries)} paths · {plan['head']}"]
    for name, entry in entries[offset:offset + 40]:
        before, after = entry["base"][0], entry["head"][0]
        action = "added" if before == "000000" else "deleted" if after == "000000" else "modified"
        lines.append(f"{action} · {name} · {entry['base'][1]} → {entry['head'][1]}")
    if offset + 40 < len(entries):
        lines.extend(("", f"{command} --manifest {digest} --offset {offset + 40}"))
    outside_diff = sorted(set(plan["artifact"]["touched_paths"]) - plan["entries"].keys())
    if outside_diff:
        lines.append(f"Touched in commit history with no net change · {len(outside_diff)} paths")
    return "\n".join(lines)


def _assignment_request(args):

    parser = argparse.ArgumentParser(prog="/tower assign", add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--owns", action="append", default=[])
    parser.add_argument("--require-verification", action="store_true")
    parser.add_argument("--verifier-profile", type=Path)
    parser.add_argument("--reviewer-preset")
    parser.add_argument("--review-budget")
    try:
        options, unknown = parser.parse_known_args(args)
    except argparse.ArgumentError as exc:
        raise ValueError(str(exc)) from exc
    if options.path is None or unknown:
        raise ValueError("Use /help tower for assignment arguments.")
    if bool(options.reviewer_preset) != bool(options.review_budget) or (
        options.reviewer_preset and options.verifier_profile is None
    ):
        raise ValueError("Pinned review requires --reviewer-preset, --review-budget and --verifier-profile")
    return options


def _create_assignment(tower, options, reviewer=None):
    from wairu.sessions.worktree_verifiers import read_profile

    if options.reviewer_preset and reviewer is None:
        raise ValueError("The selected reviewer preset must be pinned before creating the assignment")
    profile = read_profile(options.verifier_profile) if options.verifier_profile else None
    return tower.assign(options.path, options.owns, require_verification=options.require_verification,
                        profile=profile, reviewer=reviewer)


async def _assign_reviewed(tower, args, config_path):
    from llmcore.exceptions import LLMCoreError

    from wairu.cli.commands.council import pin_worktree_review
    from wairu.cli.main import _load_toml_config

    options = _assignment_request(args)
    policy = None
    if options.reviewer_preset:
        config = await asyncio.to_thread(_load_toml_config, config_path)
        try:
            policy = await pin_worktree_review(options.reviewer_preset, options.review_budget, {
                "config_path": config_path, "early_config": config,
            })
        except LLMCoreError as exc:
            raise ValueError("The Tower reviewer roster could not be initialized") from exc
    return await asyncio.to_thread(_create_assignment, tower, options, policy)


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
        landing = row.get("landing", {})
        applied = landing.get("state") == "integrated" and landing["head"] == row["head"]
        revision = landing["base"] if applied else row["target_head"], row["head"]
        details = ["dirty"] if row["dirty"] else []
        if reviews := row.get("reviews"):
            last = reviews[-1]
            if not applied or last["seq"] != landing["review"]:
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
        if not applied and row.get("reviews") and any(
            published["review_seq"] == row["reviews"][-1]["seq"]
            and (published["base"], published["head"]) == revision for published in row["prepared"]
        ):
            details.append("handoff prepared")
        if owner := row["owner"]:
            details.append(f"swarm {owner['batch']} member {owner['member']}")
        if row.get("rebase_pending"):
            details.append(f"rebase pending · /tower rebase {row['assignment']}")
        if landing:
            if landing["state"] == "pending":
                from wairu.sessions.tower_landing import integration_command

                details.append(f"integration pending · {integration_command(landing, landing['digest'])}")
            else:
                details.append(f"integrated {landing['head']}")
                if row["head"] != landing["head"]:
                    details.append("new assignment tip outstanding")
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
