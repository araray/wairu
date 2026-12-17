"""Discover Tower activity from any checkout of the repository."""

import re
import sqlite3
from collections import Counter
from contextlib import suppress
from pathlib import Path

from wairu.sessions.journal import JournalWriter, UninitializedJournal
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.swarm_retry import retry_candidate
from wairu.sessions.tower_auto_commit import describe_commit
from wairu.sessions.tower_auto_review import ACTIVE_REVIEW_STATES, describe_review
from wairu.sessions.tower_missions import batch_status

BATCH_PAGE_SIZE = 8
_ID = re.compile(r"[0-9a-f]{32}")
_ADMISSIONS = """FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
    JOIN events latest ON latest.stream=s.id AND latest.seq=s.tail
    WHERE s.category='swarm' AND opening.kind='batch.opened'
    AND json_extract(opening.body,'$.operator_submission.tower.repository')=?"""


def batch_page(tower, *, before=None, dashboard_base=None):
    """Return bounded repository history, or prioritize open batches on one base."""
    records = []
    with suppress(FileNotFoundError, UninitializedJournal), tower.journal.transaction() as db:
        db.execute("BEGIN")
        params = [tower.workspace]
        where = ""
        if before is not None:
            if not _ID.fullmatch(before):
                raise ValueError("Use a batch from this repository as the history cursor")
            anchor = db.execute(f"SELECT s.created {_ADMISSIONS} AND s.id=?", (*params, before)).fetchone()
            if anchor is None:
                raise ValueError("Use a batch from this repository as the history cursor")
            where = " AND (s.created,s.id)<(?,?)"
            params.extend((anchor["created"], before))
        priority = ""
        if dashboard_base is not None:
            where += " AND json_extract(opening.body,'$.operator_submission.tower.base')=?"
            params.append(dashboard_base)
            priority = "(latest.kind!='batch.closed') DESC, "
        records = db.execute(f"""SELECT s.id, latest.at {_ADMISSIONS}{where}
            ORDER BY {priority}s.created DESC,s.id DESC LIMIT ?""", (*params, BATCH_PAGE_SIZE + 1)).fetchall()
    budgets = {}
    batches = [_batch(tower, record, budgets) for record in records[:BATCH_PAGE_SIZE]]
    return {"batches": batches, "next": batches[-1]["id"] if len(records) > BATCH_PAGE_SIZE else None}


def _batch(tower, record, budgets):
    identifier = record["id"]
    plan, roster = batch_status(tower, identifier)
    workspace, budget = plan["workspace"], plan["budget"]
    writer = JournalWriter(tower.journal, workspace, roster["session_id"], "swarm", identifier)
    running = writer.claimed()
    open_batch = roster["state"] == "open"
    members = []
    inbox = Counter()
    for mission, worker in zip(plan["missions"], roster["members"], strict=True):
        ordinal = worker["ordinal"]
        state = worker["state"]
        kind = mission.get("kind", "build")
        commit = worker.get("auto_commit")
        review = worker.get("auto_review")
        address = f"{identifier} {ordinal}"
        if successor := worker.get("continued_as"):
            state = "continued"
            action = f"wairu swarm status {successor.partition('/')[0]}"
        elif open_batch and running and state in {"queued", "started"}:
            action = f"/tower stop {address} {roster['generation']}"
        elif worker.get("retained_completion") and "dispatch_paused_at" not in roster:
            action = f"/tower resume {identifier} --generation {roster['generation']} --member {ordinal}"
        elif ((not running and retry_candidate(worker)) or (commit and commit["state"] != "committed")
              or (review and review["state"] in ACTIVE_REVIEW_STATES | {"blocked"})):
            action = f"/tower resume {identifier} --generation {roster['generation']} --member {ordinal}"
        elif review and review["state"] == "awaiting_commit":
            action = f"/tower commit {address}"
        elif review and review.get("recommendation") == "approve":
            action = f"/tower land {worker['worktree']['assignment']}"
        elif state == "completed":
            operation = {"survey": "survey", "artifact": "artifact", "build": "review"}[kind]
            action = f"/tower {operation} {address}"
        else:
            action = None
        inbox.update(message["state"] for message in worker.get("messages", ()))
        members.append({"id": mission["id"], "kind": kind, "ordinal": ordinal, "state": state, "route": mission["route"],
                        "action": action, **({"commit": commit} if commit else {}), **({"review": review} if review else {}),
                        **({"retained_completion": True} if worker.get("retained_completion") else {})})
    key = workspace, budget
    if key not in budgets:
        try:
            budgets[key] = BudgetLedger(tower.journal, workspace).status(budget)
        except (OSError, ValueError, sqlite3.Error):
            budgets[key] = None
    return {"id": identifier, "target": plan["base"], "workspace": workspace, "updated": record["at"],
            "state": ("running" if running else "interrupted") if open_batch else roster["state"],
            "generation": roster["generation"], "members": members, "inbox": dict(inbox),
            "budget_id": budget, "budget": budgets[key], "wave": plan.get("wave")}


def batch_heading(batch, *, short=False):
    states = Counter(member["state"].replace("_", " ") for member in batch["members"])
    counts = " · ".join(f"{count} {state}" for state, count in sorted(states.items()))
    identifier = batch["id"][:8] if short else batch["id"]
    return (f"{identifier} · {batch['target'].removeprefix('refs/heads/')} · {batch['state']} · "
            f"generation {batch['generation']} · {counts}")


def batch_detail(batch):
    identifier = batch["id"]
    lines = [batch_heading(batch), f"Last batch receipt {batch['updated']}",
             f"Launch checkout {batch['workspace']}"]
    if wave := batch["wave"]:
        lines.append(f"Wave {wave['number']} · /tower graph {wave['plan']}")
    lines.extend((*batch_totals(batch), f"/tower batch {identifier}", f"/tower timeline {identifier}", ""))
    for member in batch["members"]:
        state = "result saved, awaiting publication" if member.get("retained_completion") else member["state"]
        lines.append(f"{member['ordinal']}. {member['id']} · {member['kind']} · {state} · {member['route']}")
        if commit := member.get("commit"):
            lines.append(f"   {describe_commit(commit)}")
        if review := member.get("review"):
            lines.append(f"   {describe_review(review)}")
        if member["action"]:
            lines.append(f"   {member['action']}")
    return "\n".join(lines)


def batch_totals(batch):
    inbox = " · ".join(f"{count} {state.replace('_', ' ')}" for state, count in sorted(batch["inbox"].items()))
    messages = f"Inbox · {inbox or 'empty'}"
    if balance := batch["budget"]:
        funds = " · ".join(f"{format_usd(balance[state])} {state}" for state in ("available", "held", "settled"))
        spending = f"Shared budget {batch['budget_id']} · {funds}"
    else:
        spending = f"Shared budget {batch['budget_id']} unavailable"
    return messages, spending


def batch_history_args(args):
    if not args:
        return None
    if len(args) == 2 and args[0] == "--before" and _ID.fullmatch(args[1]):
        return args[1]
    raise ValueError("Use /tower batches [--before BATCH]")


def local_batch_page(before=None):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.tower import Tower
    from wairu.sessions.worktrees import Worktrees

    return batch_page(Tower(Worktrees(default_journal(), Path.cwd())), before=before)
