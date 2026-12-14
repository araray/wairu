"""Read workflow progress and child receipts without driving the coordinator."""

from wairu.sessions.coding_program_contract import require_live_program
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_timeline import inspect_swarm_timeline
from wairu.sessions.trace_catalog import workflow_model_captures_in
from wairu.sessions.trace_timeline import inspect_timeline
from wairu.sessions.workflow_git import git_roster_summary
from wairu.sessions.workflow_index import index_roster_summary
from wairu.sessions.workflow_maps import mapped_ids
from wairu.sessions.workflow_model_observation import (
    workflow_model_activity_in,
    workflow_model_scope_in,
)
from wairu.sessions.workflow_plan import ASK, COUNCIL, REVIEW
from wairu.sessions.workflows import ACTIVE_STATES, CATEGORY

WORKFLOW_VIEW_SCHEMA = "wairu.workflow.view.v1"


def workflow_catalog(journal, workspace, limit):
    """List run identities and names without reopening each run or exposing its inputs."""
    try:
        with journal.transaction() as db:
            return [dict(row) for row in db.execute(
                """SELECT s.id, s.created, s.tail, json_extract(e.body,'$.plan.ritual') AS ritual
                   FROM streams s JOIN events e ON e.stream=s.id AND e.seq=1 AND e.kind='workflow.opened'
                   WHERE s.workspace=? AND s.category=? ORDER BY s.created DESC, s.id LIMIT ?""",
                (workspace, CATEGORY, limit),
            )]
    except (FileNotFoundError, UninitializedJournal):
        return []


def observed_workflow(store, run_id):
    """Apply the recorded coding owner boundary to read-only workflow views."""
    run = store.show(run_id)
    if run["state"] in ACTIVE_STATES and run["plan"].get("program_owner"):
        try:
            with store.journal.transaction() as db:
                db.execute("BEGIN")
                require_live_program(db, store.workspace, run_id, run["plan"])
        except JournalConflict:
            # The coding cancellation can advance without writing a
            # workflow event. Keep its child receipts visible and freeze actions.
            run.update(state="cancelled", owner_stopped=True)
    return run


def workflow_graph(store, run_id, *, shared=False):
    run = observed_workflow(store, run_id)
    steps = []
    # Native member state can advance at the same workflow cursor.
    for step in run["plan"]["steps"]:
        steps.append(step)
        record = run["steps"][step["id"]]
        if collection := record.get("collection"):
            if "search_id" in collection:
                record["index_roster"] = index_roster_summary(collection)
            else:
                record["git_roster"] = git_roster_summary(collection)
        if expansion := record.get("expansion"):
            record["map_count"] = len(expansion["items"])
            record["map_source"] = expansion["source"]
            steps.extend(
                {"id": child, "tool": step["tool"], "needs": []}
                for child in mapped_ids(step["id"], record)
            )
        steps.extend(
            {"id": child, "tool": run["steps"][child]["program_tool"], "needs": []}
            for child in record.get("program_calls", [])
        )
        if step["tool"] != REVIEW or record["state"] != "running":
            continue
        try:
            roster = read_swarm(store.journal, store.workspace, record["call_id"])
        except ValueError:
            continue
        if roster.get("workflow") == {"run": run_id, "step": step["id"]}:
            record["live_roster"] = roster
    run["plan"] = {**run["plan"], "steps": steps}
    if model_steps := [spec["id"] for spec in steps if spec["tool"] == ASK]:
        with store.journal.transaction() as db:
            db.execute("BEGIN")
            for sid in model_steps:
                record = run["steps"][sid]
                scope = workflow_model_scope_in(db, store.workspace, run_id, sid, record, run["through_seq"])
                if scope is not None:
                    if activity := workflow_model_activity_in(db, scope, record):
                        record["model_activity"] = activity
                    if not shared and workflow_model_captures_in(db, store.workspace, scope, limit=1):
                        record["model_trace_available"] = True
    return _shared_graph(run) if shared else run


def _members(roster):
    rows = []
    for member in roster["members"]:
        item = {
            "ordinal": member["ordinal"], "item": member["item"][:512],
            "state": member.get("state") or ("completed" if member.get("ok") else "incomplete"),
            "confirmed_reads": len(member.get("read_receipts", [])) or member.get("file_reads", {}).get("confirmed", 0),
        }
        if summary := (member.get("result") or member).get("summary"):
            item["summary"] = summary[:512]
        rows.append(item)
    return rows


def _shared_graph(run):
    plan = run["plan"]
    steps = []
    records = {}
    for step in plan["steps"]:
        sid = step["id"]
        steps.append({key: step[key] for key in ("id", "tool", "needs")})
        source = run["steps"][sid]
        record = {key: source[key] for key in (
            "state", "call_id", "approval", "map_count", "map_source", "recovery_pending",
            "map_step", "ordinal", "path", "bound_revision", "git_roster", "index_roster", "item_budget_nusd",
            "program_step", "program_path", "program_count", "model_activity", "budget_denial",
        ) if key in source}
        for key in ("reason", "recovery"):
            if key in source:
                record[key] = str(source[key])[:512]
        if artifact := source.get("artifact"):
            record["artifact"] = {key: artifact[key] for key in (
                "artifact_id", "label", "media_type", "retained_bytes", "sha256", "source",
            )}
        if service := source.get("service"):
            public = {key: service[key] for key in (
                "attempt", "batch", "council", "generation", "seal_seq", "status", "votes", "pending_reviewers",
                "unconfirmed",
                "attempt_number", "retry_number", "spend_state", "budget_denial",
            ) if key in service}
            if "members" in service:
                public["members"] = _members(service)
            record["service"] = public
        if roster := source.get("live_roster"):
            record["live_roster"] = {
                "batch_id": roster["batch_id"], "generation": roster["generation"], "members": _members(roster),
            }
        if outputs := source.get("outputs"):
            record["export_names"] = list(outputs)
        records[sid] = record
    view = {
        "schema": WORKFLOW_VIEW_SCHEMA, "id": run["id"], "state": run["state"], "through_seq": run["through_seq"],
        "plan": {"ritual": plan["ritual"], "sha256": plan["sha256"], "jobs": plan.get("jobs", 1), "steps": steps},
        "steps": records,
    }
    if schedule := run.get("schedule"):
        view["schedule"] = {"revision": schedule["revision"]}
    if owner := plan.get("program_owner"):
        view["coding_turn"] = {"id": owner["turn"], "model_step": owner["step"]}
    if run.get("owner_stopped"):
        view["owner_stopped"] = True
    if "worker" in run:
        view["worker"] = True
    return view


def workflow_timeline(store, run_id, step, child=None, *, captures=(), recorded_captures=False):
    run = store.show(run_id)
    record = run["steps"].get(step, {})
    parent_step = record.get("map_step", step)
    spec = next((spec for spec in run["plan"]["steps"] if spec["id"] == parent_step), None)
    child = record.get("call_id") if child is None else child
    if spec is None or child is None or record.get("call_id") != child:
        raise ValueError("The child does not belong to the selected workflow step")
    if spec["tool"] == REVIEW:
        report = inspect_swarm_timeline(store.journal, store.workspace, child,
                                        captures=captures, recorded_captures=recorded_captures)
        parent = report["parent"] or {}
        if (parent.get("kind"), parent.get("run_id"), parent.get("step")) != ("workflow", run_id, step):
            raise ValueError("The review batch belongs to another workflow step")
        return {"kind": "review", "report": report}
    if spec["tool"] == COUNCIL:
        if recorded_captures and not captures:
            from wairu.sessions.trace_timeline import inspect_registered_council_timeline

            report = inspect_registered_council_timeline(store.journal, store.workspace, child)
        else:
            report = inspect_timeline(list(captures), journal=store.journal, workspace=store.workspace, council_id=child)
        parent = report.get("workflow") or {}
        if (parent.get("run"), parent.get("step")) != (run_id, step):
            raise ValueError("The council belongs to another workflow step")
        return {"kind": "council", "report": report}
    raise ValueError("The workflow step has no review or council timeline")
