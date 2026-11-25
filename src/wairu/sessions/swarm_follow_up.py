"""Pin settled background reviewer heads for a reviewed follow-up."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from wairu.sessions.swarm_continuations import member_ref, source_pin, stable_worker_head
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_routes import MemberRoute, read_member_route
from wairu.sessions.swarm_submissions import (
    OperatorSubmission,
    operator_manifest,
    operator_parent,
    validate_submission,
)


@dataclass(frozen=True)
class ScopedFollowUp:
    budget: str | None
    readers: dict
    routes: dict[str, MemberRoute]
    sources: list[dict]

    def submission(self, workspace, request_id, instructions):
        return OperatorSubmission.bind(
            workspace, request_id, instructions, self.budget, readers=self.readers,
            destinations={grant: route.destination_revision for grant, route in self.routes.items()},
            source_pins=self.sources,
        )

    def require_readers(self, readers):
        if any(not any(Path(root).is_relative_to(allowed) for allowed in readers.get(tool, ()))
               for tool, roots in self.readers.items() for root in roots):
            raise ValueError("This conversation no longer grants the original reviewer scope")


def follow_arguments(worker, instruction):
    return validate_submission({
        "description": "Follow up with a saved reviewer", "resume_agent_ids": {worker: instruction},
    })


def _require_source(pin, expected):
    if expected is not None and (pin is None or (pin["agent_id"], pin["source_id"], pin["generation"]) != (
        expected.worker_id, expected.position, expected.generation,
    )):
        raise ValueError("The reviewer advanced. Refresh the roster and open its latest result before following up.")


def bind_operator_follow(journal, workspace, args, request_id, *, expected=None):
    """Bind a follow-up to the saved scope, or reopen an already admitted request."""
    if request_id is not None:
        batch = OperatorSubmission.bind(workspace, request_id, args, None).batch
        if replay := operator_manifest(journal, workspace, batch):
            marker = replay["operator_submission"]
            pins = marker.get("source_pins", [])
            _require_source(pins[0] if len(pins) == 1 else None, expected)
            budget = replay.get("budget_id")
            return budget, OperatorSubmission.bind(
                workspace, request_id, args, budget, readers=marker.get("readers"),
                destinations=marker.get("destinations"), source_pins=marker.get("source_pins"),
            )
    (agent,) = args["resume_agent_ids"]
    marker, budget, worker, pin = _settled_reviewer(journal, workspace, agent)
    _require_source(pin, expected)
    if marker["version"] == 3:
        grants = _bound_follow_up([(marker, budget, worker, pin)])
        return grants.budget, grants.submission(workspace, request_id, args)
    return budget, OperatorSubmission.bind(workspace, request_id, args, budget, source_pins=[pin])


def _settled_reviewer(journal, workspace, agent, *, jobs=None):
    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            head = stable_worker_head(db, workspace, operator_parent(workspace), agent)
        batch, ordinal = member_ref(head)
        opening = operator_manifest(journal, workspace, batch)
    except (FileNotFoundError, ValueError):
        raise ValueError("Use a saved background reviewer in this workspace") from None
    marker = opening["operator_submission"] if opening else None
    if jobs is not None and (
        jobs.workspace != workspace or not marker or not jobs.owns_swarm_review(batch, marker["sha256"])
    ):
        raise ValueError("Use a saved background reviewer from this conversation")
    if not marker or marker["version"] == 2:
        raise ValueError("Use a read-only operator review worker with swarm follow")
    roster = read_swarm(journal, workspace, batch)
    row = roster["members"][ordinal - 1]
    history = (row.get("result") or {}).get("transcript")
    if (row["agent_id"] != agent or row.get("continued_as") or row.get("stop_requested_at")
            or row["state"] not in {"completed", "failed"} or not history):
        raise ValueError("Wait for the selected reviewer to settle with a saved conversation before following up")
    return marker, roster.get("budget_id"), row, source_pin(agent, head, row.get("generation", 1), history)


def _bound_follow_up(reviewers):
    sources, routes = [], {}
    budget, readers = None, None
    for marker, source_budget, row, pin in reviewers:
        if marker["version"] != 3:
            raise ValueError("This reviewer needs a saved reader scope and configured destination for a background follow-up")
        if readers is not None and (readers != marker["readers"] or budget != source_budget):
            raise ValueError("One follow-up batch needs reviewers with the same original reader scope and budget")
        readers, budget = marker["readers"], source_budget
        route = read_member_route(row["requested_route"])
        if not isinstance(route, MemberRoute):
            raise ValueError("A background follow-up requires the original configured worker route")
        bound = replace(route, destination_revision=marker["destinations"][route.grant])
        if route.grant in routes and routes[route.grant] != bound:
            raise ValueError("The selected reviewers disagree on their original destination")
        routes[route.grant] = bound
        sources.append(pin)
    if readers is None:
        raise ValueError("Choose at least one stable reviewer ID")
    return ScopedFollowUp(budget, readers, routes, sources)


def scoped_follow_up(journal, workspace, instructions, *, jobs=None):
    """Read exact verified heads and their destination seals, optionally under a job owner."""
    return _bound_follow_up(_settled_reviewer(journal, workspace, agent, jobs=jobs) for agent in instructions)
