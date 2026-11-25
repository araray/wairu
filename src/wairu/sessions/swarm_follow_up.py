"""Pin settled background reviewer heads for a reviewed follow-up."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from wairu.sessions.swarm_continuations import member_ref, source_pin, stable_worker_head
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_routes import MemberRoute, read_member_route
from wairu.sessions.swarm_submissions import OperatorSubmission, operator_manifest, operator_parent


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


def scoped_follow_up(journal, workspace, instructions, *, jobs=None):
    """Read exact verified heads and their destination seals, optionally under a job owner."""
    sources, routes = [], {}
    budget, readers = None, None
    parent = operator_parent(workspace)
    for agent in instructions:
        try:
            with journal.transaction() as db:
                db.execute("BEGIN")
                head = stable_worker_head(db, workspace, parent, agent)
            batch, ordinal = member_ref(head)
            opening = operator_manifest(journal, workspace, batch)
        except (FileNotFoundError, ValueError):
            raise ValueError("Use a saved background reviewer from this workspace") from None
        marker = opening["operator_submission"] if opening else {}
        if jobs is not None and (
            jobs.workspace != workspace or not marker or not jobs.owns_swarm_review(batch, marker["sha256"])
        ):
            raise ValueError("Use a saved background reviewer from this conversation")
        if marker.get("version") != 3:
            raise ValueError("This reviewer needs a saved reader scope and configured destination for a background follow-up")
        roster = read_swarm(journal, workspace, batch)
        row = roster["members"][ordinal - 1]
        history = (row.get("result") or {}).get("transcript")
        if (row["agent_id"] != agent or row.get("continued_as") or row.get("stop_requested_at")
                or row["state"] not in {"completed", "failed"} or not history):
            raise ValueError("Wait for the selected reviewer to settle with a saved conversation before following up")
        if readers is not None and (readers != marker["readers"] or budget != roster.get("budget_id")):
            raise ValueError("One follow-up batch needs reviewers with the same original reader scope and budget")
        readers, budget = marker["readers"], roster.get("budget_id")
        route = read_member_route(row["requested_route"])
        if not isinstance(route, MemberRoute):
            raise ValueError("A background follow-up requires the original configured worker route")
        bound = replace(route, destination_revision=marker["destinations"][route.grant])
        if route.grant in routes and routes[route.grant] != bound:
            raise ValueError("The selected reviewers disagree on their original destination")
        routes[route.grant] = bound
        sources.append(source_pin(agent, head, row.get("generation", 1), history))
    if readers is None:
        raise ValueError("Choose at least one stable reviewer ID")
    return ScopedFollowUp(budget, readers, routes, sources)
