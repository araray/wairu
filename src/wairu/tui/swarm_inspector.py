"""AVUI observer for a local review batch. All authority stays in the workspace journal."""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
import uuid
from dataclasses import replace
from datetime import datetime, timezone

from avui import Application
from avui.commands import CommandResult
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentComposer,
    AgentComposerConfig,
    AgentGraph,
    AgentGraphNode,
    AgentTaskActionService,
    AgentTaskState,
    Label,
    Stack,
)

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_peers import revoke_peers
from wairu.sessions.swarm_receipts import read_swarm

_STATES = {
    "queued": AgentTaskState.PENDING,
    "open": AgentTaskState.RUNNING,
    "started": AgentTaskState.RUNNING,
    "stop_requested": AgentTaskState.RUNNING,
    "completed": AgentTaskState.SUCCEEDED,
    "cancelled": AgentTaskState.CANCELLED,
}


def _summary(record: dict) -> str:
    result = record.get("result") or {}
    lines = []
    if role := record.get("role"):
        lines.append(f"Role {role['id']} · {role['name']} {role['version']} · {role['layer']}")
        lines.append(f"Role SHA256 {role['sha256']}")
        lines.append(f"System SHA256 {role['system_sha256']}")
    if service := result.get("last_service"):
        lines.append(f"Last service {service.get('provider') or '?'}/{service.get('model') or '?'}")
        if (instance := service.get("configured_instance")) and instance != service.get("provider"):
            lines.append(f"Configured instance {instance}")
        if reported := service.get("reported_model"):
            lines.append(f"Provider reported {reported}")
    for msg in record.get("sent_messages", []):
        lines.append(f"Sent {msg['sequence']} to member {msg['member']} · {msg['state']}")
    for msg in record.get("messages", []):
        attempts = ", ".join(f"g{a['generation']} {a['state']}" for a in msg["attempts"])
        source = msg.get("source", {}).get("member")
        origin = f"member {source}" if source else "operator"
        lines.append(f"Message {msg['sequence']} · from {origin} · {msg['message_id']} · {msg['state']}" +
                     (f" · {attempts}" if attempts else ""))
    lines.extend(text[:2000] for text in (result.get("summary"), result.get("error")) if text)
    return "\n".join(lines)


class SwarmInspector(AgentTaskActionService):
    def __init__(self, journal: SessionJournal, workspace: str, batch: str, *, backend=None):
        self.journal = journal
        self.workspace = workspace
        self.batch = batch
        self.eligible: dict[str, tuple[int, int]] = {}
        self.pending: dict[str, asyncio.Task] = {}
        self.last_roster: dict | None = None
        self.read_error = False
        self.graph = AgentGraph(WidgetConfig("roster", tab_index=1))
        self.status = Label("")
        supports_actions = "agent_task_action_service" in inspect.signature(Application).parameters
        self.app = Application(
            id="wairu-swarm",
            title="Wairu swarm",
            backend=backend,
            **({"agent_task_action_service": self} if supports_actions else {}),
        )
        help_text = (
            "↑↓ Select · Enter Details · c Stop selected member · Ctrl+Q Close"
            if supports_actions
            else "↑↓ Select · Enter Details · Ctrl+Q Close · use wairu swarm stop to cancel"
        )
        self.root = Stack(self.graph, self.status, Label(help_text))
        self.composer = None
        self.root.set_tracks([Length.fill(), Length.cells(1), Length.cells(1)])
        self.app.set_root(self.root)

    def _show_composer(self):
        self.composer = AgentComposer(WidgetConfig("steer", focusable=True, tab_index=2),
                                     AgentComposerConfig(persist_history=False))
        self.composer.set_submission_handler(self._submit_message)
        hint = "Tab to steer · GENERATION MEMBER MESSAGE"
        if self.last_roster.get("peer_messages"):
            hint += " · /revoke-peers GENERATION"
        self.root.add_child(Label(hint))
        self.root.add_child(self.composer)
        self.root.set_tracks([Length.fill(), Length.cells(1), Length.cells(1), Length.cells(1), Length.cells(3)])

    def _submit_message(self, draft, done):
        parts = draft.split(maxsplit=2)
        if self.read_error or not self.last_roster:
            done(False, "Roster unavailable")
            return
        parent = self.last_roster["session_id"]
        if parts[:1] == ["/revoke-peers"]:
            if len(parts) != 2 or not parts[1].isascii() or not parts[1].isdecimal():
                done(False, "Enter /revoke-peers GENERATION")
                return
            generation = int(parts[1])
            target = self.batch
            if (not self.last_roster.get("peer_messages") or target in self.pending
                    or generation != self.last_roster["generation"]):
                done(False, "No peer grant in that generation")
                return
            request = asyncio.to_thread(revoke_peers, self.journal, self.workspace, parent,
                                        self.batch, generation)
        else:
            if len(parts) != 3 or not all(p.isascii() and p.isdecimal() for p in parts[:2]):
                done(False, "Enter GENERATION MEMBER MESSAGE")
                return
            generation, member = map(int, parts[:2])
            target = f"{self.batch}/{member}"
            if self.eligible.get(target) != (member, generation) or target in self.pending:
                done(False, "Member is unavailable in that generation")
                return
            request = asyncio.to_thread(submit_message, self.journal, self.workspace, parent,
                                        self.batch, member, generation, uuid.uuid4().hex, parts[2])

        async def send():
            try:
                receipt = await request
            except (ValueError, OSError, sqlite3.Error) as exc:
                self.status.set_text(str(exc))
                done(False, str(exc))
            else:
                if receipt.get("peer_messages") == "revoked":
                    self.status.set_text(f"Peer messaging revoked for generation {generation}")
                else:
                    self.status.set_text(f"Queued message {receipt['sequence']} for member {receipt['member']}")
                done(True, "")
            finally:
                self.pending.pop(target, None)
        self.pending[target] = asyncio.create_task(send())

    def can_cancel(self, node, context) -> bool:
        return (
            not self.read_error
            and self.graph.selected_node == node
            and node.task_id in self.eligible
            and node.task_id not in self.pending
            and len(self.graph.selected_task_ids) <= 1
        )

    def cancel(self, node, context) -> CommandResult:
        if not self.can_cancel(node, context):
            return CommandResult.failed("Select one active member")
        member, generation = self.eligible[node.task_id]
        self.pending[node.task_id] = asyncio.create_task(
            self._stop(node.task_id, member, generation)
        )
        return CommandResult.pending()

    async def _stop(self, node_id, member, generation) -> None:
        try:
            await asyncio.to_thread(
                request_member_stop, self.journal, self.workspace, self.batch, member, generation
            )
            self.status.set_text(f"Stop requested for member {member} in generation {generation}")
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.status.set_text(str(exc))
        finally:
            self.pending.pop(node_id, None)

    # Retries and approvals belong to the coordinator session.
    def can_retry(self, node, context):
        return False

    def can_raise_approval(self, node, context):
        return False

    def can_open_log(self, node, context):
        return False

    def retry(self, node, context):
        return CommandResult.failed("Resume from the parent session")

    def raise_approval(self, node, context):
        return CommandResult.failed("No member approval")

    def open_log(self, node, context):
        return CommandResult.failed("No separate log")

    def _put(self, node: AgentGraphNode) -> None:
        model = self.graph.model
        previous = model.node(node.task_id)
        if previous is None:
            model.add_node(node)
        elif previous != node:
            if (
                previous.state in {AgentTaskState.FAILED, AgentTaskState.CANCELLED}
                and node.state
                in {AgentTaskState.SUCCEEDED, AgentTaskState.FAILED, AgentTaskState.CANCELLED}
                and previous.state != node.state
            ):
                # This reader may have missed the queued state of a new generation.
                model.replace_node(replace(previous, state=AgentTaskState.PENDING))
            model.replace_node(node)

    def _read_detail(self, attempt, ordinal):
        if counts := attempt.get("file_reads"):
            return (
                f"File reads · {counts['confirmed']} confirmed · {counts['unconfirmed']} unconfirmed\n"
                f"/council reads {self.batch} --member {ordinal} --generation {attempt.get('generation', 1)}"
            )
        return ""

    def _snapshot(self) -> dict:
        roster = read_swarm(self.journal, self.workspace, self.batch)
        if budget_id := roster.get("budget_id"):
            try:
                balance = BudgetLedger(self.journal, self.workspace).status(budget_id)
                roster["budget_detail"] = (
                    f"Budget {budget_id} · {format_usd(balance['available'])} available · "
                    f"{format_usd(balance['held'])} held · {format_usd(balance['settled'])} settled"
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                roster["budget_detail"] = f"Budget {budget_id} unavailable: {exc}"
        return roster

    def show(self, roster: dict) -> None:
        if self.last_roster == roster:
            return
        generation = roster["generation"]
        self.eligible.clear()
        details = [
            f"Batch {self.batch}",
            f"{roster['state']} · journal event {roster['through_seq']}",
        ]
        if grant := roster.get("peer_messages"):
            state = "revoked" if roster.get("peer_messages_revoked") else "granted"
            details.append(f"Peer messages {state} · {grant['generation_limit']} per generation · {grant['pending_limit']} pending per member")
        if deadline := roster.get("generation_deadline"):
            details.append(
                f"Deadline {datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec='seconds')}"
            )
        if balance := roster.get("budget_detail"):
            details.append(balance)
        for route in roster.get("routes", []):
            details.append(
                f"{route['provider']}/{route['model']} · {route['active']} active · "
                f"{route['queued']} waiting · limit {route['capacity']}"
            )
        self._put(
            AgentGraphNode(
                self.batch,
                f"Generation {generation} · {roster['description'][:140]}",
                state=_STATES.get(roster["state"], AgentTaskState.FAILED),
                detail="\n".join(details),
            )
        )
        routes = {}
        for route in roster.get("routes", []):
            for field, phase in (("queued_members", "waiting for"), ("active_members", "using")):
                for ordinal in route[field]:
                    routes[ordinal] = f"{phase} {route['provider']}/{route['model']}"
        for member in roster["members"]:
            ordinal, state = member["ordinal"], member["state"]
            owner = member["id"]
            attempt = member.get("generation", 1)
            if (
                roster.get("member_control") == 1
                and roster["state"] == "open"
                and attempt == generation
                and state in {"queued", "started"}
            ):
                self.eligible[owner] = ordinal, generation
            display = (
                "outcome unknown"
                if state == "started" and (attempt != generation or roster["state"] != "open")
                else state
            )
            detail = "\n".join(
                filter(
                    None,
                    (
                        f"Member {ordinal} · generation {attempt} · {display}",
                        f"Requested {member['requested_route']['grant']}" if "requested_route" in member else "",
                        f"Agent {member['agent_id']}" if member.get("source_id") else "",
                        (f"Continues {member['source_id']} · generation {member['source_generation']}"
                         if member.get("source_id") else ""),
                        f"Continued in {member['continued_as']}" if member.get("continued_as") else "",
                        self._read_detail(member, ordinal),
                        routes.get(ordinal),
                        member["item"][:1400],
                        _summary(member),
                    ),
                )
            )
            label = f"{ordinal} · {member['item'][:140]}"
            if role := member.get("role"):
                label = f"{ordinal} · {role['name']} · {member['item'][:140]}"
            self._put(
                AgentGraphNode(
                    owner,
                    label,
                    delegated_by=self.batch,
                    state=_STATES.get(display, AgentTaskState.FAILED),
                    detail=detail,
                )
            )
            for prior in member.get("history", [])[-5:]:
                number = prior["generation"]
                last_state = _summary(prior) or (
                    "Outcome unknown after start" if prior["state"] == "started"
                    else f"Last recorded state: {prior['state']}"
                )
                prior_details = (self._read_detail(prior, ordinal), last_state)
                self._put(
                    AgentGraphNode(
                        f"{owner}/generation/{number}",
                        f"Generation {number} · {prior['state']}",
                        delegated_by=owner,
                        state=AgentTaskState.FAILED
                        if prior["state"] == "started"
                        else _STATES.get(prior["state"], AgentTaskState.FAILED),
                        detail="\n".join(filter(None, prior_details)),
                    )
                )
            previous = self.last_roster["members"][ordinal - 1] if self.last_roster else {}
            old_history = {p["generation"] for p in previous.get("history", [])[-5:]}
            new_history = {p["generation"] for p in member.get("history", [])[-5:]}
            for retired in old_history - new_history:
                self.graph.model.remove_node(f"{owner}/generation/{retired}")
        if self.last_roster is None:
            self.graph.tree_view.expand(self.batch)
        self.last_roster = roster
        if self.composer is None and roster.get("steering") == 1:
            self._show_composer()

    async def _refresh(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            try:
                roster = await asyncio.to_thread(self._snapshot)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.read_error = True
                self.status.set_text(f"Could not refresh roster: {exc}")
            else:
                if self.read_error:
                    self.status.set_text("Roster refreshed")
                self.read_error = False
                self.show(roster)

    async def run(self) -> None:
        self.show(await asyncio.to_thread(self._snapshot))
        async with asyncio.TaskGroup() as group:
            refresh = group.create_task(self._refresh())
            try:
                await self.app.run_until_stopped()
            finally:
                refresh.cancel()
                if self.pending:
                    await asyncio.gather(*list(self.pending.values()))
