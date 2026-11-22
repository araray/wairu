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
from wairu.sessions.swarm_addresses import (
    inspect_worker_address,
    submit_worker_message,
    worker_message_args,
)
from wairu.sessions.swarm_control import request_member_stop
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_peer_groups import read_peer_group, revoke_peer_group
from wairu.sessions.swarm_peer_wakes import revoke_peer_wake
from wairu.sessions.swarm_peers import revoke_peers
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_retry import (
    batch_retries,
    coordinator_available,
    needs_replay_authority,
    request_retry,
    retry_candidate,
)
from wairu.sessions.swarm_wake import request_wake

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
    if worktree := record.get("worktree"):
        if handoff := worktree.get("handoff"):
            state = handoff["state"].replace("_", " ")
            lines.append(f"Handoff {handoff['id'][:8]} · {state}")
        verification = worktree.get("verification_round")
        if verification:
            round_label = f"Verifier round {verification['round'][:8]} · {verification['state']}"
            checks = verification["checks"]
            if len(checks) == 1:
                check = checks[0]
                receipt = f" · #{check['seq']}" if "seq" in check else ""
                round_label += f" · {check['name']}{receipt}"
            lines.append(round_label)
        review = worktree.get("review")
        policy = worktree.get("reviewer_profile")
        if review:
            lines.append(f"Review #{review['seq']} · {review['decision']}")
            shown_receipts = (
                [check["seq"] for check in checks if "seq" in check]
                if verification and review.get("verification_round") == verification["round"] else []
            )
            if (receipts := review.get("verifications")) and receipts != shown_receipts:
                lines.append("Verifier receipts " + ", ".join(f"#{seq}" for seq in receipts))
            if branch := review.get("published_branch"):
                lines.extend(("Prepared branch", branch))
            if council := review.get("council"):
                voter = f" · {council['seat']}" if "seat" in council else ""
                label = f"Council advice · {policy['name']} ·" if policy else "Council advice"
                lines.append(f"{label} {council['id']} · memo #{council['seq']}{voter}")
        else:
            lines.append("Awaiting worktree review")
            if policy:
                lines.append(f"Reviewer profile {policy['name']} · {policy['sha256'][:8]}")
        if verification and len(checks) > 1:
            for check in checks:
                receipt = f" · #{check['seq']}" if "seq" in check else ""
                lines.append(f"{check['name']} · {check['state']}{receipt}")
        lines.extend((
            f"Worktree {worktree['assignment']} · {worktree['path']}",
            f"Pinned base {worktree['base']}",
            "Owned paths " + ", ".join(worktree["owned_paths"]),
            f"wairu worktree show {worktree['assignment']}",
        ))
        if review:
            lines.append(f"Reviewed base {review['base']}")
            lines.append(f"Reviewed head {review['head']}")
    if service := result.get("last_service"):
        lines.append(f"Last service {service.get('provider') or '?'}/{service.get('model') or '?'}")
        if (instance := service.get("configured_instance")) and instance != service.get("provider"):
            lines.append(f"Configured instance {instance}")
        if reported := service.get("reported_model"):
            lines.append(f"Provider reported {reported}")
    if spending := record.get("pool_spending"):
        recent = spending["recent"][-5:]
        lines.append(f"Pool attempts {spending['attempt_count']} · held {format_usd(spending['held_nusd'])}")
        for attempt in recent:
            lines.append(f"Generation {attempt['generation']} · {attempt['instance']}/{attempt['model']} · {attempt['state']}")
        if omitted := spending["attempt_count"] - len(recent):
            lines.append(f"Earlier attempts {omitted} · see budget history")
    for msg in record.get("sent_messages", []):
        target = msg.get("worker_id") or f"member {msg['member']}"
        if wake := msg.get("wake_id"):
            lines.append(f"Wake request {wake} for {target} · {msg['state']}")
            if msg.get("sequence"):
                lines.append(f"Message {msg['sequence']} · parked target {msg['wake_origin']}"
                             f" · generation {msg['wake_origin_generation']}")
            if msg.get("detail"):
                lines.append(msg["detail"])
        else:
            lines.append(f"Sent {msg['sequence']} to {target} · {msg['state']}")
        if msg.get("batch_id"):
            lines.append(f"Target {msg['batch_id']}/{msg['member']} · generation {msg['target_generation']}")
    for msg in record.get("messages", []):
        attempts = ", ".join(f"g{a['generation']} {a['state']}" for a in msg["attempts"])
        source = msg.get("source")
        origin = (source.get("worker_id") or f"member {source['member']}") if source else "operator"
        identity = msg.get("client_message_id", msg["message_id"])
        lines.append(f"Message {msg['sequence']} · from {origin} · {identity} · {msg['state']}" +
                     (f" · {attempts}" if attempts else ""))
        if "worker_id" in msg:
            lines.append(f"Addressed {msg['worker_id']} at {msg['target']}")
        if "wake_id" in msg:
            lines.append(f"Wake request {msg['wake_id']}")
        if source and source.get("batch_id"):
            lines.append(f"Sender {source['batch_id']}/{source['member']} · generation {source['generation']}")
    lines.extend(text[:2000] for text in (result.get("summary"), result.get("error")) if text)
    return "\n".join(lines)


class SwarmInspector(AgentTaskActionService):
    def __init__(self, journal: SessionJournal, workspace: str, batch: str, *, backend=None):
        self.journal = journal
        self.workspace = workspace
        self.batch = batch
        self.eligible: dict[str, tuple[int, int]] = {}
        self.retryable: dict[str, tuple[int, bool]] = {}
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
            "↑↓ Select · Enter Details · c Stop selected member · r Retry · Ctrl+Q Close"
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
        hint = (
            "Tab to steer · GEN MEMBER TEXT · /retry GEN CURSOR MEMBER …"
            if self.last_roster.get("steering")
            else "Tab · /retry GEN CURSOR MEMBER … [--retry-unknown]"
        )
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
        if parts[:1] == ["/retry"]:
            tokens = draft.split()[1:]
            unknown = tokens[-1:] == ["--retry-unknown"]
            if unknown:
                tokens.pop()
            if len(tokens) < 3 or not all(p.isascii() and p.isdecimal() for p in tokens):
                done(False, "Enter /retry GEN CURSOR MEMBER … [--retry-unknown]")
                return
            generation, cursor, *members = map(int, tokens)
            self._enqueue_retry(generation, cursor, members, unknown, done)
            return
        if parts[:1] == ["/address"]:
            if len(parts) != 2:
                done(False, "Enter /address WORKER")
                return
            target = parts[1]
            operation = inspect_worker_address
            arguments = (target,)
        elif parts[:1] in (["/steer-worker"], ["/wake-worker"]):
            try:
                payload = draft.split(maxsplit=1)[1] if len(parts) > 1 else ""
                worker, target, generation, text = worker_message_args(payload)
            except ValueError as exc:
                done(False, str(exc))
                return
            operation = request_wake if parts[0] == "/wake-worker" else submit_worker_message
            arguments = (worker, target, generation, uuid.uuid4().hex, text)
        elif parts[:1] == ["/revoke-peer-wake"]:
            if len(parts) != 3 or parts[1] != self.last_roster.get("peer_group") or len(parts[2].split()) != 1:
                done(False, "Enter /revoke-peer-wake GROUP GRANT for the inspected group")
                return
            target = self.batch
            operation = revoke_peer_wake
            arguments = (parts[1], parts[2])
        elif parts[:1] == ["/revoke-peer-group"]:
            if len(parts) != 2 or parts[1] != self.last_roster.get("peer_group"):
                done(False, "Use /revoke-peer-group with the inspected group ID")
                return
            target = self.batch
            operation = revoke_peer_group
            arguments = (parts[1],)
        elif parts[:1] == ["/revoke-peers"]:
            if len(parts) != 2 or not parts[1].isascii() or not parts[1].isdecimal():
                done(False, "Enter /revoke-peers GENERATION")
                return
            generation = int(parts[1])
            target = self.batch
            if (not self.last_roster.get("peer_messages") or target in self.pending
                    or generation != self.last_roster["generation"]):
                done(False, "No peer grant in that generation")
                return
            operation = revoke_peers
            arguments = (self.batch, generation)
        else:
            if len(parts) != 3 or not all(p.isascii() and p.isdecimal() for p in parts[:2]):
                done(False, "Enter GENERATION MEMBER MESSAGE")
                return
            generation, member = map(int, parts[:2])
            target = f"{self.batch}/{member}"
            if self.eligible.get(target) != (member, generation) or target in self.pending:
                done(False, "Member is unavailable in that generation")
                return
            operation = submit_message
            arguments = (self.batch, member, generation, uuid.uuid4().hex, parts[2])

        if target in self.pending:
            done(False, "Another action is pending for that worker")
            return

        async def send():
            try:
                receipt = await asyncio.to_thread(
                    operation, self.journal, self.workspace, parent, *arguments,
                )
            except (ValueError, OSError, sqlite3.Error) as exc:
                self.status.set_text(str(exc))
                done(False, str(exc))
            else:
                if receipt.get("peer_messages") == "revoked":
                    self.status.set_text(f"Peer messaging revoked for generation {receipt['generation']}")
                elif receipt.get("revoked") and "activation_limit" in receipt:
                    self.status.set_text(f"Wake grant {receipt['id']} revoked")
                elif receipt.get("revoked") and "group_id" in receipt:
                    self.status.set_text(f"Peer group {receipt['group_id']} revoked")
                elif "accepts_messages" in receipt:
                    if receipt.get("can_wake"):
                        self.status.set_text(f"Head {receipt['target']} · wake generation {receipt['wake_generation']}")
                    else:
                        phase = "open" if receipt["accepts_messages"] else "unavailable"
                        self.status.set_text(f"Head {receipt['target']} · generation {receipt['generation']} · {phase}")
                elif "source_generation" in receipt and "id" in receipt:
                    self.status.set_text(f"Wake {receipt['state']} · request {receipt['id']}")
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

    def can_retry(self, node, context):
        return (
            not self.read_error and self.batch not in self.pending
            and self.graph.selected_node == node and len(self.graph.selected_task_ids) <= 1
            and node.task_id in self.retryable and not self.retryable[node.task_id][1]
        )

    def can_raise_approval(self, node, context):
        return False

    def can_open_log(self, node, context):
        return False

    def retry(self, node, context):
        if not self.can_retry(node, context):
            return CommandResult.failed("Select one member eligible for retry")
        member, _ = self.retryable[node.task_id]
        self._enqueue_retry(
            self.last_roster["generation"], self.last_roster["through_seq"], [member], False,
        )
        return CommandResult.pending()

    def _enqueue_retry(self, generation, cursor, members, unknown, done=None):
        if self.batch in self.pending:
            if done:
                done(False, "Another batch request is being sent")
            return
        parent = self.last_roster["session_id"]
        request_id = uuid.uuid4().hex

        async def send():
            try:
                receipt = await asyncio.to_thread(
                    request_retry, self.journal, self.workspace, parent, self.batch,
                    generation, cursor, members, unknown, request_id,
                )
                self.status.set_text(f"Retry {receipt['state']} for generation {generation}")
                if done:
                    done(True, "")
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.status.set_text(str(exc))
                if done:
                    done(False, str(exc))
            finally:
                self.pending.pop(self.batch, None)

        self.pending[self.batch] = asyncio.create_task(send())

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
        roster["retry_requests"] = batch_retries(self.journal, self.workspace, self.batch)
        if group := roster.get("peer_group"):
            roster["peer_wake_grants"] = read_peer_group(
                self.journal, self.workspace, roster["session_id"], group,
            )["wake_grants"]
        if any(m["state"] in {"queued", "failed", "started"} for m in roster["members"]):
            roster["retry_available"] = coordinator_available(self.journal, self.workspace, self.batch)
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
        self.retryable.clear()
        details = [
            f"Batch {self.batch}",
            f"{roster['state']} · journal event {roster['through_seq']}",
        ]
        if grant := roster.get("peer_messages"):
            state = "revoked" if roster.get("peer_messages_revoked") else "granted"
            details.append(f"Peer messages {state} · {grant['generation_limit']} per generation · {grant['pending_limit']} pending per member")
        if group := roster.get("peer_group"):
            state = "revoked" if roster.get("peer_group_revoked") else "granted"
            details.extend((f"Peer group {group} · {state}", f"/revoke-peer-group {group}"))
            for wake_grant in roster.get("peer_wake_grants", []):
                state = "revoked" if wake_grant["revoked"] or roster.get("peer_group_revoked") else (
                    "expired" if wake_grant["expired"] else "granted"
                )
                details.append(f"Wake grant {wake_grant['id']} · {state} · "
                               f"{wake_grant['activations']}/{wake_grant['activation_limit']} activations")
        if deadline := roster.get("generation_deadline"):
            details.append(
                f"Deadline {datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec='seconds')}"
            )
        if balance := roster.get("budget_detail"):
            details.append(balance)
        requests = roster.get("retry_requests", [])
        for request in requests:
            members = ",".join(map(str, request["members"]))
            text = f"Retry {request['state']} · g{request['generation']} · members {members}"
            if request["admitted_generation"]:
                text += f" · admitted as g{request['admitted_generation']}"
            details.extend([text, f"Request {request['id']}"])
            if request["detail"]:
                details.append(request["detail"])
        has_retry = any(r["state"] == "queued" and r["generation"] == generation for r in requests)
        if requests and (self.last_roster or {}).get("retry_requests") != requests:
            self.status.set_text(f"Retry {requests[0]['state']} · generation {requests[0]['generation']}")
        retry_available = roster.get("retry_available", False) and not has_retry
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
                if state == "started" and (attempt != generation or roster["state"] != "open"
                                           or roster.get("retry_available"))
                else state
            )
            retry_hint = ""
            if retry_available and retry_candidate(member):
                unknown = needs_replay_authority(member)
                self.retryable[owner] = ordinal, unknown
                retry_hint = f"/retry {generation} {roster['through_seq']} {ordinal}"
                if unknown:
                    retry_hint += " --retry-unknown"
                if state == "queued":
                    display = "queued for recovery"
            detail = "\n".join(
                filter(
                    None,
                    (
                        f"Member {ordinal} · generation {attempt} · {display}",
                        f"Requested {member['requested_route']['grant']}" if "requested_route" in member else "",
                        f"Agent {member['agent_id']}" if member.get("agent_id") else "",
                        f"Head {owner} · generation {attempt}" if member.get("agent_id") and not member.get("continued_as") else "",
                        (f"Continues {member['source_id']} · generation {member['source_generation']}"
                         if member.get("source_id") else ""),
                        f"Continued in {member['continued_as']}" if member.get("continued_as") else "",
                        f"/address {member['agent_id']}" if member.get("continued_as") else "",
                        self._read_detail(member, ordinal),
                        retry_hint,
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
        if self.composer is None and (
            roster.get("steering") == 1 or self.retryable
            or any(member.get("continued_as") for member in roster["members"])
            or any((member.get("result") or {}).get("transcript") for member in roster["members"])
        ):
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
