"""A local AVUI client of the durable workflow journal."""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
import unicodedata
from collections import Counter
from datetime import datetime, timezone

from avui import Application
from avui.commands import CommandResult
from avui.core import Visibility
from avui.layout import Length
from avui.widget import WidgetConfig
from avui.widgets import (
    AgentGraph,
    AgentGraphNode,
    AgentTaskActionService,
    AgentTaskState,
    Dialog,
    Label,
    Stack,
    TextBuffer,
    TextBufferConfig,
    TextView,
    TextWrap,
)

from wairu.host.protocol import HostError
from wairu.host.workflow_access import LocalWorkflowAccess, SocketWorkflowAccess
from wairu.plugins.line_reader import WORKFLOW_REVIEW_REVISION_CHANGED, WORKFLOW_REVIEW_REVISION_NOTICE
from wairu.sessions.council_search import RANKED_SEARCH_REVOKED, RANKED_SEARCH_REVOKED_NOTICE
from wairu.sessions.schedule_rules import format_due
from wairu.sessions.spending import format_usd
from wairu.sessions.tool_artifacts import ArtifactExpired
from wairu.sessions.trace_follow import start_trace_follow
from wairu.sessions.workflow_model_recovery import MODEL_BUDGET_WAIT, MODEL_RUNTIME_BLOCKS
from wairu.sessions.workflow_plan import COUNCIL, PATCH, REVIEW
from wairu.sessions.workflow_watch import (
    format_prior_unconfirmed, format_unconfirmed_council_request, native_budget_wait_active, workflow_runtime_notice,
)
from wairu.sessions.workflows import Workflows
from wairu.tui.trace_browser import TraceBrowser
from wairu.tui.trace_timeline_view import TraceTimelineView

_STATES = {
    "pending": AgentTaskState.PENDING,
    "awaiting_approval": AgentTaskState.WAITING_APPROVAL,
    "approved": AgentTaskState.PENDING,
    "running": AgentTaskState.RUNNING,
    "succeeded": AgentTaskState.SUCCEEDED,
    "failed": AgentTaskState.FAILED,
    "unconfirmed": AgentTaskState.FAILED,
    "denied": AgentTaskState.CANCELLED,
    "skipped": AgentTaskState.CANCELLED,
}
_LOCAL_ERRORS = (OSError, ValueError, sqlite3.Error)
_PREVIEW_BYTES = 4096
_BACK = {"label": "Back", "role": "default"}
_APPROVAL_ACTIONS = [_BACK, {"label": "Approve once"}, {"label": "Deny", "variant": "danger"}]


def _visible(text: str) -> str:
    # Preserve the existence of controls in an effect preview without running them.
    return "".join(
        c if c in "\n\t" or unicodedata.category(c)[0] != "C" else repr(c)[1:-1] for c in text
    )


def _step_detail(step: dict, record: dict, roster: dict | None, council: str | None = None) -> str:
    state = "recovery pending" if record.get("recovery_pending") else record["state"].replace("_", " ")
    lines = [f"{step['tool']} · {state}"]
    if step["needs"]:
        lines.append("Depends on " + ", ".join(step["needs"]))
    if reason := record.get("reason"):
        lines.append(workflow_runtime_notice(reason) or {
            "council_budget_wait": "Waiting for shared budget funds",
            "council_budget_denied": "The budget could not admit all Council ballots",
            "council_request_unconfirmed": "The Council has a request with an unconfirmed provider outcome.",
            MODEL_BUDGET_WAIT: "Waiting for shared budget funds",
            "review_budget_wait": "Waiting for shared budget funds",
            RANKED_SEARCH_REVOKED: RANKED_SEARCH_REVOKED_NOTICE,
            WORKFLOW_REVIEW_REVISION_CHANGED: WORKFLOW_REVIEW_REVISION_NOTICE,
            "swarm_result_unconfirmed": "Run the workflow again to recover saved reviewer results.",
        }.get(reason, str(reason)))
    if recovery := record.get("recovery"):
        lines.append("Recovery " + recovery.replace("_", " "))
    service = record.get("service") or {}
    lines.extend(format_prior_unconfirmed(attempt) for attempt in service.get("prior_unconfirmed", ()))
    selected_retry = service.get("authorized_retry") if record.get("recovery_pending") else None
    if selected_retry:
        lines.append(f"Resend authorized for request #{selected_retry['selected_seq']}")
    if resend := service.get("review_resend"):
        lines.append(f"Resend authorized for reviewer {resend['ordinal']} · generation {resend['generation']}")
    for request in service.get("budget_waiting", ()):
        if "ordinal" in request:
            participant, sequence = f"Reviewer {request['ordinal']}", request["attempt_sequence"]
        else:
            participant, sequence = request["seat"] or "Facilitator", request["started_seq"]
        denial = request["denial"]
        budget_state = "awaiting funds" if native_budget_wait_active(record.get("reason")) else "last reservation refused"
        lines.append(f"{participant} · request #{sequence} {budget_state}")
        lines.extend((
            f"Required {format_usd(denial['required_nusd'])}",
            f"Available {format_usd(denial['available_nusd'])}",
            f"Held {format_usd(denial['held_nusd'])} · settled {format_usd(denial['settled_nusd'])}",
            f"Limit {format_usd(denial['limit_nusd'])}",
        ))
    if denial := record.get("budget_denial") or service.get("budget_denial"):
        scope = "Shared budget" if denial["scope"] == "workspace" else "Workflow item budget"
        lines.extend((
            f"{scope} · reservation denied",
            f"Required {format_usd(denial['required_nusd'])}",
            f"Available {format_usd(denial['available_nusd'])}",
            f"Held {format_usd(denial['held_nusd'])} · settled {format_usd(denial['settled_nusd'])}",
            f"Limit {format_usd(denial['limit_nusd'])}",
        ))
    if "attempt_number" in service:
        spending = service["spend_state"] or ("never admitted" if record.get("reason") == RANKED_SEARCH_REVOKED
                                               else "awaiting admission")
        lines.append(f"Model attempt {service['attempt_number']} · spend {spending}")
        if record.get("recovery_pending") and (retry := service.get("retry_number")):
            if record.get("reason") == MODEL_BUDGET_WAIT or (
                record.get("reason") in MODEL_RUNTIME_BLOCKS and service.get("budget_denial")
            ):
                lines.append(f"Resend authorized for attempt {retry}")
            else:
                lines.append(f"Use --retry-model {step['id']}:{retry} to authorize or resume a resend.")
    if activity := record.get("model_activity"):
        from wairu.sessions.workflow_model_observation import format_workflow_model_activity

        lines.extend(format_workflow_model_activity(activity))
    if record.get("model_trace_available"):
        lines.append("Press l to open the private model trace.")
    if call := record.get("call_id"):
        lines.append(f"Call {call}")
    if parent := record.get("map_step"):
        lines.append(f"Item {record['ordinal']} of {parent} · {record['path']}")
        if revision := record.get("bound_revision"):
            lines.append(f"Pinned revision {revision}")
        if cap := record.get("item_budget_nusd"):
            lines.append(f"Item spending limit {cap:,} nanoUSD")
    if parent := record.get("program_step"):
        lines.append(f"Call {record['ordinal']} of {parent} · {record['program_path']}")
    if source := record.get("map_source"):
        lines.extend((
            f"{record['map_count']} mapped items · roster from {source['step']}",
            f"Roster SHA-256 {source['sha256']}",
        ))
    if comparison := record.get("git_roster"):
        lines.extend((
            f"Git base {comparison['base']}",
            f"Git head {comparison['head']}",
            f"Scope {comparison['scope']} · {sum(comparison['omitted'].values())} omitted",
            f"Comparison SHA-256 {comparison['sha256']}",
        ))
    if ranking := record.get("index_roster"):
        lines.extend((
            f"Ranked search {ranking['search_id']}",
            f"Scope {ranking['scope']} · {sum(ranking['omitted'].values())} hits omitted",
            f"Ranking SHA-256 {ranking['ranking_sha256']}",
        ))
        lines.extend(f"Rank {item['rank']} · {item['path']}" for item in ranking["items"])
    if artifact := record.get("artifact"):
        lines.extend(
            (
                f"{artifact['label']} · {artifact['media_type']} · {artifact['retained_bytes']} bytes",
                f"Source {artifact['source']}",
                f"SHA-256 {artifact['sha256']}",
                "Press l on this step to verify and preview the stored bytes.",
            )
        )
    pending_reviewers = service.get("pending_reviewers", ())
    if unknown := [item["ordinal"] for item in pending_reviewers if item["state"] == "provider_outcome_unknown"]:
        for member in unknown:
            lines.append(f"Reviewer {member} · provider outcome unknown")
        if record.get("recovery_pending"):
            lines.append(f"Use --retry-review {step['id']}:{unknown[0]} to authorize one reviewer resend.")
    if requests := service.get("unconfirmed"):
        for request in requests:
            lines.append(format_unconfirmed_council_request(request))
        if record.get("recovery_pending"):
            waiting = selected_retry and any(
                row["started_seq"] == selected_retry["replacement_seq"] for row in service.get("budget_waiting", ())
            )
            if not waiting:
                action = "continue this resend" if selected_retry else "authorize one resend"
                lines.append(f"Use --retry-council {step['id']}:{requests[0]['started_seq']} to {action}.")
    if swarm := roster or (service if "batch" in service else None):
        batch = swarm.get("batch") or swarm["batch_id"]
        lines.append(f"Swarm {batch} · generation {swarm['generation']}")
        lines.append("Press l to preview the review timeline.")
        changed = set(service.get("changed_source_members", ()))
        for member in swarm["members"]:
            if member["ordinal"] in changed:
                member_state = "approved source changed"
            else:
                member_state = member.get("state") or ("completed" if member["ok"] else "incomplete")
            reads = member.get("confirmed_reads", len(member.get("read_receipts", []))
                               or member.get("file_reads", {}).get("confirmed", 0))
            lines.append(
                f"Member {member['ordinal']} · {member['item']} · {member_state} · {reads} confirmed reads"
            )
            if git := member.get("git"):
                lines.append(f"Git head {git['head']} · blob {git['blob']}")
            result = member.get("result") or member
            if (summary := result.get("summary")) and summary != WORKFLOW_REVIEW_REVISION_NOTICE:
                lines.append(summary[:512])
    if service.get("attempt"):
        lines.append(f"Provider attempt {service['attempt']}")
    if waits := service.get("budget_waits"):
        peers = "reviewers" if step["tool"] == REVIEW else "seats"
        lines.append(f"Budget waits · {waits:,} · {service['budget_wait_ms'] / 1000:.2f}s across {peers}")
    if council:
        lines.append(f"Council {council}")
        lines.append("Press l to preview the council timeline.")
        if seal := service.get("seal_seq"):
            lines.append(f"Seal #{seal} · {service['status']}")
        if votes := service.get("votes"):
            lines.append(
                "Votes · " + ", ".join(f"{option}: {count}" for option, count in votes.items())
            )
    if outputs := record.get("outputs"):
        shown = dict(outputs)
        if "batch" in service:
            shown.pop("text", None)  # The ordered member findings are above.
        if shown:
            lines.extend(("Exports", json.dumps(shown, ensure_ascii=False, indent=2)[:4096]))
    elif names := record.get("export_names"):
        lines.append("Exports · " + ", ".join(names))
    return _visible("\n".join(lines))


def _approval_body(step: str, tool: str, record: dict) -> str:
    request = record["request"]
    heading = f"{step} · {tool}"
    approval = f"Approval {record['approval']}"
    if expiry := record.get("approval_expires_at"):
        heading += f"\nOffer expires {format_due(expiry)}"
    if tool == PATCH:
        proof = request["proof"]
        return _visible(
            f"{heading}\n\n{request['diff']}\n"
            f"{proof['path']}\nBefore {proof['before']}\nAfter {proof['after']}\n{approval}"
        )
    if review := request.get("review"):
        count = len(review["files"])
        if "max_members" in review:
            parallel = min(count, review["policy"]["max_parallel"])
            heading += f"\n{count} reviewers · up to {parallel} concurrent · {review['timeout_seconds']} s per generation"
        if review.get("wait_for_peer_reservations"):
            heading += "\nWait for funds from active reviewers in this Swarm."
        if "stream_idle_seconds" in review:
            idle = review["stream_idle_seconds"]
            heading += f"\nStream idle limit {idle:g} s" if idle else "\nStream idle watchdog disabled"
        if roles := review.get("role_manifest"):
            for key, seats in Counter(roles["member_roles"]).items():
                role = roles["role_bindings"].get(key)
                if role:
                    persona = role.get("persona")
                    name = f"{persona['name']} r{persona['revision']}" if persona else f"{role['name']} {role['version']}"
                else:
                    name = "Standard reviewer"
                heading += f"\n{name} · {seats}"
        if routes := review.get("member_routes"):
            for grant, seats in Counter(route["grant"] for route in routes).items():
                heading += f"\n{grant} · {seats} {'reviewer' if seats == 1 else 'reviewers'}"
        if engines := review.get("member_engines"):
            for engine, seats in Counter("Darwin" if binding else "Lite" for binding in engines).items():
                heading += f"\n{engine} · {seats} {'reviewer' if seats == 1 else 'reviewers'}"
        if discovery := review.get("discovery"):
            heading += f"\n{count} discovered files from {discovery['step']}"
        if review["files"] and (git := review["files"][0].get("git")):
            heading += f"\nCommitted Git head\n{git['head']}"
    for seat, role in request.get("council", {}).get("roster", {}).get("voter_roles", {}).items():
        heading += f"\n{seat} · {role['name']} {role['version']}"
    if request.get("require_recommendation"):
        heading += "\nA completed recommendation is required"
    effect = json.dumps(request, ensure_ascii=False, indent=2)
    return _visible(f"{heading}\n{approval}\n\n{effect}")


class WorkflowInspector(AgentTaskActionService):
    def __init__(self, store: Workflows, run_id: str, *, backend=None, captures=(), socket_path=None):
        if "agent_task_action_service" not in inspect.signature(Application).parameters:
            raise ValueError("Workflow attach requires AVUI with agent task actions")
        self.access = (
            LocalWorkflowAccess(store, run_id, tuple(captures)) if socket_path is None
            else SocketWorkflowAccess(socket_path, store.workspace, run_id)
        )
        self.run_id = run_id
        self.waiting = "journal" if socket_path is None else "companion host"
        self.run_snapshot: dict | None = None
        self.read_error = False
        self.operation: asyncio.Task | None = None
        self.timeline: TraceTimelineView | TraceBrowser | None = None
        self.capture_scope = (store.journal, store.workspace) if socket_path is None else None
        self.graph = AgentGraph(WidgetConfig("workflow-steps", tab_index=1))
        self.title = Label("")
        self.progress = Label("")
        self.feedback = Label("")
        self.dialog = Dialog(WidgetConfig("workflow-detail"))
        self.dialog.set_auto_open(False)
        self.dialog.set_dismiss_policy("dismiss")
        self.dialog.set_close_callback(self._closed)
        self.preview = TextView(
            WidgetConfig("workflow-preview", focusable=True),
            TextBuffer(TextBufferConfig(max_lines=70_000, max_line_bytes=256 * 1024)),
        )
        self.preview.set_wrap(TextWrap.CHAR)
        self.preview.set_selectable(True)
        self.dialog.set_body_widget(self.preview)
        self.offer: tuple[str, str] | None = None
        self._unconfirmed_decisions: dict[tuple[str, str], str] = {}

        self.app = Application(
            id="wairu-workflow",
            title="Wairu workflow",
            backend=backend,
            agent_task_action_service=self,
        )
        hints = Label("↑↓ Step · Enter Detail · a Review · l Preview · Ctrl+Q Close")
        self.panel = Stack(self.title, self.graph, self.progress, self.feedback, hints, self.dialog)
        self.panel.set_tracks([Length.cells(1), Length.fill(), *[Length.cells(1)] * 3, Length.cells(0)])
        self.surface = Stack(self.panel)
        self.surface.set_tracks([Length.fill()])
        self.app.set_root(self.surface)

    def _show(self, run: dict) -> None:
        if self.run_snapshot is not None:
            if run["through_seq"] < self.run_snapshot["through_seq"]:
                return
            if self.run_snapshot == run and not self.read_error:
                return
        self.read_error = False
        previous_steps = self.run_snapshot["steps"] if self.run_snapshot is not None else {}
        self.run_snapshot = run
        self.title.set_text(_visible(f"{run['plan']['ritual']} · {self.run_id}"))
        progress = f"{run['state'].replace('_', ' ').capitalize()} · journal #{run['through_seq']}"
        if schedule := run.get("schedule"):
            progress += f" · schedule r{schedule['revision']}"
        if "worker" in run:
            progress += " · worker blocked"
        if jobs := run["plan"].get("jobs"):
            progress += f" · {jobs} jobs"
        if run.get("read_only"):
            progress += " · read-only"
        self.progress.set_text(progress)
        for step in run["plan"]["steps"]:
            sid = step["id"]
            record = run["steps"][sid]
            artifact = record.get("artifact") or {}
            roster = record.get("live_roster")
            service = record.get("service") or {}
            review = (roster or {}).get("batch_id") or service.get("batch")
            council = None
            if step["tool"] == COUNCIL and (
                record["state"] == "running" or service.get("council") == record.get("call_id")
            ):
                council = record.get("call_id")
            approval = (
                record["approval"]
                if record["state"] == "awaiting_approval" and run["state"] != "cancelled"
                else ""
            )
            parent = record.get("map_step") or record.get("program_step")
            label = f"{sid} · {record.get('path') or record['program_path']}" if parent else f"{sid} · {step['tool']}"
            model_trace = record["call_id"] if self.capture_scope and record.get("model_trace_available") else None
            node = AgentGraphNode(
                sid,
                label,
                state=_STATES[record["state"]],
                delegated_by=parent,
                dependencies=tuple(step["needs"]),
                approval_id=approval,
                log_link=artifact.get("artifact_id") or (review if step["tool"] == REVIEW else "") or council or model_trace or "",
                detail=_step_detail(step, record, roster, council),
            )
            if self.graph.model.node(sid) is None:
                self.graph.model.add_node(node)
            else:
                self.graph.model.replace_node(node)
        for sid, record in run["steps"].items():
            if record.get("map_count") and not previous_steps.get(sid, {}).get("map_count"):
                self.graph.tree_view.expand(sid)
            if (parent := record.get("program_step")) and sid not in previous_steps:
                self.graph.tree_view.expand(parent)

    def _one_selected(self, node) -> bool:
        return (
            not self.read_error
            and self.operation is None
            and self.offer is None
            and self.timeline is None
            and not self.dialog.is_open
            and self.graph.selected_node == node
            and len(self.graph.selected_task_ids) <= 1
        )

    def can_raise_approval(self, node, _context) -> bool:
        return bool(node.approval_id) and self._one_selected(node)

    def can_open_log(self, node, _context) -> bool:
        return bool(node.log_link) and self._one_selected(node)

    def can_cancel(self, _node, _context) -> bool:
        return False

    can_retry = can_cancel

    def cancel(self, _node, _context):
        return CommandResult.failed("Use the workflow coordinator for run controls")

    retry = cancel

    def _open_dialog(self, title: str, body: str, actions: list[dict]) -> bool:
        self.dialog.set_title(title)
        # The text body establishes the panel width. The scrollable view retains the full review.
        self.dialog.set_body(body[:256])
        self.preview.set_text(body)
        self.preview.scroll_to_line(0)
        self.dialog.set_actions(actions)
        return self.dialog.open()

    def raise_approval(self, node, context):
        if not self.can_raise_approval(node, context):
            return CommandResult.failed("Select one step with an available approval")
        self.operation = asyncio.create_task(self._review(node.task_id, node.approval_id))
        return CommandResult.pending()

    async def _review(self, step, digest):
        try:
            receipt = await self.access.approval(step, digest, review=True)
            if receipt["state"] != "pending":
                self.feedback.set_text(f"{step} · approval {receipt['state']}")
                return
            actions = [_BACK] if self.access.read_only else _APPROVAL_ACTIONS
            self.offer = (step, digest)
            if not self._open_dialog("Review exact request", _approval_body(step, receipt["tool"], receipt), actions):
                self.offer = None
                self.feedback.set_text("Could not open the approval review")
        except _LOCAL_ERRORS as exc:
            self.feedback.set_text(_visible(str(exc)))
        finally:
            self.operation = None

    def _closed(self, result) -> None:
        offer, self.offer = self.offer, None
        if offer and result.reason == "action" and result.action_index in {1, 2}:
            self.operation = asyncio.create_task(self._decide(*offer, result.action_index == 1))

    async def _decide(self, step: str, digest: str, approve: bool) -> None:
        decision = "approved" if approve else "denied"
        try:
            receipt = await self.access.decide(step, digest, approve)
            self._unconfirmed_decisions.pop((step, digest), None)
            self._show_decision(step, decision, receipt["state"])
        except OSError:
            self._unconfirmed_decisions[step, digest] = decision
            self.feedback.set_text(f"Decision unconfirmed for {step} · watching for its receipt")
            await self._recover_decision(step, digest, decision)
        except _LOCAL_ERRORS as exc:
            self.feedback.set_text(_visible(str(exc)))
        finally:
            self.operation = None

    def _show_decision(self, step: str, expected: str, state: str) -> None:
        if state == expected:
            self.feedback.set_text(f"{state.capitalize()} {step} · wairu workflow run to advance")
        else:
            self.feedback.set_text(f"{step} · approval {state}")

    async def _recover_decision(self, step: str, digest: str, expected: str) -> None:
        try:
            receipt = await self.access.approval(step, digest, review=False)
            state = receipt["state"]
        except HostError as exc:
            if exc.error["code"] != "not_found":
                return
            state = "unavailable"
        except _LOCAL_ERRORS:
            return
        key = (step, digest)
        if state != "pending" and self._unconfirmed_decisions.get(key) == expected:
            del self._unconfirmed_decisions[key]
            self._show_decision(step, expected, state)

    async def _open_artifact(self, artifact: str, expected: str) -> None:
        try:
            record, payload = await self.access.artifact(artifact, expected, _PREVIEW_BYTES)
            size, media_type = record["retained_bytes"], record["media_type"]
            expiry = datetime.fromtimestamp(record["expires_at"], timezone.utc).isoformat(
                timespec="seconds"
            )
            if media_type.startswith("text/") or media_type == "application/json":
                content = payload.decode("utf-8", errors="replace")
            else:
                payload = payload[:64]
                content = "First bytes (hex)\n" + payload.hex(" ", 1)
            body = (
                f"{record['label']} · {media_type}\n"
                f"Verified snapshot · {size} bytes · expires {expiry}\n"
                f"Source {record['source']}\nSHA-256 {record['sha256']}\n"
                f"Showing {len(payload)} of {size} bytes\n\n"
                f"{content or '(empty file)'}"
            )
            self._open_dialog("Retained deliverable", _visible(body), [_BACK])
        except ArtifactExpired:
            self.feedback.set_text("Deliverable expired")
        except FileNotFoundError:
            self.feedback.set_text("Retained deliverable is missing")
        except HostError as exc:
            self.feedback.set_text(_visible(str(exc)))
        except _LOCAL_ERRORS as exc:
            self.feedback.set_text(_visible(f"Cannot verify deliverable · {exc}"))
        finally:
            self.operation = None

    def open_log(self, node, context):
        if not self.can_open_log(node, context):
            return CommandResult.failed("Select one step with an available preview")
        self.graph.focus_graph()
        run = self.run_snapshot
        record = run["steps"][node.task_id]
        if artifact := record.get("artifact"):
            preview = self._open_artifact(node.log_link, artifact["sha256"])
        elif self.capture_scope and record.get("model_trace_available"):
            preview = self._open_model_trace(node.task_id, node.log_link)
        else:
            preview = self._open_timeline(node.task_id, node.log_link)
        self.operation = asyncio.create_task(preview)
        return CommandResult.pending()

    async def _open_timeline(self, step: str, child: str) -> None:
        try:
            evidence = await self.access.timeline(step, child)
            view = TraceTimelineView(evidence["report"], self._close_timeline, return_label="Return to workflow",
                                     capture_scope=self.capture_scope)
            self._mount_inspection(view)
        except _LOCAL_ERRORS as exc:
            self.feedback.set_text(_visible(f"Cannot inspect step timeline · {exc}"))
        finally:
            self.operation = None

    async def _open_model_trace(self, step: str, call: str) -> None:
        try:
            captures = await self.access.model_traces(step, call)
            for capture in captures:
                try:
                    follower, update = await asyncio.to_thread(
                        start_trace_follow, capture.path, binding=capture.binding,
                    )
                except (OSError, ValueError):
                    continue
                view = TraceBrowser(
                    update.report, self.capture_scope[1], self._close_timeline, path=capture.path,
                    checkpoint=update.checkpoint, close_label="Return to workflow",
                    follow_state=update.state if not update.terminal else None,
                )
                self._mount_inspection(view)
                if self.timeline is view and not update.terminal:
                    view.follow(follower)
                return
            self.feedback.set_text("Registered model trace unavailable")
        except _LOCAL_ERRORS as exc:
            self.feedback.set_text(_visible(f"Cannot inspect model trace · {exc}"))
        finally:
            self.operation = None

    def _mount_inspection(self, view):
        tree = self.surface.tree
        if tree is not None:
            tree.mount(self.surface, view)
            if isinstance(view, TraceBrowser):
                view.bind_keys()
            self.timeline = view
            self.panel.set_visibility(Visibility.HIDDEN)
            self.surface.set_tracks([Length.cells(0), Length.fill()])
            tree.focus_manager.request_focus(view.selection, "workflow-inspection")

    def _close_timeline(self):
        asyncio.get_running_loop().call_soon(self._restore_workflow)

    def _restore_workflow(self):
        tree, view = self.surface.tree, self.timeline
        if tree is None or view is None:
            return
        tree.unmount(view.identifier)
        self.timeline = None
        self.panel.set_visibility(Visibility.VISIBLE)
        self.surface.set_tracks([Length.fill()])
        self.graph.focus_graph()

    async def _refresh(self) -> None:
        while True:
            await asyncio.sleep(0.35)
            try:
                run = await self.access.graph()
            except _LOCAL_ERRORS:
                self.read_error = True
                self.progress.set_text(f"Workflow receipts unavailable · waiting for {self.waiting}")
            else:
                # A completed decision can advance the view while a poll is in flight.
                self._show(run)
                if self.operation is None and self._unconfirmed_decisions:
                    # A graph change signals when to read the exact approval receipt again.
                    current = self.run_snapshot
                    for (step, digest), decision in tuple(self._unconfirmed_decisions.items()):
                        record = current["steps"].get(step, {})
                        if (current["state"] == "cancelled" or record.get("state") != "awaiting_approval"
                                or record.get("approval") != digest):
                            await self._recover_decision(step, digest, decision)

    async def run(self) -> None:
        self._show(await self.access.graph())
        async with asyncio.TaskGroup() as group:
            refresh = group.create_task(self._refresh())
            try:
                await self.app.run_until_stopped()
            finally:
                refresh.cancel()
                if self.operation:
                    await self.operation
