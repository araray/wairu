"""Workspace-scoped views and operator actions over existing journal receipts."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
from base64 import b64encode
from uuid import UUID, uuid4

from wairu.host.artifacts import CATALOG_LIMIT, ArtifactTransfer, artifact_catalog, artifact_find, artifact_range
from wairu.host.protocol import (
    INTERACTION_DENIAL_REASON,
    MAX_VIEW_BYTES,
    TRANSCRIPT_TEXT_LIMIT,
    TRANSCRIPT_WINDOW_LIMIT,
    TURN_CONTEXT_CHANGE,
    TURN_PROVIDER_BUDGET_ADMISSION,
    TURN_PROVIDER_CLIENT_TIMING,
    TURN_PROVIDER_PHASES,
    TURN_PROVIDER_STREAM_DRAIN,
    TURN_RECEIPT_DARWIN,
    TURN_RECEIPT_DARWIN_READ_OUTPUT,
    TURN_RECEIPT_TIMING,
    TURN_TOOLS_TRANSPORT,
    TURN_TOOL_PROPOSAL_ISSUES,
    TURN_TOOL_PROPOSAL_SCHEMA_FIELDS,
    TURN_TOOL_PROPOSAL_SCHEMA_LIMITS,
    TURN_TOOL_PROPOSAL_ENUM_CONSTRAINTS,
    TURN_TOOL_PROPOSAL_STRING_CONSTRAINTS,
    VIEW_CHUNK,
    HostError,
    require_fields,
)
from wairu.host.transcript import direct_scope, read_conversation, read_text, text_source, window_approvals
from wairu.host.transcript import read_page as read_transcript_page
from wairu.sessions.background_questions import (
    MAX_VISIBLE_QUESTIONS,
    active_question_turn,
    answer_background_question,
    background_offer_page,
    background_offers,
    background_status,
    withdraw_background_question,
)
from wairu.sessions.coding_archive import archive_turn, inspect_archive
from wairu.sessions.coding_receipts import (
    CodingReceipts,
    decide_headless_approval,
    decide_interactive_approval,
    pending_interactive_in,
)
from wairu.sessions.conversation_goals import ConversationGoal
from wairu.sessions.conversation_index import (
    conversation_parent,
    conversation_positions,
    conversation_tail,
    pending_interactive_darwin_in,
)
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    SessionJournal,
    UninitializedJournal,
)
from wairu.sessions.live_response import (
    LIVE_BOUNDARY, LIVE_MCP_EFFECT, live_response_supported, read_darwin_progress, read_live_snapshot, read_mcp_progress,
)
from wairu.sessions.process_jobs import (
    COMPLETION_LIMIT,
    PAGE_BYTES,
    STREAMS,
    JobCursorError,
    JobError,
    ProcessJobs,
)
from wairu.sessions.recorded_provider import trim_provider_timing
from wairu.sessions.swarm_addresses import (
    WORKER_MESSAGE_HISTORY,
    inspect_worker_address,
    read_worker_message,
    read_worker_messages,
    submit_worker_message,
)
from wairu.sessions.swarm_broadcast import broadcast_message, read_broadcast
from wairu.sessions.swarm_continuations import member_ref
from wairu.sessions.swarm_control import request_member_stop, request_members_stop, set_dispatch_hold
from wairu.sessions.swarm_diff import SWARM_DIFF_PAGE, SWARM_DIFF_READ, read_swarm_diff
from wairu.sessions.swarm_inbox import submit_message, validate_message_id, validate_message_text, withdraw_message
from wairu.sessions.swarm_live import SWARM_LIVE, read_swarm_live
from wairu.sessions.swarm_peer_authority import (
    apply_peer_authority, peer_candidates, preview_peer_authority, read_peer_authority_receipt,
)
from wairu.sessions.swarm_reads import inspect_read_evidence, inspect_read_page
from wairu.sessions.swarm_peer_groups import revoke_peer_group
from wairu.sessions.swarm_peer_wakes import revoke_peer_wake
from wairu.sessions.swarm_peers import revoke_peers
from wairu.sessions.swarm_retry import read_retry, request_retry
from wairu.sessions.swarm_lineage import inspect_swarm_lineage
from wairu.sessions.swarm_timeline import inspect_swarm_timeline, read_timeline_inbox
from wairu.sessions.swarm_tree import inspect_swarm_tree
from wairu.sessions.swarm_usage import SWARM_TREE_USAGE_CAPABILITY, read_swarm_usage
from wairu.sessions.swarm_view import (
    SWARM_RESULT_READ,
    WorkerResultRef,
    project_swarm_view,
    read_swarm_roster,
    read_worker_result_page,
)
from wairu.sessions.swarm_wake import read_wake, request_wake
from wairu.sessions.swarm_wake_history import read_batch_wakes
from wairu.sessions.tool_artifacts import RANGE_LIMIT, TRANSFER_CHUNK, artifact_directory
from wairu.sessions.tool_inventory_receipts import read_tool_inventory
from wairu.sessions.tool_outcomes import TOOL_SCHEMA_BOUND_RULES, TOOL_SCHEMA_STRING_RULES
from wairu.sessions.turn_cancellation import (
    cancel_headless_turn, cancel_status, cancel_target, headless_cancel_target, queue_cancel,
)
from wairu.sessions.turn_pausing import DARWIN_PAUSE_CATEGORIES, pause_darwin_turn, pause_headless_turn, pause_receipt_in, pause_target
from wairu.sessions.turn_steering import attached_steering_at, queue_steering, steering_status, validate_steer_text
from wairu.sessions.turn_submissions import queue_submission, submission_status, submission_target, validate_prompt
from wairu.sessions.user_questions import darwin_question_scope, question_status, resolve_question

logger = logging.getLogger(__name__)

_READ = ("session.list", "session.load", "session.read", "session.transcript", "session.transcript.text",
         "session.transcript.snapshot",
         "conversation.plan", "turn.diff", "coding.view.page",
         "transcript.window", "transcript.window.page", "conversation.transcript.text",
         "job.list", "job.read", "job.completions", "job.review-completions",
         "artifact.catalogs", "artifact.list", "artifact.open", "artifact.find", "artifact.transfer", "artifact.transfer.page",
         "workflow.list", "workflow.view", "workflow.view.page",
         "workflow.approval.read", "workflow.approval.status", "workflow.timeline",
         "conversation.transcript", "conversation.usage", "conversation.usage.page",
         "conversation.history.list", "conversation.history.show", "conversation.history.page",
         "goal.queue.read", "goal.queue.page",
         "goal.verified.read", "goal.verified.history", "goal.verified.page", "goal.verified.run.status",
         "schedule.list", "schedule.show", "schedule.history", "schedule.notifications", "schedule.page",
         "turn.submit.target", "turn.submit.status", "turn.cancel.target", "turn.cancel.status",
         "turn.pause.target", "turn.pause.status",
         "turn.steer.status", "turn.steer.receipt", "turn.provider_retry.inspect", "turn.provider_retry.receipt", "turn.archive.inspect",
         "interaction.read", "conversation.approvals",
         "darwin.review.read", "darwin.turn.follow", "darwin.response", "darwin.response.page",
         "turn.tools", TURN_TOOLS_TRANSPORT, "turn.tools.page", "turn.receipt", TURN_RECEIPT_DARWIN,
         TURN_RECEIPT_DARWIN_READ_OUTPUT,
         "turn.attempts", "turn.attempts.page", TURN_RECEIPT_TIMING,
         TURN_PROVIDER_PHASES, TURN_PROVIDER_CLIENT_TIMING, TURN_PROVIDER_BUDGET_ADMISSION, TURN_PROVIDER_STREAM_DRAIN,
         TURN_CONTEXT_CHANGE,
         TURN_TOOL_PROPOSAL_ISSUES,
         TURN_TOOL_PROPOSAL_SCHEMA_LIMITS,
         TURN_TOOL_PROPOSAL_SCHEMA_FIELDS,
         TURN_TOOL_PROPOSAL_STRING_CONSTRAINTS, TURN_TOOL_PROPOSAL_ENUM_CONSTRAINTS,
         "question.pending", "question.read",
         "question.form.pending", "question.form.read",
         "question.background.list", "question.background.page", "question.background.read",
         "swarm.list", "swarm.tree", "swarm.timeline", "swarm.timeline.page", "swarm.timeline.inbox", "swarm.receipt",
         "swarm.lineage", "swarm.lineage.page", "swarm.recovery", "swarm.recovery.page",
         "swarm.read", SWARM_RESULT_READ, SWARM_DIFF_READ, SWARM_DIFF_PAGE,
         "swarm.retry.status", "swarm.usage", "swarm.usage.page", SWARM_TREE_USAGE_CAPABILITY,
         "swarm.address", "swarm.steer.status", WORKER_MESSAGE_HISTORY,
         "swarm.broadcast.status", "swarm.wake.status", "swarm.wake.history", "swarm.peer_authority.preview",
         "swarm.peer_authority.candidates", "swarm.peer_authority.receipt",
         "swarm.view", "swarm.view.page", "swarm.reads", "swarm.read.evidence", "swarm.board.view", "swarm.board.history", "swarm.board.timeline", "swarm.board.page",
         "swarm.board.proposals", "swarm.board.proposal", "swarm.board.evidence")
_CONTROL = ("turn.submit", "turn.cancel", "turn.pause", "turn.steer", "interaction.decide", "darwin.review.decide",
            INTERACTION_DENIAL_REASON,
            "question.answer", "question.form.answer",
            "goal.queue.change",
            "goal.verified.change", "goal.verified.run.submit", "goal.verified.run.withdraw",
            "schedule.change",
            "job.stop", "job.detach",
            "question.background.answer", "question.background.withdraw", "turn.provider_retry.authorize", "turn.archive",
            "swarm.stop", "swarm.stop.members", "swarm.dispatch.set", "swarm.retry", "swarm.steer", "swarm.wake", "swarm.broadcast",
            "swarm.steer.member", "swarm.steer.withdraw", "swarm.peers.revoke", "swarm.peer_group.revoke",
            "swarm.peer_wake.revoke",
            "swarm.peer_authority.apply", "workflow.approval.decide", "swarm.board.decide", "swarm.board.decide_proposal",
            "swarm.board.assign")
_MAX_CURSOR = 2**63 - 1
_DIGEST = re.compile(r"[0-9a-f]{64}")
_STEP = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}(?::[1-9][0-9]?)?")

# The public feed selects metadata in SQLite. Large tool replies, prompts,
# reports and request arguments stay off the wire.
_EVENT_COLUMNS = {
    "coding": """
        CASE WHEN kind IN ('approval.requested', 'approval.decided')
             THEN json_extract(body,'$.request_id') END AS request_id,
        CASE WHEN kind='approval.decided' THEN json_extract(body,'$.approved') END AS approved
    """,
    "swarm": """
        CASE WHEN kind IN ('batch.opened', 'batch.resumed', 'batch.closed', 'member.started', 'member.result')
             THEN json_extract(body,'$.generation') END AS generation,
        CASE WHEN kind IN ('member.started', 'member.result') THEN json_extract(body,'$.ordinal') END AS member,
        CASE WHEN kind='batch.closed' THEN json_extract(body,'$.state')
             WHEN kind='member.result' THEN
                 CASE WHEN json_extract(body,'$.result.cancelled')=1 THEN 'cancelled'
                      WHEN json_extract(body,'$.result.ok')=1 THEN 'completed'
                      ELSE 'failed' END END AS state
    """,
}


def _number(value, name, low, high=_MAX_CURSOR):
    if type(value) is not int or not low <= value <= high:
        raise HostError("invalid_params", f"{name} is outside its accepted integer range")
    return value


def _stream_id(value, name):
    if not isinstance(value, str) or len(value) not in (32, 36):
        raise HostError("invalid_params", f"{name} must be a UUID")
    try:
        return UUID(value).hex
    except ValueError as exc:
        raise HostError("invalid_params", f"{name} must be a UUID") from exc


def _digest(value, name):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise HostError("invalid_params", f"{name} must be a lowercase SHA-256 digest")
    return value


def _boolean(value, name):
    if type(value) is not bool:
        raise HostError("invalid_params", f"{name} must be a boolean")
    return value


def _receipt_output_options(params):
    from wairu.sessions.tool_inventory_receipts import TOOL_OUTPUT_PAGE, TOOL_OUTPUT_PAGE_MAX

    output = _boolean(params.get("output", False), "output")
    if not output and {"offset", "limit"} & params.keys():
        raise HostError("invalid_params", "Select output before requesting a page")
    return dict(output=output, offset=_number(params.get("offset", 0), "offset", 0),
                limit=_number(params.get("limit", TOOL_OUTPUT_PAGE), "limit", 1, TOOL_OUTPUT_PAGE_MAX))


def _member_batch(value):
    try:
        return member_ref(value)[0]
    except ValueError as exc:
        raise HostError("invalid_params", str(exc)) from exc


class HostService:
    """Local companion access for the workspace selected by the launcher."""

    def __init__(self, journal: SessionJournal, workspace: str, *, read_only: bool = False, config_path=None):
        self.journal = journal
        self.workspace = workspace
        self.read_only = read_only
        self.config_path = config_path
        reads = _READ + (("session.live", SWARM_LIVE) if live_response_supported() else ())
        self.capabilities = reads if read_only else reads + _CONTROL
        self._view: tuple[str, str, bytes] | None = None
        self._artifact_transfer: ArtifactTransfer | None = None
        self._darwin_feed = None

    def for_connection(self):
        return HostService(self.journal, self.workspace, read_only=self.read_only, config_path=self.config_path)

    def call(self, method: str, params: dict) -> dict:
        if method in _CONTROL and self.read_only:
            raise HostError("forbidden", "This host is read-only")
        try:
            return self._dispatch(method, params)
        except HostError:
            raise
        except (FileNotFoundError, UninitializedJournal) as exc:
            raise HostError("not_found", "No recorded journal in this workspace") from exc
        except CoordinatorBusy as exc:
            raise HostError("busy", "A coordinator currently owns the requested operation") from exc
        except JournalConflict as exc:
            raise HostError("conflict", str(exc)) from exc
        except (OSError, sqlite3.Error) as exc:
            raise HostError("unavailable", "The workspace journal is unavailable") from exc
        except ValueError as exc:
            raise HostError("rejected", "The recorded state refused the requested operation") from exc
        except Exception as exc:
            # A control may already have committed. Its caller must recover the receipt.
            if method in _CONTROL or method not in self.capabilities:
                raise
            logger.error("Host inspection %s failed (%s)", method, type(exc).__name__)
            raise HostError("internal_error", "The host could not complete this inspection") from None

    def _dispatch(self, method, params):
        match method:
            case "session.list" | "swarm.list":
                require_fields(params, optional=("limit", "include_darwin") if method == "session.list" else ("limit",))
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                category = "coding" if method == "session.list" else "swarm"
                try:
                    if _boolean(params.get("include_darwin", False), "include_darwin"):
                        with self.journal.transaction() as db:
                            rows = db.execute("""
                                SELECT id,parent,created,tail,CASE category WHEN 'coding' THEN 'lite' ELSE 'darwin' END AS engine
                                FROM streams WHERE workspace=? AND category IN ('coding','darwin-interactive','darwin-headless')
                                ORDER BY created DESC,id LIMIT ?
                            """, (self.workspace, limit)).fetchall()
                            return {"streams": [dict(row) for row in rows]}
                    return {"streams": self.journal.streams(self.workspace, category, limit=limit)}
                except (FileNotFoundError, UninitializedJournal):
                    return {"streams": []}
            case "session.load":
                require_fields(params, ("turn_id",))
                return self._load(params["turn_id"])
            case "conversation.plan":
                from wairu.sessions.session_plans import read_plan

                require_fields(params, ("anchor_turn_id",))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                parent = self._scope("coding", anchor)["parent"]
                plan = read_plan(self.journal, self.workspace, parent) if parent else {"state": "inactive"}
                return self._open_view("coding", {"anchor_turn_id": anchor, "plan": plan})
            case "turn.diff":
                from wairu.sessions.turn_diff import read_turn_diff

                require_fields(params, ("turn_id",), ("operation", "page"))
                turn = _stream_id(params["turn_id"], "turn_id")
                if not self._is_interactive_darwin(turn):
                    self._scope("coding", turn)
                operation = _number(params["operation"], "operation", 1) if "operation" in params else None
                page = _number(params.get("page", 1), "page", 1)
                return self._open_view("coding", read_turn_diff(self.journal, self.workspace, turn,
                                                               operation=operation, page=page, shared=True))
            case "coding.view.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("coding", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "turn.tools" | "turn.tools.transport":
                require_fields(params, ("turn_id",), (
                    "attempt", "include_timing", "include_phases", "include_client_timing", "include_issues", "include_schema_limits",
                    "include_schema_fields", "include_stream_drain", "include_budget_admission",
                    "include_string_constraints", "include_enum_constraints",
                ))
                turn = _stream_id(params["turn_id"], "turn_id")
                attempt = _number(params["attempt"], "attempt", 1) if "attempt" in params else None
                include_timing = _boolean(params.get("include_timing", False), "include_timing")
                include_phases = _boolean(params.get("include_phases", False), "include_phases")
                include_client_timing = _boolean(params.get("include_client_timing", False), "include_client_timing")
                include_stream_drain = _boolean(params.get("include_stream_drain", False), "include_stream_drain")
                include_budget_admission = _boolean(params.get("include_budget_admission", False), "include_budget_admission")
                include_issues = _boolean(params.get("include_issues", False), "include_issues")
                include_schema_limits = _boolean(params.get("include_schema_limits", False), "include_schema_limits")
                include_schema_fields = _boolean(params.get("include_schema_fields", False), "include_schema_fields")
                include_string_constraints = _boolean(params.get("include_string_constraints", False), "include_string_constraints")
                include_enum_constraints = _boolean(params.get("include_enum_constraints", False), "include_enum_constraints")
                self._scope("coding", turn)
                view = read_tool_inventory(self.journal, self.workspace, turn, attempt, include_timing=include_timing)
                if (execution := view.get("tool_execution")) and (issue := execution.get("issue")):
                    if not include_issues:
                        execution.pop("issue")
                    elif "violations" in issue:
                        violations = [row for row in issue["violations"] if (
                            include_schema_fields
                            and (include_string_constraints or row["rule"] not in TOOL_SCHEMA_STRING_RULES)
                            and (include_enum_constraints or row["rule"] != "enum")
                            or include_schema_limits and row["rule"] in TOOL_SCHEMA_BOUND_RULES
                        )]
                        execution["issue"] = ({**issue, "violations": violations} if violations else
                                              {key: issue[key] for key in ("code", "call")})
                if outcome := view.get("provider_outcome"):
                    for route in outcome["routes"]:
                        if method == "turn.tools":
                            route.pop("http", None)
                            route.pop("http_transfers", None)
                        trim_provider_timing(route, include_phases=include_phases, include_client_timing=include_client_timing,
                                             include_stream_drain=include_stream_drain,
                                             include_budget_admission=include_budget_admission)
                return self._open_view("turn tools", view)
            case "turn.tools.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("turn tools", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "turn.attempts":
                from wairu.sessions.recorded_provider import read_turn_attempts

                require_fields(params, ("turn_id",), (
                    "anchor_turn_id", "before", "limit", "include_timing", "include_phases", "include_context_change",
                    "include_client_timing", "include_stream_drain", "include_budget_admission",
                ))
                turn = _stream_id(params["turn_id"], "turn_id")
                limit = _number(params.get("limit", 12), "limit", 1, 50)
                before = _number(params["before"], "before", 1) if "before" in params else None
                include_timing = _boolean(params.get("include_timing", False), "include_timing")
                include_phases = _boolean(params.get("include_phases", False), "include_phases")
                include_client_timing = _boolean(params.get("include_client_timing", False), "include_client_timing")
                include_stream_drain = _boolean(params.get("include_stream_drain", False), "include_stream_drain")
                include_budget_admission = _boolean(params.get("include_budget_admission", False), "include_budget_admission")
                include_context_change = _boolean(params.get("include_context_change", False), "include_context_change")
                parent = None
                if "anchor_turn_id" in params:
                    anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                    parent = self._parent(anchor)
                    if turn != anchor and self._parent(turn) != parent:
                        raise HostError("not_found", "Unknown recorded turn in this conversation")
                else:
                    self._scope("coding", turn)
                return self._open_view("turn attempts", read_turn_attempts(
                    self.journal, self.workspace, turn, parent=parent, limit=limit, before=before,
                    include_timing=include_timing, include_phases=include_phases,
                    include_context_change=include_context_change, include_client_timing=include_client_timing,
                    include_stream_drain=include_stream_drain, include_budget_admission=include_budget_admission,
                ))
            case "turn.attempts.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("turn attempts", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "session.read" | "swarm.read":
                category, field = ("coding", "turn_id") if method == "session.read" else ("swarm", "batch_id")
                require_fields(params, (field,), ("after_seq", "limit"))
                stream = _stream_id(params[field], field)
                after = _number(params.get("after_seq", 0), "after_seq", 0)
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                return self._page(category, stream, after, limit)
            case "session.transcript" | "session.transcript.snapshot":
                snapshot = method == "session.transcript.snapshot"
                optional = ("after_seq", "through_seq", "limit", "include_tool_text", "include_headless")
                require_fields(params, ("turn_id",), (*optional, "recent") if snapshot else optional)
                turn = _stream_id(params["turn_id"], "turn_id")
                after = _number(params.get("after_seq", 0), "after_seq", 0)
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                through = _number(params["through_seq"], "through_seq", after) if "through_seq" in params else None
                recent = _boolean(params.get("recent", False), "recent")
                if recent and {"after_seq", "through_seq"} & params.keys():
                    raise HostError("invalid_params", "Choose a recent window or an explicit transcript interval")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    scope = direct_scope(db, self.workspace, turn)
                    tail = scope["tail"]
                    if after > tail or (through is not None and through > tail):
                        raise HostError("cursor_ahead", "Cursor is ahead of the committed stream", through_seq=tail)
                    if recent:
                        after = max(0, tail - limit)
                    headless = _boolean(params.get("include_headless", False), "include_headless") and not scope["parent"]
                    view = read_transcript_page(
                        db, self.workspace, turn, after, tail if through is None else through, limit,
                        include_tool_text=_boolean(params.get("include_tool_text", False), "include_tool_text"),
                        include_headless=headless,
                        darwin=scope["category"] != "coding",
                    )
                    if snapshot:
                        view.update(after=after, pending=window_approvals(db, self.workspace, turn, tail),
                                    engine="lite" if scope["category"] == "coding" else "darwin")
                        if headless and scope["category"] == "coding" and through is None and view["next_after"] == tail:
                            view["pause_target"] = pause_target(db, self.workspace, turn)
                        if through is None and view["next_after"] == tail and (scope["parent"] or headless):
                            at = attached_steering_at(db, self.workspace, turn)
                            if at is not None:
                                view["steering_at"] = at
                return self._open_view("coding", view) if snapshot else view
            case "conversation.transcript":
                require_fields(params, ("anchor_turn_id",),
                               ("after_position", "through_position", "limit", "include_tool_text", "include_darwin",
                                "include_controls"))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                mixed = _boolean(params.get("include_darwin", False), "include_darwin")
                controls = _boolean(params.get("include_controls", False), "include_controls")
                if controls and not mixed:
                    raise HostError("invalid_params", "Turn controls require a mixed conversation transcript")
                after = _number(params.get("after_position", 0), "after_position", 0)
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                through = (
                    _number(params["through_position"], "through_position", after)
                    if "through_position" in params else None
                )
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    return read_conversation(
                        db, self.workspace, anchor, after, through, limit,
                        include_tool_text=_boolean(params.get("include_tool_text", False), "include_tool_text"),
                        include_darwin=mixed, include_controls=controls,
                    )
            case "transcript.window":
                require_fields(params, optional=("turn_id", "anchor_turn_id", "limit", "include_darwin"))
                limit = _number(params.get("limit", TRANSCRIPT_WINDOW_LIMIT), "limit", 1, TRANSCRIPT_WINDOW_LIMIT)
                scope = params.keys() & {"turn_id", "anchor_turn_id"}
                if len(scope) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                field, = scope
                selected = _stream_id(params[field], field)
                include_darwin = _boolean(params.get("include_darwin", False), "include_darwin")
                if include_darwin and field != "anchor_turn_id":
                    raise HostError("invalid_params", "Mixed transcript positions need a conversation anchor")
                return self._open_view("transcript window", self._transcript_window(
                    field, selected, limit, include_darwin=include_darwin,
                ))
            case "transcript.window.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("transcript window", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "conversation.usage":
                from wairu.repl.usage_stats import recorded_conversation_usage_json
                from wairu.sessions.turn_usage import read_recorded_conversation_usage

                require_fields(params, ("anchor_turn_id",))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                parent = self._parent(anchor, include_darwin=True)
                report = read_recorded_conversation_usage(self.journal, self.workspace, parent)
                return self._open_view("conversation usage", {
                    "anchor_turn_id": anchor, "usage": recorded_conversation_usage_json(report),
                })
            case "conversation.usage.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("conversation usage", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "conversation.history.list" | "conversation.history.show":
                return self._open_view("conversation history", self._conversation_history(method, params))
            case "conversation.history.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("conversation history", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "goal.queue.read" | "goal.queue.change":
                return self._goal_queue(method, params)
            case "goal.queue.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("goal queue", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "goal.verified.read" | "goal.verified.history" | "goal.verified.change":
                return self._verified_goal(method, params)
            case "goal.verified.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("verified goal", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "goal.verified.run.submit" | "goal.verified.run.status" | "goal.verified.run.withdraw":
                return self._verified_goal_run(method, params)
            case "schedule.list" | "schedule.show" | "schedule.history" | "schedule.notifications" | "schedule.change":
                return self._schedule(method, params)
            case "schedule.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("schedule", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "session.transcript.text" | "conversation.transcript.text":
                conversation = method == "conversation.transcript.text"
                identity, index = ("anchor_turn_id", "position") if conversation else ("turn_id", "seq")
                optional = ("offset", "limit", "include_tool_text")
                require_fields(params, (identity, index), (*optional, "include_darwin") if conversation else optional)
                selected = _stream_id(params[identity], identity)
                coordinate = _number(params[index], index, 1)
                offset = _number(params.get("offset", 0), "offset", 0)
                limit = _number(params.get("limit", TRANSCRIPT_TEXT_LIMIT), "limit", 1, TRANSCRIPT_TEXT_LIMIT)
                tools = _boolean(params.get("include_tool_text", False), "include_tool_text")
                include_darwin = _boolean(params.get("include_darwin", False), "include_darwin")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    turn, seq = text_source(db, self.workspace, selected, coordinate,
                                            conversation=conversation, include_darwin=include_darwin)
                    page = read_text(db, turn, seq, offset, limit, include_tool_text=tools)
                    if include_darwin:
                        page["include_darwin"] = True
                    return {**page, identity: selected, index: coordinate} if conversation else page
            case "turn.receipt":
                from wairu.sessions.tool_inventory_receipts import (
                    ToolReceiptNotFound,
                    ToolReceiptOutputUnavailable,
                    read_tool_receipt,
                )

                conversation = "anchor_turn_id" in params
                identity, index = ("anchor_turn_id", "position") if conversation else ("turn_id", "seq")
                require_fields(params, (identity, index), ("output", "offset", "limit", "include_darwin")
                               if conversation else ("output", "offset", "limit"))
                selected = _stream_id(params[identity], identity)
                coordinate = _number(params[index], index, 1)
                options = _receipt_output_options(params)
                include_darwin = _boolean(params.get("include_darwin", False), "include_darwin")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    turn, seq = text_source(db, self.workspace, selected, coordinate,
                                            conversation=conversation, include_darwin=include_darwin)
                    try:
                        report = read_tool_receipt(self.journal, self.workspace, seq, turn_id=turn, db=db, **options)
                    except ToolReceiptNotFound as exc:
                        raise HostError("not_found", str(exc)) from exc
                    except ToolReceiptOutputUnavailable as exc:
                        raise HostError("unavailable", str(exc)) from exc
                    return {**report, identity: selected, index: coordinate} if conversation else report
            case "session.live" if live_response_supported():
                require_fields(params, optional=("turn_id", "anchor_turn_id", "include_darwin"))
                selectors = [field for field in ("turn_id", "anchor_turn_id") if field in params]
                if len(selectors) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                field, = selectors
                return self._live(
                    _stream_id(params[field], field), conversation=field == "anchor_turn_id",
                    include_darwin=_boolean(params.get("include_darwin", False), "include_darwin"),
                )
            case "turn.submit.target":
                require_fields(params, ("anchor_turn_id",))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                if (target := submission_target(self.journal, self.workspace, anchor)) is None:
                    raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                return target
            case "turn.submit":
                from wairu.sessions.response_schema import ResponseSchema

                require_fields(params, ("anchor_turn_id", "command_id", "at", "text"), ("response_schema", "include_darwin"))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                command = _stream_id(params["command_id"], "command_id")
                at = _number(params["at"], "at", 1)
                mixed = _boolean(params.get("include_darwin", False), "include_darwin")
                text = params["text"]
                try:
                    validate_prompt(text)
                    schema = ResponseSchema(params["response_schema"]) if "response_schema" in params else None
                except ValueError as exc:
                    raise HostError("invalid_params", str(exc)) from exc
                parent = self._parent(anchor, include_darwin=mixed)
                return queue_submission(self.journal, self.workspace, parent, command, at, text,
                                        response_schema=schema, include_darwin=mixed)
            case "turn.submit.status":
                require_fields(params, ("anchor_turn_id", "command_id"), ("include_darwin", "digest"))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                command = _stream_id(params["command_id"], "command_id")
                mixed = _boolean(params.get("include_darwin", False), "include_darwin")
                digest = _digest(params["digest"], "digest") if "digest" in params else None
                parent = self._parent(anchor, include_darwin=mixed)
                result = submission_status(self.journal, self.workspace, parent, command, include_darwin=mixed, digest=digest)
                if result is None:
                    raise HostError("not_found", "Unknown submission in this conversation")
                return result
            case "question.pending" | "question.form.pending":
                require_fields(params, optional=("turn_id", "anchor_turn_id", "include_darwin"))
                fields = [field for field in ("turn_id", "anchor_turn_id") if field in params]
                if len(fields) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                field, = fields
                selected = _stream_id(params[field], field)
                include_darwin = _boolean(params.get("include_darwin", False), "include_darwin")
                if include_darwin and field != "anchor_turn_id":
                    raise HostError("invalid_params", "Mixed question discovery requires a conversation anchor")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    if field == "anchor_turn_id":
                        parent = conversation_parent(db, self.workspace, selected, include_darwin=include_darwin)
                        if parent is None:
                            raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                        active = active_question_turn if include_darwin else pending_interactive_in
                        turn = active(db, self.workspace, parent)
                    else:
                        turn = selected
                    darwin = darwin_question_scope(db, self.workspace, turn, include_headless=field == "turn_id") if turn else None
                    if field == "turn_id" and darwin is None:
                        self._scope_in(db, "coding", turn)
                    question = None
                    if darwin is None or darwin["shared"]:
                        question = question_status(db, self.workspace, turn, darwin=darwin is not None,
                                                   headless=darwin is not None and not darwin["parent"],
                                                   form=method == "question.form.pending")
                    return {"question": question if question and question["state"] in ("pending", "expiring") else None}
            case "turn.cancel.target":
                require_fields(params, optional=("turn_id", "anchor_turn_id"))
                if len(params) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                field, value = next(iter(params.items()))
                selected = _stream_id(value, field)
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    parent = conversation_parent(db, self.workspace, selected)
                    if parent is None:
                        if field != "turn_id":
                            raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                        self._scope_in(db, "coding", selected)
                        return headless_cancel_target(db, self.workspace, selected)
                    turn = pending_interactive_in(db, self.workspace, parent) if field == "anchor_turn_id" else selected
                    return cancel_target(db, self.workspace, turn)
            case "turn.cancel" | "turn.cancel.status":
                is_write = method == "turn.cancel"
                require_fields(params, ("turn_id", "command_id", "at") if is_write else ("turn_id", "command_id"))
                turn = _stream_id(params["turn_id"], "turn_id")
                command = _stream_id(params["command_id"], "command_id")
                headless = not self._scope("coding", turn)["parent"]
                if is_write:
                    args = self.journal, self.workspace, turn, command, _number(params["at"], "at", 1)
                    receipt = asyncio.run(cancel_headless_turn(*args)) if headless else queue_cancel(*args)
                else:
                    with self.journal.transaction() as db:
                        db.execute("BEGIN")
                        receipt = cancel_status(db, self.workspace, turn, command)
                if receipt is None:
                    raise HostError("not_found", "Unknown cancellation for this turn")
                return {**receipt, "headless": True} if headless else receipt
            case "turn.pause.target" | "turn.pause.status" | "turn.pause":
                extra = () if method.endswith(".target") else ("command_id",) if method.endswith(".status") else ("command_id", "at")
                require_fields(params, ("turn_id", *extra))
                turn = _stream_id(params["turn_id"], "turn_id")
                command = _stream_id(params["command_id"], "command_id") if "command_id" in params else None
                with self.journal.transaction() as db:
                    category = db.execute(
                        "SELECT category FROM streams WHERE workspace=? AND id=? AND category IN ('coding',?,?)",
                        (self.workspace, turn, *DARWIN_PAUSE_CATEGORIES),
                    ).fetchone()
                if category is None:
                    raise HostError("not_found", "Unknown recorded turn in this workspace")
                if method == "turn.pause":
                    args = (self.journal, self.workspace, turn, command, _number(params["at"], "at", 1))
                    if category["category"] in DARWIN_PAUSE_CATEGORIES:
                        return pause_darwin_turn(*args)
                    return asyncio.run(pause_headless_turn(*args))
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    if method == "turn.pause.target":
                        return pause_target(db, self.workspace, turn)
                    receipt = pause_receipt_in(db, self.workspace, turn, command_id=command)
                if receipt is None:
                    raise HostError("not_found", "Unknown pause for this turn")
                return receipt
            case "turn.steer" | "turn.steer.status" | "turn.steer.receipt":
                is_write = method == "turn.steer"
                exact = method == "turn.steer.receipt"
                fields = ("turn_id", "command_id")
                require_fields(params, (*fields, "at", "text" if is_write else "text_sha256") if is_write or exact else fields)
                turn = _stream_id(params["turn_id"], "turn_id")
                command = _stream_id(params["command_id"], "command_id")
                at = _number(params["at"], "at", 1) if is_write or exact else None
                digest = _digest(params["text_sha256"], "text_sha256") if exact else None
                with self.journal.transaction() as db:
                    target = db.execute(
                        "SELECT parent,category FROM streams WHERE workspace=? AND id=? AND category IN ('coding','darwin-interactive')",
                        (self.workspace, turn),
                    ).fetchone()
                    if target is None:
                        raise HostError("not_found", "Unknown recorded turn in this workspace")
                    headless = target["category"] == "coding" and not target["parent"]
                if is_write:
                    try:
                        validate_steer_text(params["text"])
                    except ValueError as exc:
                        raise HostError("invalid_params", str(exc)) from exc
                    return queue_steering(self.journal, self.workspace, turn, command, at, params["text"], headless=headless)
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    receipt = steering_status(db, self.workspace, turn, command, at=at, text_sha256=digest)
                if receipt is None:
                    raise HostError("not_found", "Unknown steering command for this turn")
                return receipt
            case "turn.provider_retry.inspect":
                require_fields(params, ("turn_id",))
                from wairu.sessions.turn_recovery import read_turn_recovery

                turn = _stream_id(params["turn_id"], "turn_id")
                if self._is_interactive_darwin(turn):
                    from wairu.sessions.darwin_retry import inspect_darwin_provider_retry

                    return inspect_darwin_provider_retry(self.journal, self.workspace, turn)
                parent = self._scope("coding", turn)["parent"]
                return read_turn_recovery(self.journal, self.workspace, turn, parent=parent)
            case "turn.provider_retry.authorize" | "turn.provider_retry.receipt":
                require_fields(params, ("turn_id", "at"), optional=("http_read_timeout",))
                at = _number(params["at"], "at", 1)
                turn_id = _stream_id(params["turn_id"], "turn_id")
                seconds = (_number(params["http_read_timeout"], "http_read_timeout", 1, 2**31 - 1)
                           if "http_read_timeout" in params else None)
                darwin = self._is_interactive_darwin(turn_id)
                if method.endswith(".receipt"):
                    if darwin:
                        from wairu.sessions.darwin_retry import read_darwin_provider_retry

                        receipt = read_darwin_provider_retry(self.journal, self.workspace, turn_id, at) if seconds is None else None
                    else:
                        receipt = self._turn(turn_id).provider_retry_receipt(at, http_read_timeout=seconds)
                    if receipt is None:
                        raise HostError("not_found", "No matching provider resend authorization")
                    return {"turn_id": turn_id, **receipt}
                if darwin:
                    from wairu.sessions.darwin_retry import authorize_darwin_provider_retry

                    if seconds is not None:
                        raise HostError("invalid_params", "A Darwin resend uses the saved provider configuration")
                    return authorize_darwin_provider_retry(self.journal, self.workspace, turn_id, at)
                turn = self._turn(turn_id)
                if seconds is not None:
                    from wairu.sessions.turn_recovery import authorize_retry_read_timeout

                    try:
                        receipt = asyncio.run(authorize_retry_read_timeout(turn, at, seconds, self.config_path))
                    except (CoordinatorBusy, JournalConflict):
                        raise
                    except ValueError as exc:
                        raise HostError("rejected", str(exc)) from exc
                    return {"turn_id": turn.id, **receipt}
                return {"turn_id": turn.id, **turn.authorize_provider_retry(at)}
            case "turn.archive.inspect":
                require_fields(params, optional=("turn_id", "anchor_turn_id"))
                if len(params) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                if "turn_id" in params:
                    turn_id = params["turn_id"]
                else:
                    parent = self._parent(_stream_id(params["anchor_turn_id"], "anchor_turn_id"))
                    with self.journal.transaction() as db:
                        turn_id = pending_interactive_in(db, self.workspace, parent)
                    if turn_id is None:
                        return {"archive": None}
                return {"archive": inspect_archive(self._turn(turn_id))}
            case "turn.archive":
                require_fields(params, ("turn_id", "at"))
                at = _number(params["at"], "at", 1)
                turn = self._turn(params["turn_id"])
                try:
                    asyncio.run(archive_turn(turn, at, self.config_path))
                except (CoordinatorBusy, JournalConflict):
                    raise
                except ValueError as exc:
                    raise HostError("rejected", "Use the original Wairu profile and verify its stored pre-turn history before archiving") from exc
                return {"archive": inspect_archive(turn)}
            case "conversation.approvals":
                require_fields(params, ("anchor_turn_id",))
                anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
                return self._open_view("coding", self._mixed_approvals(anchor))
            case "interaction.read":
                require_fields(params, ("turn_id", "request_id"))
                return self._interaction(params["turn_id"], params["request_id"])
            case "interaction.decide":
                require_fields(params, ("turn_id", "request_id", "at", "approved", "arguments_sha256"), ("denial_reason",))
                return self._decide(params)
            case "darwin.turn.follow":
                from wairu.host.darwin_feed import DarwinFeed

                require_fields(params, ("turn_id",), ("after", "limit", "through"))
                turn_id = _stream_id(params["turn_id"], "turn_id")
                after = _number(params.get("after", 0), "after", 0)
                limit = _number(params.get("limit", 32), "limit", 1, 32)
                through = _number(params["through"], "through", after) if "through" in params else None
                if self._darwin_feed is None:
                    self._darwin_feed = DarwinFeed(self.journal, self.workspace)
                return self._darwin_feed.read(turn_id, after=after, limit=limit, through=through)
            case "darwin.response":
                from wairu.host.darwin_feed import structured_response_view

                require_fields(params, ("turn_id", "seq"))
                turn = _stream_id(params["turn_id"], "turn_id")
                seq = _number(params["seq"], "seq", 1)
                return self._open_view("darwin response", structured_response_view(self.journal, self.workspace, turn, seq))
            case "darwin.response.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("darwin response", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "darwin.review.read" | "darwin.review.decide":
                from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING
                from wairu.sessions.darwin_shared_review import decide_shared_review, read_shared_review

                write = method.endswith(".decide")
                require_fields(params, ("turn_id", "review_id", "approved") if write else ("turn_id",),
                               () if write else ("review_id",))
                turn_id = _stream_id(params["turn_id"], "turn_id")
                self._scope(INTERACTIVE_DARWIN_RECORDING, turn_id)
                if not write:
                    review_id = _digest(params["review_id"], "review_id") if "review_id" in params else None
                    return read_shared_review(self.journal, self.workspace, turn_id, review_id=review_id)
                return decide_shared_review(self.journal, self.workspace, turn_id,
                                            _digest(params["review_id"], "review_id"),
                                            _boolean(params["approved"], "approved"))
            case "question.read" | "question.answer" | "question.form.read" | "question.form.answer":
                write = method.endswith(".answer")
                form = method.startswith("question.form.")
                require_fields(params, ("turn_id", "question_id", "at", "command_id", "answer") if write
                               else ("turn_id", "question_id"))
                turn = _stream_id(params["turn_id"], "turn_id")
                question_id = _digest(params["question_id"], "question_id")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    darwin = darwin_question_scope(db, self.workspace, turn, include_headless=True)
                    if darwin is not None and not darwin["shared"]:
                        raise HostError("not_found", "No such shared question")
                if write:
                    parent = darwin["parent"] if darwin is not None else self._scope("coding", turn)["parent"]
                    at = _number(params["at"], "at", 1)
                    command_id = _stream_id(params["command_id"], "command_id")
                    return resolve_question(
                        self.journal, self.workspace, turn, parent, question_id, at,
                        command_id=command_id, answer=params["answer"], form=form, headless=not parent, darwin=darwin is not None,
                    )
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    self._scope_in(db, darwin["category"] if darwin is not None else "coding", turn)
                    question = question_status(db, self.workspace, turn, question_id, form=form, darwin=darwin is not None,
                                               headless=darwin is not None and not darwin["parent"])
                if question is None:
                    raise HostError("not_found", "No such recorded question")
                return question
            case "question.background.list" | "question.background.page":
                paged = method.endswith(".page")
                selection = ("turn_id", "anchor_turn_id")
                require_fields(params, optional=selection + (("after", "through", "limit") if paged else ()))
                fields = [field for field in selection if field in params]
                if len(fields) != 1:
                    raise HostError("invalid_params", "Supply a turn ID or a conversation anchor")
                field = fields[0]
                anchor = _stream_id(params[field], field)
                if paged:
                    options = {
                        "after": _number(params.get("after", 0), "after", 0),
                        "through": _number(params["through"], "through", 0) if "through" in params else None,
                        "limit": _number(params.get("limit", MAX_VISIBLE_QUESTIONS), "limit", 1, MAX_VISIBLE_QUESTIONS),
                    }
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    parent = conversation_parent(db, self.workspace, anchor, include_darwin=True)
                    if parent is None:
                        if field == "turn_id":
                            self._scope_in(db, "coding", anchor)
                            if paged:
                                return background_offer_page(db, self.workspace, None, anchor, None, **options)
                            return {"questions": [], "has_more": False}
                        raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                    turn = anchor if field == "turn_id" else None
                    active = active_question_turn(db, self.workspace, parent)
                    foreground = active if not turn or turn == active else None
                    if paged:
                        return background_offer_page(db, self.workspace, parent, turn, foreground, shared_only=True, **options)
                    return background_offers(db, self.workspace, parent, turn, foreground, shared_only=True)
            case "question.background.read" | "question.background.answer" | "question.background.withdraw":
                write = method != "question.background.read"
                answer = method == "question.background.answer"
                require_fields(params, ("turn_id", "question_id") + (("at", "command_id") if write else ())
                               + (("answer",) if answer else ()))
                turn = _stream_id(params["turn_id"], "turn_id")
                question_id = _digest(params["question_id"], "question_id")
                with self.journal.transaction() as db:
                    db.execute("BEGIN")
                    darwin = darwin_question_scope(db, self.workspace, turn)
                    if darwin is not None and not darwin["shared"]:
                        raise HostError("not_found", "No such shared background question")
                    parent = darwin["parent"] if darwin is not None else conversation_parent(db, self.workspace, turn)
                    if not write:
                        self._scope_in(db, "darwin-interactive" if darwin is not None else "coding", turn)
                        question = background_status(db, self.workspace, turn, question_id)
                if write:
                    if parent is None:
                        raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                    args = (self.journal, self.workspace, parent, turn, question_id, _number(params["at"], "at", 1),
                            _stream_id(params["command_id"], "command_id"))
                    if answer:
                        return answer_background_question(*args, params["answer"])
                    return withdraw_background_question(*args)
                if question is None:
                    raise HostError("not_found", "No such background question")
                return question
            case "swarm.tree":
                require_fields(params, ("batch_id",), ("before",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                before = _number(params["before"], "before", 1) if "before" in params else None
                return inspect_swarm_tree(self.journal, self.workspace, batch, before=before)
            case "swarm.timeline":
                require_fields(params, ("batch_id",), ("member",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                member = _number(params["member"], "member", 1, 128) if "member" in params else None
                return self._open_view("swarm timeline", inspect_swarm_timeline(self.journal, self.workspace, batch, member))
            case "swarm.timeline.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("swarm timeline", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "swarm.lineage":
                from wairu.sessions.swarm_continuations import member_ref

                require_fields(params, ("worker_id",))
                worker = params["worker_id"]
                batch, _ = member_ref(worker)
                self._scope("swarm", batch)
                return self._open_view("swarm lineage",
                                       inspect_swarm_lineage(self.journal, self.workspace, worker))
            case "swarm.lineage.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("swarm lineage", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "swarm.recovery":
                from wairu.sessions.swarm_recovery_view import read_swarm_recovery

                require_fields(params, ("batch_id",), ("members",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                members = params.get("members", [])
                if not isinstance(members, list) or len(members) > 128 \
                        or any(type(member) is not int or not 1 <= member <= 128 for member in members):
                    raise HostError("invalid_params", "members must be worker ordinals")
                return self._open_view("swarm recovery", read_swarm_recovery(self.journal, self.workspace, batch, members))
            case "swarm.recovery.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("swarm recovery", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "swarm.receipt":
                from wairu.sessions.swarm_timeline import read_swarm_tool_receipt
                from wairu.sessions.tool_inventory_receipts import ToolReceiptNotFound

                require_fields(params, ("batch_id", "turn_id", "seq"), ("output", "offset", "limit"))
                batch = _stream_id(params["batch_id"], "batch_id")
                turn = _stream_id(params["turn_id"], "turn_id")
                seq = _number(params["seq"], "seq", 1)
                options = _receipt_output_options(params)
                try:
                    return read_swarm_tool_receipt(self.journal, self.workspace, batch, turn, seq, **options)
                except ToolReceiptNotFound as exc:
                    raise HostError("not_found", str(exc)) from exc
            case "swarm.timeline.inbox":
                require_fields(params, ("batch_id", "member", "turn_id", "at", "receipt", "expected"),
                               ("handoff", "prefix_position"))
                if "handoff" in params and "prefix_position" in params:
                    raise HostError("invalid_params", "Select either a handoff or a copied prefix position")
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                address = dict(
                    member=_number(params["member"], "member", 1, 128),
                    turn_id=_stream_id(params["turn_id"], "turn_id"), at=_number(params["at"], "at", 1),
                    receipt=_number(params["receipt"], "receipt", 1),
                    expected=_digest(params["expected"], "expected"),
                )
                if "handoff" in params:
                    address["handoff"] = _number(params["handoff"], "handoff", 1)
                if "prefix_position" in params:
                    address["prefix_position"] = _number(params["prefix_position"], "prefix_position", 1)
                try:
                    return read_timeline_inbox(self.journal, self.workspace, batch, **address)
                except ValueError as exc:
                    raise HostError("conflict", str(exc)) from exc
            case "swarm.view":
                require_fields(params, ("batch_id",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                return self._open_view("swarm", project_swarm_view(
                    batch, read_swarm_roster(self.journal, self.workspace, batch, include_result_sequences=True),
                ))
            case "swarm.result.page":
                require_fields(params, ("batch_id", "member", "generation", "receipt", "page"))
                batch = _stream_id(params["batch_id"], "batch_id")
                ref = WorkerResultRef(batch, _number(params["member"], "member", 1, 128),
                                      _number(params["generation"], "generation", 1),
                                      _number(params["receipt"], "receipt", 1))
                page = _number(params["page"], "page", 1)
                self._scope("swarm", batch)
                return read_worker_result_page(self.journal, self.workspace, ref, page).record()
            case "swarm.member.live" if live_response_supported():
                require_fields(params, ("batch_id", "member", "generation"))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                return read_swarm_live(
                    self.journal, self.workspace, batch, _number(params["member"], "member", 1, 128),
                    generation=_number(params["generation"], "generation", 1),
                )
            case "swarm.diff":
                require_fields(params, ("batch_id", "member", "generation", "receipt", "page"), ("operation",))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                return self._open_view("swarm diff", read_swarm_diff(
                    self.journal, self.workspace, batch, _number(params["member"], "member", 1, 128),
                    generation=_number(params["generation"], "generation", 1),
                    receipt=_number(params["receipt"], "receipt", 1),
                    operation=_number(params["operation"], "operation", 1) if "operation" in params else None,
                    page=_number(params["page"], "page", 1),
                ))
            case "swarm.diff.page":
                require_fields(params, ("snapshot_id", "offset"))
                return self._view_page("swarm diff", _stream_id(params["snapshot_id"], "snapshot_id"),
                                       _number(params["offset"], "offset", 1))
            case "swarm.usage":
                require_fields(params, ("batch_id",), (
                    "member", "generation", "details", "include_phases", "include_client_timing", "include_stream_drain",
                    "include_budget_admission", "tree",
                ))
                batch = _stream_id(params["batch_id"], "batch_id")
                self._scope("swarm", batch)
                member = _number(params["member"], "member", 1, 128) if "member" in params else None
                generation = _number(params["generation"], "generation", 1) if "generation" in params else None
                details = _boolean(params.get("details", False), "details")
                tree = _boolean(params.get("tree", False), "tree")
                include_phases = _boolean(params.get("include_phases", False), "include_phases")
                include_client_timing = _boolean(params.get("include_client_timing", False), "include_client_timing")
                include_stream_drain = _boolean(params.get("include_stream_drain", False), "include_stream_drain")
                include_budget_admission = _boolean(params.get("include_budget_admission", False), "include_budget_admission")
                report = read_swarm_usage(
                    self.journal, self.workspace, batch, member=member, generation=generation, details=details, tree=tree,
                )
                for request in report.get("provider_requests", ()):
                    for route in request["routes"]:
                        trim_provider_timing(route, include_phases=include_phases, include_client_timing=include_client_timing,
                                             include_stream_drain=include_stream_drain,
                                             include_budget_admission=include_budget_admission)
                return self._open_view("swarm usage", report)
            case "swarm.usage.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("swarm usage", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case ("swarm.board.view" | "swarm.board.history" | "swarm.board.timeline" | "swarm.board.decide" | "swarm.board.assign"
                  | "swarm.board.proposals" | "swarm.board.proposal" | "swarm.board.decide_proposal" | "swarm.board.evidence"):
                return self._swarm_board(method.rpartition(".")[2], params)
            case "swarm.board.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                return self._view_page("swarm board", snapshot, _number(params["offset"], "offset", 0, MAX_VIEW_BYTES))
            case "swarm.view.page" | "workflow.view.page":
                require_fields(params, ("snapshot_id", "offset"))
                snapshot = _stream_id(params["snapshot_id"], "snapshot_id")
                offset = _number(params["offset"], "offset", 0, MAX_VIEW_BYTES)
                return self._view_page(method.split(".")[0], snapshot, offset)
            case "swarm.stop":
                require_fields(params, ("batch_id", "member", "generation"))
                batch = _stream_id(params["batch_id"], "batch_id")
                member = _number(params["member"], "member", 1)
                generation = _number(params["generation"], "generation", 1)
                self._scope("swarm", batch)
                return request_member_stop(self.journal, self.workspace, batch, member, generation)
            case "swarm.stop.members":
                require_fields(params, ("batch_id", "generation", "members"))
                batch = _stream_id(params["batch_id"], "batch_id")
                generation = _number(params["generation"], "generation", 1)
                members = params["members"]
                if members is not None:
                    if not isinstance(members, list) or not 1 <= len(members) <= 128:
                        raise ValueError("Choose up to 128 member ordinals")
                    members = [_number(member, "member", 1, 128) for member in members]
                self._scope("swarm", batch)
                return request_members_stop(self.journal, self.workspace, batch, generation, members)
            case "swarm.dispatch.set":
                require_fields(params, ("batch_id", "generation", "pause"))
                batch = _stream_id(params["batch_id"], "batch_id")
                generation = _number(params["generation"], "generation", 1)
                pause = _boolean(params["pause"], "pause")
                self._scope("swarm", batch)
                return set_dispatch_hold(self.journal, self.workspace, batch, generation, pause=pause)
            case "swarm.retry":
                require_fields(params, ("batch_id", "generation", "at", "members", "retry_unknown", "request_id"),
                               ("turn_id",))
                return self._retry(params)
            case "swarm.retry.status":
                require_fields(params, ("batch_id", "request_id"))
                batch = _stream_id(params["batch_id"], "batch_id")
                request_id = _stream_id(params["request_id"], "request_id")
                parent = self._scope("swarm", batch)["parent"]
                receipt = read_retry(self.journal, self.workspace, parent, request_id)
                if receipt["batch"] != batch:
                    raise HostError("not_found", "Unknown retry for this swarm")
                return receipt
            case "swarm.address":
                require_fields(params, ("worker_id",), ("batch_id",))
                worker = params["worker_id"]
                parent = self._worker_parent(worker, params)
                return inspect_worker_address(self.journal, self.workspace, parent, worker)
            case "swarm.steer" | "swarm.wake":
                require_fields(params, ("worker_id", "target", "generation", "message_id", "text"), ("batch_id",))
                return self._message(params, wake=method == "swarm.wake")
            case "swarm.steer.member":
                require_fields(params, ("batch_id", "member", "generation", "message_id", "text"))
                batch = _stream_id(params["batch_id"], "batch_id")
                member = _number(params["member"], "member", 1, 128)
                generation = _number(params["generation"], "generation", 1)
                message, text = self._instruction(params)
                parent = self._scope("swarm", batch)["parent"]
                return submit_message(self.journal, self.workspace, parent, batch, member, generation, message, text)
            case "swarm.steer.withdraw":
                require_fields(params, ("batch_id", "member", "generation", "sequence"))
                batch = _stream_id(params["batch_id"], "batch_id")
                member = _number(params["member"], "member", 1, 128)
                generation = _number(params["generation"], "generation", 1, _MAX_CURSOR)
                sequence = _number(params["sequence"], "sequence", 1, _MAX_CURSOR)
                parent = self._scope("swarm", batch)["parent"]
                return withdraw_message(self.journal, self.workspace, parent, batch, member, generation, sequence)
            case "swarm.broadcast" | "swarm.broadcast.status":
                is_write = method == "swarm.broadcast"
                require_fields(params, ("batch_id", "broadcast_id", "generation", "text") if is_write else
                               ("batch_id", "broadcast_id"))
                batch = _stream_id(params["batch_id"], "batch_id")
                parent = self._scope("swarm", batch)["parent"]
                broadcast = params["broadcast_id"]
                try:
                    validate_message_id(broadcast)
                    if is_write:
                        validate_message_text(params["text"])
                except ValueError as exc:
                    raise HostError("invalid_params", str(exc)) from exc
                if is_write:
                    generation = _number(params["generation"], "generation", 1)
                    return broadcast_message(self.journal, self.workspace, parent, batch, generation, broadcast, params["text"])
                return read_broadcast(self.journal, self.workspace, parent, batch, broadcast)
            case "swarm.peers.revoke":
                require_fields(params, ("batch_id", "generation"))
                batch = _stream_id(params["batch_id"], "batch_id")
                generation = _number(params["generation"], "generation", 1)
                parent = self._scope("swarm", batch)["parent"]
                return revoke_peers(self.journal, self.workspace, parent, batch, generation)
            case "swarm.peer_group.revoke" | "swarm.peer_wake.revoke":
                grant_required = ("grant",) if method == "swarm.peer_wake.revoke" else ()
                require_fields(params, ("batch_id", "group", *grant_required))
                batch = _stream_id(params["batch_id"], "batch_id")
                group = _stream_id(params["group"], "group")
                parent = self._peer_group_of(batch, group)
                if grant_required:
                    grant = _stream_id(params["grant"], "grant")
                    return revoke_peer_wake(self.journal, self.workspace, parent, group, grant)
                return revoke_peer_group(self.journal, self.workspace, parent, group)
            case "swarm.steer.status":
                require_fields(params, ("worker_id", "message_id"))
                worker, message = params["worker_id"], params["message_id"]
                parent = self._scope("swarm", _member_batch(worker))["parent"]
                receipt = read_worker_message(self.journal, self.workspace, parent, worker, message)
                return {key: value for key, value in receipt.items() if key != "text"}
            case "swarm.steer.history":
                require_fields(params, ("batch_id", "worker_id"), ("before",))
                worker = params["worker_id"]
                parent = self._worker_parent(worker, params)
                before = _number(params["before"], "before", 1, _MAX_CURSOR) if "before" in params else None
                return read_worker_messages(self.journal, self.workspace, parent, worker, before=before)
            case "swarm.wake.status":
                require_fields(params, ("worker_id", "request_id"))
                worker = params["worker_id"]
                request_id = _stream_id(params["request_id"], "request_id")
                parent = self._scope("swarm", _member_batch(worker))["parent"]
                receipt = read_wake(self.journal, self.workspace, parent, request_id)
                if receipt["worker_id"] != worker:
                    raise HostError("not_found", "Unknown wake for this worker")
                return receipt
            case "swarm.wake.history":
                require_fields(params, ("batch_id",), ("before",))
                batch = _stream_id(params["batch_id"], "batch_id")
                before = _number(params["before"], "before", 1) if "before" in params else None
                return read_batch_wakes(self.journal, self.workspace, batch, before=before)
            case "swarm.reads" | "swarm.read.evidence":
                detail = method == "swarm.read.evidence"
                require_fields(params, ("batch_id", "member", "read_id") if detail else ("batch_id", "member"),
                               () if detail else ("before",))
                batch = _stream_id(params["batch_id"], "batch_id")
                member = _number(params["member"], "member", 1, 128)
                if detail:
                    return inspect_read_evidence(self.journal, self.workspace, batch, params["read_id"], member=member)
                before = _number(params["before"], "before", 1) if "before" in params else None
                return inspect_read_page(self.journal, self.workspace, batch, member=member, before=before)
            case "swarm.peer_authority.preview":
                require_fields(params, ("batch_id", "request"))
                batch = _stream_id(params["batch_id"], "batch_id")
                return preview_peer_authority(self.journal, self.workspace, batch, params["request"])
            case "swarm.peer_authority.candidates":
                require_fields(params, ("batch_id",), ("after", "exclude"))
                batch = _stream_id(params["batch_id"], "batch_id")
                return peer_candidates(self.journal, self.workspace, batch,
                                       after=params.get("after"), exclude=params.get("exclude"))
            case "swarm.peer_authority.apply" | "swarm.peer_authority.receipt":
                require_fields(params, ("batch_id", "request", "expected", "command_id"))
                batch = _stream_id(params["batch_id"], "batch_id")
                expected = _digest(params["expected"], "expected")
                command_id = _stream_id(params["command_id"], "command_id")
                if method == "swarm.peer_authority.receipt":
                    return {"receipt": read_peer_authority_receipt(
                        self.journal, self.workspace, batch, params["request"], expected, command_id,
                    )}
                return apply_peer_authority(self.journal, self.workspace, batch, params["request"], expected, command_id)
            case "artifact.catalogs":
                from wairu.sessions.produced_artifacts import PRODUCED_KINDS, produced_catalog_page

                require_fields(params, optional=("kind", "before"))
                kind = params.get("kind")
                if "kind" in params and kind not in PRODUCED_KINDS:
                    raise HostError("invalid_params", "Choose decision, media, or research")
                before = _number(params["before"], "before", 1) if "before" in params else None
                return produced_catalog_page(self.journal, self.workspace, kind=kind, before=before)
            case "artifact.list" | "artifact.open" | "artifact.find" | "artifact.transfer":
                return self._artifact(method, params)
            case "artifact.transfer.page":
                return self._artifact_transfer_page(params)
            case "job.list" | "job.read" | "job.completions" | "job.review-completions" | "job.stop" | "job.detach":
                return self._job(method, params)
            case "workflow.list":
                from wairu.sessions.workflow_views import workflow_catalog

                require_fields(params, optional=("limit",))
                limit = _number(params.get("limit", 50), "limit", 1, 100)
                return {"streams": workflow_catalog(self.journal, self.workspace, limit)}
            case "workflow.view" | "workflow.approval.read" | "workflow.approval.status" | "workflow.approval.decide" | "workflow.timeline":
                return self._workflow(method, params)
        raise HostError("unknown_method", "The negotiated host does not provide that method")

    def _scope(self, category, stream):
        with self.journal.transaction() as db:
            return self._scope_in(db, category, stream)

    def _is_interactive_darwin(self, turn):
        with self.journal.transaction() as db:
            return db.execute("SELECT 1 FROM streams WHERE workspace=? AND category='darwin-interactive' AND id=?",
                              (self.workspace, turn)).fetchone() is not None

    def _swarm_board(self, action, params):
        from wairu.sessions.swarm_task_proposals import decide_proposal, list_proposals, read_proposal
        from wairu.sessions.swarm_task_views import task_history, task_worker_timeline
        from wairu.sessions.swarm_tasks import assign_task, read_board, task_evidence, update_task

        extra, optional = {
            "view": ((), ("if_at",)), "history": (("task_id",), ("before", "through")),
            "timeline": (("task_id", "sequence"), ()),
            "evidence": (("task_id", "revision"), ()),
            "decide": (("task_id", "revision", "action", "reason"), ("evidence_sha256",)),
            "assign": (("task_id", "revision", "worker_id"), ()),
            "proposals": ((), ()), "proposal": (("proposal_id",), ()),
            "decide_proposal": (("proposal_id", "digest", "action", "reason"), ()),
        }[action]
        require_fields(params, ("board_id", "parent", *extra), optional)
        parent = params["parent"]
        if not isinstance(parent, str) or not parent.strip():
            raise HostError("invalid_params", "Supply the recorded parent conversation ID")
        scope = self.journal, self.workspace, parent, _stream_id(params["board_id"], "board_id")
        key = params.get("task_id")
        if "task_id" in extra and (not isinstance(key, str) or not 1 <= len(key) <= 64):
            raise HostError("invalid_params", "Supply the recorded task ID")
        if action == "view":
            revision = _number(params["if_at"], "if_at", 1) if "if_at" in params else None
            result = read_board(*scope, if_at=revision)
        elif action == "history":
            cursor = {name: _number(params[name], name, 1) for name in optional if name in params}
            result = task_history(*scope, key, **cursor)
        elif action == "timeline":
            result = task_worker_timeline(*scope, key, _number(params["sequence"], "sequence", 1))
        elif action == "evidence":
            result = task_evidence(*scope, key, _number(params["revision"], "revision", 1))
        elif action == "proposals":
            result = list_proposals(*scope)
        elif action == "proposal":
            result = read_proposal(*scope, _stream_id(params["proposal_id"], "proposal_id"))
        elif action == "decide_proposal":
            decision = decide_proposal(*scope, _stream_id(params["proposal_id"], "proposal_id"),
                                       _digest(params["digest"], "digest"), params["action"], params["reason"])
            return {field: decision[field] for field in ("id", "digest", "state", "at", "reason", "published") if field in decision}
        elif action == "assign":
            return assign_task(*scope, key, _number(params["revision"], "revision", 1), params["worker_id"])
        else:
            if params["action"] not in ("accept", "return", "release"):
                raise HostError("invalid_params", "Choose accept, return or release")
            evidence = _digest(params["evidence_sha256"], "evidence_sha256") if "evidence_sha256" in params else None
            return update_task(*scope, key, _number(params["revision"], "revision", 1), params["action"],
                               reason=params["reason"], evidence_sha256=evidence)
        return self._open_view("swarm board", result)

    def _parent(self, anchor, *, include_darwin=False):
        with self.journal.transaction() as db:
            parent = conversation_parent(db, self.workspace, anchor, include_darwin=include_darwin)
        if parent is None:
            raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
        return parent

    def _goal_queue(self, method, params):
        if method == "goal.queue.read":
            require_fields(params, ("anchor_turn_id",))
        else:
            require_fields(params, ("anchor_turn_id", "at", "action"), ("identifier", "value"))
        anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
        store = ConversationGoal(self.journal, self.workspace, self._parent(anchor, include_darwin=True))
        if method == "goal.queue.read":
            view = store.queue_view()
        else:
            action = params["action"]
            extra = {"add": {"value"}, "start": set(), "withdraw": set(), "remove": {"identifier"},
                     "edit": {"identifier", "value"}, "move": {"identifier", "value"}}
            if not isinstance(action, str) or action not in extra or params.keys() - {"anchor_turn_id", "at", "action"} != extra[action]:
                raise HostError("invalid_params", "Supply the fields for a supported goal queue operation")
            identifier, value = params.get("identifier"), params.get("value")
            if "identifier" in extra[action] and (not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{1,32}", identifier)):
                raise HostError("invalid_params", "Choose one queued goal ID")
            if "value" in extra[action] and not isinstance(value, str):
                raise HostError("invalid_params", "Goal values must be text")
            at = _number(params["at"], "at", 0)
            try:
                view = store.change_attached(action, identifier, value, at=at)
            except (JournalConflict, CoordinatorBusy):
                raise
            except ValueError as exc:
                raise HostError("rejected", str(exc)) from exc
        return self._open_view("goal queue", {"anchor_turn_id": anchor, **view})

    def _verified_goal(self, method, params):
        from wairu.sessions.verified_goals import (
            VERIFIED_CHANGE_FIELDS, change_verified_goal, goal_view, verified_goal_command,
        )

        action = method.rsplit(".", 1)[-1]
        if action == "read":
            require_fields(params, ("anchor_turn_id",))
        elif action == "history":
            require_fields(params, ("anchor_turn_id",), ("after",))
        else:
            required = ("anchor_turn_id", "action", "at")
            change = params.get("action")
            if not isinstance(change, str) or change not in VERIFIED_CHANGE_FIELDS:
                raise HostError("invalid_params", "Choose a verified goal change")
            require_fields(params, required + VERIFIED_CHANGE_FIELDS[change])
            at = _number(params["at"], "at", 0 if change == "track" else 1)
            values = [params[key] for key in VERIFIED_CHANGE_FIELDS[change]]
            if change == "track":
                values = [_stream_id(values[0], "assignment"), _number(values[1], "plan_revision", 1),
                          _digest(values[2], "digest")]
            elif any(not isinstance(value, str) or not value.strip() for value in values):
                raise HostError("invalid_params", "Verified goal arguments must be nonempty text")
        anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
        scope = self.journal, self.workspace, self._parent(anchor, include_darwin=action != "change")
        try:
            if action == "change":
                result = goal_view(change_verified_goal(*scope, change, at, *values))
            elif action == "history":
                after = _number(params.get("after", 0), "after", 0, 10**18 - 1)
                result = verified_goal_command(*scope, f"history {after}" if after else "history")
            else:
                result = verified_goal_command(*scope, "status")
        except (JournalConflict, CoordinatorBusy, HostError):
            raise
        except ValueError as exc:
            raise HostError("rejected", str(exc)) from exc
        return self._open_view("verified goal", {"anchor_turn_id": anchor, "view": result})

    def _verified_goal_run(self, method, params):
        from wairu.sessions.goal_rounds import MAX_DEADLINE_SECONDS, MAX_ROUNDS
        from wairu.sessions.goal_run_requests import goal_run_status, queue_goal_run, withdraw_goal_run

        action = method.rsplit(".", 1)[-1]
        required = ("anchor_turn_id", "command_id")
        if action == "submit":
            require_fields(params, required + ("at",),
                           ("limit", "route", "budget", "verify_rounds", "fresh_rounds", "deadline_seconds"))
        elif action == "withdraw":
            require_fields(params, required)
        else:
            require_fields(params, ("anchor_turn_id",), ("command_id",))
        anchor = _stream_id(params["anchor_turn_id"], "anchor_turn_id")
        command = _stream_id(params["command_id"], "command_id") if "command_id" in params else None
        scope = self.journal, self.workspace, self._parent(anchor, include_darwin=action == "status")
        if action == "status":
            receipt = goal_run_status(*scope, command)
            if receipt is None and command is not None:
                raise HostError("not_found", "Unknown run request in this conversation")
        elif action == "withdraw":
            receipt = withdraw_goal_run(*scope, command)
        else:
            options = dict.fromkeys(("limit", "route", "budget", "deadline_seconds"))
            for field, maximum in (("limit", MAX_ROUNDS), ("deadline_seconds", MAX_DEADLINE_SECONDS)):
                if field in params:
                    options[field] = _number(params[field], field, 1, maximum)
            for field in ("verify_rounds", "fresh_rounds"):
                options[field] = _boolean(params.get(field, False), field)
            if "route" in params:
                route = params["route"]
                if not isinstance(route, str) or not 1 <= len(route) <= 512 or not route.isprintable():
                    raise HostError("invalid_params", "Choose a configured goal worker route")
                options["route"] = route
            if "budget" in params:
                options["budget"] = _stream_id(params["budget"], "budget")
            try:
                receipt = queue_goal_run(*scope, command, _number(params["at"], "at", 1), options)
            except (JournalConflict, CoordinatorBusy, HostError):
                raise
            except ValueError as exc:
                raise HostError("rejected", str(exc)) from exc
        return {"anchor_turn_id": anchor, "request": receipt}

    def _schedule(self, method, params):
        from wairu.sessions.schedule_access import ScheduleAccess, UnknownSchedule
        from wairu.sessions.schedule_rules import KINDS

        operation = method.rsplit(".", 1)[-1]
        selected = ("kind", "schedule_id")
        fields = {
            "list": ((), ("kind", "before")), "show": (selected, ()),
            "history": (selected, ("after", "through")), "notifications": (("schedule_id",), ()),
            "change": (selected + ("revision", "action", "command_id"), ("timing",)),
        }
        require_fields(params, *fields[operation])
        kind = params.get("kind")
        if "kind" in params and kind not in KINDS:
            raise HostError("invalid_params", "Choose worktree or workflow schedules")
        schedule = _stream_id(params["schedule_id"], "schedule_id") if "schedule_id" in params else None
        store = ScheduleAccess(self.journal, self.workspace)
        try:
            if operation == "list":
                before = _stream_id(params["before"], "before") if "before" in params else None
                view = store.list(kind, before=before)
            elif operation == "show":
                view = store.show(kind, schedule)
            elif operation == "history":
                after = _number(params.get("after", 0), "after", 0)
                through = _number(params["through"], "through", 0) if "through" in params else None
                view = store.history(kind, schedule, after=after, through=through)
            elif operation == "notifications":
                view = store.notifications(schedule)
            else:
                timing = params.get("timing")
                if "timing" in params and not isinstance(timing, dict):
                    raise HostError("invalid_params", "Supply a schedule timing object")
                view = store.change(kind, schedule, _number(params["revision"], "revision", 1), params["action"],
                                    command_id=_stream_id(params["command_id"], "command_id"), timing=timing)
        except UnknownSchedule as exc:
            raise HostError("not_found", str(exc)) from exc
        except (HostError, JournalConflict, CoordinatorBusy):
            raise
        except ValueError as exc:
            raise HostError("rejected", str(exc)) from exc
        return self._open_view("schedule", {"workspace": self.workspace, "operation": operation, "view": view})

    def _live(self, target, *, conversation, include_darwin=False):
        from wairu.host.darwin_feed import DarwinFeed

        phase, attempt, effect, position = None, None, None, None
        darwin = False
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if conversation:
                parent = conversation_parent(db, self.workspace, target, include_darwin=include_darwin)
                if parent is None:
                    raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                turn = pending_interactive_in(db, self.workspace, parent)
                if turn is None and include_darwin:
                    turn = pending_interactive_darwin_in(db, self.workspace, parent)
                    darwin = turn is not None
            else:
                turn = target
                if include_darwin:
                    scope = direct_scope(db, self.workspace, turn)
                    parent, darwin = scope["parent"], scope["category"] == "darwin-interactive"
                    if not darwin and scope["category"] != "coding":
                        raise HostError("not_found", "No interactive live publisher for this Darwin turn")
                else:
                    self._scope_in(db, "coding", turn)
            if darwin:
                if self._darwin_feed is None:
                    self._darwin_feed = DarwinFeed(self.journal, self.workspace)
                attempt, phase = self._darwin_feed.live_attempt_in(db, parent, turn)
            elif turn and (row := db.execute(LIVE_BOUNDARY, (turn,)).fetchone()):
                if row["kind"] == "attempt.started" and row["streaming"] == 1:
                    attempt = row["seq"]
                elif row["kind"] in ("attempt.settled", "attempt.reconciled"):
                    effect = db.execute(LIVE_MCP_EFFECT, (turn, row["seq"])).fetchone()
            if include_darwin and conversation and (attempt is not None or effect is not None):
                position = self._mixed_position(db, parent, turn, attempt if attempt is not None else effect["seq"])

        result = {"turn_id": turn, "attempt_seq": attempt}
        if include_darwin:
            result["engine"] = ("darwin" if darwin else "lite") if turn else None
            if conversation:
                result.update(anchor_turn_id=target, position=position)
        if attempt is None:
            idle = {**result, "state": "idle"}
            if effect is not None and (progress := read_mcp_progress(self.journal.path, turn, effect["seq"])):
                idle["tool_progress"] = {"effect_at": effect["seq"], **progress}
            elif include_darwin and conversation:
                idle["position"] = None
            return idle
        if darwin:
            progress = read_darwin_progress(self.journal.path, turn, attempt)
            return {**result, "phase": phase, "state": "running" if progress is not None else "unavailable", **(progress or {})}
        snapshot = read_live_snapshot(self.journal.path, turn, attempt)
        if snapshot is None:
            return {**result, "state": "unavailable"}
        return {**result, "state": "streaming", **snapshot}

    def _mixed_position(self, db, parent, turn, sequence):
        selection, scope = conversation_positions(db, self.workspace, parent, include_darwin=True)
        row = db.execute(f"SELECT position FROM ({selection}) WHERE stream=? AND seq=?",
                         (*scope, turn, sequence)).fetchone()
        if row is None:
            raise HostError("unavailable", "The recorded event has no mixed conversation position")
        return row["position"]

    def _scope_in(self, db, category, stream):
        row = db.execute(
            "SELECT parent, tail FROM streams WHERE workspace=? AND category=? AND id=?",
            (self.workspace, category, stream),
        ).fetchone()
        if row is None:
            raise HostError("not_found", "Unknown stream in this workspace")
        return row

    def _mixed_approvals(self, anchor):
        from wairu.host.darwin_feed import DarwinFeed

        with self.journal.transaction() as db:
            db.execute("BEGIN")
            parent = conversation_parent(db, self.workspace, anchor, include_darwin=True)
            if parent is None:
                raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
            through = conversation_tail(db, self.workspace, parent, include_darwin=True)
            approvals = []
            if turn := pending_interactive_in(db, self.workspace, parent):
                approvals = [
                    {**{key: header[key] for key in ("position", "turn_id", "seq", "request_id", "tool")},
                     "engine": "lite"} for header in
                    window_approvals(db, self.workspace, turn, through, parent=parent, include_darwin=True)
                ]
            elif turn := pending_interactive_darwin_in(db, self.workspace, parent):
                if self._darwin_feed is None:
                    self._darwin_feed = DarwinFeed(self.journal, self.workspace)
                if header := self._darwin_feed.pending_approval_in(db, parent, turn):
                    position = self._mixed_position(db, parent, turn, header["seq"])
                    approvals = [{**header, "turn_id": turn, "position": position, "engine": "darwin"}]
            return {"anchor_turn_id": anchor, "through_position": through, "approvals": approvals}

    def _transcript_window(self, field, selected, limit, *, include_darwin=False):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            if field == "turn_id":
                parent, turn = None, selected
                through = direct_scope(db, self.workspace, selected)["tail"]
            else:
                parent = conversation_parent(db, self.workspace, selected, include_darwin=include_darwin)
                if parent is None:
                    raise HostError("not_found", "Unknown recorded interactive turn in this workspace")
                through = conversation_tail(db, self.workspace, parent, include_darwin=include_darwin)
                turn = pending_interactive_in(db, self.workspace, parent) if through > limit and not include_darwin else None
            after = max(0, through - limit)
            pending = window_approvals(db, self.workspace, turn, after, parent=parent)
        return {field: selected, "after": after, "through": through, "pending_approvals": pending,
                **({"include_darwin": True} if include_darwin else {})}

    def _conversation_history(self, method, params):
        from wairu.sessions.session_history import UnknownRecordedSession, browse_sessions, show_session

        listing = method == "conversation.history.list"
        bounds = {"cursor": 512}
        if listing:
            bounds.update(query=512, role=16, since=10, before=10)
            require_fields(params, optional=(*bounds, "limit", "by_turn", "pending_only"))
        else:
            bounds.update(session_id=512)
            require_fields(params, ("session_id",), ("cursor", "limit", "at_turn"))
        options = {}
        for field, maximum in bounds.items():
            if field not in params:
                continue
            value = params[field]
            if not isinstance(value, str) or not 1 <= len(value) <= maximum:
                raise HostError("invalid_params", f"Invalid {field} in conversation history")
            options[field] = value
        if not listing and not options["session_id"].isprintable():
            raise HostError("invalid_params", "Invalid session ID in conversation history")
        if listing:
            options["limit"] = _number(params.get("limit", 20), "limit", 1, 100)
            for field in ("by_turn", "pending_only"):
                options[field] = _boolean(params.get(field, False), field)
        else:
            options["limit"] = _number(params.get("limit", 8), "limit", 0, 50)
            if "at_turn" in params:
                options["at_turn"] = _stream_id(params["at_turn"], "at_turn")
        try:
            if listing:
                return browse_sessions(self.journal, self.workspace, **options)
            parent = options.pop("session_id")
            return show_session(self.journal, self.workspace, parent, **options)
        except UnknownRecordedSession as exc:
            raise HostError("not_found", "Unknown recorded session in this workspace") from exc
        except ValueError as exc:
            raise HostError("invalid_history", "History filters or cursor are invalid. Open a fresh page.") from exc

    def _peer_group_of(self, batch, group):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            parent = self._scope_in(db, "swarm", batch)["parent"]
            row = db.execute(
                "SELECT json_extract(body,'$.peer_group') AS peer_group FROM events "
                "WHERE stream=? AND seq=1 AND kind='batch.opened'", (batch,),
            ).fetchone()
            if row is None or row["peer_group"] != group:
                raise HostError("conflict", "The inspected batch is outside that peer group")
            return parent

    def _open_view(self, kind, view):
        self._view = None
        data = json.dumps(view, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(data) > MAX_VIEW_BYTES:
            raise HostError("response_too_large", f"The {kind} view exceeds the snapshot byte limit")
        snapshot = uuid4().hex
        self._view = kind, snapshot, data
        return self._view_page(kind, snapshot, 0)

    def _view_page(self, kind, snapshot, offset):
        if self._view is None or self._view[:2] != (kind, snapshot):
            raise HostError("snapshot_gone", f"Open a new {kind} view on this connection")
        data = self._view[2]
        if offset >= len(data) or offset % VIEW_CHUNK:
            raise HostError("invalid_params", "Offset is outside the snapshot page boundaries")
        chunk = data[offset:offset + VIEW_CHUNK]
        after = offset + len(chunk)
        if after == len(data):
            self._view = None
        return {"snapshot_id": snapshot, "size": len(data), "offset": offset,
                "next_offset": after if after < len(data) else None, "data": b64encode(chunk).decode("ascii")}

    def _page(self, category, stream, after, limit):
        with self.journal.transaction() as db:
            db.execute("BEGIN")
            tail = self._scope_in(db, category, stream)["tail"]
            if after > tail:
                raise HostError("cursor_ahead", "Cursor is ahead of the committed stream", through_seq=tail)
            rows = db.execute(
                f"SELECT seq,at,kind,{_EVENT_COLUMNS[category]} FROM events "
                "WHERE stream=? AND seq>? ORDER BY seq LIMIT ?",
                (stream, after, limit),
            ).fetchall()
        cursor = min(tail, after + limit)
        if len(rows) != cursor - after or any(row["seq"] != after + i for i, row in enumerate(rows, 1)):
            raise HostError("cursor_gone", "Committed events are missing from the requested range")
        records = [{key: value for key, value in dict(row).items() if value is not None} for row in rows]
        for row in records:
            if "approved" in row:
                row["approved"] = bool(row["approved"])
        return {"stream_id": stream, "through_seq": tail, "next_after": cursor,
                "has_more": cursor < tail, "events": records}

    def _turn(self, turn_id):
        stream = _stream_id(turn_id, "turn_id")
        parent = self._scope("coding", stream)["parent"]
        receipt = CodingReceipts(self.journal, self.workspace, stream, parent=parent)
        receipt.load()
        return receipt

    def _artifact(self, method, params):
        from wairu.sessions.produced_artifacts import PRODUCED_KINDS, produced_artifact_receipts

        listing = method == "artifact.list"
        transfer = method == "artifact.transfer"
        finding = method == "artifact.find"
        if listing:
            require_fields(params, ("kind", "stream_id"), ("after", "through", "limit"))
            after = _number(params.get("after", 0), "after", 0)
            through = _number(params["through"], "through", 1) if "through" in params else None
            limit = _number(params.get("limit", CATALOG_LIMIT), "limit", 1, CATALOG_LIMIT)
        else:
            optional = ("expected",) if transfer else ("offset", "limit", "expected")
            required = ("kind", "stream_id", "artifact_id", "literal") if finding else ("kind", "stream_id", "artifact_id")
            require_fields(params, required, optional)
            artifact = _stream_id(params["artifact_id"], "artifact_id")
            offset = _number(params.get("offset", 0), "offset", 0)
            limit = _number(params.get("limit", 4096), "limit", 1, RANGE_LIMIT)
            expected = _digest(params["expected"], "expected") if "expected" in params else None
        kind = params["kind"]
        stream = _stream_id(params["stream_id"], "stream_id")
        if kind == "turn":
            turn = self._turn(stream)
            directory, tail, records = turn.output_directory, turn.tail, list(turn.output_receipts())
        elif kind == "workflow":
            from wairu.sessions.workflows import Workflows

            self._scope("workflow", stream)
            tail, records = Workflows(self.journal, self.workspace).artifact_receipts(stream)
            directory = artifact_directory(self.journal.path, stream)
        elif kind in PRODUCED_KINDS:
            self._scope(kind, stream)
            tail, records = produced_artifact_receipts(self.journal, self.workspace, kind, stream)
            directory = artifact_directory(self.journal.path, stream)
        else:
            raise HostError("invalid_params", "Choose a decision, media, research, workflow, or recorded turn artifact")
        if listing:
            return artifact_catalog(kind, stream, directory, tail, records, after=after, through=through, limit=limit)
        if transfer:
            self._artifact_transfer = None
            opened, header = ArtifactTransfer.start(kind, stream, directory, records, artifact, expected)
            if opened.digests:
                self._artifact_transfer = opened
            return header
        if finding:
            return artifact_find(kind, stream, directory, records, artifact, literal=params["literal"],
                                 offset=offset, limit=limit, expected=expected)
        return artifact_range(kind, stream, directory, records, artifact, offset=offset, limit=limit, expected=expected)

    def _artifact_transfer_page(self, params):
        require_fields(params, ("transfer_id", "offset"))
        identifier = _stream_id(params["transfer_id"], "transfer_id")
        offset = _number(params["offset"], "offset", 0)
        transfer = self._artifact_transfer
        if transfer is None or transfer.id != identifier:
            raise HostError("snapshot_gone", "Open a new artifact transfer on this connection")
        result = transfer.page(offset)
        if offset + TRANSFER_CHUNK >= transfer.record["retained_bytes"]:
            self._artifact_transfer = None
        return result

    def _job(self, method, params):
        required, optional = {
            "job.list": ((), ()),
            "job.completions": ((), ("after", "limit")),
            "job.review-completions": ((), ("after", "limit")),
            "job.read": (("job_id",), ("stream", "offset", "limit")),
            "job.stop": (("job_id",), ()),
            "job.detach": (("job_id",), ()),
        }[method]
        fields = ("turn_id", "anchor_turn_id")
        require_fields(params, required, (*fields, *optional))
        scope = [field for field in fields if field in params]
        if len(scope) != 1:
            raise HostError("invalid_params", "Supply a turn ID or conversation anchor for local jobs")
        field = scope[0]
        turn = _stream_id(params[field], field)
        if field == "anchor_turn_id":
            owner = self._parent(turn, include_darwin=True)
        else:
            with self.journal.transaction() as db:
                selected = db.execute("""
                    SELECT parent FROM streams WHERE workspace=? AND id=? AND (
                        category='coding' OR (category='darwin-interactive' AND parent<>'')
                        OR (category='darwin-headless' AND parent='')
                    )
                """, (self.workspace, turn)).fetchone()
            if selected is None:
                raise HostError("not_found", "Unknown recorded turn in this workspace")
            owner = selected["parent"] or f"headless-{turn}"
        jobs = ProcessJobs(self.journal, self.workspace, owner)
        if method == "job.list":
            return {"jobs": jobs.list(include_sample=True)}
        if method in ("job.completions", "job.review-completions"):
            after = _number(params["after"], "after", 0) if "after" in params else None
            limit = _number(params.get("limit", COMPLETION_LIMIT), "limit", 1, COMPLETION_LIMIT)
            try:
                if method == "job.review-completions":
                    return jobs.review_completions(after, limit)
                return jobs.completions(after, limit)
            except JobCursorError as exc:
                raise HostError("cursor_ahead", str(exc), through=exc.through) from exc
        job = _stream_id(params["job_id"], "job_id")
        try:
            if method == "job.stop":
                return {"job": jobs.stop(job)}
            if method == "job.detach":
                return {"job": jobs.detach(job)}
            stream = params.get("stream", "stdout")
            if not isinstance(stream, str) or stream not in STREAMS:
                raise HostError("invalid_params", "Choose stdout or stderr")
            offset = _number(params.get("offset", 0), "offset", 0)
            limit = _number(params.get("limit", 4096), "limit", 1, PAGE_BYTES)
            page, data = jobs.read(job, stream, offset, limit, include_sample=True)
            return {**page, "base64": b64encode(data).decode("ascii")}
        except JobError as exc:
            raise HostError("job_unavailable", str(exc)) from exc

    def _workflow(self, method, params):
        from wairu.sessions.workflow_views import workflow_graph, workflow_timeline
        from wairu.sessions.workflows import WorkflowApprovalError, Workflows

        fields = {
            "workflow.view": (),
            "workflow.approval.read": ("step", "approval"),
            "workflow.approval.status": ("step", "approval"),
            "workflow.approval.decide": ("step", "approval", "approved"),
            "workflow.timeline": ("step", "child_id"),
        }
        require_fields(params, ("run_id", *fields[method]))
        run = _stream_id(params["run_id"], "run_id")
        self._scope("workflow", run)
        store = Workflows(self.journal, self.workspace)
        if method == "workflow.view":
            return self._open_view("workflow", workflow_graph(store, run, shared=True))
        step = params["step"]
        if not isinstance(step, str) or not _STEP.fullmatch(step):
            raise HostError("invalid_params", "Expected a workflow step ID")
        if method == "workflow.timeline":
            child = _stream_id(params["child_id"], "child_id")
            try:
                timeline = workflow_timeline(store, run, step, child)
            except ValueError as exc:
                raise HostError("not_found", "No admitted child timeline for this workflow step") from exc
            return self._open_view("workflow", {"run_id": run, "step": step, "child_id": child, **timeline})
        approval = _digest(params["approval"], "approval")
        try:
            if method == "workflow.approval.decide":
                approved = _boolean(params["approved"], "approved")
                return asyncio.run(store.decide_receipt(run, approval, approved, step=step))
            review = method == "workflow.approval.read"
            receipt = store.approval_status(run, approval, step=step, review=review)
        except WorkflowApprovalError as exc:
            raise HostError(exc.code, str(exc)) from exc
        return self._open_view("workflow", receipt) if review else receipt

    def _load(self, turn_id):
        turn = self._turn(turn_id)
        pending = [
            {field: request[field] for field in ("request_id", "sequence", "tool", "step")}
            for request in turn.pending_approval_requests()
        ]
        return {"turn_id": turn.id, "parent_session": turn.parent, "through_seq": turn.tail,
                "closed": turn.closed is not None, "pending_approvals": pending,
                **({"paused": turn.paused} if turn.paused else {}),
                **({"cancelled": turn.cancelled} if turn.cancelled else {})}

    def _interaction(self, turn_id, request_id):
        request_id = _digest(request_id, "request_id")
        turn = self._turn(turn_id)
        for key, request in turn.requests.items():
            if request["request_id"] != request_id:
                continue
            if key in turn.approvals:
                decision = turn.approvals[key]
                return {"state": "decided", "approved": decision["approved"],
                        "request_id": request_id, "sequence": turn.approval_sequences[key],
                        "through_seq": turn.tail, "turn_id": turn.id}
            if key in turn.results:
                return {"state": "settled", "request_id": request_id, "sequence": turn.result_sequences[key],
                        "through_seq": turn.tail, "turn_id": turn.id}
            if turn.closed or turn.archive_request or turn.cancelled:
                break
            call = turn._reviewed_call(request)
            if call is None:
                raise HostError("unavailable", "Approval does not match its proposal")
            return {**request, "state": "pending", "through_seq": turn.tail, "arguments": call["arguments"]}
        raise HostError("not_found", "No such approval in this recorded turn")

    def _decide(self, params):
        turn_id = _stream_id(params["turn_id"], "turn_id")
        request_id = _digest(params["request_id"], "request_id")
        fingerprint = _digest(params["arguments_sha256"], "arguments_sha256")
        cursor = _number(params["at"], "at", 1)
        approved = _boolean(params["approved"], "approved")
        reason = params.get("denial_reason")
        if "denial_reason" in params and not isinstance(reason, str):
            raise HostError("invalid_params", "Expected text for the denial reason")
        parent = self._scope("coding", turn_id)["parent"]
        decision = decide_interactive_approval if parent else decide_headless_approval
        scope = (self.journal, self.workspace, turn_id, parent) if parent else (self.journal, self.workspace, turn_id)
        result = decision(
            *scope, request_id, cursor, approved,
            arguments_sha256=fingerprint, denial_reason=reason,
        )
        return {field: result[field] for field in ("turn_id", "request_id", "sequence", "approved")}

    def _retry(self, params):
        batch = _stream_id(params["batch_id"], "batch_id")
        request_id = _stream_id(params["request_id"], "request_id")
        turn = _stream_id(params["turn_id"], "turn_id") if "turn_id" in params else None
        generation = _number(params["generation"], "generation", 1)
        cursor = _number(params["at"], "at", 1)
        unknown = _boolean(params["retry_unknown"], "retry_unknown")
        members = params["members"]
        if (
            not isinstance(members, list) or not 1 <= len(members) <= 128
            or any(type(member) is not int or not 1 <= member <= 128 for member in members)
            or len(set(members)) != len(members)
        ):
            raise HostError("invalid_params", "Select each original member ordinal at most once")
        parent = self._scope("swarm", batch)["parent"]
        return request_retry(
            self.journal, self.workspace, parent, batch, generation, cursor, members, unknown, request_id,
            turn_id=turn,
        )

    @staticmethod
    def _instruction(params):
        message, text = params["message_id"], params["text"]
        try:
            validate_message_id(message)
            validate_message_text(text)
        except UnicodeError as exc:
            raise HostError("invalid_params", "Message text must be valid UTF-8") from exc
        except ValueError as exc:
            raise HostError("invalid_params", str(exc)) from exc
        return message, text

    def _message(self, params, *, wake):
        worker, target = params["worker_id"], params["target"]
        _member_batch(target)
        generation = _number(params["generation"], "generation", 1)
        message, text = self._instruction(params)
        parent = self._worker_parent(worker, params)
        operation = request_wake if wake else submit_worker_message
        return operation(self.journal, self.workspace, parent, worker, target, generation, message, text)

    def _worker_parent(self, worker, params):
        parent = self._scope("swarm", _member_batch(worker))["parent"]
        if "batch_id" in params:
            anchor = _stream_id(params["batch_id"], "batch_id")
            if self._scope("swarm", anchor)["parent"] != parent:
                raise HostError("conflict", "The worker is outside the inspected parent session")
        return parent
