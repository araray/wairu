"""Read original Darwin tool observations without exposing saved arguments or results."""

import re

from wairu.sessions.darwin_read_observation import (
    READ_OBSERVATION,
    SOURCE_READERS,
    WORKSPACE_SEARCH_READERS,
    DarwinReadObservation,
    observe_workspace_searches,
    read_observation_limit,
    swarm_result_observation_limit,
)
from wairu.sessions.darwin_recording import (
    DARWIN_RECORDING,
    DARWIN_SHELL_OBSERVED,
    load_darwin_turn_in,
)
from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED, approval_display_state
from wairu.sessions.editor_line_reader import READ_EDITOR_TOOL
from wairu.sessions.process_jobs import SWARM_ARCHIVE_READERS
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.tool_inventory_receipts import (
    DARWIN_TOOL_RECEIPT,
    ToolReceiptNotFound,
    ToolReceiptOutputUnavailable,
    add_tool_timings,
)

_EFFECT_ID = re.compile(r"[0-9a-f]{32}")
_SIGNATURE = re.compile(r"[0-9a-f]{64}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_SETTLED = frozenset({"succeeded", "failed", "detached", "skipped"})
_EFFECT_STATES = {"started": "effect pending", "unknown": "outcome unconfirmed"}
_CHECKPOINT_STATES = _SETTLED | _EFFECT_STATES.keys()
_SAVED_READERS = SOURCE_READERS | WORKSPACE_SEARCH_READERS | SWARM_ARCHIVE_READERS | {"read_file", READ_EDITOR_TOOL}


class DarwinToolHistory:
    def __init__(self, *, include_source_reads=True):
        self.effects = {}
        self.reviews = {}
        self.reads = {}
        self.stamps = {}
        self.include_source_reads = include_source_reads

    def observe(self, event, recording):
        sequence, kind, body = event["seq"], event["kind"], event["body"]
        self.stamps[sequence] = event["at"]
        if kind in ("darwin.checkpoint", DARWIN_REVIEW_DECIDED):
            self._review(sequence, recording)
        if kind == "darwin.checkpoint":
            if effect := body.get("darwin_effect"):
                self._effect(sequence, effect, recording, recovered=False)
            for effect in body.get("darwin_recovered_effects", ()):
                self._effect(sequence, effect, recording, recovered=True)
            if self.include_source_reads and (read := body.get(READ_OBSERVATION)):
                self._read(sequence, read, recording)
        elif kind == DARWIN_SHELL_OBSERVED:
            self._effect(sequence, recording.extra["darwin_effect"], recording, recovered=True)

    def _review(self, sequence, recording):
        if not (review := recording.tool_lineage.pending_review):
            return
        request, tool = review["review_at"], review["tool"]
        pending = recording.extra["pending_approval"]
        state = approval_display_state(pending)
        row = self.reviews.setdefault(request, {"tool": tool, "receipts": {"approval_request": request}})
        row["state"] = "awaiting approval" if state == "waiting" else state
        if state in {"approved", "denied", "stale"} and "approval_decision" not in row["receipts"]:
            row["receipts"]["approval_decision"] = sequence
            if state != "stale":
                row["approval_granted"] = state == "approved"

    def _effect(self, sequence, effect, recording, *, recovered):
        effect_id, tool, signature, state = (effect.get(key) for key in ("id", "tool", "signature", "state"))
        if (type(effect.get("version")) is not int or effect["version"] != 1
                or not _valid_label(effect_id, _EFFECT_ID) or not _valid_label(tool, _TOOL_NAME)
                or not _valid_label(signature, _SIGNATURE) or state not in _CHECKPOINT_STATES
                or (effect.get("workspace"), effect.get("session")) != (recording.writer.workspace, recording.session_id)):
            raise ValueError("Invalid recorded Darwin effect identity.")
        if state == "started":
            self.effects.setdefault(effect_id, (signature, {"effect": effect_id, "tool": tool,
                                                            "receipts": {"effect_start": sequence}}))
        if effect_id not in self.effects:
            raise ValueError("Darwin effect is missing its recorded dispatch.")
        original_signature, row = self.effects[effect_id]
        receipts = row["receipts"]
        if ((tool, signature) != (row["tool"], original_signature)
                or (state == "started" and receipts["effect_start"] != sequence)):
            raise ValueError("Darwin effect differs from its recorded dispatch.")
        if "result" in receipts:
            if not recovered or row["state"] != state:
                raise ValueError("Conflicting Darwin effect outcomes.")
            return  # Later checkpoints can carry the same result in their recovery history.
        row.update(state=_EFFECT_STATES.get(state, state), recovered=recovered)
        if state in _SETTLED:
            receipts["result"] = sequence
            if (shell := recording.shell_exits.get(effect_id)) and shell["sequence"] == sequence:
                row.update(exit_code=shell["exit_code"], timed_out=shell["timed_out"])

    def _read(self, sequence, saved, recording):
        config = recording.opening["darwin_config"]
        limit = read_observation_limit(config, headless=recording.writer.category == DARWIN_RECORDING)
        observation = DarwinReadObservation(
            recording, limit, {}, None, workspace_searches=observe_workspace_searches(config),
            swarm_result_bytes=swarm_result_observation_limit(config),
        ).load(saved, _SAVED_READERS)
        self.reads.setdefault((observation.iteration, observation.action.id), {
            "tool": observation.action.name, "state": "succeeded", "source_read": True,
            "receipts": {"result": sequence},
        })

    def rows(self, recording):
        used_reviews = set()
        rows = list(self.reads.values())
        for effect, (_, row) in self.effects.items():
            if link := recording.tool_lineage.effects.get(effect):
                request = link["review_at"]
                review = self.reviews[request]
                used_reviews.add(request)
                row = {**review, **row, "receipts": {**review["receipts"], **row["receipts"]}}
            rows.append(row)
        rows.extend(row for request, row in self.reviews.items() if request not in used_reviews)
        return rows

    def calls(self, db, recording):
        rows = self.rows(recording)
        add_tool_timings(db, recording.writer.id, rows, stamps=self.stamps)
        return rows

    def timing_windows(self):
        """Return approval and effect boundaries, omitting unverifiable execution starts."""
        return {
            "approval_wait": [(row["receipts"]["approval_request"], row["receipts"].get("approval_decision"))
                              for row in self.reviews.values()],
            # A recovered result is settled, but its original execution end is unknown.
            "effect_to_result": [(None if row["recovered"] else row["receipts"]["effect_start"],
                                  row["receipts"].get("result")) for _, row in self.effects.values()],
        }


def _valid_label(value, pattern):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def darwin_tool_calls_in(db, journal, workspace, turn_id, *, parent=None, closed=False):
    history = DarwinToolHistory()
    recording = load_darwin_turn_in(db, journal, workspace, turn_id, parent=parent, on_receipt=history.observe)
    if recording is None or (closed and recording.completed is None):
        raise ValueError("Missing recorded Darwin turn.")
    return recording, history.calls(db, recording)


def read_darwin_tool_receipt_in(db, journal, workspace, turn_id, sequence, *, parent, output):
    recording, rows = darwin_tool_calls_in(db, journal, workspace, turn_id, parent=parent)
    matches = [row for row in rows if type(sequence) is int and row["receipts"].get("result") == sequence]
    if not matches:
        raise ToolReceiptNotFound(f"Receipt #{sequence} is not a tool result in turn {turn_id}.")
    if len(matches) != 1:
        raise ValueError("This Darwin receipt settles multiple tools and has no single result.")
    if output:
        raise ToolReceiptOutputUnavailable("Darwin tool receipts contain metadata only. Omit --output.")
    row, = matches
    return {**row, "tool": redact_known_secrets(row["tool"]), "schema": DARWIN_TOOL_RECEIPT,
            "turn_id": turn_id, "receipt": sequence, "through_seq": recording.writer.tail}


def valid_darwin_tool_receipt(report):
    """Validate the metadata-only result variant returned over the local host."""
    receipt, links = report["receipt"], report["receipts"]
    tool = report["tool"]
    if (not 1 <= len(tool) <= 160 or not tool.isprintable()
            or type(report.get("through_seq")) is not int or report["through_seq"] < receipt
            or links.keys() - {"effect_start", "result", "approval_request", "approval_decision"}
            or any(type(value) is not int or not 0 < value < receipt
                   for key, value in links.items() if key != "result")):
        return False
    if report.get("source_read") is True:
        return (report["state"] == "succeeded" and tool in _SAVED_READERS and links.keys() == {"result"}
                and not ({"effect", "recovered", "effect_to_result_us", "approval_wait_us"} & report.keys()))
    start, request, decision = (links.get(key) for key in ("effect_start", "approval_request", "approval_decision"))
    if (("approval_granted" in report and (decision is None or type(report["approval_granted"]) is not bool))
            or ("approval_wait_us" in report and (decision is None or not _valid_duration(report["approval_wait_us"])))
            or ("effect_to_result_us" in report and (report.get("recovered") or not _valid_duration(report["effect_to_result_us"])))
            or (bool({"exit_code", "timed_out"} & report.keys())
                and (tool != "run_command" or type(report.get("exit_code")) is not int
                     or type(report.get("timed_out")) is not bool))):
        return False
    return (_valid_label(report.get("effect"), _EFFECT_ID) and report["state"] in _SETTLED and start is not None
            and type(report.get("recovered")) is bool and (request is None or request < start)
            and (decision is None or (request is not None and request <= decision < start)))


def _valid_duration(value):
    return type(value) is int and value >= 0
