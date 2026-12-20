"""Deliver complete, turn-owned Swarm reports in recorded Darwin history."""

from __future__ import annotations

import asyncio
import json
import re

from wairu.plugins.base import ToolDefinition
from wairu.sessions.swarm_parent import darwin_swarm_result

SWARM_REPORT_CONTEXT = "swarm_report_context_bytes"
READ_SWARM_REPORT = "read_swarm_report"
DEFAULT_SWARM_REPORT_BYTES = 16_384
SWARM_REPORT_PAGE_BYTES = "swarm_report_page_bytes"


def swarm_report_context_limit(config):
    limit = config.get(SWARM_REPORT_CONTEXT, 0)
    if type(limit) is not int or (limit != 0 and not 512 <= limit <= 65_536):
        raise ValueError(f"[wairu.darwin].{SWARM_REPORT_CONTEXT} must be zero or between 512 and 65536 bytes.")
    return limit


def admit_swarm_report_context(config, scope):
    default = DEFAULT_SWARM_REPORT_BYTES if scope and scope.get("require_reads") else 0
    limit = swarm_report_context_limit({SWARM_REPORT_CONTEXT: config.pop(SWARM_REPORT_CONTEXT, default)})
    if scope and limit:
        config[SWARM_REPORT_CONTEXT] = limit
        if SWARM_REPORT_PAGE_BYTES in config:
            swarm_report_page_limit(config)
    else:
        config.pop(SWARM_REPORT_PAGE_BYTES, None)


def swarm_report_page_limit(config):
    limit = config.get(SWARM_REPORT_PAGE_BYTES, 1800)
    if type(limit) is not int or not 512 <= limit <= 2800:
        raise ValueError(f"[wairu.darwin].{SWARM_REPORT_PAGE_BYTES} must be between 512 and 2800 bytes.")
    return min(limit, swarm_report_context_limit(config))


def _content(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _history_bytes(value):
    # Count the quoting applied when llmcore serializes this string into history.
    return len(_content(_content(value)))


def _member_report(member, require_reads):
    entry = {"ordinal": member["ordinal"], "ok": member["ok"]}
    if status := member.get("state"):
        entry["state"] = status
    if require_reads:
        entry["required_reads_verified"] = (member.get("read_evidence") or {}).get("verified") is True
    if isinstance(text := member.get("summary"), str) and text:
        entry["summary"] = text
    return entry


def project_swarm_reports(result, allowance, *, require_reads, can_read):
    """Fit complete reports. The compact roster reference can survive a snapshot cut."""
    if result.get("status") == "owner_review":
        return result
    reports = [_member_report(member, require_reads) for member in result.get("members", ())]
    header = {key: result[key] for key in ("batch_id", "generation", "ok", "count") if key in result}
    denied = sum(not member["ok"] and isinstance(error := member.get("error"), str) and error.startswith("budget_denied:")
                 for member in result.get("members", ()))
    if denied:
        header["budget_denied"] = denied
    omitted = [report["ordinal"] for report in reports]
    payload = {**header, "members": [], "omitted_ordinals": omitted}
    if can_read:
        payload["read_reports_with"] = READ_SWARM_REPORT
    if _history_bytes(payload) > allowance:
        return {**header, "reports_omitted": len(reports),
                **({"read_reports_with": READ_SWARM_REPORT} if can_read else {})}
    for report in reports:
        ordinal = report["ordinal"]
        omitted.remove(ordinal)
        payload["members"].append(report)
        if _history_bytes(payload) > allowance:
            payload["members"].pop()
            omitted.append(ordinal)
    omitted.sort()
    if not omitted:
        payload.pop("read_reports_with", None)
    return payload


class DarwinSwarmReports:
    """Reopen only sealed Swarm effects admitted by this recorded turn."""

    def __init__(self, recording, *, can_read=False):
        self.recording = recording
        config = recording.opening["darwin_config"]
        self.limit = swarm_report_context_limit(config)
        self.page_limit = swarm_report_page_limit(config)
        self.require_reads = recording.opening["swarm_scope"].get("require_reads") is True
        self.can_read = can_read
        self._projected = {}

    def definition(self):
        return ToolDefinition(
            name=READ_SWARM_REPORT,
            description=(
                "Read an omitted member report from a sealed Swarm launched by this Darwin turn. "
                "Use the exact batch_id and generation in the result and a member ordinal. "
                "Pass next_offset back here to read the rest of the same report."
            ),
            parameters={
                "batch_id": {"type": "string", "pattern": "^[a-f0-9]{32}$", "required": True},
                "generation": {"type": "integer", "minimum": 1, "required": True},
                "member": {"type": "integer", "minimum": 1, "required": True},
                "offset": {"type": "integer", "minimum": 0},
            },
            handler=self.read,
            idempotent=True,
        )

    async def read(self, batch_id: str, generation: int, member: int, offset: int = 0):
        if not isinstance(batch_id, str) or not re.fullmatch("[a-f0-9]{32}", batch_id) or not all(
            type(value) is int and value >= minimum for value, minimum in ((generation, 1), (member, 1), (offset, 0))
        ):
            raise ValueError("Use the sealed batch ID and generation, member ordinal, and a nonnegative offset.")
        return await asyncio.to_thread(self._read, batch_id, generation, member, offset)

    def _read(self, batch, generation, member, offset):
        bindings = list(self._effects(batch=batch))
        if len(bindings) != 1:
            raise ValueError("Select a Swarm launched by this recorded turn.")
        _, result = darwin_swarm_result(self.recording, bindings[0][1])
        if result is None or result["generation"] != generation or result.get("status") == "owner_review":
            raise ValueError("Select the exact sealed generation of a Swarm shared with this turn.")
        row = next((row for row in result.get("members", ()) if row["ordinal"] == member), None)
        if row is None or not row["ok"]:
            raise ValueError("This worker did not publish a completed report in that generation.")
        report = _member_report(row, self.require_reads)
        summary = report.pop("summary", "")
        if offset > len(summary):
            raise ValueError("The offset exceeds the report. Start at zero or use next_offset.")
        page = {"batch_id": batch, "generation": generation, **report, "offset": offset}
        low, high = offset, len(summary)
        # Fit the escaped JSON returned through Darwin's ordinary history window.
        while low < high:
            end = (low + high + 1) // 2
            candidate = {**page, "summary": summary[offset:end], "next_offset": end}
            if _history_bytes(candidate) <= self.page_limit:
                low = end
            else:
                high = end - 1
        if low == offset < len(summary):
            raise ValueError("The saved report page cannot fit the admitted report allowance.")
        return {**page, "summary": summary[offset:low], "next_offset": low if low < len(summary) else None}

    def _effects(self, *, iterations=(), batch=None):
        writer = self.recording.writer
        with writer.journal.transaction() as db:
            rows = db.execute(
                """SELECT body FROM events WHERE stream=? AND kind='darwin.checkpoint'
                   AND json_extract(body,'$.darwin_effect.state')='started'
                   AND json_extract(body,'$.darwin_effect.tool')='agent_swarm'
                   AND json_extract(body,'$.pending_coordination_observation.effect')=
                       json_extract(body,'$.darwin_effect.id')
                   AND ((? IS NULL AND json_extract(body,'$.pending_coordination_observation.act.iteration')
                        IN (SELECT value FROM json_each(?)))
                        OR json_extract(body,'$.darwin_effect.swarm.batch')=?) ORDER BY seq""",
                (writer.id, batch, json.dumps(iterations), batch),
            ).fetchall()
        seen = set()
        for row in rows:
            saved = json.loads(row["body"])
            action = saved["pending_coordination_observation"]["act"]
            if action["session_id"] != self.recording.session_id or action["action"]["name"] != "agent_swarm":
                raise ValueError("The Swarm report link differs from its recorded Darwin action.")
            effect = saved["darwin_effect"]
            if effect["id"] not in seen:
                seen.add(effect["id"])
                yield (action["iteration"], action["action"]["id"]), effect

    def _prepare(self, numbers):
        projected = {}
        remaining = self.limit
        for key, effect in reversed(list(self._effects(iterations=numbers))):
            _, result = darwin_swarm_result(self.recording, effect)
            if result is not None:
                view = project_swarm_reports(result, remaining, require_reads=self.require_reads, can_read=self.can_read)
                projected[key] = _content(view)
                remaining = max(0, remaining - _history_bytes(view))
        return projected

    async def prepare(self, state, iteration_numbers):
        numbers = [item.iteration_number for item in state.iterations
                   if item.iteration_number in iteration_numbers and item.think_output
                   and (action := item.think_output.proposed_action) is not None and action.name == "agent_swarm"]
        self._projected = await asyncio.to_thread(self._prepare, numbers) if numbers else {}

    def project(self, summary, _bound):
        action = summary.get("action") or {}
        result = summary.get("tool_result") or {}
        key = summary["iteration_number"], action.get("id")
        if (action.get("name") != "agent_swarm" or result.get("tool_call_id") != key[1]
                or (content := self._projected.get(key)) is None):
            return summary
        return {
            **summary, "tool_result": {**result, "content": content, "truncated": False},
            "observation": {"content": "Use the sealed reports. An omitted report supplies no finding.", "truncated": False},
        }
