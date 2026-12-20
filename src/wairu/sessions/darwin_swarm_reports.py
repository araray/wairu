"""Deliver complete, turn-owned Swarm reports in recorded Darwin history."""

from __future__ import annotations

import asyncio
import json
import re
from ast import literal_eval

from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_parent import darwin_swarm_result

SWARM_REPORT_CONTEXT = "swarm_report_context_bytes"
READ_SWARM_REPORT = "read_swarm_report"
SWARM_REPORT_CARRY = "swarm_report_carry_bytes"
SWARM_REPORT_PAGE = "swarm_report_page"
DEFAULT_SWARM_REPORT_BYTES = 16_384
DEFAULT_REPORT_CARRY_BYTES = 8_192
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
        config.setdefault(SWARM_REPORT_CARRY, DEFAULT_REPORT_CARRY_BYTES)
        swarm_report_carry_limit(config)
        if SWARM_REPORT_PAGE_BYTES in config:
            swarm_report_page_limit(config)
    else:
        config.pop(SWARM_REPORT_PAGE_BYTES, None)
        config.pop(SWARM_REPORT_CARRY, None)


def swarm_report_carry_limit(config):
    limit = config.get(SWARM_REPORT_CARRY, 0)
    if type(limit) is not int or (limit != 0 and not 512 <= limit <= 65_536):
        raise ValueError(f"[wairu.darwin].{SWARM_REPORT_CARRY} must be zero or between 512 and 65536 bytes.")
    return limit


def swarm_report_page_limit(config):
    limit = config.get(SWARM_REPORT_PAGE_BYTES, 1800)
    if type(limit) is not int or not 512 <= limit <= 2800:
        raise ValueError(f"[wairu.darwin].{SWARM_REPORT_PAGE_BYTES} must be between 512 and 2800 bytes.")
    if SWARM_REPORT_CARRY in config:
        return limit
    return min(limit, swarm_report_context_limit(config))


def _content(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _history_bytes(value):
    # Count the quoting applied when llmcore serializes this string into history.
    return len(_content(_content(value)))


def _page_address(arguments):
    return {key: arguments.get(key, 0 if key == "offset" else None)
            for key in ("batch_id", "generation", "member", "offset")}


def _valid_page_address(address):
    batch = address["batch_id"]
    return isinstance(batch, str) and re.fullmatch("[a-f0-9]{32}", batch) is not None and all(
        type(address[key]) is int and address[key] >= minimum
        for key, minimum in (("generation", 1), ("member", 1), ("offset", 0))
    )


def validate_swarm_report_page(body, config, previous_iteration):
    page = body[SWARM_REPORT_PAGE]
    iterations = (body.get("state") or {}).get("iterations") or []
    last = iterations[-1] if iterations else {}
    action = last.get("action") or {}
    result = last.get("tool_result") or {}
    if (not swarm_report_carry_limit(config) or not isinstance(page, dict)
            or set(page) != {"iteration", "call", "address", "digest"}
            or type(page["iteration"]) is not int or page["iteration"] <= previous_iteration
            or page["iteration"] != body.get("iteration") or page["iteration"] != last.get("iteration_number")
            or action.get("name") != READ_SWARM_REPORT or not isinstance(page["call"], str)
            or action.get("id") != page["call"] or result.get("tool_call_id") != page["call"]
            or result.get("execution_success") is not True or result.get("is_error") is not False
            or not isinstance(page["address"], dict) or page["address"] != _page_address(action.get("arguments") or {})
            or not _valid_page_address(page["address"])
            or not isinstance(page["digest"], str) or not re.fullmatch("[0-9a-f]{64}", page["digest"])):
        raise ValueError("The saved Swarm report page differs from its recorded Darwin action.")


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
        self.carry_limit = swarm_report_carry_limit(config)
        self.page_limit = swarm_report_page_limit(config)
        self.require_reads = recording.opening["swarm_scope"].get("require_reads") is True
        self.can_read = can_read
        self._projected = {}
        self._visible_pages = {}
        self._carried = {}
        self._carry_iteration = None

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
        address = {"batch_id": batch_id, "generation": generation, "member": member, "offset": offset}
        if not _valid_page_address(address):
            raise ValueError("Use the sealed batch ID and generation, member ordinal, and a nonnegative offset.")
        return await asyncio.to_thread(self._read, address)

    def _read(self, address):
        return self._report_page(self._sealed_batch(address["batch_id"]), **address)

    def _sealed_batch(self, batch):
        bindings = list(self._effects(batch=batch))
        if len(bindings) != 1:
            raise ValueError("Select a Swarm launched by this recorded turn.")
        _, result = darwin_swarm_result(self.recording, bindings[0][1])
        return result

    def _report_page(self, result, batch_id, generation, member, offset):
        if result is None or result["generation"] != generation or result.get("status") == "owner_review":
            raise ValueError("Select the exact sealed generation of a Swarm shared with this turn.")
        row = next((row for row in result.get("members", ()) if row["ordinal"] == member), None)
        if row is None or not row["ok"]:
            raise ValueError("This worker did not publish a completed report in that generation.")
        report = _member_report(row, self.require_reads)
        summary = report.pop("summary", "")
        if offset > len(summary):
            raise ValueError("The offset exceeds the report. Start at zero or use next_offset.")
        page = {"batch_id": batch_id, "generation": generation, **report, "offset": offset}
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

    def observe(self, state):
        """Bind a delivered page at the same boundary as its completed iteration."""
        if not self.can_read or not self.carry_limit or not state.iterations:
            return {}
        iteration = state.iterations[-1]
        if iteration.iteration_number <= self.recording.extra.get("iteration", 0) or iteration.act_output is None:
            return {}
        action = iteration.think_output.proposed_action if iteration.think_output else None
        result = iteration.act_output.tool_result
        if (action is None or action.name != READ_SWARM_REPORT or not iteration.act_output.success
                or result.is_error or result.tool_call_id != action.id):
            return {}
        try:
            payload = json.loads(result.content)
        except ValueError:
            try:
                payload = literal_eval(result.content)
            except (SyntaxError, ValueError) as exc:
                raise ValueError("The delivered Swarm report page is not a saved result.") from exc
        address = _page_address(action.arguments)
        if not isinstance(payload, dict) or {
            "batch_id": payload.get("batch_id"), "generation": payload.get("generation"),
            "member": payload.get("ordinal"), "offset": payload.get("offset"),
        } != address:
            raise ValueError("The delivered Swarm page does not match the active report call.")
        return {SWARM_REPORT_PAGE: {
            "iteration": iteration.iteration_number, "call": action.id, "address": address,
            "digest": contract_digest(payload),
        }}

    def _saved_pages(self):
        writer = self.recording.writer
        with writer.journal.transaction() as db:
            rows = db.execute(
                """SELECT json_extract(body,?) AS page FROM events
                   WHERE stream=? AND kind='darwin.checkpoint' AND seq<=? AND json_type(body,?)='object'
                   ORDER BY seq DESC""",
                (f"$.{SWARM_REPORT_PAGE}", writer.id, writer.tail, f"$.{SWARM_REPORT_PAGE}"),
            ).fetchall()
        return [json.loads(row["page"]) for row in rows]

    def _prepare_pages(self, iterations, batches):
        if not self.can_read or not self.carry_limit:
            return {}, {}
        receipts = self._saved_pages()
        visible = [row for row in receipts if row["iteration"] in iterations]
        seen = {_content(row["address"]) for row in visible}
        older = []
        for row in receipts:
            address = _content(row["address"])
            if address not in seen:
                seen.add(address)
                older.append(row)

        def reopen(row):
            batch = row["address"]["batch_id"]
            if batch not in batches:
                batches[batch] = self._sealed_batch(batch)
            payload = self._report_page(batches[batch], **row["address"])
            if contract_digest(payload) != row["digest"]:
                raise ValueError("The reopened Swarm report page differs from the delivered page.")
            return payload

        visible_pages = {(row["iteration"], row["call"]): _content(reopen(row)) for row in visible}
        if not older:
            return visible_pages, {}
        capsule = {
            "pages": [], "omitted_page_count": len(older), "omitted_addresses": [],
            "read_reports_with": READ_SWARM_REPORT,
        }
        # Keep the navigation address even after the original Swarm action ages out.
        batch = receipts[0]["address"]["batch_id"]
        if batch not in batches:
            batches[batch] = self._sealed_batch(batch)
        roster = batches[batch]
        opened = {row["address"]["member"] for row in receipts if row["address"]["batch_id"] == batch}
        unopened = [row["ordinal"] for row in roster["members"] if row["ok"] and row["ordinal"] not in opened]
        if unopened:
            address = {"batch_id": batch, "generation": roster["generation"], "unopened_members": unopened}
            if _history_bytes({**capsule, "remaining_reports": address}) <= self.carry_limit:
                capsule["remaining_reports"] = address
        omitted = []
        for row in older:
            capsule["pages"].append(reopen(row))
            capsule["omitted_page_count"] -= 1
            if _history_bytes(capsule) > self.carry_limit:
                capsule["pages"].pop()
                capsule["omitted_page_count"] += 1
                omitted.append(row["address"])
        for address in omitted:
            capsule["omitted_addresses"].append(address)
            if _history_bytes(capsule) > self.carry_limit:
                capsule["omitted_addresses"].pop()
        capsule["pages"].reverse()
        return visible_pages, capsule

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

    def _prepare(self, numbers, iterations):
        projected = {}
        batches = {}
        remaining = self.limit
        effects = list(self._effects(iterations=numbers)) if numbers else []
        for key, effect in reversed(effects):
            _, result = darwin_swarm_result(self.recording, effect)
            batches[effect["swarm"]["batch"]] = result
            if result is not None:
                view = project_swarm_reports(result, remaining, require_reads=self.require_reads, can_read=self.can_read)
                projected[key] = _content(view)
                remaining = max(0, remaining - _history_bytes(view))
        pages, carried = self._prepare_pages(iterations, batches)
        return projected, pages, carried

    async def prepare(self, state, iteration_numbers):
        numbers = [item.iteration_number for item in state.iterations
                   if item.iteration_number in iteration_numbers and item.think_output
                   and (action := item.think_output.proposed_action) is not None and action.name == "agent_swarm"]
        self._projected, self._visible_pages, self._carried = await asyncio.to_thread(
            self._prepare, numbers, iteration_numbers,
        )
        self._carry_iteration = iteration_numbers[-1] if iteration_numbers else None

    def project(self, summary, _bound):
        action = summary.get("action") or {}
        result = summary.get("tool_result") or {}
        key = summary["iteration_number"], action.get("id")
        if result.get("tool_call_id") == key[1]:
            if action.get("name") == "agent_swarm" and (content := self._projected.get(key)) is not None:
                summary = {
                    **summary, "tool_result": {**result, "content": content, "truncated": False},
                    "observation": {"content": "Use the sealed reports. An omitted report supplies no finding.",
                                    "truncated": False},
                }
            elif action.get("name") == READ_SWARM_REPORT and (page := self._visible_pages.get(key)) is not None:
                summary = {
                    **summary, "tool_result": {**result, "content": page, "truncated": False},
                    "observation": {"content": "This is an exact saved report page.", "truncated": False},
                }
        if key[0] == self._carry_iteration and self._carried:
            summary = {**summary, "carried_swarm_report_pages": self._carried}
        return summary
