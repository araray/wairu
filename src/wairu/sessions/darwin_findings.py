"""Check recorded Darwin findings against delivered native source reads."""

import json
import re
from ast import literal_eval
from collections import Counter, defaultdict
from pathlib import Path

from wairu.plugins.line_reader import complete_numbered_rows, numbered_row_fragments
from wairu.sessions.darwin_findings_swarm import verified_swarm_finding_rows
from wairu.sessions.darwin_history import RETRY_PRESERVE_FINDING_LINES
from wairu.sessions.darwin_read_observation import SOURCE_READERS, DarwinReadObservation
from wairu.sessions.findings_source_guidance import joined_finding_line
from wairu.sessions.journal import contract_bytes
from wairu.sessions.swarm_evidence import ranges_within, validate_foreground_reads, validate_nested_read_targets
from wairu.sessions.swarm_findings import MAX_QUOTE, check_findings_from_rows, finding_source_ranges, findings_pass
from wairu.sessions.turn_findings import (
    finding_contract,
    findings_verdict,
    valid_findings_excerpt_bytes,
)

DARWIN_FINDINGS = "darwin_findings"
REQUIRED_FINDINGS = "required_findings"
FINDINGS_FEEDBACK = "findings_feedback"
FINDINGS_DEFERRAL = "findings_deferral"
FINDINGS_SOURCE_EXCERPTS = "required_findings_source_excerpts"
FINDINGS_SWARM_EXCERPTS = "required_findings_swarm_source_excerpts"
FINDINGS_SWARM_GAPS = "required_findings_swarm_gaps"
FINDINGS_DECISION_PHASES = frozenset({"think", "think.activity", "think_activity", "finalize"})
DEFAULT_FINDINGS_READ_BYTES = 16_384


def nested_swarm_findings_enabled(scope):
    return bool(scope.get("nested_reviewers") and scope.get("nested_read_policy") == "required"
                and scope.get("nested_findings_policy"))


def bind_nested_swarm_findings(contract, scope, protocol, *, fenced_prose_setting):
    if not contract.get("from_swarm") or not nested_swarm_findings_enabled(scope):
        return contract
    allow_prose = protocol.get(fenced_prose_setting, True)
    if type(allow_prose) is not bool:
        raise ValueError(f"{fenced_prose_setting} must be a boolean.")
    bound = {**contract, "from_nested_swarm": True, **({"allow_fenced_prose": True} if allow_prose else {})}
    if not scope.get("require_reads"):
        if bound.pop("target_missing", False) and scope.get("nested_read_targets"):
            bound["target_nested_gaps"] = True
    return bound


def check_darwin_findings_contract(contract):
    required = {"manifest", "repairs", "excerpt_bytes", "synthesis_bytes"}
    optional = {"from_swarm", "from_nested_swarm", "swarm_only", "synthesize_when_covered", "include_partial_batches",
                "target_missing", "target_nested_gaps", "allow_fenced_prose", RETRY_PRESERVE_FINDING_LINES}
    if (not isinstance(contract, dict) or contract.keys() - optional != required
            or type(contract["repairs"]) is not int or not 0 <= contract["repairs"] < 2**63
            or not valid_findings_excerpt_bytes(contract["excerpt_bytes"])
            or not valid_findings_excerpt_bytes(contract["synthesis_bytes"])
            or (RETRY_PRESERVE_FINDING_LINES in contract and contract[RETRY_PRESERVE_FINDING_LINES] is not True)
            or ("from_swarm" in contract and (contract["from_swarm"] is not True or not contract["synthesis_bytes"]))
            or ("from_nested_swarm" in contract and (
                contract["from_nested_swarm"] is not True or contract.get("from_swarm") is not True
            ))
            or ("allow_fenced_prose" in contract and contract["allow_fenced_prose"] is not True)
            or ("swarm_only" in contract and (contract["swarm_only"] is not True or contract.get("from_swarm") is not True))
            or ("include_partial_batches" in contract and (
                contract["include_partial_batches"] is not True or contract.get("from_swarm") is not True
            ))
            or ("target_missing" in contract and (
                contract["target_missing"] is not True or contract.get("swarm_only") is not True
            ))
            or ("target_nested_gaps" in contract and (
                contract["target_nested_gaps"] is not True or contract.get("from_nested_swarm") is not True
                or contract.get("swarm_only") is not True or "target_missing" in contract
            ))
            or ("synthesize_when_covered" in contract and (
                contract["synthesize_when_covered"] is not True or contract.get("swarm_only") is not True
            ))):
        raise ValueError("Invalid recorded Darwin findings policy.")
    return finding_contract(contract["manifest"])


def darwin_history_rows(messages):
    """Read the structured history sections rendered by the Darwin cycle."""
    decoder = json.JSONDecoder()
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if not isinstance(content, str):
            continue
        for match in re.finditer(r'\{\s*"(?:recent_iterations|older_iterations_omitted)"\s*:', content):
            try:
                history, _ = decoder.raw_decode(content, match.start())
            except (ValueError, RecursionError):
                continue
            if isinstance(rows := history.get("recent_iterations"), list):
                yield from (row for row in rows if isinstance(row, dict))


def _numbered_read_key(row):
    action, result = row.get("action"), row.get("tool_result")
    if not (isinstance(action, dict) and isinstance(result, dict)):
        return None
    iteration, call, name = row.get("iteration_number"), action.get("id"), action.get("name")
    content = result.get("content")
    if (type(iteration) is int and all(isinstance(value, str) for value in (call, name, content))
            and name in SOURCE_READERS and result.get("tool_call_id") == call):
        return iteration, call, name, content
    return None


def _read_payload(content):
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        try:
            payload = literal_eval(content)
        except (ValueError, SyntaxError, RecursionError):
            return {}
    return payload if isinstance(payload, dict) else {}


def _uncovered_lines(first, last, covered):
    for line in sorted(covered):
        if first < line:
            yield first, line - 1
        first = line + 1
    if first <= last:
        yield first, last


def _merge_lines(spans):
    first, last = None, None
    for start, end in sorted(spans):
        if first is None or start > last + 1:
            if first is not None:
                yield first, last
            first, last = start, end
        else:
            last = max(last, end)
    if first is not None:
        yield first, last


class DarwinFindings:
    def __init__(self, recording, contract, read_limit):
        self.recording = recording
        policy, self.ranges = check_darwin_findings_contract(contract)
        self.manifest = contract["manifest"]
        self.policy = {**policy, "correction_excerpt_bytes": contract["excerpt_bytes"]}
        self.allow_fenced_prose = contract.get("allow_fenced_prose", False)
        if self.allow_fenced_prose:
            self.policy["allow_fenced_prose"] = True
        self.repair_limit = contract["repairs"]
        self.synthesis_bytes = contract["synthesis_bytes"]
        self.preserve_retry_lines = contract.get(RETRY_PRESERVE_FINDING_LINES, False)
        self.from_swarm = contract.get("from_swarm", False)
        self.from_nested_swarm = contract.get("from_nested_swarm", False)
        self.swarm_only = contract.get("swarm_only", False)
        self.synthesize_when_covered = contract.get("synthesize_when_covered", False)
        self.include_partial_batches = contract.get("include_partial_batches", False)
        self.target_missing = contract.get("target_missing", False)
        self.target_nested_gaps = contract.get("target_nested_gaps", False)
        self.target_swarm_followups = self.target_missing or self.target_nested_gaps
        self.relevant_ranges = finding_source_ranges(self.policy["checks"])
        self.deferrals = set()
        self.join_fragments = self.manifest.get("join_numbered_fragments", True)
        self._observation = DarwinReadObservation(recording, read_limit, {}, None)
        self._reads = {}
        self._retry_reads = {}
        self._parts = {}
        self._delivered = set()
        self._swarm_effects = {}
        self._swarm_cache = {}
        self._swarm_projection = None
        self._swarm_rows = []

    def settled_swarm(self, effect):
        settled = effect["state"] == "succeeded" or (effect["state"] == "failed" and self.include_partial_batches)
        if self.from_swarm and settled and effect.get("swarm"):
            self._swarm_effects[effect["swarm"]["batch"]] = effect

    def _swarm_sources(self, batch):
        if batch not in self._swarm_effects:
            return {}
        if batch not in self._swarm_cache:
            self._swarm_cache[batch] = verified_swarm_finding_rows(
                self.recording, self._swarm_effects[batch], self.ranges, join_fragments=self.join_fragments,
                nested=self.from_nested_swarm,
            )
        return self._swarm_cache[batch]

    def _swarm_candidates(self, available):
        candidates, conflicts = {}, set()
        for batch in self._swarm_effects:
            for key, source in self._swarm_sources(batch).items():
                if key in available or key[0] not in self.relevant_ranges:
                    continue
                prior = candidates.setdefault(key, source)
                if source["text"] != prior["text"]:
                    conflicts.add(key)
        return {key: row for key, row in candidates.items() if key not in conflicts}

    def _swarm_missing(self, available, candidates):
        covered = defaultdict(set)
        for index, line in available.keys() | candidates.keys():
            covered[index].add(line)
        gaps = defaultdict(list)
        for index in sorted(self.relevant_ranges):
            scope = self.ranges[index - 1]
            gaps[scope["path"]].extend(_uncovered_lines(scope["start"], scope["end"], covered[index]))
        return [{"path": path, "start": first, "end": last}
                for path, spans in sorted(gaps.items()) for first, last in _merge_lines(spans)]

    def _gap_view(self, gaps, budget):
        view = {"ranges": [], "omitted": len(gaps)}
        for row in gaps:
            view["ranges"].append(row)
            view["omitted"] -= 1
            if len(contract_bytes(view)) > budget:
                view["ranges"].pop()
                view["omitted"] += 1
                break
        return view if len(contract_bytes(view)) <= budget else None

    def check_swarm_followup(self, arguments):
        """Validate new assignments before requesting approval or launching any worker."""
        if not self.target_swarm_followups or not self._swarm_effects:
            return None
        available = self.available_rows()
        gaps = self._swarm_missing(available, self._swarm_candidates(available))
        if not gaps:
            return "Every required source line already has verified evidence. Use the numbered excerpts for the findings."
        if self.target_nested_gaps:
            if "nested_read_targets" in arguments and ranges_within(
                validate_nested_read_targets(arguments["nested_read_targets"]), gaps,
            ):
                return None
            message = "Supply nested_read_targets limited to uncovered lines in the findings manifest."
        else:
            items = arguments.get("items")
            proposed = validate_foreground_reads(arguments.get("member_required_reads"), len(items) if isinstance(items, list) else 0)
            if ranges_within((row for member in proposed for row in member), gaps):
                return None
            message = "Follow-up Swarm reads must target only uncovered lines in the findings manifest."
        view = self._gap_view(gaps, self.synthesis_bytes)
        return f"{message} Missing source ranges: {contract_bytes(view).decode()}" if view and view["ranges"] else message

    def prepare_history(self, visible):
        self._swarm_projection = None
        self._swarm_rows = []
        if not visible:
            return {}
        budget = self.synthesis_bytes
        fields = {}
        if self._swarm_effects:
            projected = {
                "guidance": "Checked Swarm workers read these exact source lines. Cite the matching range and line.",
                "rows": [],
            }
            available = self.available_rows()
            candidates = self._swarm_candidates(available)
            if self.target_swarm_followups:
                gaps = self._swarm_missing(available, candidates)
                if gaps and (gap_view := self._gap_view(gaps, budget // 2)) and gap_view["ranges"]:
                    fields[FINDINGS_SWARM_GAPS] = gap_view
                    budget -= len(contract_bytes(gap_view))
            for _, source in sorted(candidates.items()):
                rows = [*self._swarm_rows, source]
                if len(contract_bytes(rows)) > budget:
                    continue
                projected["rows"].append({key: source[key] for key in ("range", "line", "text")})
                if len(contract_bytes(projected)) > budget:
                    projected["rows"].pop()
                    continue
                self._swarm_rows = rows
            if self._swarm_rows:
                self._swarm_projection = projected
                fields[FINDINGS_SWARM_EXCERPTS] = projected
                budget -= len(contract_bytes(projected))
        if excerpts := self.synthesis_excerpts(budget):
            fields[FINDINGS_SOURCE_EXCERPTS] = excerpts
        return fields

    def can_synthesize_from_swarm(self):
        """Require complete projection coverage before retiring the parent tool."""
        if not self._swarm_effects:
            return False
        projection = self.prepare_history(True)
        locations = {
            (row["range"], row["line"])
            for field in (FINDINGS_SOURCE_EXCERPTS, FINDINGS_SWARM_EXCERPTS)
            for row in projection.get(field, {}).get("rows", ())
            if row.get("complete_line", True)
        }
        counts = Counter(index for index, _ in locations)
        return all(counts[index] == self.ranges[index - 1]["end"] - self.ranges[index - 1]["start"] + 1
                   for index in self.relevant_ranges)

    def source_read(self, sequence, observation):
        action = observation.get("act", {}).get("action", {})
        if action.get("name") not in SOURCE_READERS:
            return
        checkpoint = self._observation.load(observation, SOURCE_READERS)
        if checkpoint.result.tool_call_id != checkpoint.action.id:
            raise ValueError("A Darwin findings source must match the original native read.")
        content = checkpoint.result.content
        payload = _read_payload(content)
        pages = [payload] if action["name"] == "read_file_lines" else payload.get("results", [])
        root = Path(self.recording.writer.workspace)
        parts = []
        for page in pages if isinstance(pages, list) else ():
            if not isinstance(page, dict) or not isinstance(page.get("path"), str):
                continue
            scopes = [(index, scope) for index, scope in enumerate(self.ranges, 1)
                      if Path(page["path"]) == root / scope["path"] and page.get("revision") == scope["revision"]]
            if not scopes:
                continue
            if self.join_fragments:
                rows = numbered_row_fragments(page)
            elif complete := complete_numbered_rows(page):
                first, lines = complete
                rows = ((line, 0, text.partition("|")[2], True) for line, text in enumerate(lines, first))
            else:
                continue
            for line, column, text, final in rows:
                for index, scope in scopes:
                    if scope["start"] <= line <= scope["end"]:
                        parts.append(((index, line), (column, text, final, sequence)))
        if parts:
            self._reads[checkpoint.iteration, checkpoint.action.id, checkpoint.action.name, content] = sequence
            self._parts[sequence] = parts

    def excerpt_retry_reads(self, rows, limit):
        """Keep all scoped lines of an intact read together within one retry excerpt."""
        self._retry_reads.clear()
        if not self.preserve_retry_lines or limit is None:
            return False
        for row in rows:
            key = _numbered_read_key(row) if isinstance(row, dict) else None
            if key is None or len(key[-1]) <= limit or (receipt := self._reads.get(key)) is None:
                continue
            if excerpt := self._retry_read_excerpt(receipt, limit):
                row["tool_result"].update(content=excerpt, truncated=True)
                self._retry_reads[(*key[:-1], excerpt)] = receipt
        return bool(self._retry_reads)

    def _retry_read_excerpt(self, receipt, limit):
        lines = {}
        for location, (column, text, final, _) in self._parts[receipt]:
            if column or not final or lines.setdefault(location, text) != text:
                return None
        excerpt = contract_bytes({
            "source_read": receipt,
            "lines": [{"range": index, "line": line, "text": text} for (index, line), text in sorted(lines.items())],
        })
        return excerpt.decode() if len(excerpt) <= limit else None

    def delivery_checkpoint(self, number, phase, messages, *, history_retry=False):
        if phase not in FINDINGS_DECISION_PHASES or not (self._reads or self._swarm_projection):
            return {}
        delivered = set()
        swarm_delivered = False
        for row in darwin_history_rows(messages):
            if self._swarm_projection is not None and row.get(FINDINGS_SWARM_EXCERPTS) == self._swarm_projection:
                swarm_delivered = True
            if (key := _numbered_read_key(row)) is None:
                continue
            receipt = self._reads.get(key)
            if receipt is None and history_retry:
                receipt = self._retry_reads.get(key)
            if receipt is not None:
                delivered.add(receipt)
        new = delivered - self._delivered
        if new or swarm_delivered:
            return {FINDINGS_FEEDBACK: {"attempt": number, "reads": sorted(new),
                                        **({"swarm_reads": self._swarm_rows} if swarm_delivered else {})}}
        return {}

    def confirm_delivery(self, receipt, attempt, sequence):
        if (not isinstance(receipt, dict) or receipt.keys() - {"swarm_reads"} != {"attempt", "reads"}
                or type(receipt["attempt"]) is not int or receipt["attempt"] != attempt.get("number")
                or attempt.get("outcome") != "completed" or attempt.get("phase") not in FINDINGS_DECISION_PHASES
                or not isinstance(reads := receipt["reads"], list) or (not reads and "swarm_reads" not in receipt)
                or any(type(read) is not int or read >= sequence or read not in self._parts or read in self._delivered
                       for read in reads)
                or reads != sorted(set(reads))):
            raise ValueError("Darwin findings feedback must bind exact source reads to a settled decision.")
        if "swarm_reads" in receipt:
            self._confirm_swarm_delivery(receipt["swarm_reads"], sequence)
        self._delivered.update(reads)

    def _confirm_swarm_delivery(self, rows, sequence):
        message = "Darwin findings feedback does not match the admitted Swarm source receipts."
        if (not self.from_swarm or not isinstance(rows, list) or not rows
                or len(contract_bytes(rows)) > self.synthesis_bytes):
            raise ValueError(message)
        parts = {}
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(batch := row.get("batch_id"), str)
                    or type(index := row.get("range")) is not int or index not in self.relevant_ranges
                    or type(line := row.get("line")) is not int or (index, line) in parts):
                raise ValueError(message)
            source = self._swarm_sources(batch).get((index, line))
            if source is None or contract_bytes(source) != contract_bytes(row):
                raise ValueError(message)
            parts[index, line] = (0, source["text"], True, sequence)
        self._parts[sequence] = list(parts.items())
        self._delivered.add(sequence)
        self._swarm_projection = None
        self._swarm_rows = []

    def available_rows(self):
        parts = defaultdict(list)
        for receipt in sorted(self._delivered):
            for location, row in self._parts[receipt]:
                parts[location].append(row)
        return {location: joined for location, rows in parts.items()
                if (joined := joined_finding_line(rows)) is not None}

    def verdict(self, payload, through):
        return findings_verdict(self.recording.writer.id, self.manifest, self.available_rows(), payload, through,
                                allow_fenced_prose=self.allow_fenced_prose)

    def synthesis_excerpts(self, budget):
        if not budget:
            return None
        view = {
            "guidance": "These numbered excerpts have already reached a successful decision. "
                        "Cite the matching range and line. Use the final findings format when the evidence is sufficient.",
            "rows": [],
        }
        for (index, line), (_, text) in sorted(self.available_rows().items()):
            if index not in self.relevant_ranges:
                continue
            view["rows"].append({"range": index, "line": line, "text": text[:MAX_QUOTE],
                                 "complete_line": len(text) <= MAX_QUOTE})
            if len(contract_bytes(view)) > budget:
                view["rows"].pop()
        return view if view["rows"] else None

    def repair_feedback(self, response):
        if len(self.deferrals) >= self.repair_limit:
            return None
        review = check_findings_from_rows(self.policy, self.ranges, self.available_rows(), response,
                                          completion_required=False, prioritize_cited=True)
        if findings_pass(review):
            return None
        issues = [{key: row[key] for key in ("id", "issue")} for row in review["findings"] if "issue" in row]
        guidance = "Read any missing source and return a corrected complete report."
        if self.target_nested_gaps:
            available = self.available_rows()
            gaps = self._swarm_missing(available, self._swarm_candidates(available))
            guidance = "Return a corrected complete report using the verified numbered evidence."
            if gaps:
                guidance = ("Use agent_swarm with nested_read_targets for the uncovered lines and tell the leads to call "
                            "delegate_review with checked findings. Keep the evidence already verified.")
                if (view := self._gap_view(gaps, self.synthesis_bytes)) and view["ranges"]:
                    guidance += f" Uncovered source ranges: {contract_bytes(view).decode()}"
        text = (
            "The host could not verify all required findings. "
            f"Use the pinned findings contract. {guidance}\n"
            + json.dumps(issues, ensure_ascii=True)
        )
        if review["excerpts"]:
            text += "\nPreviously delivered numbered source excerpts:\n" + json.dumps(review["excerpts"], ensure_ascii=True)
        return text

    def confirm_deferral(self, iteration, completed):
        if (type(iteration) is not int or iteration < 1 or iteration != completed or iteration in self.deferrals
                or len(self.deferrals) >= self.repair_limit):
            raise ValueError("Darwin findings correction exceeds the recorded allowance.")
        self.deferrals.add(iteration)
