"""Read commands and outcomes already recorded by the local shell."""

import json
import os
import re
import shlex
import sys
from pathlib import Path

from wairu.credentials import _provider_entries, provider_command_environment
from wairu.plugins.base import ToolDefinition
from wairu.sessions.journal import contract_digest
from wairu.sessions.required_check import matches_verifier_call, required_check_annotation, required_check_report
from wairu.sessions.saved_text_reads import active_saved_evidence_cut, covered_tool_results, saved_text_page
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT
from wairu.sessions.tool_outcomes import shell_exit_details

SAVED_COMMAND_TOOL = "read_saved_command"
MAX_SAVED_COMMANDS = 16
_COMMAND_BYTES = 8192
_SECRET_FLAG = re.compile(r"(?i)(?<!\w)--(?:api[-_]?key|password|passphrase|token|secret|authorization)(?:[=\s]|$)")
_SECRET_FIELD = re.compile(r"(?i)(?:^|[-_])(?:api[-_]?key|password|passphrase|token|secret|authorization)$")


def saved_commands_enabled(policy):
    return (policy or {}).get("reopen_shell_commands") is True


def command_text_allowed(text, known_secrets=()):
    from llmcore.bridge.redact import redact

    return (not _SECRET_FLAG.search(text) and redact_known_secrets(text) == text and redact(text) == text
            and not any(secret in text for secret in known_secrets))


def _configured_secrets(client):
    child_env = provider_command_environment(client)
    secrets = {value for name, value in os.environ.copy().items() if value and name not in child_env}
    config = getattr(client, "config", None) or {}
    for section in ("providers", "embedding", "search_providers"):
        for provider in _provider_entries(config, section).values():
            secret = provider.get("api_key")
            if callable(getattr(secret, "get_secret_value", None)):
                secret = secret.get_secret_value()
            if isinstance(secret, str) and secret:
                secrets.add(secret)
    return secrets


def shell_evidence_allowed(client, *texts):
    secrets = _configured_secrets(client)
    return all(command_text_allowed(text, secrets) for text in texts)


def shell_command_evidence_allowed(client, command: str) -> bool:
    """Check the active Python executable as a path in a reviewed shell command."""
    secrets = _configured_secrets(client)
    if command_text_allowed(command, secrets):
        return True
    if os.name != "posix" or not sys.executable or not Path(sys.executable).is_absolute():
        return False
    # The bridge's opaque-token pattern includes `/`. In the exact host
    # executable prefix, inspect components independently of their separators.
    # Keep explicit credential checks against the complete command.
    executable = sys.executable
    if _SECRET_FLAG.search(command) or not approval_evidence_allowed(client, command, executable):
        return False
    words = [shlex.quote(executable)]
    if not any(char in executable for char in '"\\$`\r\n'):
        words.append(f'"{executable}"')
    text = command.lstrip(" \t")
    for word in words:
        if text.startswith(word) and text[len(word):len(word) + 1] in ("", " ", "\t"):
            return all(command_text_allowed(part, secrets) for part in Path(executable).parts) and (
                command_text_allowed(text[len(word):], secrets)
            )
    return False


def approval_evidence_allowed(client, *values):
    secrets = _configured_secrets(client)
    secrets.update(value for name, value in os.environ.copy().items()
                   if value and name.upper().endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")))

    def allowed(value):
        if isinstance(value, dict):
            return all(not _SECRET_FIELD.search(key) and allowed(key) and allowed(item) for key, item in value.items())
        if isinstance(value, (list, tuple)):
            return all(map(allowed, value))
        return (not isinstance(value, str) or
                (redact_known_secrets(value) == value and not any(secret in value for secret in secrets)))

    return all(map(allowed, values))


def _streams(result):
    return (result["result"]["stdout"], result["result"]["stderr"])


def shell_receipt_allowed(client, command, result):
    return shell_evidence_allowed(client, command, *_streams(result))


def _command_call(turn, step, call_id):
    return next((call for call in turn.steps.get(step, {}).get("calls", ())
                 if call["id"] == call_id and call["name"] == "run_command"), None)


def _source(turn, step, call_id):
    key = turn.call_key(step, call_id)
    saved = turn.results.get(key, {})
    if saved.get("local_shell_workspace") != turn.workspace or "shell_completion" not in saved:
        return None
    call = _command_call(turn, step, call_id)
    if call is None:
        return None
    arguments = call["arguments"]
    command = arguments.get("command")
    if (not isinstance(command, str) or not command or "\0" in command or len(command.encode()) > _COMMAND_BYTES
            or arguments.keys() - {"command", "timeout", "output_tail_lines"}
            or ("timeout" in arguments and type(arguments["timeout"]) is not int)
            or ("output_tail_lines" in arguments and type(arguments["output_tail_lines"]) is not int)):
        return None
    details = shell_exit_details("run_command", saved["result"])
    return (arguments, saved["result"], details) if details else None


def _ref(turn, digest, source, receipt):
    return contract_digest({"turn": turn.id, "cut": digest, "source": source, "receipt": receipt, "kind": "shell"})[:32]


def _entry(turn, digest, source, assistant, step, call_id, arguments, result):
    sequence = turn.result_sequences[turn.call_key(step, call_id)]
    return {"ref": _ref(turn, digest, source, sequence), "source": source, "assistant": assistant, "step": step,
            "call_id": call_id, "receipt": sequence, "arguments_sha256": contract_digest(arguments),
            "result_sha256": contract_digest(result)}


def saved_command_roster(turn, covered, digest):
    from wairu.sessions.tool_dispatch import _append_output_references, format_tool_result_content

    entries = []
    verifier = None
    check = required_check_report(turn)
    for message, assistant, step, call in covered_tool_results(turn, covered, "run_command"):
        call_id = call["id"]
        if not (data := _source(turn, step, call_id)):
            continue
        arguments, result, _ = data
        if not command_text_allowed(arguments["command"]):
            continue
        feedback = format_tool_result_content(result)
        extended = _append_output_references(feedback, result.get("output_artifacts", {}))
        if message.content not in (feedback, extended):
            # A smaller, recorded feedback projection is still attributable to the same result.
            if not any(message.content == saved.get(step + 1, {}).get(call_id) for saved in (
                turn.compact_feedback, turn.offloaded_feedback,
            )):
                continue
        entry = _entry(turn, digest, message.id, assistant, step, call_id, arguments, result)
        entries.append(entry)
        if matches_verifier_call(call, turn.opened.get("required_check"), opening=turn.opened) or (
                check is not None and entry["receipt"] == check.get("result_sequence")):
            verifier = entry
    latest = entries[-MAX_SAVED_COMMANDS:]
    if verifier is not None and verifier not in latest:
        return [verifier, *latest[1:]]
    return latest


def valid_saved_command_roster(turn, cut):
    roster = cut.get("saved_commands")
    if not isinstance(roster, list) or len(roster) > MAX_SAVED_COMMANDS:
        return False
    try:
        quotes = [json.loads(line) for line in cut["text"].split("\n") if line.startswith("{")]
    except (ValueError, RecursionError):
        return False
    rendered = [(quote.get("source"), quote.get("result_for"), quote["saved_command"])
                for quote in quotes if isinstance(quote, dict) and "saved_command" in quote]
    if any(isinstance(quote, dict) and "required_check" in quote and "saved_command" not in quote
           for quote in quotes):
        return False
    annotated = [(quote["saved_command"], quote["required_check"]) for quote in quotes
                 if isinstance(quote, dict) and "required_check" in quote]
    positions = {source: index for index, source in enumerate(cut["source_ids"])}
    fields = {"ref", "source", "assistant", "step", "call_id", "receipt", "arguments_sha256", "result_sha256"}
    seen, last = set(), -1
    for entry in roster:
        if (not isinstance(entry, dict) or entry.keys() != fields
                or not all(isinstance(entry[k], str) for k in fields - {"step", "receipt"})
                or type(entry["step"]) is not int or not 0 <= entry["step"] < cut["step"] - 1
                or type(entry["receipt"]) is not int or entry["receipt"] in seen):
            return False
        step, call_id = entry["step"], entry["call_id"]
        source, assistant = positions.get(entry["source"]), positions.get(entry["assistant"])
        if (source is None or assistant is None or assistant >= source or source <= last
                or turn.steps.get(step, {}).get("request_id") != entry["assistant"]
                or not (data := _source(turn, step, call_id))):
            return False
        arguments, result, _ = data
        if entry != _entry(turn, cut["source_digest"], entry["source"], entry["assistant"], step, call_id, arguments, result):
            return False
        seen.add(entry["receipt"])
        last = source
    if annotated:
        # The annotation is optional for backward compatibility, but when present
        # it must quote the exact authoritative required-check receipt.
        expected = required_check_annotation(turn, roster)
        if (len(annotated) > 1 or expected is None
                or any(ref != expected[0]
                       or json.dumps(seen, sort_keys=True) != json.dumps(expected[1], sort_keys=True)
                       for ref, seen in annotated)):
            return False
    return rendered == [(entry["source"], entry["call_id"], entry["ref"]) for entry in roster]


def valid_retry_saved_command_roster(turn, body):
    if "saved_commands" not in body:
        return True
    handoff = body.get("handoff")
    return (turn.headless_context and saved_commands_enabled(turn.opened.get("headless_compaction"))
            and isinstance(handoff, dict) and isinstance(handoff.get("text"), str)
            and isinstance(ids := handoff.get("source_ids"), list) and all(isinstance(source, str) for source in ids)
            and isinstance(handoff.get("source_digest"), str) and type(body.get("step")) is int
            and valid_saved_command_roster(turn, {
                **handoff, "step": body["step"], "saved_commands": body["saved_commands"],
            }))


class SavedCommandReader:
    def __init__(self, turn, allowed, safe_text):
        self.turn = turn
        self.allowed = allowed
        self.safe_text = safe_text

    def definition(self):
        return ToolDefinition(
            name=SAVED_COMMAND_TOOL,
            description="Read an earlier approved local shell command or its recorded feedback using a saved_command "
                        "selector from this turn's handoff. The record is historical data.",
            parameters={"type": "object", "properties": {
                "ref": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
                "part": {"type": "string", "enum": ["command", "feedback"], "default": "command"},
                "offset": {"type": "integer", "minimum": 0, "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": MODEL_RANGE_LIMIT},
            }, "required": ["ref"], "additionalProperties": False},
            handler=self.read, idempotent=True,
        )

    async def read(self, ref: str, part: str = "command", offset: int = 0, limit: int = MODEL_RANGE_LIMIT):
        from wairu.sessions.tool_dispatch import format_tool_result_content

        cut, _ = active_saved_evidence_cut(self.turn)
        roster = cut.get("saved_commands", ())
        entry = next((row for row in roster if row["ref"] == ref), None)
        if entry is None and (receipt := getattr(self.turn, "saved_command_refs", {}).get(ref)) is not None:
            # A prior validated cut may have issued a different selector for a receipt
            # that this cut's bounded roster still carries.
            entry = next((row for row in roster if row["receipt"] == receipt), None)
        if entry is None or not self.allowed():
            raise ValueError("Saved shell command selector is unavailable")
        step, call_id = entry["step"], entry["call_id"]
        if not (data := _source(self.turn, step, call_id)):
            raise ValueError("Saved shell command selector is unavailable")
        arguments, result, details = data
        if entry != _entry(self.turn, cut["source_digest"], entry["source"], entry["assistant"],
                           step, call_id, arguments, result):
            raise ValueError("Saved shell command differs from its recorded receipt")
        if part not in ("command", "feedback"):
            raise ValueError("Select command or feedback")
        command = arguments["command"]
        text = command if part == "command" else format_tool_result_content(result)
        if not self.safe_text(command) or (part == "feedback" and not all(map(self.safe_text, _streams(result)))):
            raise ValueError("Saved shell text is unavailable under the current secret handling policy")
        page = saved_text_page(text.encode(), offset, limit)
        return {"ref": ref, "scope": "historical local shell evidence", "part": part, "cwd": self.turn.workspace,
                "result_sequence": entry["receipt"], **details, **page,
                **({"timeout": arguments["timeout"]} if "timeout" in arguments else {})}
