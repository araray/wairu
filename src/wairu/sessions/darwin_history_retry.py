"""Prepare one smaller request after a definite Darwin decision refusal."""

import json
import re

from llmcore.context.recovery import (
    ChatInputRejection,
    ContextRequestRejected,
    LocalInputLimitRejection,
)

from wairu.sessions.darwin_retry import provider_request_digest

HISTORY_RETRY = "darwin_history_retry"
HISTORY_RETRY_OF = "darwin_history_retry_of"
HISTORY_RETRY_OPTION = "retry_history_iterations"


def retry_history_iterations(config):
    limit = config.get(HISTORY_RETRY_OPTION, 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("[wairu.darwin].retry_history_iterations must be a nonnegative integer.")
    return limit


def rejection_receipt(proof):
    if not isinstance(proof, dict):
        raise ValueError("Invalid Darwin history rejection.")
    receipt_type = LocalInputLimitRejection if "input_limit" in proof else ChatInputRejection
    try:
        return receipt_type(**proof)
    except TypeError as exc:
        raise ValueError("Invalid Darwin history rejection.") from exc


class DarwinHistoryRetry:
    """Keep the alternate rendering private and bind it to the recorded attempt."""

    def __init__(self, recording, iterations):
        self.recording = recording
        self.iterations = iterations
        self._original = ()
        self._alternate = None

    @property
    def pending(self):
        return self.recording.pending_history_retry()

    def registry(self, registry):
        if not callable(getattr(registry, "render_messages", None)):
            raise ValueError("Darwin history retry requires role-structured prompts.")
        retry = self

        class HistoryPrompts:
            def __getattr__(self, name):
                return getattr(registry, name)

            def render_messages(self, template, variables):
                original = registry.render_messages(template, variables)
                if template in {"thinking_prompt", "native_thinking_prompt"}:
                    retry.render_alternate(registry, template, variables, original)
                return original

        return HistoryPrompts()

    def render_alternate(self, registry, template, variables, original):
        self._alternate = None
        try:
            history = json.loads(variables.get("history", ""))
        except (TypeError, ValueError):
            return
        rows = history.get("recent_iterations") if isinstance(history, dict) else None
        if not isinstance(rows, list) or len(rows) <= self.iterations:
            return
        alternate = registry.render_messages(template, {**variables, "history": json.dumps({
            **history,
            "recent_iterations": rows[-self.iterations:],
            "older_iterations_omitted": len(rows) - self.iterations,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))})
        if (original and alternate and original[:-1] == alternate[:-1]
                and original[-1]["role"] == alternate[-1]["role"] == "user"
                and 0 < len(alternate[-1]["content"].encode()) < len(original[-1]["content"].encode())):
            self._original = tuple((row["role"], row["content"]) for row in original)
            self._alternate = alternate[-1]["content"]

    def shorter(self, wire):
        messages = list(wire["context"])
        if self._alternate is None or len(messages) != len(self._original):
            return None
        prior, last = messages[:-1], messages[-1]
        role, content = self._original[-1]
        if (tuple((item.role, item.content) for item in prior) != self._original[:-1]
                or role != last.role or not last.content.startswith(content)):
            return None
        # Preserve metadata and any guidance appended by the host after rendering.
        messages[-1] = last.model_copy(update={"content": self._alternate + last.content[len(content):], "tokens": None})
        return {**wire, "context": messages}

    def refusal(self, number, route, phase, wire, failure):
        if not isinstance(failure, ContextRequestRejected) or type(failure.receipt) not in (
            ChatInputRejection, LocalInputLimitRejection,
        ):
            return None
        proof = failure.receipt
        if route != (proof.provider, proof.instance, proof.model) or (alternate := self.shorter(wire)) is None:
            return None
        digest = provider_request_digest(*route, phase, alternate)
        return {"attempt": number, "rejection": proof.record(), "replacement": digest} if digest else None


def valid_replacement_digest(digest):
    return isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None


def history_retry_binding(prior, route, phase, wire):
    from wairu.sessions.darwin_stream import DarwinStop

    proof = rejection_receipt(prior["rejection"])
    if (phase != "think" or route != (proof.provider, proof.instance, proof.model)
            or provider_request_digest(*route, phase, wire) != prior["replacement"]):
        raise DarwinStop("history_retry_changed", "The shorter Darwin request changed since rejection. Review the turn.")
    return {HISTORY_RETRY_OF: prior["attempt"]}
