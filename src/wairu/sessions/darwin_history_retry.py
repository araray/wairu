"""Prepare one smaller request after a definite Darwin phase refusal."""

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
SYNTHESIS_REPLY = "darwin_synthesis_retry_reply"
SYNTHESIS_ADOPTED = "darwin_synthesis_retry_adopted"
SYNTHESIS_REASONS = frozenset({"forced_finalize", "synthesis_fallback", "progress_stall_finalized"})
_PHASES = {"thinking_prompt": "think", "native_thinking_prompt": "think", "finalize_prompt": "finalize"}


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

    def __init__(self, recording, iterations, *, excerpt_chars=None, finalize_iterations=0, finalize_excerpt_chars=None):
        self.recording = recording
        self._limits = {"think": (iterations, excerpt_chars), "finalize": (finalize_iterations, finalize_excerpt_chars)}
        self._clip_history = None
        if excerpt_chars is not None or finalize_excerpt_chars is not None:
            try:
                from llmcore.agents.cognitive.history_projection import clip_retry_history
            except ImportError as exc:
                raise ValueError("The installed llmcore cannot apply Darwin retry excerpts.") from exc
            self._clip_history = clip_retry_history
        self._original = ()
        self._alternate = None
        self._phase = None
        self._synthesis_reason = None

    def enabled(self, phase):
        return phase in self._limits and self._limits[phase][0] > 0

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
                if retry.enabled(phase := _PHASES.get(template)):
                    retry.render_alternate(registry, template, variables, original, phase)
                return original

        return HistoryPrompts()

    def render_alternate(self, registry, template, variables, original, phase):
        self._alternate = None
        self._phase = phase
        self._synthesis_reason = variables.get("reason") if phase == "finalize" else None
        if phase == "finalize" and self._synthesis_reason not in SYNTHESIS_REASONS:
            return
        iterations, excerpt_chars = self._limits[phase]
        try:
            history = json.loads(variables.get("history", ""))
        except (TypeError, ValueError):
            return
        rows = history.get("recent_iterations") if isinstance(history, dict) else None
        if not isinstance(rows, list) or not rows:
            return
        retained = rows[-iterations:]
        omitted = len(rows) - len(retained)
        clipped = self._clip_history(retained, excerpt_chars, keep_tail=True) if excerpt_chars is not None else False
        if not omitted and not clipped:
            return
        alternate = registry.render_messages(template, {**variables, "history": json.dumps({
            **history,
            "recent_iterations": retained,
            "older_iterations_omitted": omitted,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":"))})
        if (original and alternate and original[:-1] == alternate[:-1]
                and original[-1]["role"] == alternate[-1]["role"] == "user"
                and 0 < len(alternate[-1]["content"].encode()) < len(original[-1]["content"].encode())):
            self._original = tuple((row["role"], row["content"]) for row in original)
            self._alternate = alternate[-1]["content"]

    def shorter(self, wire, phase):
        messages = list(wire["context"])
        if self._alternate is None or self._phase != phase or len(messages) != len(self._original):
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
        if route != (proof.provider, proof.instance, proof.model) or (alternate := self.shorter(wire, phase)) is None:
            return None
        digest = provider_request_digest(*route, phase, alternate)
        if not digest:
            return None
        return {
            "attempt": number, "rejection": proof.record(), "replacement": digest,
            **({"reason": self._synthesis_reason} if phase == "finalize" else {}),
        }


def valid_replacement_digest(digest):
    return isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None


def history_retry_binding(prior, route, phase, wire):
    from wairu.sessions.darwin_stream import DarwinStop

    proof = rejection_receipt(prior["rejection"])
    if (phase != prior["phase"] or route != (proof.provider, proof.instance, proof.model)
            or provider_request_digest(*route, phase, wire) != prior["replacement"]):
        raise DarwinStop("history_retry_changed", "The shorter Darwin request changed since rejection. Review the turn.")
    return {HISTORY_RETRY_OF: prior["attempt"]}
