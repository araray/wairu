"""Join Darwin reviews and effects to exact native decisions and trace calls."""

import re

from wairu.sessions.darwin_approval import reviewed_arguments
from wairu.sessions.journal import contract_digest
from wairu.sessions.trace_context import PUBLIC_TOOLS


def valid_trace_call(link) -> bool:
    return (isinstance(link, dict) and link.keys() == {"run", "call"}
            and isinstance(link["run"], str) and re.fullmatch(r"[0-9a-f]{32}", link["run"]) is not None
            and type(link["call"]) is int and 0 < link["call"] < 2**63)


class DarwinToolLineage:
    def __init__(self):
        self.pending_review = None
        self._signature = None
        self._reviews = {}
        self._dispatches = {}
        self.effects = {}
        self.editor_reviews: dict[int, tuple[int, str]] = {}

    @staticmethod
    def _bind(index, trace_call, coordinates):
        if not valid_trace_call(trace_call):
            return
        key = trace_call["run"], trace_call["call"]
        if index.setdefault(key, coordinates) != coordinates:
            raise ValueError("Darwin journal reuses a capture's tool call coordinate.")

    def observe(self, sequence, body, recording):
        if (review := body.get("pending_approval")) and not recording.extra.get("pending_approval"):
            act = review.get("act") or {}
            action = act.get("action") or {}
            name, iteration = action.get("name"), act.get("iteration")
            if isinstance(name, str) and isinstance(arguments := action.get("arguments"), dict):
                editor = (getattr(recording, "opening", {}).get("editor_buffer_guard") is True
                          and type(iteration) is int and iteration > 0)
                if editor:
                    self.editor_reviews[sequence] = iteration, name
                if editor or name in PUBLIC_TOOLS:
                    self._signature = contract_digest({"tool": name, "arguments": reviewed_arguments(arguments, review)})
                    self.pending_review = {"review_at": sequence, "tool": name}
            decision = recording.extra.get("pending_native_decision") or {}
            proposal = decision.get("proposal") or {}
            if (self.pending_review and decision.get("path_correction") == review.get("path_correction")
                    and all(key in act and proposal.get(key) == act[key] for key in ("action", "session_id", "iteration"))):
                number = decision.get("attempt")
                attempt = recording.attempts.get(number, {})
                if (attempt.get("phase"), attempt.get("outcome")) == ("think", "completed"):
                    self.pending_review.update(model_call=number, attempt_at=recording.attempt_sequences[number])
        if (trace_call := body.get("darwin_review_trace")) and self.pending_review:
            self._bind(self._reviews, trace_call, self.pending_review)
        if "pending_approval" in body and body["pending_approval"] is None:
            previous = recording.extra.get("pending_approval") or {}
            effect = body.get("darwin_effect") or {}
            if (self.pending_review and previous.get("decision") in ("waiting", "approved") and effect.get("state") == "started"
                    and effect.get("signature") == self._signature and effect.get("tool") == self.pending_review["tool"]):
                linked = {**self.pending_review, "effect_at": sequence, "effect": effect["id"]}
                self.effects[effect["id"]] = linked
                self._bind(self._dispatches, effect.get("trace_call"), linked)
            self.pending_review = self._signature = None

    @staticmethod
    def coordinates(link):
        return {key: value for key, value in link.items() if key != "tool"} if link else {}

    def trace_link(self, run, call, tool, *, effect=False):
        key = run, call
        link = self._dispatches.get(key)
        if not effect and link is None:
            link = self._reviews.get(key)
        if link and tool in PUBLIC_TOOLS and link["tool"] == tool:
            return self.coordinates(link)
        return {}
