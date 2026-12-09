"""Verify the query and excerpts behind a scoped code synthesis reply."""

import hmac
import json
from secrets import token_bytes

from wairu.sessions.evidence_probe import evidence_probe, unique_json_object

EVIDENCE_HEADER = "Verified source excerpts (JSON Lines):\n"


def _rank(row):
    rank = row.get("rank") if isinstance(row, dict) else None
    if type(rank) is not int or rank < 1:
        raise ValueError("Expected a positive source rank")
    return rank


class PreparedCodeQuery:
    """Attach prepared evidence only to the adapter that returned the answer."""

    def __init__(self, query, guidance, excerpts):
        from llmcore.context.guidance import prepend_request_guidance
        from llmcore.routing.context_manifest import (
            AttemptContextPolicy,
            PreparedTextProbe,
            prepared_text_identity,
        )

        key = token_bytes(32)
        self.identify = lambda text: prepared_text_identity(key, text)
        self.question = self.identify(query)
        expected = self.identify(prepend_request_guidance(query, guidance))

        def digest(value):
            encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
            return hmac.digest(key, encoded, "sha256")

        self.compare_excerpts = evidence_probe(digest, excerpts, _rank, len(excerpts))
        options = {}
        if hasattr(AttemptContextPolicy, "prepared_query_observer"):
            options["prepared_query_observer"] = self.observe_query
        self.policy = AttemptContextPolicy(key, text_probe=PreparedTextProbe(system=None, query=expected), **options)
        self._prepared = {}
        self._entered = {}
        self.result = {"status": "unavailable"}

    def observe_query(self, attempt_id, text):
        identity = self.identify(text)
        if identity is None or identity == self.policy.text_probe.query:
            return
        guidance, separator, question = text.partition("\n\n")
        if identity == self.question:
            lines = []
        elif not separator or self.identify(question) != self.question:
            self._prepared[attempt_id] = {"state": "unrecognized_query"}
            return
        elif guidance == EVIDENCE_HEADER.rstrip("\n"):
            lines = []
        elif guidance.startswith(EVIDENCE_HEADER):
            lines = guidance[len(EVIDENCE_HEADER):].split("\n")
        else:
            self._prepared[attempt_id] = {"state": "unsupported_evidence"}
            return
        try:
            observed = [json.loads(line, object_pairs_hook=unique_json_object) for line in lines]
            passages, coverage = self.compare_excerpts(observed)
        except (TypeError, ValueError, OverflowError, RecursionError):
            self._prepared[attempt_id] = {"state": "unsupported_evidence"}
        else:
            prepared_count = coverage.pop("count")
            self._prepared[attempt_id] = {"state": "observed", "prepared_count": prepared_count,
                                         "passages": passages, **coverage}

    def observe(self, event):
        identity = event.request_id, event.attempt_id
        if event.phase == "adapter_entered":
            matches = getattr(event.context_manifest, "prepared_text", ())
            query = next((row for row in matches if row.source == "query"), None)
            evidence = self._prepared.pop(event.attempt_id, None)
            if query is not None:
                self._entered[identity] = {
                    "status": query.status,
                    **({"position": query.position} if query.position is not None else {}),
                    **({"evidence": evidence} if query.status == "changed" and evidence is not None else {}),
                }
        elif event.phase == "finished":
            observation = self._entered.pop(identity, None)
            self._prepared.pop(event.attempt_id, None)
            if event.outcome == "returned":
                self.result = observation or {"status": "unavailable"}
