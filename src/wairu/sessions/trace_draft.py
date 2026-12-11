"""A single draft's bounded, transient preparation evidence."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import blake2b
from secrets import token_bytes

from wairu.sessions.trace_context import PUBLIC_TOOLS, manifest_fields, validate_manifest


def _draft_tag(key, text):
    return blake2b(text.strip().encode(), key=key, digest_size=24, person=b"wairu-draft").digest()


@dataclass
class DraftContext:
    scope: tuple[str, str, str]
    history: str
    key: bytes = field(repr=False)
    prompt_tag: bytes = field(repr=False)
    routes: dict = field(default_factory=dict, repr=False)

    @classmethod
    def start(cls, scope, history, text):
        key = token_bytes(32)
        return cls(scope, history, key, _draft_tag(key, text))

    def matches(self, scope, history, text):
        return self.scope == scope and self.history == history and self.prompt_tag == _draft_tag(self.key, text)

    @staticmethod
    def route(details):
        return tuple(details.get(name) for name in ("provider", "configured_instance", "model"))

    def capture(self, details, tools):
        try:
            from llmcore.routing.context_manifest import AttemptContextPolicy, capture_context
        except ImportError:
            raise ValueError("Tracking a draft requires llmcore context manifests") from None

        from wairu.sessions.trace_context import estimate_fields

        policy = AttemptContextPolicy(self.key, PUBLIC_TOOLS)
        messages = details["prepared_messages"]
        manifest = manifest_fields(capture_context(policy, messages, tools, None))
        manifest["estimated_budget"] = estimate_fields(details)
        manifest["truncation_observed"] = details.get("context_truncation_applied")
        evidence = details.get("preparation_evidence") or {}
        sources = evidence.get("sources")
        if isinstance(sources, (list, tuple)) and len(sources) == len(messages):
            manifest["preparation"] = {
                "source_counts": dict(Counter(sources)),
                "positions": [sources[row[0] - 1] for row in manifest["messages"]["blocks"]],
                "changes": [list(change) for change in evidence.get("changes", ())],
            }
        self.routes[self.route(details)] = validate_manifest(manifest)

    def compare(self, attempt, manifest):
        from wairu.sessions.trace_context import draft_difference

        if not self.routes:
            return {"status": "draft_preparation_unavailable"}
        before = self.routes.get(self.route(attempt))
        if before is None:
            return {"status": "route_not_previewed"}
        if manifest is None:
            return {"status": "adapter_input_unavailable"}
        return draft_difference(before, validate_manifest(manifest))
