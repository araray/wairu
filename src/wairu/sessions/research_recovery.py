"""Bind interrupted research calls to their original private evidence store."""

from wairu.sessions.journal import contract_digest

RESEARCH_JOB_TOOLS = frozenset({
    "research_start", "research_job_status", "research_resume", "research_pause", "research_cancel",
})
RESEARCH_JOB_RECOVERED = "research_job_progress_observed"
RESEARCH_CLAIM_RECOVERED = "research_claim_reconciled"
RESEARCH_RECOVERABLE_TOOLS = RESEARCH_JOB_TOOLS | {"research_claim"}


def claim_request_id(
    job_id, entity_id, feature_key, statement, evidence=None, entity_anchors=None, status="supported",
    examined_source_ids=None, entity_aliases=None,
):
    """Bind the same compact claim submission to the same local receipt."""
    fields = ("snapshot_id", "extraction_id", "text_start", "text_end", "quote_sha256")

    def references(items, keys):
        if not all(isinstance(item, dict) for item in items or ()):
            raise ValueError("Supply citation references as objects")
        return [[item.get(field) for field in keys] for item in items or ()]

    return contract_digest({
        "version": 1, "job_id": job_id, "entity_id": entity_id, "feature_key": feature_key,
        "statement": statement, "status": status, "examined_source_ids": examined_source_ids or [],
        "entity_aliases": entity_aliases or [], "evidence": references(evidence, (*fields, "stance")),
        "entity_anchors": references(entity_anchors, fields),
    })


def bind_research_job(definition, source, call):
    from wairu.plugins.builtin.web import WebPlugin
    from wairu.subagents import ScopedToolSource

    name = call["name"]
    if (name not in RESEARCH_RECOVERABLE_TOOLS or definition is None or not definition.idempotent
            or definition.execution_target == "remote" or definition.name != name):
        return None
    handler = definition.handler
    if source is not None and (type(source) is not ScopedToolSource or source.direct_handler(name) is not handler):
        return None
    web = getattr(handler, "__self__", None)
    if type(web) is not WebPlugin or getattr(handler, "__func__", None) is not getattr(WebPlugin, name):
        return None
    scope = web.recorded_job_scope()
    if scope is None:
        return None
    if name == "research_claim":
        scope = {**scope, "claim_limits": (web.research_max_report_items, web.research_page_max_chars)}
    return web, {"research_job": contract_digest({
        "version": 1, "scope": scope, "name": name, "arguments": call["arguments"],
    })}
