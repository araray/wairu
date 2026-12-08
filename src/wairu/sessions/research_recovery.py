"""Bind interrupted research calls to their original private evidence store."""

from wairu.sessions.journal import contract_digest

RESEARCH_JOB_TOOLS = frozenset({
    "research_start", "research_job_status", "research_resume", "research_pause", "research_cancel",
})
RESEARCH_JOB_RECOVERED = "research_job_progress_observed"


def bind_research_job(definition, source, call):
    from wairu.plugins.builtin.web import WebPlugin
    from wairu.subagents import ScopedToolSource

    name = call["name"]
    if (name not in RESEARCH_JOB_TOOLS or definition is None or not definition.idempotent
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
    return web, {"research_job": contract_digest({
        "version": 1, "scope": scope, "name": name, "arguments": call["arguments"],
    })}
