from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from llmcore.context.budgeting import ContextReserves, ContextWindowEvidence
from llmcore.exceptions import RequiredContextOverflow
from llmcore.models import Message, Role

from wairu.sessions.research_context import prepare_research_planning_context
from wairu.sessions.research_run import LITE_RESEARCH_PLAN, read_lite_research_plan, seal_lite_research_plan


async def test_research_planning_reserves_margin_and_uses_native_output_parameter():
    messages = [Message(role=Role.SYSTEM, content="Plan the study."), Message(role=Role.USER, content="Study A.")]
    preview = AsyncMock(return_value={"final_token_count": 75, "max_tokens_for_model": 100,
                                      "context_window_evidence": {"source": "configured_fallback"},
                                      "prepared_messages": [message.model_dump() for message in messages]})
    reserves = ContextReserves(reserved_response_tokens=80, safety_margin_tokens=10)
    llm = SimpleNamespace(preview_context_for_chat=preview, default_context_reserves=reserves,
                          get_model_card=lambda *_: None)
    provider = SimpleNamespace(get_supported_parameters=lambda _: {"max_completion_tokens"}, get_name=lambda: "test")
    evidence, options = await prepare_research_planning_context(llm, provider, "configured", "model", messages, 75)
    assert options == {"max_completion_tokens": 15}
    assert evidence == {"decision": "admitted", "input_tokens": 75, "model_window": 100,
                        "wairu_input_limit": 75, "output_tokens": 15, "safety_margin_tokens": 10,
                        "window_source": "configured_fallback"}
    assert preview.await_args.kwargs["local_only"] is True
    assert preview.await_args.kwargs["context_reserves"] is reserves


async def test_research_planning_reports_required_input_excluding_reserves():
    error = RequiredContextOverflow("model", 100, 96, 89, 11, source="chat_request")
    error.context_window_evidence = ContextWindowEvidence(100, "model_card")
    llm = SimpleNamespace(preview_context_for_chat=AsyncMock(side_effect=error),
                          default_context_reserves=ContextReserves(80, 10))
    messages = [Message(role=Role.SYSTEM, content="Plan the study."), Message(role=Role.USER, content="Study A.")]
    evidence, options = await prepare_research_planning_context(llm, None, "configured", "model", messages, 0)
    assert options == {}
    assert evidence["decision"] == "model_window"
    assert evidence["input_tokens"] == 96 and evidence["model_window"] == 100
    assert evidence["window_source"] == "model_card"


def test_lite_plan_reads_older_versions_and_validates_private_context():
    record = seal_lite_research_plan("study", ["Read the source"])
    assert read_lite_research_plan({LITE_RESEARCH_PLAN: record}, "study") == record and record["version"] == 1
    with pytest.raises(ValueError, match="planning context"):
        seal_lite_research_plan("study", [], context={"decision": "input_cap", "input_tokens": 100,
                                                     "model_window": 2048, "wairu_input_limit": 32,
                                                     "output_tokens": 0, "safety_margin_tokens": 0,
                                                     "window_source": "configured_fallback", "private_text": "goal input"})
