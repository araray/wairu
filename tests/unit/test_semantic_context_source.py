# tests/unit/test_semantic_context_source.py
"""
Unit tests for AutonomousSession._register_semantic_context_source.

The semantic (RAG) context source is registered on the ContextSynthesizer
only when the semantiscan API is available (memory integration enabled).
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from wairu.sessions.manager import AutonomousSession


def _bare_session() -> AutonomousSession:
    """Build an AutonomousSession without running the heavy initialize()."""
    session = AutonomousSession.__new__(AutonomousSession)
    session._context_synthesizer = MagicMock()
    session._runtime_config = {
        "wairu": {"semantiscan": {"collection": "code", "strategy": "hybrid"}}
    }
    return session


def test_semantic_source_registered_when_api_present():
    session = _bare_session()
    api = MagicMock()
    api.retrieve = AsyncMock(return_value=[{"content": "chunk"}])
    session._semantiscan_api = api

    session._register_semantic_context_source()

    call = session._context_synthesizer.add_source.call_args
    assert call is not None, "add_source was not called"
    assert call.args[0] == "semantic"
    assert call.kwargs.get("priority") == 90


def test_semantic_source_skipped_when_no_api():
    session = _bare_session()
    session._semantiscan_api = None

    session._register_semantic_context_source()

    session._context_synthesizer.add_source.assert_not_called()


def test_semantic_source_skipped_when_no_synthesizer():
    session = _bare_session()
    session._context_synthesizer = None
    session._semantiscan_api = MagicMock()

    # Should be a no-op (and must not raise) when there is no synthesizer.
    session._register_semantic_context_source()
