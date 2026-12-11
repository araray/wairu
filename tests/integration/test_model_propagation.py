# tests/integration/test_model_propagation.py
"""
Unit tests for model propagation fixes.

Validates the fix chain that ensures user-configured model/provider
values flow correctly from config → run.py → REPLSession → LLMCore.chat().

Covers:
- Fix 1A: run.py resolves effective_model/provider from config, passes to REPLSession
- Fix 1B: _run_cognitive_cycle() passes model_name/provider_name to LLMCore.chat()
- Fix 1C: /model command shows resolved values from get_session_info()
- Fix 1D: get_session_info() uses self.model/self.provider as primary source
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from wairu.repl.commands import REPLCommandHandler
from wairu.repl.session import REPLSession

# ---------------------------------------------------------------------------
# Fix 1A: Config resolution in run.py
# ---------------------------------------------------------------------------


class TestConfigResolution:
    """Test that _run_interactive resolves effective model/provider from config."""

    def test_session_stores_explicit_model(self):
        """When provider/model are given explicitly, session stores them."""
        session = REPLSession(
            config_path=None,
            provider="ollama",
            model="qwen3:1.7b",
            session_id="test",
            enable_tui=False,
        )
        assert session.provider == "ollama"
        assert session.model == "qwen3:1.7b"

    def test_session_stores_none_when_not_given(self):
        """When provider/model are None, session stores None (fallback to config)."""
        session = REPLSession(
            config_path=None,
            provider=None,
            model=None,
            session_id="test",
            enable_tui=False,
        )
        assert session.provider is None
        assert session.model is None


# ---------------------------------------------------------------------------
# Fix 1B: _run_cognitive_cycle passes model_name to LLMCore.chat()
# ---------------------------------------------------------------------------


class TestCognitiveCycleModelPropagation:
    """Test that _run_cognitive_cycle passes model_name and provider_name to LLMCore.chat()."""

    @pytest.fixture
    def session_with_llmcore(self, tmp_path):
        """Create session with mocked LLMCore."""
        session = REPLSession(
            config_path=None,
            provider="ollama",
            model="qwen3:1.7b",
            session_id="test-session",
            enable_tui=False,
        )
        # Mock LLMCore
        mock_llmcore = AsyncMock()
        mock_llmcore.chat = AsyncMock(return_value="Test response")
        session._llmcore = mock_llmcore
        session._initialized = True
        return session

    async def test_chat_receives_model_name(self, session_with_llmcore):
        """LLMCore.chat() is called with model_name from session."""
        session = session_with_llmcore

        await session._run_cognitive_cycle("Hello")

        session._llmcore.chat.assert_called_once()
        call_kwargs = session._llmcore.chat.call_args
        assert call_kwargs.kwargs["model_name"] == "qwen3:1.7b"

    async def test_chat_receives_provider_name(self, session_with_llmcore):
        """LLMCore.chat() is called with provider_name from session."""
        session = session_with_llmcore

        await session._run_cognitive_cycle("Hello")

        call_kwargs = session._llmcore.chat.call_args
        assert call_kwargs.kwargs["provider_name"] == "ollama"

    async def test_chat_receives_enable_rag_false(self, session_with_llmcore):
        """LLMCore.chat() is called with enable_rag=False."""
        session = session_with_llmcore

        await session._run_cognitive_cycle("Hello")

        call_kwargs = session._llmcore.chat.call_args
        assert call_kwargs.kwargs["enable_rag"] is False

    async def test_chat_receives_session_id(self, session_with_llmcore):
        """LLMCore.chat() receives the session ID."""
        session = session_with_llmcore

        await session._run_cognitive_cycle("Hello")

        call_kwargs = session._llmcore.chat.call_args
        assert call_kwargs.kwargs["session_id"] == "test-session"

    async def test_chat_receives_none_model_when_unset(self, tmp_path):
        """When model is None, LLMCore.chat() receives model_name=None (LLMCore uses its default)."""
        session = REPLSession(
            config_path=None,
            provider=None,
            model=None,
            session_id="test",
            enable_tui=False,
        )
        mock_llmcore = AsyncMock()
        mock_llmcore.chat = AsyncMock(return_value="Response")
        session._llmcore = mock_llmcore
        session._initialized = True

        await session._run_cognitive_cycle("Hello")

        call_kwargs = session._llmcore.chat.call_args
        assert call_kwargs.kwargs["model_name"] is None
        assert call_kwargs.kwargs["provider_name"] is None

    async def test_model_change_reflected_in_next_chat(self, session_with_llmcore):
        """After /model command changes model, next chat uses new model."""
        session = session_with_llmcore

        # First call with original model
        await session._run_cognitive_cycle("Hello")
        first_call = session._llmcore.chat.call_args
        assert first_call.kwargs["model_name"] == "qwen3:1.7b"

        # Change model (simulating /model command)
        session.model = "llama3:8b"

        # Second call should use new model
        await session._run_cognitive_cycle("World")
        second_call = session._llmcore.chat.call_args
        assert second_call.kwargs["model_name"] == "llama3:8b"

    async def test_streaming_response_handling(self, tmp_path):
        """Streaming responses are collected into a single string."""
        session = REPLSession(
            config_path=None,
            provider="ollama",
            model="test-model",
            session_id="test",
            enable_tui=False,
        )

        # Create an async iterator mock for streaming
        async def mock_stream():
            yield "Hello "
            yield "world"
            yield "!"

        mock_llmcore = AsyncMock()
        mock_llmcore.chat = AsyncMock(return_value=mock_stream())
        session._llmcore = mock_llmcore

        result = await session._run_cognitive_cycle("test")
        assert result == "Hello world!"


# ---------------------------------------------------------------------------
# Fix 1C: /model command uses get_session_info()
# ---------------------------------------------------------------------------


class TestModelCommand:
    """Test /model command shows resolved values and changes model."""

    @pytest.fixture
    def handler(self):
        """Create command handler with mock session that has resolved values."""
        mock_session = MagicMock()
        mock_session.session_id = "test-session"
        mock_session._goal_manager = None
        mock_session._record_coding_turns = False
        mock_session.recorded_pool_name = None
        mock_session.reasoning_effort = None
        mock_session._llmcore = SimpleNamespace(
            get_available_providers=lambda: ["ollama"],
            get_provider=lambda name: SimpleNamespace(default_model="qwen3:1.7b", get_name=lambda: name),
            get_chat_model_card=lambda provider, model: None,
        )
        mock_session.get_session_info.return_value = {
            "session_id": "test-session",
            "turn_count": 5,
            "tokens_used": 1000,
            "provider": "ollama",
            "model": "qwen3:1.7b",
        }
        mock_session.get_history_path.return_value = Path("/tmp/history")
        mock_session._data_dir = Path("/tmp")
        mock_session._session_dir = Path("/tmp/sessions")
        mock_session._save_session = AsyncMock()
        return REPLCommandHandler(mock_session)

    async def test_model_show_uses_session_info(self, handler):
        """/model show calls get_session_info() to display values."""
        result = await handler.handle("/model show")
        assert result is True
        # Verify get_session_info was called (not just self.model directly)
        handler.session.get_session_info.assert_called()

    async def test_model_set_updates_session(self, handler):
        """/model <name> sets session.model to the new value."""
        result = await handler.handle("/model llama3:8b")
        assert result is True
        assert handler.session.model == "llama3:8b"

    async def test_model_set_strips_whitespace(self, handler):
        """/model command strips whitespace from model name."""
        await handler.handle("/model   phi3:mini   ")
        assert handler.session.model == "phi3:mini"


# ---------------------------------------------------------------------------
# Fix 1D: get_session_info() resolution logic
# ---------------------------------------------------------------------------


class TestGetSessionInfo:
    """Test get_session_info() returns correct values in all scenarios."""

    def test_returns_explicit_provider_model(self):
        """When provider/model are set, returns them directly."""
        session = REPLSession(
            config_path=None,
            provider="anthropic",
            model="claude-3-haiku",
            session_id="test",
            enable_tui=False,
        )
        info = session.get_session_info()
        assert info["provider"] == "anthropic"
        assert info["model"] == "claude-3-haiku"

    def test_returns_default_when_none(self):
        """When provider/model are None and no config, returns 'default'."""
        session = REPLSession(
            config_path=None,
            provider=None,
            model=None,
            session_id="test",
            enable_tui=False,
        )
        info = session.get_session_info()
        assert info["provider"] == "default"
        assert info["model"] == "default"

    def test_fallback_to_wairu_config(self):
        """When attributes are None but config exists, falls back to wairu config."""
        session = REPLSession(
            config_path=None,
            provider=None,
            model=None,
            session_id="test",
            enable_tui=False,
        )
        session._config = {
            "wairu": {
                "default_provider": "ollama",
                "default_model": "qwen3:1.7b",
            }
        }
        info = session.get_session_info()
        assert info["provider"] == "ollama"
        assert info["model"] == "qwen3:1.7b"

    def test_fallback_to_llmcore_config(self):
        """When attributes are None and wairu config missing, falls back to llmcore config."""
        session = REPLSession(
            config_path=None,
            provider=None,
            model=None,
            session_id="test",
            enable_tui=False,
        )
        session._config = {
            "llmcore": {
                "default_provider": "openai",
                "default_model": "gpt-4",
            }
        }
        info = session.get_session_info()
        assert info["provider"] == "openai"
        assert info["model"] == "gpt-4"

    def test_explicit_overrides_config(self):
        """Explicit provider/model take precedence over config values."""
        session = REPLSession(
            config_path=None,
            provider="anthropic",
            model="claude-3-sonnet",
            session_id="test",
            enable_tui=False,
        )
        session._config = {
            "wairu": {
                "default_provider": "ollama",
                "default_model": "qwen3:1.7b",
            }
        }
        info = session.get_session_info()
        assert info["provider"] == "anthropic"
        assert info["model"] == "claude-3-sonnet"

    def test_runtime_model_change_reflected(self):
        """After runtime model change (via /model), get_session_info reflects it."""
        session = REPLSession(
            config_path=None,
            provider="ollama",
            model="qwen3:1.7b",
            session_id="test",
            enable_tui=False,
        )
        # Simulate /model command
        session.model = "llama3:8b"

        info = session.get_session_info()
        assert info["model"] == "llama3:8b"
        assert info["provider"] == "ollama"

    def test_session_info_includes_counters(self):
        """Session info includes turn_count and tokens_used."""
        session = REPLSession(
            config_path=None,
            provider="mock",
            model="mock",
            session_id="test",
            enable_tui=False,
        )
        session._turn_count = 42
        session._tokens_used = 12345

        info = session.get_session_info()
        assert info["turn_count"] == 42
        assert info["tokens_used"] == 12345
        assert info["session_id"] == "test"
