# tests/unit/test_long_term_memory.py
"""Unit tests for wairu.long_term_memory (F6) against a FAKE MemoryService.

No real metastore is touched: the fake records MemoryItem/MemoryQuery
arguments so the tests verify wairu's mapping onto semantiscan's models.
Tests that build semantiscan model instances are skipped when semantiscan
is not installed (as in wairu's CI); the pure config/formatting/guard
tests always run.
"""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime, timedelta

import pytest

from wairu.long_term_memory import (
    MEMORY_TENANT,
    LongTermMemory,
    LongTermMemoryConfig,
    build_episode_text,
    capture_episode,
    format_recall_block,
    long_term_memory_from_registry,
)


def _semantiscan_installed() -> bool:
    try:
        return importlib.util.find_spec("semantiscan") is not None
    except Exception:
        return False


requires_semantiscan = pytest.mark.skipif(
    not _semantiscan_installed(),
    reason="semantiscan not installed",
)


class FakeMemoryService:
    """Minimal MemoryService double: add/search/get/forget/meta_store/close."""

    def __init__(self) -> None:
        self.added: list = []
        self.queries: list = []
        self.forgotten: list = []
        self.closed = False
        self.search_response = None
        self._items: dict[str, object] = {}

    async def add(self, item):
        item.entity_id = f"ent-{len(self.added) + 1}"
        self.added.append(item)
        self._items[item.entity_id] = item
        return item

    async def search(self, query):
        self.queries.append(query)
        if self.search_response is not None:
            return self.search_response
        from semantiscan.memory.models import MemorySearchResponse

        return MemorySearchResponse(results=[], query=query)

    async def get(self, entity_id):
        return self._items.get(entity_id)

    async def forget(self, entity_id, hard=False):
        self.forgotten.append((entity_id, hard))
        return entity_id in self._items

    @property
    def meta_store(self):
        service = self

        class _Meta:
            async def search_entities(self, entity_type=None, text=None, keys=None, limit=100):
                return [{"entity_id": eid} for eid in service._items][:limit]

        return _Meta()

    async def close(self):
        self.closed = True


def _make_response(items_with_scores):
    from semantiscan.memory.models import (
        MemoryQuery,
        MemorySearchResponse,
        MemorySearchResult,
    )

    return MemorySearchResponse(
        results=[MemorySearchResult(item=item, score=score) for item, score in items_with_scores],
        query=MemoryQuery(text="q"),
    )


def _make_item(text, **kwargs):
    from semantiscan.memory.models import MemoryItem

    defaults = {"tenant_id": MEMORY_TENANT, "workspace_id": "wairu"}
    defaults.update(kwargs)
    return MemoryItem(text=text, **defaults)


@pytest.fixture
def service() -> FakeMemoryService:
    return FakeMemoryService()


@pytest.fixture
def memory(service: FakeMemoryService) -> LongTermMemory:
    return LongTermMemory(service, namespace="wairu")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_disabled(self):
        config = LongTermMemoryConfig.from_section({})
        assert config.enabled is False
        assert config.namespace == "wairu"
        assert config.recall_top_k == 3

    def test_non_dict_section(self):
        assert LongTermMemoryConfig.from_section(None).enabled is False
        assert LongTermMemoryConfig.from_section("x").enabled is False

    def test_parses_section(self):
        config = LongTermMemoryConfig.from_section(
            {
                "long_term": True,
                "namespace": "MyProj",
                "recall_top_k": 7,
                "metastore": {"sqlite_path": "/tmp/x.db"},
            }
        )
        assert config.enabled is True
        assert config.recall_top_k == 7
        assert config.resolved_namespace() == "myproj"
        assert config.semantiscan_config() == {"metastore": {"sqlite_path": "/tmp/x.db"}}

    def test_auto_namespace_uses_cwd_name(self, monkeypatch, tmp_path):
        project = tmp_path / "My Project!"
        project.mkdir()
        monkeypatch.chdir(project)
        config = LongTermMemoryConfig.from_section({"namespace": "auto"})
        assert config.resolved_namespace() == "my_project"

    def test_bad_top_k_falls_back(self):
        config = LongTermMemoryConfig.from_section({"recall_top_k": "many"})
        assert config.recall_top_k == 3

    @pytest.mark.parametrize("settings", [
        {"scope": "invalid"}, {"purpose": "coding"}, {"scope": "project", "owner": ""},
        {"scope": "project", "purpose": "coding/review"},
    ])
    def test_invalid_scope_config_cannot_open_a_named_store(self, settings):
        with pytest.raises(ValueError, match="Memory"):
            LongTermMemoryConfig.from_section({"long_term": True, **settings})

    def test_empty_semantiscan_config_is_none(self):
        assert LongTermMemoryConfig.from_section({}).semantiscan_config() is None


# ---------------------------------------------------------------------------
# Store / recall mapping onto MemoryItem / MemoryQuery
# ---------------------------------------------------------------------------


@requires_semantiscan
class TestStore:
    async def test_store_maps_to_memory_item(self, memory, service):
        result = await memory.store(
            "We decided to use sqlite",
            tags=["decision"],
            importance=0.9,
            tier="semantic",
            session_id="s1",
        )
        assert result["stored"] is True
        assert result["id"] == "ent-1"

        item = service.added[0]
        assert item.text == "We decided to use sqlite"
        assert item.tags == ["decision"]
        assert item.importance == 0.9
        assert item.tier.value == "semantic"
        assert item.kind.value == "long_term"
        assert item.session_id == "s1"
        assert item.tenant_id == MEMORY_TENANT
        assert item.workspace_id == "wairu"

    async def test_store_rejects_empty_text(self, memory, service):
        result = await memory.store("   ")
        assert result["stored"] is False
        assert "error" in result
        assert service.added == []

    async def test_store_clamps_importance_and_truncates(self, memory, service):
        await memory.store("x" * 10_000, importance=7.5)
        item = service.added[0]
        assert item.importance == 1.0
        assert len(item.text) == 4000


@requires_semantiscan
class TestRecall:
    async def test_recall_maps_query_and_results(self, memory, service):
        item = _make_item("Auth uses OAuth2", tags=["auth"], session_id="s0")
        service.search_response = _make_response([(item, 0.87)])

        results = await memory.recall("how does auth work", top_k=2)

        query = service.queries[0]
        assert query.text == "how does auth work"
        assert query.limit == 2
        assert query.tenant_id == MEMORY_TENANT
        assert query.workspace_id == "wairu"

        assert len(results) == 1
        assert results[0]["text"] == "Auth uses OAuth2"
        assert results[0]["score"] == 0.87
        assert results[0]["tags"] == ["auth"]

    async def test_recall_empty_query_short_circuits(self, memory, service):
        assert await memory.recall("   ") == []
        assert service.queries == []

    async def test_recall_no_results(self, memory):
        assert await memory.recall("anything") == []

    async def test_recall_explanation_withholds_out_of_scope_backend_rows(self, memory, service):
        private = _make_item("foreign history", workspace_id="other")
        own = _make_item("the local design")
        service.search_response = _make_response([(private, 0.99), (own, 0.65)])
        batch = await memory.recall_with_explanation("design", top_k=2)
        assert [item["text"] for item in batch.memories] == ["the local design"]
        assert batch.observation["items"][0]["rank"] == 2
        assert private.id not in str(batch.observation)


@requires_semantiscan
class TestRecentAndForget:
    async def test_recent_filters_namespace_and_sorts(self, memory, service):
        old = _make_item("old", created_at=datetime.now(UTC) - timedelta(days=2))
        new = _make_item("new")
        other = _make_item("other ns", workspace_id="elsewhere")
        for item in (old, new, other):
            await service.add(item)

        recent = await memory.recent(limit=10)
        texts = [m["text"] for m in recent]
        assert texts == ["new", "old"]

    async def test_recent_skips_tombstoned(self, memory, service):
        alive = _make_item("alive")
        dead = _make_item("dead", metadata={"tombstoned": True})
        for item in (alive, dead):
            await service.add(item)
        texts = [m["text"] for m in await memory.recent()]
        assert texts == ["alive"]

    async def test_forget_delegates(self, memory, service):
        stored = await memory.store("bye")
        assert await memory.forget(stored["id"]) is True
        assert service.forgotten == [(stored["id"], False)]
        assert await memory.forget("missing") is False

    async def test_close_closes_service(self, memory, service):
        await memory.close()
        assert service.closed is True


# ---------------------------------------------------------------------------
# Formatting + episodic capture
# ---------------------------------------------------------------------------


class TestFormatRecallBlock:
    def test_empty_results_inject_nothing(self):
        assert format_recall_block([]) == ""
        assert format_recall_block([{"text": "   "}]) == ""

    def test_block_is_delimited(self):
        block = format_recall_block([{"text": "fact one"}, {"text": "fact\ntwo"}])
        assert block.startswith("--- Long-term memory (recalled) ---")
        assert block.endswith("--- End long-term memory ---")
        assert "- fact one" in block
        assert "- fact two" in block  # newlines collapsed

    def test_long_lines_truncated(self):
        block = format_recall_block([{"text": "y" * 1000}])
        assert "y" * 400 not in block
        assert "…" in block


class TestEpisodicCapture:
    def test_build_episode_text_structure(self):
        text = build_episode_text(
            goal="Fix the login bug",
            outcome="Patched auth.py and added a regression test",
            tools_used=["run_command", "patch_file", "run_command"],
            session_id="abc123",
            turn_count=4,
        )
        assert "Session episode abc123 (4 turn(s))" in text
        assert "Goal: Fix the login bug" in text
        assert "Outcome: Patched auth.py" in text
        assert "Tools used: patch_file, run_command" in text  # deduped + sorted

    def test_build_episode_text_handles_missing(self):
        text = build_episode_text(goal="", outcome="", session_id="", turn_count=0)
        assert "(no goal recorded)" in text
        assert "(no outcome recorded)" in text
        assert "Tools used" not in text

    @requires_semantiscan
    async def test_capture_episode_stores_episodic_item(self, memory, service):
        stored = await capture_episode(
            memory,
            goal="Do a thing",
            outcome="Did the thing",
            tools_used=["shell"],
            session_id="sess-9",
            turn_count=2,
        )
        assert stored is True
        item = service.added[0]
        assert item.tier.value == "episodic"
        assert item.session_id == "sess-9"
        assert "episode" in item.tags
        assert "Goal: Do a thing" in item.text

    async def test_capture_episode_guards(self, memory, service):
        # No memory service → skipped.
        assert await capture_episode(None, goal="g", outcome="o", turn_count=3) is False
        # Zero real turns → skipped.
        assert await capture_episode(memory, goal="g", outcome="o", turn_count=0) is False
        assert service.added == []

    async def test_capture_episode_swallows_store_errors(self, service):
        class Exploding(LongTermMemory):
            async def store(self, *a, **k):
                raise RuntimeError("db gone")

        memory = Exploding(service)
        assert await capture_episode(memory, goal="g", outcome="o", turn_count=1) is False


# ---------------------------------------------------------------------------
# Registry helper
# ---------------------------------------------------------------------------


class _FakeRegistry:
    def __init__(self, plugin):
        self._plugin = plugin

    def get(self, name):
        return self._plugin if name == "memory" else None


class TestRegistryHelper:
    async def test_returns_plugin_memory(self, memory):
        class Plugin:
            async def get_long_term_memory(self):
                return memory

        assert await long_term_memory_from_registry(_FakeRegistry(Plugin())) is memory

    async def test_none_paths(self):
        assert await long_term_memory_from_registry(None) is None
        assert await long_term_memory_from_registry(_FakeRegistry(None)) is None

        class Plugin:  # no get_long_term_memory
            pass

        assert await long_term_memory_from_registry(_FakeRegistry(Plugin())) is None

    async def test_getter_errors_swallowed(self):
        class Plugin:
            async def get_long_term_memory(self):
                raise RuntimeError("boom")

        assert await long_term_memory_from_registry(_FakeRegistry(Plugin())) is None
