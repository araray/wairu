# tests/integration/test_long_term_memory_integration.py
"""Integration test: LongTermMemory against a REAL sqlite metastore (F6).

Mirrors semantiscan's own MemoryService integration tests: a temporary
SQLite MetaStore, plus a tiny deterministic embedder and in-memory vector
store standing in for the llmcore-derived vector plane (so recall uses the
same vector-search path as production).  Skipped when semantiscan is not
installed.
"""

from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace

import pytest

semantiscan = pytest.importorskip("semantiscan")

from semantiscan.memory.service import MemoryService  # noqa: E402
from semantiscan.metastore.sqlite_store import SqliteMetaStore  # noqa: E402

from wairu.long_term_memory import LongTermMemory, LongTermMemoryConfig, capture_episode  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny vector plane (deterministic, in-process)
# ---------------------------------------------------------------------------


class TinyEmbedder:
    """Give fixture tokens stable coordinates across Python processes."""

    async def embed(self, texts):
        return [self._vector(t) for t in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vec = [0.0] * 256
        for token in re.findall(r"[a-z0-9]+", str(text).lower()):
            index = hashlib.sha256(token.encode()).digest()[0]
            vec[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class TinyVectorStore:
    """Minimal cosine-similarity store matching MemoryService's adapter."""

    def __init__(self) -> None:
        self.collections: dict[str, list[tuple[str, list[float]]]] = {}

    async def add(self, collection, ids, documents, embeddings, metadatas):
        self.collections.setdefault(collection, []).extend(zip(ids, embeddings, strict=True))

    async def query(self, collection, query_embedding, top_k=10, filters=None):
        entries = self.collections.get(collection, [])
        scored = [
            {
                "id": doc_id,
                "score": sum(a * b for a, b in zip(emb, query_embedding, strict=True)),
            }
            for doc_id, emb in entries
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:top_k]

    async def delete(self, collection, ids):
        self.collections[collection] = [
            entry for entry in self.collections.get(collection, []) if entry[0] not in ids
        ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def memory(tmp_path):
    store = SqliteMetaStore(str(tmp_path / "metastore.db"))
    await store.ensure_schema()
    service = MemoryService(
        meta_store=store,
        embedder=TinyEmbedder(),
        vector_store=TinyVectorStore(),
        owns_meta_store=True,
    )
    memory = LongTermMemory(service, namespace="itest")
    yield memory
    await memory.close()


async def test_project_memory_binds_checkout_owner_and_purpose_with_lexical_recall(tmp_path, monkeypatch):
    from semantiscan.api import SemantiscanAPI

    from wairu.plugins.builtin.memory import MemoryPlugin

    original = tmp_path / "team-a" / "service"
    other = tmp_path / "team-b" / "service"
    subdir = original / "src"
    for checkout in (original, other):
        (checkout / ".git").mkdir(parents=True)
    subdir.mkdir()
    store = SqliteMetaStore(str(tmp_path / "shared.sqlite"))
    await store.ensure_schema()
    service = MemoryService(meta_store=store)
    monkeypatch.setattr(SemantiscanAPI, "from_llmcore", lambda *_args, **_kwargs: SimpleNamespace(_memory_service=service))
    settings = {"long_term": True, "scope": "project", "owner": "developer", "purpose": "coding"}
    config = LongTermMemoryConfig.from_section(settings)
    scope = config.resolved_scope(original)
    monkeypatch.chdir(subdir)
    plugin = MemoryPlugin(settings)
    await plugin.initialize()
    plugin.set_llmcore(object())

    try:
        monkeypatch.chdir(other)
        saved = await plugin.memory_store("SQLite journal layout selected by the first checkout.")
        assert saved["namespace"] == scope.namespace
        reopened = LongTermMemory(service, scope=config.resolved_scope(original))
        isolated = [
            LongTermMemory(service, scope=config.resolved_scope(other)),
            LongTermMemory(service, scope=LongTermMemoryConfig.from_section({**settings, "owner": "other"}).resolved_scope(original)),
            LongTermMemory(service, scope=LongTermMemoryConfig.from_section({**settings, "purpose": "review"}).resolved_scope(original)),
            LongTermMemory(service, namespace=scope.namespace),
        ]
        for number, memory in enumerate(isolated):
            foreign = await memory.store(f"SQLite journal layout from isolated namespace {number}.")
            assert [row["id"] for row in await memory.recall("SQLite journal")] == [foreign["id"]]
            assert (await memory.forget_with_receipt(saved["id"]))["status"] == "not_found"

        recall = await reopened.recall_with_explanation("SQLite journal", top_k=10, preview=True)
        assert [row["id"] for row in recall.memories] == [saved["id"]]
        assert recall.observation["strategy"] == "metastore_lexical"
        assert [row["id"] for row in await reopened.recent()] == [saved["id"]]
        assert (await reopened.forget_with_receipt(saved["id"]))["recall"] == "excluded"
        assert not await reopened.recall("SQLite journal")
    finally:
        await plugin.shutdown()
        await store.close()


async def test_forget_receipt_through_llmcore_chroma(tmp_path):
    pytest.importorskip("chromadb")
    from llmcore.storage.chromadb_vector import ChromaVectorStorage
    from semantiscan.adapters.llmcore_adapter import LLMCoreVectorStoreAdapter

    storage = ChromaVectorStorage()
    await storage.initialize({"path": str(tmp_path / "vectors")})
    store = SqliteMetaStore(str(tmp_path / "meta.sqlite"))
    await store.ensure_schema()
    service = MemoryService(
        meta_store=store, embedder=TinyEmbedder(),
        vector_store=LLMCoreVectorStoreAdapter(SimpleNamespace(
            _storage_manager=SimpleNamespace(vector_storage=storage)
        )),
    )
    memory = LongTermMemory(service, namespace="project")
    sibling = LongTermMemory(service, namespace="sibling")
    try:
        target = await memory.store("Remember the SQLite vector preference.", importance=0.9)
        other = await sibling.store("Independent SQLite vector preference.", importance=0.9)
        assert [row["id"] for row in await memory.recall("SQLite vector")] == [target["id"]]
        assert (await sibling.forget_with_receipt(target["id"])) == {
            "status": "not_found", "recall": "unconfirmed", "lineage": "unverified", "records": [], "run_id": None,
        }
        receipt = await memory.forget_with_receipt(target["id"])
        assert receipt["status"] == "forgotten" and receipt["recall"] == "excluded"
        assert receipt["records"] == [
            {"entity_id": target["id"], "relation": "requested", "metastore": "excluded", "vector": "removed"},
        ]
        assert await storage.get_documents([target["id"]], collection_name="mem_wairu_project") == []
        assert await memory.recall("SQLite vector") == [] and await memory.recent() == []
        assert [row["id"] for row in await sibling.recall("SQLite vector")] == [other["id"]]
    finally:
        await store.close()
        await storage.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSqliteRoundTrip:
    async def test_store_recall_recent_forget(self, memory):
        stored = await memory.store(
            "The user prefers Python for data analysis",
            tags=["preference"],
            importance=0.8,
        )
        assert stored["stored"] is True
        entity_id = stored["id"]
        assert entity_id

        await memory.store("Completely unrelated note about kubernetes ingress")

        # Recall through the real vector-search path.
        recalled = await memory.recall("what language does the user prefer", top_k=2)
        assert recalled
        assert recalled[0]["id"] == entity_id
        assert recalled[0]["tags"] == ["preference"]
        assert recalled[0]["importance"] == 0.8
        assert recalled[0]["score"] > 0

        # Recent listing is namespace-scoped and includes both memories.
        recent = await memory.recent(limit=10)
        assert len(recent) == 2
        assert {m["id"] for m in recent} >= {entity_id}

        # Forget tombstones the item: gone from search and recent.
        assert await memory.forget(entity_id) is True
        recalled_after = await memory.recall("what language does the user prefer", top_k=5)
        assert all(r["id"] != entity_id for r in recalled_after)
        recent_after = await memory.recent(limit=10)
        assert all(m["id"] != entity_id for m in recent_after)

    async def test_episode_capture_persists(self, memory):
        stored = await capture_episode(
            memory,
            goal="Ship the release",
            outcome="Release v1.2 tagged and pushed",
            tools_used=["run_command"],
            session_id="sess-int-1",
            turn_count=5,
        )
        assert stored is True

        recent = await memory.recent(limit=5)
        assert len(recent) == 1
        episode = recent[0]
        assert episode["tier"] == "episodic"
        assert episode["session_id"] == "sess-int-1"
        assert "Goal: Ship the release" in episode["text"]
        assert "Tools used: run_command" in episode["text"]

        # And it is recallable by content.
        recalled = await memory.recall("shipping the release", top_k=3)
        assert any("Ship the release" in r["text"] for r in recalled)

    async def test_namespace_isolation(self, memory):
        await memory.store("visible in itest only")
        other = LongTermMemory(memory._service, namespace="other")
        assert await other.recent(limit=10) == []
        assert await other.recall("visible", top_k=5) == []

    async def test_preview_explains_actual_scores_without_changing_recall_frequency(self, memory):
        saved = await memory.store("important SQLite choice", importance=0.8, session_id="design-session")
        lookup = await memory.recall_with_explanation("SQLite choice", top_k=1, preview=True)
        chosen, = lookup.observation["items"]
        assert lookup.observation["mode"] == "preview" and lookup.observation["strategy"] == "vector"
        assert lookup.observation["eligible_candidates"] == 1
        assert chosen["id"] == saved["id"] and chosen["source_session"] == "design-session"
        assert chosen["contributions"]["importance"] == 0.16
        assert chosen["score"] == pytest.approx(sum(chosen["contributions"].values()), abs=0.000005)
        assert "SQLite choice" not in str(lookup.observation)
        assert (await memory._service.get(saved["id"])).access_count == 0

    async def test_forget_rejects_foreign_scope(self, memory):
        saved = await memory.store("keep this account detail")
        foreign = LongTermMemory(memory._service, namespace="another-checkout")
        assert await foreign.forget(saved["id"]) is False
        assert (await memory.recall("account detail"))[0]["id"] == saved["id"]
