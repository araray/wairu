# tests/unit/test_research_ingest.py
"""Tests for F9 part B — per-run document ingestion + grounded synthesis.

Hermetic: most tests use a fake corpus. The provenance fixtures exercise
Semantiscan with an in-memory vector store and an offline embedder.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.research import ResearchPlugin
from wairu.sessions.research_corpus import (
    RESEARCH_COLLECTION_PREFIX,
    research_collection_name,
)
from wairu.sessions.research_receipt import (
    ResearchEvidence,
    observation_digest,
    verify_research_receipt,
)
from wairu.sessions.research_state import make_source

RUN_ID = "fly-abcd1234"


class FakeCorpus:
    """In-memory stand-in for the semantiscan-backed per-run corpus."""

    def __init__(self, collection: str) -> None:
        self.collection = collection
        self.created = False
        self.deleted = False
        self.ingested: list[str] = []
        self.strategy_used: str | None = None
        self.chunks_per_doc = 3

    async def create(self) -> None:
        self.created = True

    async def ingest(self, path: str) -> int:
        self.ingested.append(path)
        return self.chunks_per_doc

    async def retrieve(self, *, query: str, top_k: int, strategy: str):
        self.strategy_used = strategy
        return [
            SimpleNamespace(
                content=f"passage about {query} from {p}",
                source_file=p,
                score=0.91,
                start_line=1,
                end_line=9,
                chunk_id="chunk-1",
                metadata={},
            )
            for p in self.ingested[:top_k]
        ]

    async def delete(self) -> None:
        self.deleted = True


async def _make_plugin(**config) -> ResearchPlugin:
    cfg = {"enabled": True, "ingest": True, "run_id": RUN_ID}
    cfg.update(config)
    plugin = ResearchPlugin(config=cfg)
    await plugin.initialize()
    return plugin


def _with_fake(plugin: ResearchPlugin, collection: str | None = None) -> FakeCorpus:
    fake = FakeCorpus(collection or research_collection_name(RUN_ID))
    plugin._corpus_override = fake
    return fake


class TestToolGating:
    async def test_ingest_tools_advertised_when_opted_in(self):
        plugin = await _make_plugin(ingest=True)
        names = {t.name for t in plugin.get_tools()}
        assert {"research_ingest", "research_search"} <= names
        assert {"get_sources", "format_citations"} <= names

    async def test_ingest_tools_hidden_when_ingest_off(self):
        plugin = await _make_plugin(ingest=False)
        names = {t.name for t in plugin.get_tools()}
        assert "research_ingest" not in names
        assert "research_search" not in names
        # Citation tools remain.
        assert {"get_sources", "format_citations"} <= names

    async def test_no_tools_when_plugin_disabled(self):
        plugin = ResearchPlugin(config={"enabled": False, "ingest": True})
        await plugin.initialize()
        assert plugin.get_tools() == []


class TestOptInGating:
    async def test_ingest_disabled_performs_no_writes(self):
        plugin = await _make_plugin(ingest=False)
        fake = _with_fake(plugin)
        out = await plugin.research_ingest("/tmp/whatever.pdf")
        assert out["status"] == "disabled"
        # No collection created, nothing ingested — the opt-in boundary held.
        assert fake.created is False
        assert fake.ingested == []

    async def test_search_disabled_performs_no_reads(self):
        plugin = await _make_plugin(ingest=False)
        fake = _with_fake(plugin)
        out = await plugin.research_search("q")
        assert out["status"] == "disabled"
        assert fake.created is False


class TestRunScopedIsolation:
    async def test_collection_is_run_scoped_and_not_default(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html><body>hello</body></html>")
        plugin = await _make_plugin(default_collection="default")
        fake = _with_fake(plugin)
        out = await plugin.research_ingest(str(doc))
        assert out["status"] == "success"
        assert out["collection"] == research_collection_name(RUN_ID)
        assert out["collection"].startswith(RESEARCH_COLLECTION_PREFIX)
        assert out["collection"] != "default"
        assert fake.created is True
        assert fake.ingested == [str(doc)]

    async def test_default_index_collection_is_refused(self, tmp_path):
        # A backend whose collection is the user's default index must be rejected
        # by the isolation guard before any write happens.
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin()
        fake = _with_fake(plugin, collection="default")
        out = await plugin.research_ingest(str(doc))
        assert out["status"] == "error"
        assert fake.ingested == []

    async def test_blank_run_id_is_error(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin(run_id="")
        _with_fake(plugin, collection=research_collection_name("placeholder"))
        out = await plugin.research_ingest(str(doc))
        assert out["status"] == "error"


class TestRoundTrip:
    async def test_ingest_then_search_links_sources(self, tmp_path):
        doc = tmp_path / "paper.html"
        doc.write_text("<html><body>grounded content</body></html>")
        plugin = await _make_plugin()
        fake = _with_fake(plugin)

        ing = await plugin.research_ingest(str(doc))
        assert ing["status"] == "success"
        assert ing["chunks_indexed"] == 3

        res = await plugin.research_search("grounded", top_k=5)
        assert res["status"] == "success"
        # Strategy passed EXPLICITLY as hybrid, not semantiscan's vector default.
        assert res["strategy"] == "hybrid"
        assert fake.strategy_used == "hybrid"
        assert res["count"] == 1
        item = res["results"][0]
        assert "grounded" in item["content"]
        # Retrieved passage links back to a citation source id.
        assert item["source_id"].startswith("src-")
        assert item["url"] == str(doc)

    async def test_url_source_links_to_partA_citation_id(self, tmp_path, monkeypatch):
        url = "http://example.com/paper.pdf"
        downloaded = tmp_path / "dl.pdf"
        downloaded.write_text("pdf-bytes")

        async def _fake_download(self, u, cap):
            return str(downloaded), None, True

        monkeypatch.setattr(ResearchPlugin, "_download_url", _fake_download)
        plugin = await _make_plugin()
        fake = _with_fake(plugin)

        ing = await plugin.research_ingest(url)
        assert ing["status"] == "success"
        assert fake.ingested == [str(downloaded)]

        res = await plugin.research_search("anything")
        item = res["results"][0]
        # source id matches part-A make_source() so citations align.
        assert item["source_id"] == make_source(url)["id"]
        assert item["url"] == make_source(url)["url"]


@pytest.fixture
def document_backend(monkeypatch):
    adapters = pytest.importorskip("semantiscan.adapters.standalone")
    from semantiscan.adapters import llmcore_adapter

    store = adapters.InMemoryVectorStore()
    embedder = adapters.SimpleEmbedder(dim=32)
    monkeypatch.setattr(llmcore_adapter, "create_adapters_from_llmcore", lambda _: {
        "storage": store, "embedder": embedder,
    })
    return store


async def test_pdf_provenance_binds_identical_filenames_to_distinct_revisions(tmp_path, document_backend):
    fitz = pytest.importorskip("fitz")
    paths = []
    for name, subject in (("alpha", "Alpha monitors marine turtles"), ("beta", "Beta monitors river dolphins")):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "field-notes.pdf"
        with fitz.open() as pdf:
            page = pdf.new_page()
            page.insert_textbox(fitz.Rect(40, 40, 550, 650), (
                f"{subject}. The field observations took place over twenty weeks. "
                "Researchers recorded the date and location of every observation."
            ))
            pdf.save(path)
        paths.append(path)

    plugin = await _make_plugin()
    plugin.set_llmcore(object())
    for path in paths:
        output = await plugin.research_ingest(str(path))
        assert output["status"] == "success", output
        assert output["document"]["source_sha256"] == sha256(path.read_bytes()).hexdigest()

    initial = await plugin.research_search("observations in the field", top_k=15)
    assert initial["status"] == "success" and not initial["withheld"]
    by_source = {hit["url"]: hit for hit in initial["results"]}
    assert set(by_source) == set(map(str, paths))
    for path in paths:
        hit = by_source[str(path)]
        assert hit["source_file"] == str(path) and hit["start_line"] is None
        provenance = hit["provenance"]
        assert provenance["status"] == "current" and provenance["pages"] == [1, 1]
        assert provenance["source_sha256"] == sha256(path.read_bytes()).hexdigest()
        assert provenance["excerpt_sha256"] == sha256(hit["content"].encode()).hexdigest()
    assert "turtles" in by_source[str(paths[0])]["content"]
    assert "dolphins" in by_source[str(paths[1])]["content"]

    paths[0].write_bytes(b"changed after ingestion")
    searched = await plugin.research_search("observations in the field", top_k=15)
    assert [hit["url"] for hit in searched["results"]] == [str(paths[1])]
    assert searched["withheld"] == {"stale": 1}

    # A store can retain the same IDs and source metadata while its text changes.
    document, = [doc for doc, _, _ in plugin._documents.values() if doc.original == paths[1]]
    assert not Path(document.indexed_path).exists()  # noqa: ASYNC240
    hit = by_source[str(paths[1])]
    await document_backend.add(
        initial["collection"], [hit["chunk_id"]], [[0.2] * 32], ["Altered passage"],
        [{"file_path": document.indexed_path}],
    )
    searched = await plugin.research_search("observations in the field", top_k=15)
    assert searched["results"] == []
    assert searched["withheld"] == {"stale": 1, "passage_mismatch": 1}


async def test_downloaded_document_keeps_capture_provenance_after_cleanup(tmp_path, monkeypatch, document_backend):
    pytest.importorskip("bs4")
    download = tmp_path / "source.html"
    download.write_text(
        "<html><body><article><h1>Field observations</h1>"
        "<p>Researchers recorded volcanic activity in three valleys. "
        "These observations covered historical events and present-day monitoring.</p></article></body></html>"
    )
    digest = sha256(download.read_bytes()).hexdigest()
    original_copy = tmp_path / "retained-copy.html"
    original_copy.write_bytes(download.read_bytes())

    async def materialize(self, url, cap):
        return str(download), None, True

    monkeypatch.setattr(ResearchPlugin, "_download_url", materialize)
    plugin = await _make_plugin()
    plugin.set_llmcore(object())
    evidence = ResearchEvidence()
    plugin.set_evidence_observer(evidence.observe)
    url = "https://user:private@example.com/observations?token=private"
    result = await plugin.research_ingest(url)
    assert result["status"] == "success", result
    assert not download.exists()

    report = await plugin.research_search("volcanic activity")
    assert not report["withheld"]
    assert report["results"]
    for hit in report["results"]:
        assert hit["url"] == url
        assert hit["provenance"]["status"] == "captured"
        assert hit["provenance"]["source_sha256"] == digest

    claim = "Researchers recorded volcanic activity in three valleys."

    async def judge(prompt):
        entry, = json.loads(prompt)["claims"]
        passage = next(row for row in entry["passages"] if claim in row["text"])
        return json.dumps({"claims": [{"claim_id": entry["claim_id"], "evidence": [
            {"passage_id": passage["passage_id"], "relation": "supports", "quote": claim},
        ]}]})

    plugin.set_claim_judge(judge)
    verdict, = (await plugin.research_verify([claim]))["verifications"]
    assert verdict["status"] == "supported"
    citation, = verdict["evidence"]
    assert citation["source_sha256"] == digest and citation["quote"] == claim
    await plugin.on_session_end(RUN_ID)
    assert result["collection"] not in await document_backend.list_collections()
    receipt = tmp_path / "research.json"
    saved = evidence.save(receipt, RUN_ID)
    assert "private" not in receipt.read_text() and str(tmp_path) not in receipt.read_text()
    assert saved["claim_digests"] == [observation_digest(claim)]
    checked = verify_research_receipt(receipt, expect=saved["sha256"], sources={digest: original_copy})
    assert checked["source_verified"] and checked["expected_digest_matched"]
    assert {item["observation_kind"] for item in checked["passages"]} == {"claim", "search"}
    assert all(row["source_kind"] == "download_capture" for row in checked["passages"])
    supporting = next(row for row in checked["passages"]
                      if row["chunk_id"] == citation["chunk_id"] and row["observation_kind"] == "claim")
    start, end = citation["char_span"]
    assert supporting["excerpt"][start:end] == citation["quote"]


async def test_research_reopen_requires_the_saved_collection(tmp_path, document_backend):
    pytest.importorskip("bs4")
    source = tmp_path / "field-notes.html"
    source.write_text(
        "<html><body><article><h1>Field observations</h1>"
        "<p>Crews recorded the deposit at three distinct shoreline stations over twenty weeks.</p>"
        "</article></body></html>"
    )
    first = await _make_plugin()
    first.set_llmcore(object())
    checkpoints = []

    async def save(value):
        checkpoints.append(value)

    first.set_corpus_checkpoint(save)
    ingested = await first.research_ingest(str(source))
    assert ingested["status"] == "success", ingested
    [saved] = checkpoints
    await first.shutdown()
    assert ingested["collection"] in await document_backend.list_collections()

    resumed = await _make_plugin()
    resumed.set_llmcore(object())
    resumed.set_corpus_checkpoint(save, saved)
    result = await resumed.research_search("shoreline stations")
    assert result["status"] == "success" and result["results"] and not result["withheld"]
    await resumed.finish_corpus()
    assert ingested["collection"] not in await document_backend.list_collections()

    missing = await _make_plugin()
    missing.set_llmcore(object())
    missing.set_corpus_checkpoint(save, saved)
    result = await missing.research_search("shoreline stations")
    assert result["status"] == "error" and "saved research collection is unavailable" in result["error"]
    assert ingested["collection"] not in await document_backend.list_collections()


class TestSizeBound:
    async def test_oversize_local_file_rejected_without_writes(self, tmp_path):
        doc = tmp_path / "big.html"
        doc.write_text("x" * 500)
        plugin = await _make_plugin(max_ingest_bytes=100)
        fake = _with_fake(plugin)
        out = await plugin.research_ingest(str(doc))
        assert out["status"] == "error"
        assert "size bound" in out["error"]
        assert fake.ingested == []
        assert fake.created is False

    async def test_missing_local_file_is_error(self, tmp_path):
        plugin = await _make_plugin()
        fake = _with_fake(plugin)
        out = await plugin.research_ingest(str(tmp_path / "nope.pdf"))
        assert out["status"] == "error"
        assert fake.ingested == []


class TestCleanupLifecycle:
    async def test_collection_deleted_on_session_end(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin(keep_collection=False)
        fake = _with_fake(plugin)
        await plugin.research_ingest(str(doc))
        assert fake.created is True

        await plugin.on_session_end("sid")
        assert fake.deleted is True

    async def test_collection_kept_when_configured(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin(keep_collection=True)
        fake = _with_fake(plugin)
        await plugin.research_ingest(str(doc))
        await plugin.on_session_end("sid")
        assert fake.deleted is False

    async def test_cleanup_is_idempotent(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin()
        fake = _with_fake(plugin)
        await plugin.research_ingest(str(doc))
        await plugin.on_session_end("sid")
        fake.deleted = False  # simulate second call
        await plugin.shutdown()
        # Already cleaned up once — no second delete.
        assert fake.deleted is False

    async def test_no_delete_when_nothing_created(self):
        plugin = await _make_plugin()
        fake = _with_fake(plugin)
        # Never ingested → collection never created → nothing to delete.
        await plugin.on_session_end("sid")
        assert fake.deleted is False


class TestBackendUnconfigured:
    async def test_ingest_without_backend_errors(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin()  # no llmcore, no override
        out = await plugin.research_ingest(str(doc))
        assert out["status"] == "error"
        assert "backend" in out["error"]

    async def test_search_without_backend_errors(self):
        plugin = await _make_plugin()  # no llmcore, no override
        out = await plugin.research_search("q")
        assert out["status"] == "error"
        assert "backend" in out["error"]

    async def test_empty_source_is_error(self):
        plugin = await _make_plugin()
        _with_fake(plugin)
        out = await plugin.research_ingest("   ")
        assert out["status"] == "error"
        assert "required" in out["error"]

    async def test_file_scheme_source_is_materialized(self, tmp_path):
        doc = tmp_path / "a.html"
        doc.write_text("<html>x</html>")
        plugin = await _make_plugin()
        fake = _with_fake(plugin)
        out = await plugin.research_ingest(f"file://{doc}")
        assert out["status"] == "success"
        assert fake.ingested == [str(doc)]

    async def test_search_empty_when_nothing_ingested(self):
        plugin = await _make_plugin()
        _with_fake(plugin)
        # Override present but nothing ingested → creates empty collection, no hits.
        out = await plugin.research_search("q")
        assert out["status"] == "success"
        assert out["count"] == 0
