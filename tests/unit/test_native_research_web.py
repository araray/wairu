# tests/unit/test_native_research_web.py
"""Offline tests for the opt-in host-native research route of the Web plugin."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from llmcore.research import PassageAnchor, PassagePage, ReportPage
from llmcore.research.errors import SearchRouteNotPermitted, URLNotPermitted

from wairu.plugins.builtin.web import WebPlugin
from wairu.sessions.tool_dispatch import format_tool_result_content

JOB_A = "a" * 32
JOB_B = "b" * 32


@pytest.mark.asyncio
async def test_quote_uses_one_bounded_verification_batch():
    web = WebPlugin({"research_max_report_items": 3})
    await web.initialize()
    snapshot_id, extraction_id = "a" * 64, "b" * 64
    anchor = PassageAnchor(snapshot_id, extraction_id, 0, 5, ((0, 5),), "quote", "", "", "c" * 64)

    async def find_verified(snapshot, extraction, quote, *, limit):
        assert (snapshot, extraction, quote, limit) == (snapshot_id, extraction_id, "quote", 3)
        return [anchor]

    web.set_host_research(SimpleNamespace(find_verified_citations=find_verified), owns_store=True)
    try:
        result = await web.research_quote(snapshot_id, extraction_id, "quote")
        assert result["status"] == "success"
        assert result["citations"][0]["exact"] == "quote"
    finally:
        await web.shutdown()


async def test_research_claim_uses_compact_references_and_preserves_opposing_sources(tmp_path):
    from llmcore.research import ResearchClient
    from llmcore.research.transport import TransportResponse

    class TwoSources:
        def __init__(self):
            self.requests: list[str] = []

        async def resolve(self, hostname, port):
            assert (hostname, port) == ("fixture.example", 443)
            return ("93.184.216.34",)

        async def request(self, request):
            path = request.url.path
            self.requests.append(path)
            if path == "/robots.txt":
                return TransportResponse(404, ())
            sentence = {"/guide": "supports branching", "/release-notes": "disables branching"}[path]
            return TransportResponse(200, (("content-type", "text/markdown"),), f"# Fixture\nIt {sentence}.\n".encode())

    site = TwoSources()
    client = ResearchClient.from_config(tmp_path, {}, transport=site)
    web = WebPlugin({})
    await web.initialize()
    web.set_host_research(client)
    try:
        assert "research_claim" not in {tool.name for tool in web.get_tools()}
        refused = await web.research_claim(JOB_A, "fixture", "branching", "Branching enabled")
        assert refused["status"] == "error"
        web.set_host_research(client, owns_store=True)
        tool = next(item for item in web.get_tools() if item.name == "research_claim")
        assert {"job_id", "evidence", "status"} <= tool.parameters.keys()
        assert "research_read_claim" in {tool.name for tool in web.get_tools()}
        site_urls = ["https://fixture.example/guide", "https://fixture.example/release-notes"]
        collected = await web.research_collect(seeds=site_urls)
        assert collected["status"] == "success"
        job = collected["job_id"]
        archived = {row["url"]: row for row in collected["report"]["sources"]}

        async def reference(url, text):
            source = archived[url]
            result = await web.research_quote(source["snapshot_id"], source["extraction_id"], text)
            [citation] = result["citations"]
            return {
                name: citation[name]
                for name in ("snapshot_id", "extraction_id", "text_start", "text_end", "quote_sha256")
            }

        mentions = [await reference(url, "Fixture") for url in site_urls]
        evidence = [
            {**await reference(site_urls[0], "supports branching"), "stance": "supports"},
            {**await reference(site_urls[1], "disables branching"), "stance": "contradicts"},
        ]
        saved = await web.research_claim(job, "fixture", "branching", "Branching enabled", evidence, mentions)
        assert saved["claim_status"] == "contested"
        assert saved["entailment"] == "not_checked" and not saved["issues"]
        page = await web.research_report_page(job, "claims")
        [found] = page["items"]
        assert found["claim_id"] == saved["claim_id"] and found["status"] == "contested"
        assert [(entry["stance"], entry["anchor"]["exact"]) for entry in found["evidence"]] == [
            ("supports", "supports branching"), ("contradicts", "disables branching"),
        ]
        reopened = await web.research_read_claim(job, saved["claim_id"])
        assert reopened["claim"] == found and reopened["untrusted_content"]
        limit = web.research_report_page_bytes
        web.research_report_page_bytes = 100
        over_limit = await web.research_read_claim(job, saved["claim_id"])
        assert over_limit["status"] == "error" and "Claim needs at least" in over_limit["error"]
        web.research_report_page_bytes = limit

        bad_evidence = [{**evidence[0], "quote_sha256": "0" * 64}]
        invalid = await web.research_claim(job, "fixture", "branching", "Invented", bad_evidence, mentions)
        assert invalid["status"] == "error" and "digest or offsets" in invalid["error"]
        assert (await web.research_report_page(job, "claims"))["total_items"] == 1
        web.set_host_research(client)
        assert "research_read_claim" not in {tool.name for tool in web.get_tools()}
        assert (await web.research_read_claim(job, saved["claim_id"]))["status"] == "error"
        assert set(site.requests) == {"/robots.txt", "/guide", "/release-notes"}
    finally:
        await web.shutdown()


async def test_research_read_requires_owned_store_and_bounds_the_verified_page():
    web = WebPlugin({"research_page_max_chars": 3})
    await web.initialize()
    snapshot_id, extraction_id = "a" * 64, "b" * 64
    anchor = PassageAnchor(snapshot_id, extraction_id, 5, 8, ((6, 12),), "😀ab", "", "", "c" * 64)
    read = AsyncMock(return_value=PassagePage(anchor, 16, "d" * 64, "e" * 64, True))
    client = SimpleNamespace(read_verified_passage=read)
    try:
        web.set_host_research(client)
        assert "research_read" not in _tool_names(web)
        assert (await web.research_read(snapshot_id, extraction_id))["status"] == "error"
        web.set_host_research(SimpleNamespace(), owns_store=True)
        assert "research_read" not in _tool_names(web)
        web.set_host_research(client, owns_store=True)
        assert "research_read" in _tool_names(web)
        assert (await web.research_read(snapshot_id, extraction_id, start=True))["status"] == "error"
        assert (await web.research_read("../bad", extraction_id))["status"] == "error"
        read.assert_not_awaited()
        result = await web.research_read(snapshot_id, extraction_id, start=5, max_chars=900)
        read.assert_awaited_once_with(snapshot_id, extraction_id, start=5, limit=3)
        assert result["status"] == "success" and result["untrusted_content"] is True
        assert result["content"] == "😀ab" and result["next_start"] == 8
        assert result["source_truncated"] is True and result["text_chars"] == 16
        assert result["citation"] == {
            "snapshot_id": snapshot_id, "extraction_id": extraction_id, "text_start": 5,
            "text_end": 8, "byte_spans": ((6, 12),), "quote_sha256": "c" * 64,
        }
        read.side_effect = RuntimeError("/private/path/snapshot.db")
        rejected = await web.research_read(snapshot_id, extraction_id)
        assert rejected["status"] == "error" and "/private/path" not in rejected["error"]
    finally:
        await web.shutdown()


async def test_revalidate_requires_a_private_store_and_keeps_old_snapshot_identity():
    from llmcore.research import SourceRevalidation

    web = WebPlugin({})
    await web.initialize()
    snapshot_id, replacement_id, extraction_id = "a" * 64, "b" * 64, "c" * 64
    receipt = SourceRevalidation(
        "d" * 64, snapshot_id, datetime(2026, 12, 8, tzinfo=UTC), "changed",
        200, "https://example.test/guide", (), "If-None-Match", replacement_id,
    )
    current = SimpleNamespace(extraction=SimpleNamespace(extraction=SimpleNamespace(extraction_id=extraction_id)))
    check = AsyncMock(return_value=SimpleNamespace(receipt=receipt, current=current))
    client = SimpleNamespace(revalidate_source=check)
    try:
        web.set_host_research(client)
        assert "research_revalidate" not in _tool_names(web)
        assert (await web.research_revalidate(snapshot_id))["status"] == "error"
        web.set_host_research(client, owns_store=True)
        assert "research_revalidate" in _tool_names(web)
        assert (await web.research_revalidate("https://example.test"))["status"] == "error"
        check.assert_not_awaited()
        projected = await web.research_revalidate(snapshot_id)
        check.assert_awaited_once_with(snapshot_id)
        assert projected["snapshot_id"] == snapshot_id and projected["new_snapshot_id"] == replacement_id
        assert projected["outcome"] == "changed" and projected["extraction_id"] == extraction_id
        assert projected["untrusted_content"] is True
    finally:
        await web.shutdown()


async def test_recheck_citation_binds_revalidation_and_exact_original_quote():
    from llmcore.research import CitationRecheck

    web = WebPlugin({})
    await web.initialize()
    original = PassageAnchor("a" * 64, "b" * 64, 1, 6, (), "quote", "", "", "c" * 64)
    receipt = "d" * 64
    comparison = AsyncMock(return_value=CitationRecheck(receipt, original, "ambiguous", reason="multiple_exact_matches"))
    client = SimpleNamespace(recheck_citation=comparison)
    args = (original.snapshot_id, original.extraction_id, 1, 6, original.quote_sha256, receipt)
    try:
        web.set_host_research(client)
        assert "research_recheck_citation" not in _tool_names(web)
        assert (await web.research_recheck_citation(*args))["status"] == "error"
        web.set_host_research(client, owns_store=True)
        assert "research_recheck_citation" in _tool_names(web)
        assert (await web.research_recheck_citation(*args[:2], True, *args[3:]))["status"] == "error"
        comparison.assert_not_awaited()
        result = await web.research_recheck_citation(*args)
        comparison.assert_awaited_once_with(*args)
        assert result["outcome"] == "ambiguous" and result["citation"] is None
        assert result["original"]["snapshot_id"] == original.snapshot_id and result["untrusted_content"]
    finally:
        await web.shutdown()


async def test_refreshed_source_admission_is_scoped_to_the_private_store_and_job():
    web = WebPlugin({})
    await web.initialize()
    original_id, refreshed_id, receipt_id = "a" * 64, "b" * 64, "d" * 64
    source = {"snapshot_id": refreshed_id, "revalidated_from": original_id, "revalidation_id": receipt_id}
    admit = AsyncMock(return_value=source)
    client = SimpleNamespace(admit_revalidated_source=admit)
    args = (JOB_A, original_id, receipt_id)
    try:
        web.set_host_research(client)
        assert "research_admit_source" not in _tool_names(web)
        assert (await web.research_admit_source(*args))["status"] == "error"
        web.set_host_research(client, owns_store=True)
        assert "research_admit_source" in _tool_names(web)
        assert (await web.research_admit_source(original_id, original_id, receipt_id))["status"] == "error"
        admit.assert_not_awaited()
        result = await web.research_admit_source(*args)
        admit.assert_awaited_once_with(*args)
        assert result["status"] == "success" and result["untrusted_content"] is True
        assert {key: result[key] for key in source} == source
    finally:
        await web.shutdown()


async def test_saved_research_job_start_and_control_require_a_compatible_owned_store():
    from llmcore.research import JobProgress, TaskSpec

    web = WebPlugin({})
    await web.initialize()
    progress = JobProgress(JOB_A, "running", {"pending": 1}, None)
    resumed = JobProgress(JOB_A, "completed", {"succeeded": 1}, None)
    client = SimpleNamespace(
        create_job=Mock(return_value=JOB_A), job_progress=AsyncMock(return_value=progress),
        resume=AsyncMock(return_value=resumed), pause=AsyncMock(return_value=None), cancel=AsyncMock(return_value=None),
    )
    controls = {"research_start", "research_job_status", "research_resume", "research_pause", "research_cancel"}
    try:
        web.set_host_research(SimpleNamespace(cancel=client.cancel), owns_store=True)
        assert not controls & _tool_names(web)
        web.set_host_research(client)
        assert not controls & _tool_names(web)
        assert (await web.research_start("guide", queries=[" q "]))["status"] == "error"
        assert (await web.research_resume(JOB_A))["status"] == "error"
        web.set_host_research(client, owns_store=True)
        assert controls <= _tool_names(web)
        assert (await web.research_start(None, queries=["q"]))["status"] == "error"
        assert (await web.research_resume("../bad"))["status"] == "error"
        client.create_job.assert_not_called()
        client.resume.assert_not_awaited()

        result = await web.research_start("guide", queries=[" q "])
        client.create_job.assert_called_once_with((TaskSpec("search", "q"),), request_id="guide")
        client.resume.assert_not_awaited()
        assert result == await web.research_job_status(JOB_A)
        assert result["job_id"] == JOB_A and result["task_counts"] == {"pending": 1}

        client.job_progress.reset_mock()
        assert (await web.research_resume(JOB_A))["job_status"] == "completed"
        client.resume.assert_awaited_once_with(JOB_A)
        client.job_progress.assert_not_awaited()
        await web.research_pause(JOB_A)
        await web.research_cancel(JOB_A)
        client.pause.assert_awaited_once_with(JOB_A)
        client.cancel.assert_awaited_once_with(JOB_A)
    finally:
        await web.shutdown()


async def test_interrupted_research_control_can_only_recover_the_original_private_store(tmp_path):
    from llmcore.research import ResearchClient

    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.research_recovery import bind_research_job
    from wairu.sessions.tool_dispatch import ToolDispatcher
    from wairu.subagents import ScopedToolSource

    web = WebPlugin({})
    await web.initialize()
    original = ResearchClient.from_config(tmp_path / "original", {})
    replacement = ResearchClient.from_config(tmp_path / "replacement", {})
    web.set_host_research(original, owns_store=True)
    try:
        created = await web.research_start("durable-guide", seeds=["https://example.org/guide"])
        job_id = created["job_id"]
        definition = next(tool for tool in web.get_tools() if tool.name == "research_resume")
        direct = ScopedToolSource([(definition, None)])
        call = {"id": "resume-one", "name": "research_resume", "arguments": {"job_id": job_id}}
        _, proof = bind_research_job(definition, direct, call)
        assert bind_research_job(definition, ScopedToolSource([(definition, object())]), call) is None

        recovered = await web.recover_recorded_job(call["name"], call["arguments"])
        assert recovered["job_id"] == job_id and recovered["interrupted_call"] == "research_resume"
        assert recovered["task_counts"]["pending"] == 1
        assert [event.kind for event in original.ledger.events(job_id)] == ["job.created", "policy.bound"]

        dispatcher = ToolDispatcher(None, "fixture", tools=[])
        turn = SimpleNamespace(call_key=lambda step, call_id: (step, call_id), effects={(1, call["id"]): {"proof": proof}})
        feedback = [{"success": True, "result": recovered}]
        await original.pause(job_id)
        await dispatcher._verify_worker_read_feedback(turn, 1, [(definition, direct)], [call], feedback, guarded=False)
        assert (await original.job_progress(job_id)).job_status == "paused"

        web.set_host_research(replacement, owns_store=True)
        assert bind_research_job(definition, direct, call)[1] != proof
        with pytest.raises(UnsettledTurn, match="store or tool grant changed"):
            await dispatcher._verify_worker_read_feedback(turn, 1, [(definition, direct)], [call], feedback, guarded=False)
        assert (await web.recover_recorded_job(call["name"], call["arguments"]))["status"] == "error"
    finally:
        await original.aclose()
        await web.shutdown()


async def test_report_page_retains_whole_rows_and_uses_actual_feedback_byte_cap():
    web = WebPlugin({"research_max_report_items": 2, "research_report_page_bytes": 650})
    await web.initialize()
    revision = "d" * 64
    items = ({"title": "é" * 80}, {"title": "界" * 54})
    read = AsyncMock(return_value=ReportPage(JOB_A, "failed", revision, "leads", 0, 2, items))
    client = SimpleNamespace(read_report_page=read)
    try:
        web.set_host_research(client)
        assert "research_report_page" not in _tool_names(web)
        assert (await web.research_report_page(JOB_A, "leads"))["status"] == "error"
        web.set_host_research(SimpleNamespace(), owns_store=True)
        assert "research_report_page" not in _tool_names(web)
        web.set_host_research(client, owns_store=True)
        assert "research_report_page" in _tool_names(web)
        assert (await web.research_report_page(JOB_A, "leads", start=1))["status"] == "error"
        assert (await web.research_report_page(JOB_A, "leads", max_items=True))["status"] == "error"
        read.assert_not_awaited()

        first = await web.research_report_page(JOB_A, "leads", max_items=999)
        read.assert_awaited_once_with(JOB_A, "leads", start=0, limit=2, revision=None)
        assert first["status"] == "success" and first["job_status"] == "failed"
        assert first["untrusted_content"] and first["items"] == [items[0]]
        assert first["next_start"] == 1 and first["total_items"] == 2
        feedback = format_tool_result_content({"tool_name": "research_report_page", "success": True, "result": first})
        assert len(feedback.encode("utf-8")) <= 650
        assert "é" * 80 in feedback

        read.return_value = ReportPage(JOB_A, "failed", revision, "leads", 1, 2, items[1:])
        last = await web.research_report_page(JOB_A, "leads", start=1, revision=first["revision"], max_items=1)
        read.assert_awaited_with(JOB_A, "leads", start=1, limit=1, revision=revision)
        assert last["items"] == [items[1]] and last["next_start"] is None
        web.research_report_page_bytes = 500
        oversized = await web.research_report_page(JOB_A, "leads", start=1, revision=revision)
        assert oversized["status"] == "error" and "Increase research_report_page_bytes" in oversized["error"]
    finally:
        await web.shutdown()


def _evidence(text: str | None = "Hello world from the page", *, truncated: bool = False):
    snapshot = SimpleNamespace(
        snapshot_id="snap-1",
        requested_url="https://example.org/start",
        final_url="https://example.org/final",
        content_type="text/html",
        body_len=1234,
        body_sha256="f" * 64,
        fetched_at=datetime(2026, 12, 1, tzinfo=UTC),
        tier="T1_host_bytes",
        truncated=truncated,
    )
    if text is None:
        return SimpleNamespace(snapshot=snapshot, extraction=None, extraction_issue="binary content")
    page = SimpleNamespace(
        extraction=SimpleNamespace(extraction_id="ext-1", text_sha256="e" * 64),
        text=text,
        limitations=("markup_extracted",),
    )
    return SimpleNamespace(snapshot=snapshot, extraction=page, extraction_issue=None)


class FakeResearchClient:
    """Test double for llmcore.research.ResearchClient."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.search_outcome: dict | Exception = {
            "job_id": JOB_A,
            "job_status": "completed",
            "provider": "searxng",
            "provenance": "search_leads",
            "hits": [{"url": "https://r.example/1", "title": "R1", "snippet": "s1"}],
        }
        self.fetch_outcome: Any = _evidence()
        self.create_outcome: str | Exception = JOB_B
        self.run_outcome: str | Exception = "completed"
        self.reports: dict[str, dict] = {}
        self.closed = 0

    async def search(self, query, *, result_limit=None):
        self.calls.append(("search", (query, result_limit)))
        if isinstance(self.search_outcome, Exception):
            raise self.search_outcome
        return self.search_outcome

    async def fetch(self, request):
        self.calls.append(("fetch", request))
        if isinstance(self.fetch_outcome, Exception):
            raise self.fetch_outcome
        return self.fetch_outcome

    def create_job(self, tasks, **kwargs):
        self.calls.append(("create_job", (tasks, kwargs)))
        if isinstance(self.create_outcome, Exception):
            raise self.create_outcome
        return self.create_outcome

    async def run(self, job_id):
        self.calls.append(("run", job_id))
        if isinstance(self.run_outcome, Exception):
            raise self.run_outcome
        return self.run_outcome

    async def cancel(self, job_id):
        self.calls.append(("cancel", job_id))

    async def report(self, job_id):
        self.calls.append(("report", job_id))
        return self.reports.get(job_id) or {
            "job_id": job_id,
            "job_status": "completed",
            "report_status": "draft",
            "sources": [{"url": "https://r.example/1", "snapshot_id": "snap-1"}],
            "claims": [],
            "failures": [],
            "disclosures": [{"provider": "searxng"}],
            "usage": {"metered_attempts": 0, "reported_credits": [], "assumed_billed": 0},
        }

    async def aclose(self):
        self.closed += 1

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


@pytest.fixture
async def plugin() -> WebPlugin:
    web = WebPlugin(config={"default_count": 5, "fetch_max_chars": 100})
    await web.initialize()
    return web


@pytest.fixture
async def native(plugin: WebPlugin) -> tuple[WebPlugin, FakeResearchClient]:
    client = FakeResearchClient()
    plugin.set_host_research(client)
    return plugin, client


def _tool_names(web: WebPlugin) -> set[str]:
    return {t.name for t in web.get_tools()}


class TestOptIn:
    async def test_research_tools_hidden_without_client(self, plugin):
        names = _tool_names(plugin)
        assert {"web_search", "web_fetch"} <= names
        assert not names & {"research_collect", "research_report"}

    async def test_research_tools_visible_with_client(self, native):
        web, _ = native
        assert {"web_search", "web_fetch", "research_collect", "research_report"} <= _tool_names(web)

    async def test_legacy_search_path_unchanged_without_client(self, plugin, monkeypatch):
        async def fake_ddg(self, query, count):
            return {"status": "success", "query": query, "provider": "duckduckgo-fallback",
                    "count": 0, "results": []}

        monkeypatch.setattr(WebPlugin, "_fallback_duckduckgo", fake_ddg)
        result = await plugin.web_search(query="q")
        assert result["provider"] == "duckduckgo-fallback"
        assert "job_id" not in result

    async def test_tools_without_client_refuse(self, plugin):
        assert (await plugin.research_collect(queries=["q"]))["status"] == "error"
        assert (await plugin.research_report(JOB_A))["status"] == "error"


class TestNativeSearch:
    async def test_search_shape_and_provenance(self, native):
        web, client = native
        result = await web.web_search(query="solar", count=3)
        assert client.calls[0] == ("search", ("solar", 3))
        assert result["status"] == "success"
        assert result["query"] == "solar"
        assert result["count"] == 1
        assert result["results"] == [{"title": "R1", "url": "https://r.example/1", "snippet": "s1"}]
        assert result["job_id"] == JOB_A
        assert result["job_status"] == "completed"
        assert result["provenance"] == "search_leads"
        assert result["untrusted_content"] is True

    async def test_default_count_defers_to_client_limit(self, native):
        web, client = native
        await web.web_search(query="solar")
        assert client.calls[0] == ("search", ("solar", None))

    async def test_failed_search_job_reports_error_without_fallback(self, native, monkeypatch):
        web, client = native
        client.search_outcome = {
            "job_id": JOB_A, "job_status": "completed",
            "error": "SearchProviderError", "message": "Search provider request failed",
        }

        async def boom(*_a, **_k):
            raise AssertionError("must not fall back")

        monkeypatch.setattr(WebPlugin, "_fallback_duckduckgo", boom)
        monkeypatch.setattr(WebPlugin, "_external_web_search", boom)
        result = await web.web_search(query="q")
        assert result["status"] == "error"
        assert result["error"] == "Search provider request failed"
        assert result["job_id"] == JOB_A
        assert result["results"] == [] and result["count"] == 0

    async def test_rejected_search_route_is_safe_error(self, native, monkeypatch):
        web, client = native
        client.search_outcome = SearchRouteNotPermitted("Configure and admit a named research search provider")

        async def boom(*_a, **_k):
            raise AssertionError("must not fall back")

        monkeypatch.setattr(WebPlugin, "_fallback_duckduckgo", boom)
        result = await web.web_search(query="q")
        assert result["status"] == "error"
        assert result["error"].startswith("SearchRouteNotPermitted: Configure")
        assert "job_id" not in result

    async def test_unexpected_exception_hides_message(self, native):
        web, client = native
        client.search_outcome = RuntimeError("/secret/path/db.sqlite3 locked")
        result = await web.web_search(query="q")
        assert result["status"] == "error"
        assert "secret" not in result["error"]
        assert result["error"].startswith("RuntimeError")

    async def test_search_job_is_reportable(self, native):
        web, _client = native
        await web.web_search(query="q")
        report = await web.research_report(JOB_A)
        assert report["status"] == "success"
        assert report["report"]["job_id"] == JOB_A


class TestNativeFetch:
    async def test_fetch_reports_provenance_and_is_observed(self, native):
        web, client = native
        seen: list[dict] = []
        web.set_research_observer(seen.append)
        result = await web.web_fetch(url="https://example.org/start")
        name, request = client.calls[0]
        assert name == "fetch" and request.url == "https://example.org/start"
        assert result["status"] == "success"
        assert result["content"] == "Hello world from the page"
        assert result["url"] == "https://example.org/final"
        assert result["requested_url"] == "https://example.org/start"
        assert result["snapshot_id"] == "snap-1"
        assert result["extraction_id"] == "ext-1"
        assert result["body_sha256"] == "f" * 64
        assert result["text_sha256"] == "e" * 64
        assert result["truncated"] is False
        assert result["untrusted_content"] is True
        assert seen == [result]

    async def test_fetch_caps_text_and_never_widens(self, native):
        web, client = native
        client.fetch_outcome = _evidence("x" * 500)
        result = await web.web_fetch(url="https://example.org/start", max_chars=10_000)
        assert result["content"].startswith("x" * 100)
        assert "x" * 101 not in result["content"]
        assert result["truncated"] is True and result["content_truncated"] is True
        assert result["text_chars"] == 500

    async def test_source_truncation_is_reported(self, native):
        web, client = native
        client.fetch_outcome = _evidence("short", truncated=True)
        result = await web.web_fetch(url="https://example.org/start")
        assert result["source_truncated"] is True
        assert result["truncated"] is True
        assert result["content_truncated"] is False

    async def test_unextractable_content_is_error_with_snapshot(self, native):
        web, client = native
        client.fetch_outcome = _evidence(None)
        result = await web.web_fetch(url="https://example.org/start")
        assert result["status"] == "error"
        assert result["snapshot_id"] == "snap-1"
        assert "binary content" in result["error"]
        assert "content" not in result

    async def test_rejected_url_does_not_fall_back(self, native, monkeypatch):
        web, client = native
        client.fetch_outcome = URLNotPermitted("Destination resolves to a private address")
        seen: list[dict] = []
        web.set_research_observer(seen.append)

        async def boom(*_a, **_k):
            raise AssertionError("must not fall back")

        monkeypatch.setattr(WebPlugin, "_fallback_curl", boom)
        result = await web.web_fetch(url="http://127.0.0.1/")
        assert result["status"] == "error"
        assert result["error"].startswith("URLNotPermitted: Destination")
        assert seen == [result]


class TestCollect:
    async def test_collect_creates_runs_and_reports(self, native):
        web, client = native
        result = await web.research_collect(
            queries=["  solar   panels ", "solar panels"], seeds=["https://example.org/a"]
        )
        tasks, kwargs = client.calls[0][1]
        assert [(t.kind, t.input) for t in tasks] == [
            ("search", "solar panels"), ("fetch", "https://example.org/a"),
        ]
        assert kwargs == {}  # no task-limit widening
        assert client.names() == ["create_job", "run", "report"]
        assert result["status"] == "success"
        assert result["job_id"] == JOB_B
        assert result["report"]["sources"][0]["snapshot_id"] == "snap-1"
        assert result["untrusted_content"] is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"queries": [], "seeds": []},
            {"queries": [f"q{i}" for i in range(6)]},
            {"seeds": [f"https://e.org/{i}" for i in range(11)]},
            {"seeds": ["file:///etc/passwd"]},
            {"seeds": ["javascript:alert(1)"]},
            {"queries": ["x" * 401]},
            {"queries": "not a list"},
        ],
    )
    async def test_collect_rejects_unbounded_or_unsafe_inputs(self, native, kwargs):
        web, client = native
        result = await web.research_collect(**kwargs)
        assert result["status"] == "error"
        assert client.calls == []

    async def test_collect_admission_failure(self, native):
        web, client = native
        client.create_outcome = URLNotPermitted("Destination is not public")
        result = await web.research_collect(seeds=["https://intranet.example/"])
        assert result["status"] == "error"
        assert "not public" in result["error"]
        assert "job_id" not in result

    async def test_collect_run_failure_keeps_job_reportable(self, native):
        web, client = native
        client.run_outcome = RuntimeError("boom internals")
        result = await web.research_collect(queries=["q"])
        assert result["status"] == "error" and result["job_id"] == JOB_B
        assert "internals" not in result["error"]
        assert (await web.research_report(JOB_B))["status"] == "success"

    async def test_collect_cancellation_cancels_job(self, native):
        web, client = native
        started = asyncio.Event()

        async def slow_run(job_id):
            client.calls.append(("run", job_id))
            started.set()
            await asyncio.sleep(60)

        client.run = slow_run
        task = asyncio.create_task(web.research_collect(queries=["q"]))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ("cancel", JOB_B) in client.calls

    async def test_failed_job_report_is_error_status(self, native):
        web, client = native
        client.reports[JOB_B] = {"job_id": JOB_B, "job_status": "failed", "sources": []}
        result = await web.research_collect(queries=["q"])
        assert result["status"] == "error"
        assert result["report"]["job_status"] == "failed"

    async def test_report_lists_are_bounded(self, native):
        web, client = native
        client.reports[JOB_B] = {
            "job_id": JOB_B, "job_status": "completed",
            "sources": [{"i": i} for i in range(75)], "raw_db": "nope",
        }
        result = await web.research_collect(queries=["q"])
        assert len(result["report"]["sources"]) == 50
        assert result["report"]["sources_omitted"] == 25
        assert "raw_db" not in result["report"]


class TestReportOwnership:
    async def test_unknown_job_rejected_without_client_call(self, native):
        web, client = native
        result = await web.research_report(JOB_A)
        assert result["status"] == "error"
        assert client.calls == []

    async def test_malformed_job_id_rejected(self, native):
        web, client = native
        result = await web.research_report("../../etc")
        assert result["status"] == "error"
        assert client.calls == []

    async def test_mismatched_report_rejected(self, native):
        web, client = native
        await web.research_collect(queries=["q"])
        client.reports[JOB_B] = {"job_id": JOB_A, "job_status": "completed"}
        result = await web.research_report(JOB_B)
        assert result["status"] == "error"

    async def test_replacing_client_forgets_jobs(self, native):
        web, _ = native
        await web.research_collect(queries=["q"])
        other = FakeResearchClient()
        web.set_host_research(other)
        result = await web.research_report(JOB_B)
        assert result["status"] == "error"
        assert other.calls == []

    async def test_jobs_are_per_plugin_instance(self, native):
        web, client = native
        await web.research_collect(queries=["q"])
        sibling = WebPlugin(config={})
        await sibling.initialize()
        sibling.set_host_research(client)
        assert (await sibling.research_report(JOB_B))["status"] == "error"


class TestLifecycle:
    async def test_shutdown_closes_injected_client(self, native):
        web, client = native
        await web.shutdown()
        assert client.closed == 1
        assert web._host_research is None
        assert not {"research_collect", "research_report"} & _tool_names(web)

    async def test_shutdown_without_client_is_noop(self, plugin):
        await plugin.shutdown()

    async def test_uninitialized_plugin_does_not_close(self):
        web = WebPlugin(config={})
        client = FakeResearchClient()
        web.set_host_research(client)
        await web.shutdown()
        assert client.closed == 0
