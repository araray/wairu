"""Live index isolation and source receipts through the built-in tools."""

import asyncio
import json
import subprocess
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.plugins.registry import PluginRegistry
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal


@pytest.fixture
def repositories(tmp_path, monkeypatch):
    from wairu.plugins import code_index

    monkeypatch.setattr(code_index, "default_journal", lambda: SessionJournal(tmp_path / "journal"))
    paths = [tmp_path / name for name in ("first", "second")]
    for path in paths:
        path.mkdir()
        subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    return paths


@pytest.fixture
def backend():
    api_module = pytest.importorskip("semantiscan.api")
    from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder

    return api_module.SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(dim=16))


async def plugin_for(path, backend, monkeypatch, *, strategy="hybrid", allowed_dirs=()):
    from semantiscan.api import SemantiscanAPI

    from wairu.plugins import builtin

    monkeypatch.chdir(path)
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", [builtin.SemantiscanPlugin])
    monkeypatch.setattr(SemantiscanAPI, "from_llmcore", lambda *args, **kwargs: backend)
    registry = PluginRegistry(
        plugin_config={
            "semantiscan": {"strategy": strategy},
            "files": {"allowed_dirs": allowed_dirs},
        }
    )
    await registry.discover_and_load()
    plugin = registry.get("semantiscan")
    client = SimpleNamespace(chat=AsyncMock(return_value="Summary of verified code."))
    plugin.set_llmcore(client)
    return plugin, client.chat


@pytest.mark.parametrize("boundary", ["changed", "not_sent"])
async def test_workspace_synthesis_withholds_unconfirmed_passages(repositories, backend, monkeypatch, boundary):
    from llmcore.exceptions import RequiredContextOverflow

    workspace, _ = repositories
    (workspace / "fixture.py").write_text("fixtureEvidence = 7\n")
    plugin, _ = await plugin_for(workspace, backend, monkeypatch, strategy="lexical")

    async def chat(message, *, request_guidance, attempt_context, attempt_observer, **kwargs):
        assert message == "Question: fixtureEvidence" and "fixtureEvidence = 7" in request_guidance
        assert attempt_context.text_probe.query and kwargs["save_session"] is False
        if boundary == "not_sent":
            error = RequiredContextOverflow("fixture", 40, 60, 35, 5, source="request_guidance")
            error.request_not_sent = True
            raise error
        identity = {"request_id": "request", "attempt_id": "route"}
        manifest = SimpleNamespace(prepared_text=(SimpleNamespace(source="query", status="changed", position=2),))
        attempt_observer(SimpleNamespace(**identity, phase="adapter_entered", context_manifest=manifest))
        attempt_observer(SimpleNamespace(**identity, phase="finished", outcome="returned"))
        return "Answer based on other material."

    plugin.set_llmcore(SimpleNamespace(chat=chat))
    result = await plugin.get_context("fixtureEvidence")
    assert result["status"] == "error" and result["answer"] == "" and result["chunks_used"] == 0 and result["sources"] == []
    [passage] = result["passages"]
    assert passage["file_path"] == "fixture.py" and passage["state"] == ("not_sent" if boundary == "not_sent" else "unverified")
    assert result["prepared_context"] == ({"status": "not_sent", "required_input_tokens": 60, "available_input_tokens": 35}
                                          if boundary == "not_sent" else {"status": "changed", "position": 2})


@pytest.mark.parametrize("change", ["removed", "question", "duplicate-key", "failed-route"])
async def test_workspace_synthesis_observes_only_the_returned_scoped_query(repositories, backend, monkeypatch, change):
    from llmcore.context.guidance import prepend_request_guidance

    workspace, _ = repositories
    (workspace / "fixture.py").write_text("fixtureEvidence = 7\n")
    plugin, _ = await plugin_for(workspace, backend, monkeypatch, strategy="lexical")

    async def chat(message, *, request_guidance, attempt_context, attempt_observer, **kwargs):
        from wairu.plugins.code_synthesis import EVIDENCE_HEADER

        [line] = request_guidance.removeprefix(EVIDENCE_HEADER).split("\n")
        excerpt = json.loads(line)
        assert excerpt["rank"] == 1
        request = {"request_id": "request"}

        def adapter(attempt, text, *, status, outcome):
            if text is not None:
                attempt_context.prepared_query_observer(attempt, text)
            manifest = SimpleNamespace(prepared_text=(SimpleNamespace(source="query", status=status, position=2),))
            event = {**request, "attempt_id": attempt}
            attempt_observer(SimpleNamespace(**event, phase="adapter_entered", context_manifest=manifest))
            attempt_observer(SimpleNamespace(**event, phase="finished", outcome=outcome))

        if change == "failed-route":
            adapter("failed", message, status="changed", outcome="failed")
            adapter("serving", None, status="changed", outcome="returned")
        else:
            prepared = {
                "removed": message,
                "question": prepend_request_guidance(message + "?", request_guidance),
                "duplicate-key": prepend_request_guidance(message, EVIDENCE_HEADER + '{"rank":1,"rank":1}'),
            }[change]
            adapter("serving", prepared, status="changed", outcome="returned")
        return "Discarded answer."

    plugin.set_llmcore(SimpleNamespace(chat=chat))
    result = await plugin.get_context("fixtureEvidence")
    assert (result["status"], result["answer"], result["sources"]) == ("error", "", [])
    prepared = result["prepared_context"]
    [passage] = result["passages"]
    if change == "removed":
        assert passage["prepared"] == {"status": "absent"}
        assert prepared["evidence"] == {"state": "observed", "prepared_count": 0, "unadmitted_count": 0, "positions": []}
    elif change == "failed-route":
        assert "evidence" not in prepared and "prepared" not in passage
    else:
        state = "unrecognized_query" if change == "question" else "unsupported_evidence"
        assert prepared["evidence"] == {"state": state} and "prepared" not in passage


@pytest.mark.asyncio
async def test_auto_identifier_uses_live_bytes_with_grants_and_no_backend(repositories, monkeypatch):
    from wairu.plugins.builtin import FilesPlugin, SemantiscanPlugin
    from wairu.plugins.registry import workspace_semantiscan_config

    workspace, other = repositories
    source = workspace / "src"
    source.mkdir()
    monkeypatch.chdir(source)
    (source / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (source / "ignored.py").write_text("mySymbol = 1\n", encoding="utf-8")
    (workspace / "outside.py").write_text("mySymbol = 2\n", encoding="utf-8")
    (other / "other.py").write_text("mySymbol = 3\n", encoding="utf-8")
    (source / "linked.py").symlink_to(other / "other.py")
    current = source / "new.py"
    current.write_text("old_mySymbol = $mySymbol\n# aé mySymbol\nmySymbol2 = 3\n", encoding="utf-8")
    plugin = SemantiscanPlugin(workspace_semantiscan_config({
        "files": {"allowed_dirs": [str(source)], "max_grep_results": 1},
    }))
    await plugin.initialize()
    assert plugin.strategy == "auto"
    hit = await plugin.search_code(" mySymbol ")
    assert (hit["strategy_requested"], hit["strategy_selected"], hit["generation"]) == ("auto", "lexical", None)
    assert hit["strategies_observed"] == ["lexical"]
    assert hit["retrieval_components"] == ["live_text"]
    result, = hit["results"]
    assert (result["file_path"], result["start_line"], result["column"], result["end_column"]) == (
        "src/new.py", 2, 5, 13,
    )
    assert result["file_revision"] == byte_revision(current.read_bytes())
    assert result["excerpt_revision"] == byte_revision("# aé mySymbol".encode())
    files = FilesPlugin({"allowed_dirs": [str(source)]})
    await files.initialize()
    assert "error" not in await files.read_file_lines(**result["next_read"])
    current.write_text("mySymbol = 1\nmySymbol = 2\n", encoding="utf-8")
    assert "error" in await files.read_file_lines(**result["next_read"])
    fresh = await plugin.search_code("mySymbol", strategy="lexical")
    assert fresh["degradation"] == ["result_limit"]
    assert fresh["results"][0]["file_revision"] == byte_revision(current.read_bytes())
    current.unlink()
    no_matches = await plugin.search_code("mySymbol")
    assert no_matches["status"] == "success" and no_matches["results"] == []
    assert (await plugin.search_code("two\nwords", strategy="lexical"))["status"] == "error"
    assert (await plugin.search_code("mySymbol", collection="../other"))["status"] == "error"

    monkeypatch.chdir(workspace)
    source.rename(workspace / "moved")
    source.symlink_to(other, target_is_directory=True)
    redirected = await plugin.search_code("mySymbol")
    assert redirected["status"] == "error"
    assert redirected["degradation"] == ["search_root_changed"]
    assert redirected["results"] == []


@pytest.mark.asyncio
async def test_auto_search_preserves_index_scope_and_hybrid_ranking(repositories, backend, monkeypatch):
    workspace, _ = repositories
    source = workspace / "selected"
    source.mkdir()
    (source / "original.py").write_text("def original_handler():\n    return 3\n")
    plugin, _ = await plugin_for(workspace, backend, monkeypatch, strategy="auto")
    build = await plugin.build_workspace_index("selected", "review")
    (source / "new.py").write_text("def recentHandler(): return 2\n")
    (workspace / "in_other_directory.py").write_text("def recentHandler(): return 4\n")
    (workspace / ".gitignore").write_text("selected/ignored.py\n")
    (source / "ignored.py").write_text("def recentHandler(): return 5\n")

    current = await plugin.search_code("recentHandler", collection="review")
    assert current["source_root"] == "selected"
    assert current["generation"] is None
    assert [row["file_path"] for row in current["results"]] == ["selected/new.py"]
    indexed = await plugin.search_code("where is the original handler", collection="review")
    assert (indexed["strategy_requested"], indexed["strategy_selected"]) == ("auto", "hybrid")
    assert indexed["generation"] == build["generation"]
    assert "vector" in indexed["retrieval_components"]
    assert indexed["results"][0]["file_path"] == "selected/original.py"

    phrase = "retry after (timeout)"
    existing = source / "original.py"
    existing.write_text(f"# {phrase}\n# retry after timeout\n")
    (source / "new.py").write_text(f"# {phrase}\n")
    (source / "ignored.py").write_text(f"# {phrase}\n")
    (workspace / "in_other_directory.py").write_text(f"# {phrase}\n")

    async def forbidden_api():
        pytest.fail("Lexical search must stay local")

    monkeypatch.setattr(plugin, "_get_search_api", forbidden_api)
    live = await plugin.search_code(phrase, strategy="lexical", collection="review")
    assert live["generation"] is None
    assert [row["file_path"] for row in live["results"]] == ["selected/new.py", "selected/original.py"]
    hit = live["results"][1]
    assert (hit["start_line"], hit["content"]) == (1, f"# {phrase}")
    assert hit["next_read"]["expected_revision"] == byte_revision(existing.read_bytes())

    scoped = await plugin.search_code(phrase, collection="review", path="selected/new.py")
    assert [row["file_path"] for row in scoped["results"]] == ["selected/new.py"]
    ignored = await plugin.search_code(phrase, collection="review", path="selected/ignored.py")
    assert ignored["status"] == "success" and not ignored["results"]
    outside = await plugin.search_code(phrase, collection="review", path="in_other_directory.py")
    assert outside["status"] == "error" and "outside the collection" in outside["error"]


async def test_live_keywords_rank_current_files_inside_grants_without_a_backend(repositories, monkeypatch):
    from wairu.plugins.builtin import FilesPlugin, SemantiscanPlugin
    from wairu.plugins.registry import workspace_semantiscan_config

    root, other = repositories
    scope = root / "src"
    scope.mkdir()
    monkeypatch.chdir(root)
    (scope / ".gitignore").write_text("ignored.py\n")
    (scope / "ignored.py").write_text("def retryBudget(): pass\n")
    (root / "private.py").write_text("def retryBudget(): pass\n")
    (other / "external.py").write_text("def retryBudget(): pass\n")
    (scope / "linked.py").symlink_to(other / "external.py")
    (scope / "a.py").write_text("retry = True\n")
    (scope / "b.py").write_text("budget = 1\n")
    wanted = scope / "z.py"
    wanted.write_text("# café\nasync def retryBudget(): pass\n")
    options = {"allowed_dirs": [str(scope)]}
    plugin = SemantiscanPlugin(workspace_semantiscan_config({"files": options}))
    await plugin.initialize()
    provider = AsyncMock(side_effect=AssertionError("Live keyword search opened a provider"))
    monkeypatch.setattr(plugin, "_get_search_api", provider)

    report = await plugin.search_code("Where is the retry budget?", top_k=2)
    assert (report["strategy_requested"], report["strategy_selected"], report["generation"]) == (
        "auto", "live-keyword", None,
    )
    assert report["retrieval_components"] == ["live_keyword_scan"]
    assert report["degradation"] == ["index_not_published", "result_limit"]
    assert [row["file_path"] for row in report["results"]] == ["src/z.py", "src/a.py"]
    result = report["results"][0]
    assert (result["start_line"], result["column"], result["end_column"]) == (2, 10, 21)
    assert result["file_revision"] == byte_revision(wanted.read_bytes())
    files = FilesPlugin(options)
    await files.initialize()
    assert "error" not in await files.read_file_lines(**result["next_read"])
    wanted.write_text("async def retry_budget(): return 2\n")
    assert "error" in await files.read_file_lines(**result["next_read"])
    fresh = await plugin.search_code("retry budget", strategy="live-keyword", top_k=1)
    assert fresh["results"][0]["content"] == "async def retry_budget(): return 2"
    denied = await plugin.search_code("retryBudget", path="private.py")
    assert denied["status"] == "error" and "outside the permitted directories" in denied["error"]
    provider.assert_not_awaited()


@pytest.mark.asyncio
async def test_unresolved_dependency_falls_back_to_keywords_when_vector_start_fails(repositories, backend, monkeypatch):
    root, _ = repositories
    (root / "service.py").write_text("def legacyLoader():\n    return 'ready'\n")
    plugin, _ = await plugin_for(root, backend, monkeypatch, strategy="auto")
    build = await plugin.build_workspace_index(".", "default")

    async def offline():
        raise RuntimeError("offline profile")

    monkeypatch.setattr(plugin, "_get_search_api", offline)
    report = await plugin.search_code("what imports legacyLoader?")
    assert report["status"] == "success" and report["generation"] == build["generation"]
    assert report["strategy_selected"] == "hybrid"
    assert report["retrieval_components"] == ["python_import_graph", "bm25"]
    assert report["degradation"] == ["dependency_target_missing", "vector_unavailable"]
    assert report["results"][0]["file_path"] == "service.py"


@pytest.mark.asyncio
async def test_budgeted_code_tools_keep_local_evidence_without_embedding_or_chat(repositories, backend, monkeypatch):
    from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope

    workspace, _ = repositories
    (workspace / "service.py").write_text("def reviewTag():\n    return True\n")
    plugin, chat = await plugin_for(workspace, backend, monkeypatch, strategy="auto")
    assert (await plugin.index_code())["status"] == "success"
    dense = AsyncMock(side_effect=AssertionError("Budgeted search must not call an embedding backend"))
    monkeypatch.setattr(backend, "retrieve", dense)

    with provider_tool_scope(ToolRoute("budgeted", "chat-model"), guarded=True):
        report = await plugin.search_code("explain reviewTag", strategy="hybrid")
        graph = await plugin.search_code("what imports reviewTag?")
        lexical = await plugin.search_code("reviewTag")
        refused = await plugin.get_context("explain reviewTag")

    assert report["strategy_requested"] == "hybrid" and report["strategy_selected"] == "sparse"
    assert report["retrieval_components"] == ["bm25"]
    assert report["degradation"] == ["embedding_budget_unavailable"]
    assert report["results"][0]["file_path"] == "service.py"
    assert graph["strategy_selected"] == "sparse"
    assert graph["degradation"] == ["dependency_target_missing", "embedding_budget_unavailable"]
    assert graph["results"][0]["file_path"] == "service.py"
    assert lexical["strategy_selected"] == "lexical" and not lexical["degradation"]
    assert refused["status"] == "error" and "Use search_code" in refused["error"]
    dense.assert_not_awaited()
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_checkout_isolation_dirty_rename_and_verified_prompt(
    repositories, backend, monkeypatch
):
    first, second = repositories
    source = first / "sample.py"
    original = b"def first_symbol():\r\n    return 1\r\n"
    source.write_bytes(original)
    (first / "current.py").write_text("def current_symbol():\n    return True\n")
    (first / ".gitignore").write_text("ignored.py\n")
    (first / "ignored.py").write_text("private_ignored_value = True\n")
    (second / "sample.py").write_text("def second_symbol():\n    return 2\n")
    (first / "linked.py").symlink_to(second / "sample.py")
    first_plugin, chat = await plugin_for(first, backend, monkeypatch)
    second_plugin, _ = await plugin_for(second, backend, monkeypatch, strategy="vector")
    second_index = await second_plugin.index_code(collection="review")
    assert second_index["status"] == "success", second_index
    assert (await first_plugin.search_code("sample", collection="review"))[
        "status"
    ] == "not_indexed"
    rejected = await first_plugin.index_code(str(second), collection="review")
    assert rejected["status"] == "error", rejected

    first_index = await first_plugin.index_code(collection="review")
    assert first_index["status"] == "success", first_index
    assert first_index["generation"] != second_index["generation"]
    assert first_index["chunks_stored"] == 2
    first_hits = await first_plugin.search_code("symbol", collection="review")
    assert first_hits["count"] == 2, first_hits
    assert first_hits["degradation"] == [], first_hits
    assert first_hits["retrieval_components"] == ["bm25", "vector"]
    hit = next(hit for hit in first_hits["results"] if hit["file_path"] == "sample.py")
    assert (hit["file_revision"], hit["start_line"], hit["end_line"]) == (
        byte_revision(original),
        1,
        2,
    )
    assert hit["citation"]["provenance"]["file_revision"] == hit["file_revision"]
    assert "first_symbol" in hit["content"]
    second_hits = await second_plugin.search_code("symbol", collection="review")
    assert "second_symbol" in second_hits["results"][0]["content"]

    source.write_text("def changed_symbol():\n    return 19\n")
    context = await first_plugin.get_context("Explain the code", collection="review")
    assert context["chunks_used"] == 1 and context["withheld"][0]["status"] == "stale"
    assert context["sources"][0]["file_path"] == "current.py"
    sent = chat.await_args.args[0]
    assert "current_symbol" in sent and "first_symbol" not in sent and "changed_symbol" not in sent
    assert chat.await_args.kwargs["save_session"] is False
    assert context["prepared_context"] == {"status": "unobserved"} and context["passages"][0]["state"] == "supplied"
    first_plugin.max_context_tokens = 0
    withheld = await first_plugin.get_context("Explain the code", collection="review")
    assert withheld["chunks_used"] == 0 and withheld["passages"][0]["state"] == "context_budget"
    assert chat.await_count == 1

    source.rename(first / "renamed.py")
    missing = await first_plugin.search_code("symbol", collection="review")
    assert missing["withheld"][0]["status"] == "missing"
    refreshed = await first_plugin.index_code(collection="review")
    assert refreshed["generation"] != first_index["generation"]
    current = await first_plugin.search_code("symbol", collection="review")
    assert {hit["file_path"] for hit in current["results"]} == {"current.py", "renamed.py"}
    assert current["withheld"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["sparse", "vector", "hybrid"])
async def test_ranked_search_fills_from_verified_candidates_and_pins_the_read(repositories, backend, monkeypatch, strategy):
    from wairu.plugins.builtin import FilesPlugin

    workspace, _ = repositories
    source = workspace / "src"
    source.mkdir()
    for number in range(4):
        (source / f"file_{number}.py").write_text(f"def reviewTag():\n    return {number}\n")
    plugin, chat = await plugin_for(workspace, backend, monkeypatch, strategy=strategy)
    build = await plugin.index_code("src", collection="review")
    assert build["status"] == "success"

    if strategy == "hybrid":
        # Match the component rankings so the fused prefix stays stable
        # when the requested candidate window changes.
        from semantiscan.models.queries import RetrievalBatch
        from semantiscan.retrieval.keyword_snapshot import KeywordSnapshot

        from wairu.plugins.code_index import _keyword_path, default_journal

        keywords = KeywordSnapshot(_keyword_path(default_journal(), build["generation"]))
        dense_order = keywords.search("reviewTag", top_k=4, expected_count=build["chunks_stored"])

        async def retrieve(_query, *, top_k, **_options):
            return RetrievalBatch(results=dense_order[:top_k])

        monkeypatch.setattr(backend, "retrieve", retrieve)

    baseline = await plugin.search_code("reviewTag", collection="review", top_k=4, strategy=strategy)
    changed, missing, current, lower = baseline["results"]
    first = workspace / changed["file_path"]
    first.write_text("Rewritten since indexing\n")
    (workspace / missing["file_path"]).unlink()

    report = await plugin.search_code("reviewTag", collection="review", top_k=1, strategy=strategy)
    assert report["generation"] == build["generation"] and report["count"] == 1
    assert [(item["file_path"], item["status"]) for item in report["withheld"]] == [
        (changed["file_path"], "stale"), (missing["file_path"], "missing"),
    ]
    hit, = report["results"]
    assert hit["file_path"] == current["file_path"] and hit["candidate_rank"] == 3
    assert report["degradation"] == []
    context = await plugin.get_context("reviewTag", collection="review", top_k=1)
    assert context["chunks_used"] == 1 and context["sources"][0]["file_path"] == current["file_path"]
    prompt = chat.await_args.args[0]
    assert current["file_path"] in prompt and str(workspace) not in prompt
    assert changed["file_path"] not in prompt and missing["file_path"] not in prompt

    files = FilesPlugin({"allowed_dirs": [str(source)]})
    await files.initialize()
    args = hit["next_read"]
    assert args["expected_revision"] == hit["file_revision"]
    path = workspace / current["file_path"]
    assert args["path"] == str(path)
    read = await files.read_file_lines(**args)
    assert read["lines"][0] == "1|def reviewTag():"
    path.write_text("Second rewrite\n")
    assert "revision changed" in (await files.read_file_lines(**args))["error"].lower()
    saturated = await plugin.search_code("reviewTag", collection="review", top_k=1, strategy=strategy)
    assert not saturated["results"] and len(saturated["withheld"]) == 3
    assert saturated["degradation"] == ["verification_candidate_limit"]
    wider = await plugin.search_code("reviewTag", collection="review", top_k=2, strategy=strategy)
    assert [item["file_path"] for item in wider["results"]] == [lower["file_path"]]


@pytest.mark.asyncio
async def test_ranked_read_maps_index_lines_to_numbered_rows(repositories):
    from semantiscan.models.queries import RetrievalResult

    from wairu.plugins.builtin import FilesPlugin
    from wairu.plugins.code_index import WorkspaceCodeIndex

    workspace, _ = repositories
    source = workspace / "rows.txt"
    data = "header\u2028continued\r\nstart\fend\r\n".encode()
    source.write_bytes(data)
    chunk = RetrievalResult(
        chunk_id="rows",
        content="start\fend",
        score=1.0,
        strategy="vector",
        metadata={"file_path": "rows.txt", "source_revision": byte_revision(data), "start_line": 2, "end_line": 2},
    )
    index = WorkspaceCodeIndex(workspace, workspace, (str(workspace),))
    evidence = index._verify(workspace, chunk)
    files = FilesPlugin({"allowed_dirs": [str(workspace)]})
    await files.initialize()

    assert (evidence["start_line"], evidence["end_line"]) == (2, 2)
    readback = await files.read_file_lines(**evidence["next_read"])
    assert readback["revision"] == evidence["file_revision"]
    assert readback["lines"] == ["3|start", "4|end"]


@pytest.mark.asyncio
async def test_keyword_only_candidates_survive_hybrid_ranking_and_vector_outages(
    repositories,
    backend,
    monkeypatch,
):
    from semantiscan.exceptions import RetrievalError
    from semantiscan.models.queries import RetrievalBatch

    workspace, second = repositories
    source = workspace / "config.py"
    source.write_text("def loadProjectConfig(): return 1\n")
    (workspace / "elsewhere.py").write_text("def ignore_this(): return 2\n")
    (second / "foreign.py").write_text("def loadProjectConfig(): return 9\n")
    other, _ = await plugin_for(second, backend, monkeypatch)
    assert (await other.index_code())["status"] == "success"
    plugin, chat = await plugin_for(workspace, backend, monkeypatch)
    index = await plugin.index_code()
    assert index["status"] == "success" and index["keyword_index"]

    physical = f"wairu-code-{index['generation']}"
    hits = await backend.retrieve("irrelevant", collection=physical, strategy="vector")
    unrelated = next(hit for hit in hits.results if hit.source_file == "elsewhere.py")
    retrieval = AsyncMock(return_value=RetrievalBatch(results=[unrelated]))
    monkeypatch.setattr(backend, "retrieve", retrieval)
    hybrid = await plugin.search_code("loadProjectConfig", top_k=1)
    assert hybrid["retrieval_components"] == ["bm25", "vector"]
    assert [(hit["file_path"], hit["strategy"]) for hit in hybrid["results"]] == [
        ("config.py", "hybrid_rrf"),
    ]

    retrieval.side_effect = RetrievalError("embeddings unavailable")
    degraded = await plugin.search_code("loadProjectConfig", top_k=1)
    assert degraded["degradation"] == ["vector_unavailable"]
    assert degraded["results"][0]["strategy"] == "bm25"
    retrieval.reset_mock()
    sparse = await plugin.search_code("loadProjectConfig", strategy="sparse")
    assert sparse["degradation"] == [] and sparse["retrieval_components"] == ["bm25"]
    assert [hit["file_path"] for hit in sparse["results"]] == ["config.py"]
    retrieval.assert_not_awaited()

    source.write_text("def loadProjectConfig(): return 3\n")
    context = await plugin.get_context("loadProjectConfig")
    assert context["chunks_used"] == 0
    assert context["withheld"][0]["status"] == "stale"
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_keyword_capability_absent_or_failed_leaves_a_searchable_index(
    repositories,
    backend,
    monkeypatch,
):
    from semantiscan.retrieval.keyword_snapshot import KeywordIndexUnavailableError, KeywordSnapshot

    workspace, _ = repositories
    (workspace / "source.py").write_text("def ready(): return True\n")
    plugin, _ = await plugin_for(workspace, backend, monkeypatch)

    def missing_fts(path):
        raise KeywordIndexUnavailableError("SQLite FTS5 is unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(KeywordSnapshot, "create", missing_fts)
        first = await plugin.index_code()
    assert first["status"] == "success" and not first["keyword_index"]
    dense = await plugin.search_code("ready")
    assert dense["degradation"] == ["sparse_unavailable"]
    assert dense["results"][0]["file_path"] == "source.py"

    def failed_write(self, chunks):
        raise OSError("keywords could not be saved")

    with monkeypatch.context() as patch:
        patch.setattr(KeywordSnapshot, "add_chunks", failed_write)
        failed = await plugin.index_code()
    assert failed["status"] == "error" and failed["generation"] == first["generation"]
    assert (await plugin.search_code("ready"))["generation"] == first["generation"]
    assert await backend.list_collections() == [f"wairu-code-{first['generation']}"]


@pytest.mark.asyncio
async def test_build_cancellation_and_concurrent_publish_keep_the_active_generation(
    repositories, backend, monkeypatch
):
    first, _ = repositories
    (first / "sample.py").write_text("def example(): return 1\n")
    plugin, _ = await plugin_for(first, backend, monkeypatch)
    active = await plugin.index_code()
    real_index = backend.index_codebase
    staged = asyncio.Event()
    release = asyncio.Event()

    async def wait_after_staging(*args, **kwargs):
        stats = await real_index(*args, **kwargs)
        staged.set()
        await release.wait()
        return stats

    monkeypatch.setattr(backend, "index_codebase", wait_after_staging)
    pending = asyncio.create_task(plugin.index_code())
    await staged.wait()
    assert (await plugin.search_code("example"))["generation"] == active["generation"]
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert await backend.list_collections() == [f"wairu-code-{active['generation']}"]

    staged.clear()
    pending = asyncio.create_task(plugin.index_code())
    await staged.wait()
    monkeypatch.setattr(backend, "index_codebase", real_index)
    winner = await plugin.index_code()
    release.set()
    lost = await pending
    assert winner["status"] == "success" and winner["generation"] != active["generation"]
    assert lost["status"] == "conflict" and lost["generation"] == winner["generation"]
    assert (await plugin.search_code("example"))["generation"] == winner["generation"]
    assert len(await backend.list_collections()) == 2


@pytest.mark.asyncio
async def test_prune_preserves_live_searches_and_other_collections(
    repositories,
    backend,
    monkeypatch,
    tmp_path,
):
    first, second = repositories
    (first / "source.py").write_text("def example(): return 1\n")
    (second / "source.py").write_text("def example(): return 2\n")
    plugin, _ = await plugin_for(first, backend, monkeypatch, strategy="vector")
    older = (await plugin.index_code())["generation"]
    other_name = (await plugin.index_code(collection="research"))["generation"]
    other, _ = await plugin_for(second, backend, monkeypatch, strategy="vector")
    other_workspace = (await other.index_code())["generation"]
    real_retrieve = backend.retrieve
    entered = asyncio.Event()
    release = asyncio.Event()

    async def wait_with_old_generation(*args, **kwargs):
        if kwargs["collection"] == f"wairu-code-{older}":
            entered.set()
            await release.wait()
        return await real_retrieve(*args, **kwargs)

    monkeypatch.setattr(backend, "retrieve", wait_with_old_generation)
    reader = asyncio.create_task(plugin.search_code("example"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        active = (await plugin.index_code())["generation"]
        assert active != older
        first_attempt = await plugin.prune_workspace_index("", keep=1, dry_run=False)
        assert first_attempt["status"] == "partial"
        assert first_attempt["generations"] == [{"generation": older, "status": "in_use"}]
        old_keyword = tmp_path / "journal" / "keyword-index" / f"{older}.sqlite3"
        assert old_keyword.is_file()
    finally:
        release.set()
    snapshot = await asyncio.wait_for(reader, timeout=5)
    assert snapshot["generation"] == older and snapshot["count"] == 1
    report = await plugin.prune_workspace_index("", keep=1, dry_run=False)
    assert report["status"] == "success" and report["active_generation"] == active
    assert report["generations"] == [
        {"generation": older, "status": "pruned", "keyword_removed": True}
    ]
    assert not old_keyword.exists()
    assert set(await backend.list_collections()) == {
        f"wairu-code-{value}" for value in (active, other_name, other_workspace)
    }
    assert (await plugin.search_code("example"))["generation"] == active
    assert (await plugin.prune_workspace_index("", keep=1, dry_run=False))["generations"] == []


@pytest.mark.asyncio
async def test_prune_keeps_a_swarm_generation_without_a_live_lease(
    repositories, backend, monkeypatch, tmp_path,
):
    first, second = repositories
    (first / "source.py").write_text("def example(): return 1\n")
    nested = first / "nested"
    nested.mkdir()
    plugin, _ = await plugin_for(first, backend, monkeypatch, strategy="vector")
    older = (await plugin.index_code(collection="review"))["generation"]
    await plugin.index_code(collection="review")
    journal = SessionJournal(tmp_path / "journal")
    grant = {"collection": "review", "generation": older, "source_root": "."}

    def record(batch, workspace, tail, kind, *, state="completed"):
        return journal.append(
            stream=batch, workspace=str(workspace), parent="session", category="swarm",
            expected_tail=tail, command=f"{kind}/{tail}", kind=kind,
            body={"code_index_grant": grant} if kind != "batch.closed" else {"state": state},
        )

    tail = record("review-batch", nested, 0, "batch.opened")
    record("other-checkout", second, 0, "batch.opened")
    retained = {"generation": older, "status": "retained_for_swarm", "batch": "review-batch"}
    for dry_run in (True, False):
        report = await plugin.prune_workspace_index("review", keep=1, dry_run=dry_run)
        assert report["generations"] == [retained]
    old_keyword = tmp_path / "journal" / "keyword-index" / f"{older}.sqlite3"
    assert old_keyword.is_file()
    assert f"wairu-code-{older}" in await backend.list_collections()

    tail = record("review-batch", nested, tail, "batch.closed", state="partial")
    report = await plugin.prune_workspace_index("review", keep=1, dry_run=False)
    assert report["generations"] == [{**retained, "status": "retained_for_swarm_retry"}]
    report = await plugin.prune_workspace_index(
        "review", keep=1, dry_run=True, discard_closed_swarm_retries=True,
    )
    assert report["generations"] == [{"generation": older, "status": "eligible"}]
    tail = record("review-batch", nested, tail, "batch.resumed")
    report = await plugin.prune_workspace_index(
        "review", keep=1, dry_run=False, discard_closed_swarm_retries=True,
    )
    assert report["generations"] == [retained]
    record("review-batch", nested, tail, "batch.closed", state="failed")
    report = await plugin.prune_workspace_index(
        "review", keep=1, dry_run=False, discard_closed_swarm_retries=True,
    )
    assert report["generations"] == [{"generation": older, "status": "pruned", "keyword_removed": True}]
    assert not old_keyword.exists()


@pytest.mark.asyncio
async def test_prune_waits_for_a_nonempty_generation_in_its_original_backend(
    repositories,
    backend,
    monkeypatch,
):
    from semantiscan.adapters.standalone import InMemoryVectorStore, SimpleEmbedder
    from semantiscan.api import SemantiscanAPI

    first, _ = repositories
    (first / "source.py").write_text("def example(): return 1\n")
    old_plugin, _ = await plugin_for(first, backend, monkeypatch)
    earlier = (await old_plugin.index_code())["generation"]

    switched = SemantiscanAPI(storage=InMemoryVectorStore(), embedder=SimpleEmbedder(dim=16))
    new_plugin, _ = await plugin_for(first, switched, monkeypatch)
    recent = (await new_plugin.index_code())["generation"]
    partial = await new_plugin.prune_workspace_index("", keep=1, dry_run=False)
    assert partial["status"] == "partial"
    assert partial["generations"] == [
        {
            "generation": earlier,
            "status": "vector_collection_not_visible",
            "keyword_removed": True,
        }
    ]
    assert await backend.list_collections() == [f"wairu-code-{earlier}"]
    completed = await old_plugin.prune_workspace_index("", keep=1, dry_run=False)
    assert completed["generations"] == [
        {"generation": earlier, "status": "pruned", "keyword_removed": False}
    ]
    assert await backend.list_collections() == []
    assert await switched.list_collections() == [f"wairu-code-{recent}"]


@pytest.mark.asyncio
async def test_replaced_source_and_empty_generation_do_not_reach_synthesis(
    repositories, backend, monkeypatch
):
    first, second = repositories
    (first / "pkg").mkdir()
    source = first / "pkg" / "sample.py"
    source.write_text("value = 17\n")
    foreign = second / "sample.py"
    foreign.write_bytes(source.read_bytes())
    plugin, chat = await plugin_for(first, backend, monkeypatch, allowed_dirs=(str(first / "pkg"),))
    assert (await plugin.index_code())["status"] == "error"
    index = await plugin.index_code("pkg")
    assert index["status"] == "success", index
    source.unlink()
    source.symlink_to(foreign)
    context = await plugin.get_context("value")
    assert context["chunks_used"] == 0 and context["withheld"] == [
        {"file_path": "pkg/sample.py", "status": "unverifiable", "reason": "source_is_symlink"},
    ]
    chat.assert_not_awaited()
    emptied = await plugin.index_code("pkg")
    assert emptied["status"] == "success" and emptied["chunks_stored"] == 0
    assert (await plugin.search_code("value"))["results"] == []


@pytest.mark.asyncio
async def test_persistent_chroma_through_llmcore_adapter(repositories, monkeypatch, tmp_path):
    pytest.importorskip("chromadb")
    from llmcore.api import LLMCore
    from llmcore.storage.chromadb_vector import ChromaVectorStorage
    from semantiscan.adapters.standalone import SimpleEmbedder

    from wairu.plugins import builtin

    workspace, _ = repositories
    (workspace / "sample.py").write_text("def example(): return 1\n")
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", [builtin.SemantiscanPlugin])
    config = {"path": str(tmp_path / "chroma")}
    embedder = SimpleEmbedder(dim=16)

    async def generate(texts, *, model_identifier):
        return await embedder.embed(texts)

    async def open_plugin(storage):
        await storage.initialize(config)
        registry = PluginRegistry(plugin_config={"semantiscan": {"strategy": "vector"}})
        await registry.discover_and_load()
        plugin = registry.get("semantiscan")
        client = SimpleNamespace(
            _storage_manager=SimpleNamespace(vector_storage=storage),
            _embedding_manager=SimpleNamespace(generate_embeddings=generate),
        )
        client.get_rag_collection_info = MethodType(LLMCore.get_rag_collection_info, client)
        plugin.set_llmcore(client)
        return plugin

    initial_storage = ChromaVectorStorage()
    plugin = await open_plugin(initial_storage)
    try:
        indexed = await plugin.index_code()
        assert indexed["status"] == "success", indexed
    finally:
        await plugin.shutdown()
        await initial_storage.close()

    reopened_storage = ChromaVectorStorage()
    plugin = await open_plugin(reopened_storage)
    try:
        receipt = await plugin.search_code("example")
        assert receipt["generation"] == indexed["generation"]
        assert receipt["results"][0]["file_path"] == "sample.py"
        physical = f"wairu-code-{indexed['generation']}"
        await reopened_storage.delete_collection(physical, force=True)
        missing = await plugin.search_code("example")
        assert missing["degradation"] == ["generation_unavailable"], missing
        sparse = await plugin.search_code("example", strategy="sparse")
        assert sparse["results"][0]["file_path"] == "sample.py"
        assert physical not in await reopened_storage.list_collections()
    finally:
        await plugin.shutdown()
        await reopened_storage.close()
