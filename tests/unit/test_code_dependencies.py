"""Offline dependency search through Wairu's normal model tool."""

import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.plugins import code_dependencies
from wairu.plugins.builtin import FilesPlugin, SemantiscanPlugin
from wairu.plugins.registry import workspace_semantiscan_config
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.code_search_receipt import save_code_search_receipt, verify_code_search_receipt


@pytest.fixture
def project(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.analysis")
    workspace = tmp_path / "repo"
    package = workspace / "src" / "acme"
    package.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    files = {
        "__init__.py": "",
        "store.py": "class Store: pass\n",
        "api.py": "from . import (\n    store as backend,\n)\n",
        "ui.py": "import acme.api\n",
        "hidden.py": "import acme.store\n",
        "literal.py": "# import acme.store\ntext = 'import acme.store'\n",
    }
    for name, text in files.items():
        (package / name).write_text(text, encoding="utf-8")
    (package / ".gitignore").write_text("hidden.py\n")
    (workspace / "ungranted.py").write_text("import acme.store\n")
    (package / "alias.py").symlink_to(workspace / "ungranted.py")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    return workspace, package


async def test_live_imports_with_transitive_citations_and_scope(project):
    _, package = project
    plugin = SemantiscanPlugin(workspace_semantiscan_config({"files": {"allowed_dirs": [str(package)]}}))
    await plugin.initialize()
    answer = await plugin.search_code("what transitively depends on acme.store?")
    assert (answer["strategy_requested"], answer["strategy_selected"], answer["generation"]) == (
        "auto", "dependency", None,
    )
    assert answer["retrieval_components"] == ["python_import_graph"]
    assert answer["dependency"]["resolved_file"] == "src/acme/store.py"
    assert answer["dependency"]["resolved_revision"] == byte_revision((package / "store.py").read_bytes())
    first, second = answer["results"]
    assert [item["file_path"] for item in answer["results"]] == ["src/acme/api.py", "src/acme/ui.py"]
    assert first["content"] == "from . import (\n    store as backend,\n)"
    assert first["relationships"] == [{
        "kind": "imports", "importer": "src/acme/api.py", "imported": "src/acme/store.py",
        "imported_revision": byte_revision((package / "store.py").read_bytes()), "depth": 1,
    }]
    assert second["relationships"][0]["depth"] == 2
    files = FilesPlugin({"allowed_dirs": [str(package)]})
    await files.initialize()
    reopened = await files.read_file_lines(**first["next_read"])
    assert reopened["revision"] == first["file_revision"]
    assert reopened["lines"] == ["1|from . import (", "2|    store as backend,", "3|)"]

    forward = await plugin.search_code("what does acme.api import?")
    assert forward["dependency"]["direction"] == "imports"
    assert forward["results"] == [first]
    explicit = await plugin.search_code("src/acme/store.py", strategy="dependency")
    assert explicit["results"] == [first]
    assert explicit["strategy_requested"] == "dependency"

    selected = SemantiscanPlugin(workspace_semantiscan_config({
        "semantiscan": {"target_path": str(package)},
    }))
    await selected.initialize()
    scoped = await selected.search_code("what are the dependencies of api.py?")
    assert scoped["source_root"] == "src/acme"
    assert scoped["results"] == [first]

    model = SimpleNamespace(chat=AsyncMock(return_value="The API imports the store."))
    plugin.set_llmcore(model)
    context = await plugin.get_context("what imports acme.store?")
    assert context["chunks_used"] == 1
    assert context["sources"][0]["relationships"] == first["relationships"]
    prompt, = model.chat.await_args.args
    assert '"importer": "src/acme/api.py"' in prompt and '"imported": "src/acme/store.py"' in prompt


async def test_changed_import_cannot_bridge_to_a_transitive_result(project, monkeypatch):
    workspace, package = project
    plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
    await plugin.initialize()
    target = package / "api.py"
    reads = 0
    read = code_dependencies.snapshot_text

    def change_during_search(path, limit, stop):
        nonlocal reads
        if path == target:
            reads += 1
            if reads == 2:
                target.write_text("backend = None\n")
        return read(path, limit, stop)

    monkeypatch.setattr(code_dependencies, "snapshot_text", change_during_search)
    (workspace / "ungranted.py").unlink()
    report = await plugin.search_code("transitive dependents of acme.store")
    assert report["results"] == []
    assert report["withheld"] == [{"file_path": "src/acme/api.py", "status": "stale"}]
    assert report["degradation"] == ["dependency_sources_changed"]


async def test_ambiguous_module_names_and_missing_graph_report_the_outcome(project):
    workspace, _ = project
    duplicate = workspace / "other" / "store.py"
    duplicate.parent.mkdir()
    duplicate.write_text("")
    plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
    await plugin.initialize()
    report = await plugin.search_code("what imports store?")
    assert report["status"] == "ambiguous"
    assert report["dependency"]["candidates"] == ["other/store.py", "src/acme/store.py"]
    assert report["results"] == []
    fallback = await plugin.search_code("what imports absent?")
    assert fallback["status"] == "success" and fallback["results"] == []
    assert fallback["strategy_selected"] == "live-keyword"
    assert fallback["degradation"] == ["dependency_target_missing", "index_not_published"]


async def test_ecmascript_graph_cites_cross_language_workspace_edges(project, tmp_path):
    pytest.importorskip("tree_sitter_javascript")
    pytest.importorskip("tree_sitter_typescript")
    workspace, package = project
    store = package / "data-store.mts"
    store.write_text("export const value = 1;\n")
    (package / "entry.mjs").write_bytes(b"// header\r\nexport {\r\n    value\r\n} from './data-store.mts';\r\n")
    (package / "page.tsx").write_text("import { value } from './entry.mjs';\nexport const Page = <b>{value}</b>;\n")
    (package / "literal.js").write_text(
        "// import './data-store.mts';\n"
        "const example = \"import './data-store.mts'\";\n"
        "import('./data-store.mts');\n"
        "require('./data-store.mts');\n"
        "import './missing-data-store';\n"
        "import './data-store.mts/';\n"
    )
    (package / "broken.js").write_text("import './data-store.mts';\nexport const =\n")
    (package / ".gitignore").write_text("hidden.js\n")
    (package / "hidden.js").write_text("import './data-store.mts';\n")
    (package / "alias.js").symlink_to(package / "hidden.js")
    (package / "node_modules").mkdir()
    (package / "node_modules" / "ignored.js").write_text("import '../data-store.mts';\n")
    (workspace / "ungranted.js").write_text("import './src/acme/data-store.mts';\n")
    plugin = SemantiscanPlugin(workspace_semantiscan_config({
        "files": {"allowed_dirs": [str(package)]},
        "semantiscan": {"target_path": str(package)},
    }))
    await plugin.initialize()

    report = await plugin.search_code("what transitively imports data-store.mts?")
    assert report["strategy_selected"] == "dependency"
    assert report["retrieval_components"] == ["ecmascript_import_graph"]
    assert report["dependency"]["language"] == "typescript"
    assert report["dependency"]["resolution"] == "workspace_relative_paths"
    assert report["dependency"]["resolved_file"] == "src/acme/data-store.mts"
    assert report["degradation"] == ["partial_dependency_graph"]
    assert report["skipped"] == {"unparseable_ecmascript": 1, "unresolved_relative_import": 2}
    assert [
        (hit["file_path"], edge["imported"], edge["depth"])
        for hit in report["results"] for edge in hit["relationships"]
    ] == [
        ("src/acme/entry.mjs", "src/acme/data-store.mts", 1),
        ("src/acme/page.tsx", "src/acme/entry.mjs", 2),
    ]
    assert report["results"][0]["content"] == "export {\n    value\n} from './data-store.mts';"
    forward = await plugin.search_code("what does entry.mjs import?")
    assert forward["dependency"]["language"] == "javascript"
    assert forward["results"] == report["results"][:1]

    receipt = tmp_path / "dependency.json"
    saved = save_code_search_receipt(receipt, workspace, report, elapsed_ms=9)
    assert verify_code_search_receipt(receipt, expect=saved["sha256"], source_root=workspace)["source_verified"]
    store.write_text("export const value = 2;\n")
    stale = verify_code_search_receipt(receipt, source_root=workspace)
    assert stale["status"] == "source_mismatch"
    assert stale["source_checks"][0]["imported_sources"] == [{"path": "src/acme/data-store.mts", "status": "stale"}]


async def test_relative_resolution_rechecks_new_competing_modules_in_receipts_and_quotes(project, tmp_path):
    pytest.importorskip("tree_sitter_javascript")
    pytest.importorskip("tree_sitter_typescript")
    pytest.importorskip("avui")
    from wairu.repl.code_search import format_workspace_search
    from wairu.tui.file_picker import DraftFiles

    workspace, package = project
    (package / "entry.ts").write_text(
        "import './contracts.js';\n"
        "import './feature';\n"
        "import './view';\n"
        "import './ambig';\n"
        "import './canonical.js';\n"
    )
    (package / "feature").mkdir()
    for name in ("contracts.ts", "feature/index.ts", "view.tsx", "ambig.ts", "ambig.js", "canonical.js", "canonical.ts"):
        (package / name).write_text("export const value = 1;\n")
    plugin = SemantiscanPlugin(workspace_semantiscan_config({
        "files": {"allowed_dirs": [str(package)]}, "semantiscan": {"target_path": str(package)},
    }))
    await plugin.initialize()
    report = await plugin.search_code("what does entry.ts import?")
    assert report["skipped"]["ambiguous_relative_import"] == 1
    assert report["degradation"] == ["ambiguous_relative_import", "partial_dependency_graph"]
    hits = {hit["relationships"][0]["imported"]: hit for hit in report["results"]}
    assert set(hits) == {f"src/acme/{path}" for path in ("contracts.ts", "feature/index.ts", "view.tsx", "canonical.js")}
    from_ts = hits["src/acme/contracts.ts"]["relationships"][0]
    assert from_ts["resolution"] == {"policy": "ecmascript-relative-v1", "specifier": "./contracts.js"}
    assert "resolution" not in hits["src/acme/canonical.js"]["relationships"][0]
    assert "Imports src/acme/feature/index.ts · 1 hop" in format_workspace_search(report)

    selected = hits["src/acme/feature/index.ts"]
    draft = DraftFiles(workspace, [str(package)])
    assert "import './feature';" in draft.quote_search_hit(selected)
    receipt = tmp_path / "resolution.json"
    saved = save_code_search_receipt(receipt, workspace, report, elapsed_ms=8)
    assert saved["schema"] == "wairu.code-search-receipt.v3"
    assert verify_code_search_receipt(receipt, expect=saved["sha256"], source_root=workspace)["source_verified"]

    # A new compatible source makes the prior choice ambiguous even when both saved files still match.
    (package / "feature.ts").write_text("export const other = 1;\n")
    checked = verify_code_search_receipt(receipt, source_root=workspace)
    assert checked["status"] == "source_mismatch"
    assert {edge["path"]: edge["status"] for check in checked["source_checks"] for edge in check["imported_sources"]} == {
        key: "resolution_changed" if key == "src/acme/feature/index.ts" else "current" for key in hits
    }
    with pytest.raises(ValueError, match="Import resolution changed"):
        draft.quote_search_hit(selected)
    refreshed = await plugin.search_code("what does entry.ts import?")
    assert refreshed["count"] == 3 and refreshed["skipped"]["ambiguous_relative_import"] == 2

    # Parser or ignore filtering does not erase a possible competing file from the filesystem.
    (package / ".gitignore").write_text("feature.ts\n")
    ignored = await plugin.search_code("what does entry.ts import?")
    assert ignored["count"] == 3
    assert ignored["withheld"] == [{"file_path": "src/acme/entry.ts", "status": "unverifiable",
                                    "reason": "dependency_resolution_changed"}]


async def test_unavailable_ecmascript_parser_has_explicit_degradation(project, monkeypatch):
    _, package = project
    (package / "entry.js").write_text("const value = 1;\n")

    def unavailable(*args, **kwargs):
        raise ImportError

    monkeypatch.setattr(code_dependencies, "extract_ecmascript_imports", unavailable)
    plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
    await plugin.initialize()
    report = await plugin.search_code("src/acme/entry.js", strategy="dependency")
    assert report["status"] == "unavailable"
    assert report["results"] == []
    assert report["skipped"] == {"ecmascript_parser_unavailable": 1}
    assert "ecmascript_parser_unavailable" in report["degradation"]


async def test_dotted_python_module_can_end_with_a_javascript_extension(project):
    _, package = project
    (package / "js.py").write_text("value = 1\n")
    (package / "consumer.py").write_text("import acme.js\n")
    plugin = SemantiscanPlugin(workspace_semantiscan_config({}))
    await plugin.initialize()
    report = await plugin.search_code("what imports acme.js?")
    assert report["retrieval_components"] == ["python_import_graph"]
    assert report["dependency"]["resolved_file"] == "src/acme/js.py"
    assert [hit["file_path"] for hit in report["results"]] == ["src/acme/consumer.py"]
