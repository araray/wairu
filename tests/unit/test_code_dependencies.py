"""Offline Python dependency search through Wairu's normal model tool."""

import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from wairu.plugins import code_dependencies
from wairu.plugins.builtin import FilesPlugin, SemantiscanPlugin
from wairu.plugins.registry import workspace_semantiscan_config
from wairu.plugins.text_edits import byte_revision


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
    assert fallback["status"] == "not_indexed"
    assert fallback["strategy_selected"] == "hybrid"
    assert fallback["degradation"] == ["dependency_target_missing", "run_index_code"]
