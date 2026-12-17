"""Revision-bound C++ include searches through the ordinary code tool."""

import subprocess

import pytest

from wairu.plugins.builtin import SemantiscanPlugin
from wairu.plugins.registry import workspace_semantiscan_config
from wairu.repl.code_search import format_workspace_search
from wairu.sessions.code_search_receipt import save_code_search_receipt, verify_code_search_receipt


@pytest.fixture
def project(tmp_path, monkeypatch):
    pytest.importorskip("tree_sitter_cpp")
    pytest.importorskip("semantiscan.analysis")
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    files = {
        "src/main.cpp": '// #include "ignored.hpp"\n#include "board.hpp"\n#include <vector>\nint main() {}\n',
        "include/board.hpp": '#if defined(EXTENSIONS)\n#include "rules.hpp"\n#endif\n',
        "include/rules.hpp": "constexpr int max_moves = 16;\n",
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (root / "preferred").mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(tmp_path))
    return root


async def _plugin(root, *, include_roots=None, allowed=None):
    plugin = SemantiscanPlugin(workspace_semantiscan_config({
        "files": {"allowed_dirs": [str(path) for path in (allowed or (root,))]},
        "semantiscan": {"cpp_include_roots": ["preferred", "include"] if include_roots is None else include_roots},
    }))
    await plugin.initialize()
    return plugin


async def test_cpp_dependency_search_and_portable_receipt_preserve_conditional_includes(project, tmp_path):
    plugin = await _plugin(project)
    report = await plugin.search_code("what transitively includes rules.hpp?")
    assert report["retrieval_components"] == ["cpp_include_graph"]
    assert report["dependency"]["language"] == "cpp"
    assert report["degradation"] == [] and report["count"] == 2
    first, second = report["results"]
    conditional, = first["relationships"]
    assert conditional["kind"] == "includes" and conditional["imported"] == "include/rules.hpp"
    assert conditional["resolution"]["conditional"] and first["content"] == '#include "rules.hpp"'
    edge, = second["relationships"]
    assert edge["importer"] == "src/main.cpp" and edge["depth"] == 2
    assert second["start_line"] == 2 and second["content"] == '#include "board.hpp"'
    assert "Includes include/rules.hpp · 1 hop · conditional directive" in format_workspace_search(report)

    receipt = tmp_path / "includes.json"
    saved = save_code_search_receipt(receipt, project, report, elapsed_ms=2)
    assert saved["schema"] == "wairu.code-search-receipt.v4"
    assert verify_code_search_receipt(receipt, expect=saved["sha256"], source_root=project)["source_verified"]

    # A previously absent higher-priority header changes which file is included.
    (project / "preferred/board.hpp").write_text("constexpr int replacement = 42;\n")
    checked = verify_code_search_receipt(receipt, source_root=project)
    assert checked["status"] == "source_mismatch"
    assert checked["source_checks"][0]["imported_sources"] == [{"path": "include/rules.hpp", "status": "current"}]
    assert checked["source_checks"][1]["imported_sources"] == [{"path": "include/board.hpp", "status": "resolution_changed"}]
    fresh = await plugin.search_code("what does main.cpp include?")
    assert fresh["results"][0]["relationships"][0]["imported"] == "preferred/board.hpp"


async def test_cpp_quote_rechecks_resolution_before_adding_evidence_to_the_draft(project):
    pytest.importorskip("avui")
    from wairu.tui.file_picker import DraftFiles

    plugin = await _plugin(project)
    report = await plugin.search_code("what does main.cpp include?")
    hit, = report["results"]
    picker = DraftFiles(project, [str(project)])
    assert '#include "board.hpp"' in picker.quote_search_hit(hit)
    (project / "preferred/board.hpp").write_text("constexpr int replacement = 42;\n")
    with pytest.raises(ValueError, match="Include resolution changed"):
        picker.quote_search_hit(hit)


async def test_ignored_and_ungranted_cpp_paths_cannot_supply_verified_edges(project):
    (project / "preferred/board.hpp").write_text("constexpr int replacement = 42;\n")
    (project / ".gitignore").write_text("preferred/board.hpp\n")
    plugin = await _plugin(project)
    report = await plugin.search_code("what does main.cpp include?")
    assert report["count"] == 0
    assert report["withheld"] == [
        {"file_path": "src/main.cpp", "status": "unverifiable", "reason": "dependency_resolution_changed"},
    ]
    plugin = await _plugin(project, allowed=[project / "src"])
    scoped = await plugin.search_code("what does main.cpp include?")
    assert scoped["count"] == 0
    assert scoped["skipped"]["cpp_include_root_outside_scope"] == 2
    assert scoped["skipped"]["unresolved_quoted_include"] == 1


async def test_cpp_graph_works_without_include_paths_for_quoted_local_headers(project):
    plugin = await _plugin(project, include_roots=[])
    report = await plugin.search_code("what does board.hpp include?")
    assert report["count"] == 1
    assert report["dependency"]["include_roots"] == []
    assert report["results"][0]["relationships"][0]["imported"] == "include/rules.hpp"
