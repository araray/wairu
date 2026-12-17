"""Revision-bound C++ include searches through the ordinary code tool."""

import json
import subprocess
from types import SimpleNamespace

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


async def _plugin(root, *, include_roots=None, quote_roots=None, allowed=None, database=""):
    plugin = SemantiscanPlugin(workspace_semantiscan_config({
        "files": {"allowed_dirs": [str(path) for path in (allowed or (root,))]},
        "semantiscan": {
            "cpp_include_roots": ["preferred", "include"] if include_roots is None else include_roots,
            "cpp_quote_include_roots": [] if quote_roots is None else quote_roots,
            "cpp_compilation_database": database,
        },
    }))
    await plugin.initialize()
    return plugin


async def test_cpp_dependency_search_and_portable_receipt_preserve_conditional_includes(project, tmp_path):
    from wairu.sessions.summary_live_sources import LiveSummarySources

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
    limits = {"bytes": 4096, "paths": 16}
    observed = LiveSummarySources(project, limits, lambda *_: True, {})
    assert set(observed._search_checks(report, report)) == {
        ("include/board.hpp", "current"), ("src/main.cpp", "current"), (None, "current"),
    }

    # A previously absent higher-priority header changes which file is included.
    (project / "preferred/board.hpp").write_text("constexpr int replacement = 42;\n")
    checked = verify_code_search_receipt(receipt, source_root=project)
    assert checked["status"] == "source_mismatch"
    assert checked["source_checks"][0]["imported_sources"] == [{"path": "include/rules.hpp", "status": "current"}]
    assert checked["source_checks"][1]["imported_sources"] == [{"path": "include/board.hpp", "status": "resolution_changed"}]
    observed = LiveSummarySources(project, limits, lambda *_: True, {})
    assert (None, "changed") in observed._search_checks(report, report)
    fresh = await plugin.search_code("what does main.cpp include?")
    assert fresh["results"][0]["relationships"][0]["imported"] == "preferred/board.hpp"


@pytest.mark.parametrize("case", ["importer", "target", "shadow", "deleted", "restored", "forged"])
async def test_recorded_cpp_search_retires_only_superseded_evidence(project, case):
    from llmcore.context import HistoryHandoff
    from llmcore.models import Message

    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.handoff_summary import json_line
    from wairu.sessions.saved_text_reads import _saved_feedback
    from wairu.sessions.search_source_retirement import search_retirements
    from wairu.sessions.swarm_source_retirement import recent_source_projections, retire_handoff_sources
    from wairu.sessions.tool_outcomes import compact_search_feedback

    args = {"query": "what transitively includes rules.hpp?"}
    report = await (await _plugin(project)).search_code(**args)
    first, second = report["results"]
    execution = {"workspace_search": True, "success": True, "tool_name": "search_code", "result": report}
    request = Message(role="assistant", content="", tool_calls=[{
        "id": "graph", "type": "function", "function": {"name": "search_code", "arguments": json.dumps(args)},
    }])
    key = (0, "graph")
    turn = SimpleNamespace(
        workspace=str(project), steps={0: {"request_id": request.id, "calls": [
            {"id": "graph", "name": "search_code", "arguments": args},
        ]}, 1: {"calls": []}},
        results={key: {"executed": True, "result": execution}}, result_sequences={key: 4},
        call_key=lambda step, call: (step, call), compact_sequences={1: 6}, settled_retry_feedback={},
    )
    compact = compact_search_feedback(execution, archived_refs={1: "historical-rule", 2: "historical-main"})
    turn.compact_feedback = {1: {"graph": compact}}
    content = _saved_feedback(execution) if case in {"importer", "deleted"} else compact
    result = Message(role="tool", content=content, tool_call_id="graph")
    revision = byte_revision(b"the approved edit")
    relative = {"importer": "src/main.cpp", "deleted": "src/main.cpp", "shadow": "preferred/board.hpp"}.get(
        case, "include/board.hpp",
    )
    current = {project / relative: ((second["relationships"][0]["imported_revision"] if case == "restored"
                                     else "absent" if case == "deleted" else revision), 12)}
    if case == "forged":
        result = result.model_copy(update={"content": content.replace("historical-main", "unissued-selector")})
    retired = search_retirements(turn, [request, result], current)
    if case == "forged":
        assert retired == {}
        return
    if case == "restored":
        # This file is itself a hit for its outgoing edge, with the identical restored revision.
        assert first["file_revision"] == current[project / relative][0]
        assert retired == {}
        return

    [projection], proof = recent_source_projections(turn, [request, result], {}, current, searches=retired)
    assert projection.message_id == result.id
    assert json.loads(projection.text)["repeat_search"] is True
    kept, updated = json.loads(projection.text)["results"]
    original_first, original_second = json.loads(content)["results"]
    if case == "target":
        assert kept["status"] == "superseded" and "saved_text" not in kept
        assert kept["read_current"] == {"path": str(project / relative), "expected_revision": revision}
    else:
        assert kept == original_first
    if case in {"target", "shadow"}:
        assert updated == {**original_second, "relationships": [], "dependency_evidence_superseded": True,
                           "repeat_search": True}
    else:
        assert updated == {"file_path": second["file_path"], "status": "superseded",
                           "source_revision_superseded": True, "repeat_search": True,
                           **({"read_current": {"path": str(project / relative), "expected_revision": revision}}
                              if case != "deleted" else {})}
    assert proof == {"pages": 2 if case == "target" else 1, "read_results": [4], "edit_results": [12]}
    assert recent_source_projections(turn, [request, result], {"required_tool_result_ids": (result.id,)}, current,
                                     searches=retired) == ((), None)
    assert search_retirements(turn, [request, result], {path: (rev, 3) for path, (rev, _) in current.items()}) == {}

    archive = [{"source": request.id, "role": "assistant", "calls": [{"id": "graph", "name": "search_code"}]},
               {"source": result.id, "result_for": "graph", "head": second["content"], "tail": content[-100:],
                "omitted_chars": len(content) - 100 - len(second["content"]), "saved_text": "old-search-index"}]
    handoff = HistoryHandoff((request.id, result.id), "sha256:" + "a" * 64, "\n".join(map(json_line, archive)))
    projected, receipt = retire_handoff_sources(handoff, current, live_cursor=True, searches=retired)
    assert json.loads(projected.text.splitlines()[-1]) == {
        "source": result.id, "result_for": "graph", "search_evidence_superseded": True, "repeat_search": True,
    }
    assert receipt["edit_results"] == [12] and len(projected.text.encode()) <= len(handoff.text.encode())
    if case == "importer":
        full = [archive[0], {"source": result.id, "result_for": "graph", "text": content}]
        handoff = HistoryHandoff((request.id, result.id), handoff.source_digest, "\n".join(map(json_line, full)))
        projected, _ = retire_handoff_sources(handoff, current, live_cursor=True, searches=retired)
        assert json.loads(projected.text.splitlines()[-1])["text"] == projection.text


@pytest.mark.parametrize("directive", ['#include "board.hpp"', "#include <board.hpp>"])
async def test_cpp_quote_rechecks_resolution_before_adding_evidence_to_the_draft(project, directive):
    pytest.importorskip("avui")
    from wairu.tui.file_picker import DraftFiles

    (project / "src/main.cpp").write_text(f"{directive}\nint main() {{}}\n")
    plugin = await _plugin(project)
    report = await plugin.search_code("what does main.cpp include?")
    hit, = report["results"]
    picker = DraftFiles(project, [str(project)])
    assert directive in picker.quote_search_hit(hit)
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


async def test_cpp_quote_and_angle_include_searches_pin_distinct_root_order(project, tmp_path):
    (project / "src/main.cpp").write_text(
        '#include <board.hpp>\n#include "rules.hpp"\n#include <rules.hpp>\nint main() {}\n'
    )
    (project / "src/board.hpp").write_text("// This file must be ignored by the angle lookup.\n")
    quote_root = project / "quoted"
    quote_root.mkdir()
    (quote_root / "rules.hpp").write_text("// A quote-only header.\n")
    plugin = await _plugin(project, quote_roots=["quoted"])
    report = await plugin.search_code("what does main.cpp include?")
    hits = {hit["content"]: hit["relationships"][0] for hit in report["results"]}
    assert {evidence: edge["imported"] for evidence, edge in hits.items()} == {
        "#include <board.hpp>": "include/board.hpp",
        '#include "rules.hpp"': "quoted/rules.hpp",
        "#include <rules.hpp>": "include/rules.hpp",
    }
    assert hits["#include <board.hpp>"]["resolution"]["form"] == "angle"
    assert hits["#include <board.hpp>"]["resolution"]["quote_include_roots"] == []
    quote = hits['#include "rules.hpp"']["resolution"]
    assert quote["form"] == "quote" and quote["quote_include_roots"] == ["quoted"]

    receipt = tmp_path / "mixed-includes.json"
    saved = save_code_search_receipt(receipt, project, report, elapsed_ms=1)
    assert saved["schema"] == "wairu.code-search-receipt.v5"
    assert verify_code_search_receipt(receipt, expect=saved["sha256"], source_root=project)["source_verified"]

    (project / "src/board.hpp").write_text("// A changed decoy still cannot shadow an angle lookup.\n")
    assert verify_code_search_receipt(receipt, source_root=project)["source_verified"]
    (project / "preferred/board.hpp").write_text("// A new common-root header does shadow the prior angle match.\n")
    changed = verify_code_search_receipt(receipt, source_root=project)
    assert changed["status"] == "source_mismatch"
    assert [edge for row in changed["source_checks"] for edge in row["imported_sources"]
            if edge["status"] != "current"] == [{"path": "include/board.hpp", "status": "resolution_changed"}]
    fresh = await plugin.search_code("what does main.cpp include?")
    assert {hit["content"]: hit["relationships"][0]["imported"] for hit in fresh["results"]} == {
        "#include <board.hpp>": "preferred/board.hpp",
        '#include "rules.hpp"': "quoted/rules.hpp",
        "#include <rules.hpp>": "include/rules.hpp",
    }
    scoped = await _plugin(project, include_roots=[], quote_roots=["quoted"])
    without_common_roots = await scoped.search_code("what does main.cpp include?")
    [quoted_hit] = without_common_roots["results"]
    assert quoted_hit["relationships"][0]["imported"] == "quoted/rules.hpp"
    assert without_common_roots["skipped"]["unresolved_angle_include"] == 2


async def test_cpp_compilation_database_pins_translation_unit_flags_and_receipt(project, tmp_path):
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.journal import contract_bytes
    from wairu.sessions.search_source_retirement import _edge_edit

    files = {
        "src/main.cpp": '#include <board.hpp>\n#include "flavor.hpp"\nint main() {}\n',
        "src/backup.cpp": '#include <board.hpp>\n',
        "alternate/board.hpp": "#include <rules.hpp>\n",
        "quote path/flavor.hpp": "// quote-only dependency\n",
    }
    for name, content in files.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    build = project / "build"
    build.mkdir()
    database = build / "compile_commands.json"
    entries = [
        {"directory": str(build), "file": "../src/main.cpp",
         "arguments": ["c++", "-I../include", "-I../alternate", "-iquote", "../quote path",
                       "-isystem", "../include", "-c", "../src/main.cpp"]},
        {"directory": str(build), "file": "../src/backup.cpp",
         "arguments": ["c++", "-I", "../include", "-c", "../src/backup.cpp"]},
    ]
    database.write_text(json.dumps(entries))
    plugin = await _plugin(project, database="build/compile_commands.json")
    query = "what does src/main.cpp transitively include?"
    report = await plugin.search_code(query)
    relationships = [edge for hit in report["results"] for edge in hit["relationships"]]
    assert [(edge["imported"], edge["depth"]) for edge in relationships] == [
        ("alternate/board.hpp", 1), ("quote path/flavor.hpp", 1), ("include/rules.hpp", 2),
    ]
    compilation = report["dependency"]["compilation"]
    assert compilation == {"path": "build/compile_commands.json", "revision": byte_revision(database.read_bytes()),
                           "unit": "src/main.cpp"}
    assert all(edge["resolution"]["compilation"] == compilation for edge in relationships)
    backup = await plugin.search_code("what does backup.cpp include?")
    assert backup["results"][0]["relationships"][0]["imported"] == "include/board.hpp"
    assert backup["dependency"]["compilation"]["unit"] == "src/backup.cpp"

    receipt = tmp_path / "compilation.json"
    saved = save_code_search_receipt(receipt, project, report, elapsed_ms=1)
    assert saved["schema"] == "wairu.code-search-receipt.v6"
    assert verify_code_search_receipt(receipt, source_root=project)["source_verified"]

    forged = json.loads(receipt.read_text())
    forged["hits"][0]["relationships"][0]["resolution"]["include_roots"].append("preferred")
    forged["sha256"] = byte_revision(contract_bytes({key: value for key, value in forged.items() if key != "sha256"}))
    tampered = tmp_path / "mismatched-roots.json"
    tampered.write_text(json.dumps(forged))
    assert not verify_code_search_receipt(tampered, source_root=project)["source_verified"]

    conflicting = {**entries[0], "arguments": [*entries[1]["arguments"][:-1], "../src/main.cpp"]}
    database.write_text(json.dumps([*entries, conflicting]))
    changed = verify_code_search_receipt(receipt, source_root=project)
    assert not changed["source_verified"]
    assert all(edge["status"] == "resolution_changed" for row in changed["source_checks"] for edge in row["imported_sources"])
    later_edits = {database: (byte_revision(database.read_bytes()), 12)}
    assert all(_edge_edit(edge, edge["importer"], project, later_edits) == 12 for edge in relationships)
    ambiguous = await plugin.search_code(query, strategy="dependency")
    assert ambiguous["status"] == "unavailable" and "cpp_compile_command_ambiguous" in ambiguous["degradation"]

    entries[0]["arguments"].insert(1, "@hidden-response-file")
    database.write_text(json.dumps(entries))
    unsupported = await plugin.search_code(query, strategy="dependency")
    assert unsupported["status"] == "unavailable" and "cpp_compile_include_option_unsupported" in unsupported["degradation"]
