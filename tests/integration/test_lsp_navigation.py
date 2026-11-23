"""Prove revision-scoped navigation over stdio, CLI and a real ACP turn."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.integration.test_acp_recorded import EditorClient, _new, _prompt
from tests.integration.test_reviewed_plan import plan_host as plan_host
from wairu.plugins.registry import PluginRegistry, workspace_plugin_config
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.lsp_navigation import WorkspaceNavigator
from wairu.sessions.lsp_transport import LspError

SERVER = Path(__file__).resolve().parents[1] / "fixtures" / "language_server.py"
BUFFER = "😀value = 2\r\n"


def settings(mode, **options):
    profile = {"command": [sys.executable, str(SERVER), mode],
               "language": "python", "extensions": [".py"]}
    return {"servers": {"fixture": profile}, **options}


def profile_toml(mode):
    profile = settings(mode)["servers"]["fixture"]
    return "\n[wairu.plugins.lsp.servers.fixture]\n" + "".join(
        f"{name} = {json.dumps(value)}\n" for name, value in profile.items()
    )


SYMBOL = "analyzePacket"
DECLARATION = "emoji = '😀'; analyzePacket = 42\r\n"


def symbol_project(workspace):
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    sources = workspace / "src"
    sources.mkdir()
    (sources / "a_use.py").write_text(f"result = {SYMBOL}()\n")
    (sources / "z_def.py").write_bytes(DECLARATION.encode())
    (sources / "stale.py").write_text(f"{SYMBOL}Override = 1\n")
    (sources / "hidden.py").write_text(f"{SYMBOL} = 2\n")
    (workspace / "outside.py").write_text(f"{SYMBOL} = 3\n")
    (workspace / ".gitignore").write_text("src/hidden.py\n")
    (sources / "alias.py").symlink_to("z_def.py")


@pytest.mark.parametrize("mode", ["symbol", "symbol-utf-32", "symbol-hang", "unsupported", "definition-only"])
async def test_automatic_identifier_lookup_reuses_configured_navigation(tmp_path, monkeypatch, mode):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    symbol_project(workspace)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path))
    from wairu.plugins import builtin

    monkeypatch.setattr(builtin, "BUILTIN_PLUGINS", [builtin.SemantiscanPlugin, builtin.LanguageNavigationPlugin])
    registry = PluginRegistry(plugin_config=workspace_plugin_config({
        "semantiscan": {"target_path": "src"},
        "lsp": settings(mode, timeout=1),
    }))
    await registry.discover_and_load()
    search = registry.get("semantiscan")
    navigator = registry.get("lsp").navigator
    try:
        lexical = await search.search_code(SYMBOL, top_k=1, strategy="lexical")
        assert lexical["results"][0]["file_path"] == "src/a_use.py"
        assert not navigator.active

        automatic = await search.search_code(SYMBOL, top_k=4)
        assert automatic["strategy_selected"] == "lsp+lexical"
        assert "lsp_incomplete" in automatic["degradation"]
        hits = automatic["results"]
        if mode in {"symbol-hang", "unsupported"}:
            status = "timeout" if mode == "symbol-hang" else "unsupported"
            assert automatic["retrieval_components"] == ["live_text"]
            expected = {"server": "fixture", "status": status, "count": 0}
            if mode == "unsupported":
                expected["definition_status"] = "unsupported"
            assert automatic["language_servers"] == [expected]
            assert [hit["file_path"] for hit in hits] == ["src/a_use.py", "src/z_def.py"]
            if mode == "symbol-hang":
                assert not navigator.active
        else:
            declaration, use = hits
            assert (declaration["strategy"], declaration["file_path"], declaration["column"]) == (
                "lsp", "src/z_def.py", DECLARATION.index(SYMBOL),
            )
            assert declaration["next_read"]["expected_revision"] == byte_revision(DECLARATION.encode())
            assert use["strategy"] == "lexical" and use["file_path"] == "src/a_use.py"
            if mode == "definition-only":
                assert declaration["symbol"] == {"server": "fixture", "method": "definition", "kind": None}
                assert automatic["retrieval_components"] == ["lsp_definition", "live_text"]
                assert automatic["language_servers"][0]["definition_status"] == "success"
            else:
                assert declaration["symbol"] == {"server": "fixture", "method": "workspace_symbol", "kind": 13}
                assert automatic["retrieval_components"] == ["workspace_symbol", "live_text"]
                assert automatic["language_servers"] == [{
                    "server": "fixture", "status": "success", "omitted": 4, "truncated": False, "count": 1,
                }]
            process = navigator.active["fixture"][0].process
            narrowed = await search.search_code(SYMBOL, top_k=1)
            assert narrowed["results"] == [declaration]
            assert navigator.active["fixture"][0].process is process

        registry.disable("lsp")
        disabled = await search.search_code(SYMBOL, top_k=1)
        assert disabled["strategy_selected"] == "lexical"
        assert disabled["results"][0]["file_path"] == "src/a_use.py"
    finally:
        await registry.shutdown()


def test_cli_ranks_verified_symbol_without_a_model_or_index(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    symbol_project(workspace)
    config = tmp_path / "wairu.toml"
    config.write_text('[wairu.plugins.semantiscan]\ntarget_path = "src"\n' + profile_toml("symbol"))
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("WAIRU_", "LLMCORE_", "SEMANTISCAN_", "XDG_"))
    }
    env["HOME"] = str(tmp_path)
    receipt = tmp_path / "symbol.json"
    run = subprocess.run(
        [sys.executable, "-P", "-m", "wairu.cli.main", "--config", str(config), "index", "search",
         SYMBOL, "--top", "1", "--receipt", str(receipt)],
        cwd=workspace, env=env, capture_output=True, text=True, timeout=20, check=True,
    )
    report = json.loads(run.stdout)
    assert report["strategy_selected"] == "lsp+lexical" and report["generation"] is None
    result, = report["results"]
    assert (result["strategy"], result["file_path"]) == ("lsp", "src/z_def.py")
    from wairu.sessions.code_search_receipt import verify_code_search_receipt

    checked = verify_code_search_receipt(receipt, expect=report["receipt"]["sha256"], source_root=workspace)
    assert checked["source_verified"] and checked["scope"]["source_root"] == "src"
    assert checked["hits"][0]["symbol"] == {
        "server_sha256": byte_revision(b"fixture"), "method": "workspace_symbol", "kind": 13,
    }


async def test_native_acp_code_search_reopens_the_symbol_revision(plan_host):
    workspace, connect, model, transport, command, _ = plan_host
    await asyncio.to_thread(symbol_project, workspace)
    config = Path(command[-1])
    original = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(
        config.write_text, original + '\n[wairu.plugins.semantiscan]\ntarget_path = "src"\n' + profile_toml("symbol"),
    )
    seen = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Search the current checkout"
        if feedback := transport.native_feedback(messages, "reopen"):
            report = json.loads(feedback[1][1])
            assert feedback[0] == ("call", "read_file_lines")
            assert report["lines"] == ["1|" + DECLARATION.rstrip()]
            seen.append(report["revision"])
            return "Found and reopened the declaration."
        if feedback := transport.native_feedback(messages, "lookup"):
            assert feedback[0] == ("call", "search_code")
            match, = json.loads(feedback[1][1])["results"]
            assert match["strategy"] == "lsp" and match["file_path"] == "src/z_def.py"
            return "reopen", "read_file_lines", match["next_read"]
        tools = {x["function"]["name"] for x in body["tools"]}
        assert {"search_code", "read_file_lines"} <= tools
        return "lookup", "search_code", {"query": SYMBOL, "top_k": 1}

    model.answer = answer
    async with connect(EditorClient(workspace)) as (connection, _):
        result = await _prompt(connection, await _new(connection, workspace), "Find and reopen the declaration.")
        assert result.stop_reason == "end_turn"
    assert seen == [byte_revision(DECLARATION.encode())]


@pytest.mark.parametrize("mode", ["pull", "push", "utf-32"])
async def test_navigation_uses_versions_positions_and_bounded_locations(tmp_path, mode):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "answer.py").write_bytes(BUFFER.encode())
    (tmp_path / "foreign.py").write_bytes(BUFFER.encode())
    (workspace / "alias.py").symlink_to("answer.py")
    (workspace / "escape.py").symlink_to("../foreign.py")
    navigator = WorkspaceNavigator(workspace, settings(mode, max_results=1))
    revision = byte_revision(BUFFER.encode())
    try:
        with pytest.raises(LspError, match="Unicode code point"):
            await navigator.query("definition", "alias.py", 1, 2)
        with pytest.raises(LspError, match="authorized workspace"):
            await navigator.query("symbols", "escape.py")
        with pytest.raises(LspError, match="document changed"):
            await navigator.query("symbols", "answer.py", expected_revision=byte_revision(b"old"))
        assert not navigator.active
        definition = await navigator.query("definition", "alias.py", 1, 3, expected_revision=revision)
        assert definition["document"] == {"path": "answer.py", "revision": revision, "source": "disk", "version": 1}
        assert definition["position_encoding"] == ("utf-32" if mode == "utf-32" else "utf-8")
        location, = definition["locations"]
        assert location["observed_revision"] == revision
        assert location["range"]["start"] == {"line": 1, "character": 3, "column_offset": 1}
        assert definition["truncated"]
        navigator.limit = 4
        implementation = await navigator.query("implementation", "answer.py", 1, 3)
        assert implementation["omitted"] == 1 and not implementation["truncated"]
        assert implementation["locations"] == [location]
        references = await navigator.query("references", "answer.py", 1, 3)
        assert references["locations"] == [location]
        hover = await navigator.query("hover", "answer.py", 1, 3)
        assert hover["hover"]["text"] == BUFFER.strip()
        assert hover["document"]["version"] == 4
        symbols = await navigator.query("symbols", "answer.py")
        assert [symbol["name"] for symbol in symbols["symbols"]] == ["value", "child"]
        if mode in {"pull", "push"}:
            diagnostics = await navigator.query("diagnostics", "answer.py")
            assert diagnostics["diagnostics"] == [{
                "message": BUFFER.strip(), "severity": 2, "range": location["range"],
            }]
        assert (workspace / "answer.py").read_bytes() == BUFFER.encode()
        process = navigator.active["fixture"][0].process
    finally:
        await navigator.close()
    assert process.returncode == 0


async def test_timeout_discards_server_and_releases_query_slot(tmp_path):
    (tmp_path / "answer.py").write_text("value")
    navigator = WorkspaceNavigator(tmp_path, settings("hang", timeout=0.5))
    try:
        with pytest.raises(LspError) as exc:
            await navigator.query("hover", "answer.py", 1, 1)
        assert exc.value.code == "timeout"
        assert navigator.active == {} and not navigator.lock.locked()
        assert navigator.version == 1
    finally:
        await navigator.close()


def test_cli_shares_workspace_policy_and_configuration(tmp_path):
    config = tmp_path / "lsp.toml"
    (tmp_path / "allowed").mkdir()
    (tmp_path / "allowed" / "answer.py").write_bytes(BUFFER.encode())
    (tmp_path / "denied.py").write_text("value")
    config.write_text('[wairu.plugins.files]\nallowed_dirs = ["allowed"]\n' + profile_toml("push"))
    command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config), "lsp"]

    report = subprocess.run([*command, "definition", "allowed/answer.py", "1", "3"],
                            cwd=tmp_path, text=True, capture_output=True, timeout=20, check=True)
    assert json.loads(report.stdout)["locations"][0]["path"] == "allowed/answer.py"
    denied = subprocess.run([*command, "symbols", "denied.py"], cwd=tmp_path,
                            text=True, capture_output=True, timeout=20)
    assert denied.returncode == 1 and json.loads(denied.stdout)["code"] == "outside_workspace"


@pytest.mark.parametrize("changes", [False, True])
async def test_native_acp_tool_uses_unsaved_buffer_and_detects_stale_snapshot(plan_host, changes):
    workspace, connect, model, transport, command, _ = plan_host
    config = Path(command[-1])
    existing = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, existing + profile_toml("push"))

    class UnsavedEditor(EditorClient):
        async def read_text_file(self, session_id, path, **kwargs):
            assert path == str(workspace / "answer.py")
            self.buffer_reads.append(path)
            return {"content": BUFFER if len(self.buffer_reads) == 1 or not changes else "value = 3\n"}

    results = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Editor navigation fixture"
        if feedback := transport.native_feedback(messages, "locate"):
            assert feedback[0] == ("call", "lsp")
            results.append(json.loads(feedback[1][1]))
            return "Navigation checked."
        schema = next(x["function"]["parameters"] for x in body["tools"] if x["function"]["name"] == "lsp")
        assert "definition" in schema["properties"]["operation"]["enum"]
        return "locate", "lsp", {"operation": "definition", "file_path": "answer.py", "line": 1, "character": 3}

    model.answer = answer
    editor = UnsavedEditor(workspace)
    async with connect(editor) as (connection, _):
        result = await _prompt(connection, await _new(connection, workspace), "Find the definition in the editor.")
        assert result.stop_reason == "end_turn"
    report, = results
    assert editor.buffer_reads == [str(workspace / "answer.py")] * 2 and not editor.permissions
    assert (workspace / "answer.py").read_bytes() == b"value = 1\n"
    if changes:
        assert report["code"] == "stale_document" and "locations" not in report
    else:
        assert report["document"]["source"] == "editor"
        assert report["document"]["revision"] == byte_revision(BUFFER.encode())
        assert report["locations"][0]["range"]["start"]["character"] == 3
