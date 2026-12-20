"""Prove revision-scoped navigation over stdio, CLI and a real ACP turn."""

import asyncio
import json
import os
import shutil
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


@pytest.mark.parametrize(("operation", "target_state"), [
    ("definition", "editor"), ("references", "changed"), ("implementation", "unavailable"),
    ("definition", "retargeted"), ("definition", "saved_coordinates"), ("definition", "saved_changed"),
])
async def test_cross_file_navigation_checks_the_editor_targets(tmp_path, operation, target_state):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source, target = workspace / "answer.py", workspace / "target.py"
    saved = "def answer():\n    return 42\n"
    buffer = "def decoys(): return 0\n\n" + saved
    source.write_text("result = answer()\n")
    target.write_text(saved)
    (tmp_path / "outside.py").write_text(saved)
    alternate = workspace / "alternate.py"
    alternate.write_text(saved)
    requested = []

    async def read(path):
        requested.append(path)
        assert path in {source, target}
        if path == source:
            return await asyncio.to_thread(source.read_text)
        if target_state == "unavailable":
            raise ValueError("Editor declined the target")
        if requested.count(target) == 2:
            if target_state == "changed":
                return "\n" + buffer
            if target_state == "retargeted":
                await asyncio.to_thread(target.unlink)
                await asyncio.to_thread(target.symlink_to, alternate)
            if target_state == "saved_changed":
                await asyncio.to_thread(target.write_text, saved + "# A new saved revision.\n")
        return buffer

    server = "related-stale" if target_state in {"saved_coordinates", "saved_changed"} else "related"
    navigator = WorkspaceNavigator(workspace, settings(server))
    try:
        report = await navigator.query(operation, "answer.py", 1, 10, read_buffer=read)
        assert requested.count(source) == 2
        assert requested.count(target) == (1 if target_state == "unavailable" else 2)
        assert report["document"]["source"] == "editor"
        if target_state in {"changed", "retargeted", "saved_changed"}:
            assert not report["locations"] and report["omitted"] == 2
            if target_state == "changed":
                assert report["changed_editor_targets"] == 1
        else:
            [location] = report["locations"]
            editor = target_state == "editor"
            assert location["path"] == "target.py" and report["omitted"] == 1
            assert location["observed_source"] == ("editor" if editor else "disk")
            assert location["observed_revision"] == byte_revision((buffer if editor else saved).encode())
            assert location["range"]["start"] == {"line": 3 if editor else 1, "character": 5, "column_offset": 4}
            assert location.get("editor_range_conflict", False) == (target_state == "saved_coordinates")
        # A subsequent disk request on the same server must use the saved text.
        disk = await navigator.query(operation, "answer.py", 1, 10, source="disk")
        [location] = disk["locations"]
        assert location["observed_source"] == "disk" and location["range"]["start"]["line"] == 1
        assert "editor_range_conflict" not in location
        assert location["observed_revision"] == byte_revision(target.read_bytes())
        connection = navigator.active["fixture"][0]
    finally:
        await navigator.close()
    assert connection.process.returncode == 0


@pytest.mark.parametrize("mode", ["editor", "changed", "changed_bridge", "bounded", "unavailable"])
async def test_navigation_synchronizes_redirected_editor_target(tmp_path, mode):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    caller, intermediate, definition = (workspace / name for name in ("caller.py", "target.py", "definition.py"))
    caller.write_text("value = answer()\n")
    saved = "def answer():\n    return 42\n"
    intermediate.write_text(saved)
    definition.write_text(saved)
    shifted = "# In the editor only\n\n" + saved
    requested = []

    async def read(path):
        requested.append(path)
        if path == intermediate and mode == "changed_bridge" and requested.count(intermediate) == 2:
            return "# Changed after redirect\n" + saved
        if path == definition:
            if mode == "unavailable":
                return None
            if mode == "changed" and requested.count(definition) == 2:
                return "\n" + shifted
            return shifted
        return await asyncio.to_thread(path.read_text)

    options = {"max_editor_targets": 1} if mode == "bounded" else {}
    navigator = WorkspaceNavigator(workspace, settings("related-redirect", **options))
    try:
        if mode == "changed_bridge":
            with pytest.raises(LspError, match="related editor buffer changed") as error:
                await navigator.query("definition", "caller.py", 1, 9, read_buffer=read)
            assert error.value.code == "stale_document"
            result = None
        else:
            result = await navigator.query("definition", "caller.py", 1, 9, read_buffer=read)
        assert requested.count(intermediate) == 2
        if mode in {"bounded", "unavailable"}:
            assert requested.count(definition) == (0 if mode == "bounded" else 1)
            assert result.get("editor_target_limit_reached", False) == (mode == "bounded")
            [location] = result["locations"]
            status = "not_synchronized" if mode == "bounded" else "unavailable"
            assert location["path"] == "definition.py" and location["editor_target_status"] == status
            assert location["observed_source"] == "disk"
            assert location["next_read"] == {
                "path": "definition.py", "offset": 1, "limit": 1, "expected_revision": byte_revision(saved.encode()),
            }
        elif mode == "changed":
            assert requested.count(definition) == 2
            assert result["locations"] == [] and result["omitted"] == 2
            assert result["changed_editor_targets"] == 1
        elif mode == "editor":
            assert requested.count(definition) == 2
            [location] = result["locations"]
            assert location["observed_source"] == "editor" and location["path"] == "definition.py"
            assert location["next_read"] == {
                "path": "definition.py", "offset": 3, "limit": 1, "expected_revision": byte_revision(shifted.encode()),
            }
        assert definition.read_text() == saved
        disk = await navigator.query("definition", "caller.py", 1, 9, source="disk")
        [location] = disk["locations"]
        assert location["path"] == "target.py" and location["observed_source"] == "disk"
    finally:
        await navigator.close()


@pytest.mark.parametrize("server_case", ["pyright", "clangd", "pyright-redirect"])
async def test_acp_cross_file_lookup_on_an_installed_language_server(plan_host, server_case):
    workspace, connect, model, transport, command, _ = plan_host
    language_server, _, scenario = server_case.partition("-")
    executable = os.environ.get(f"WAIRU_TEST_{language_server.upper()}_SERVER")
    if not executable:
        pytest.skip(f"Set WAIRU_TEST_{language_server.upper()}_SERVER to an installed server entry point")
    if language_server == "pyright":
        node = shutil.which("node")
        assert node is not None
        language, argv, extensions, source, target = "python", [node, executable, "--stdio"], [".py"], "caller.py", "target.py"
        code, column = "from target import locate\nvalue = locate()\n", 9
        saved = "def locate():\n    return 42\n"
        shifted = "def decoys(): return 0\n\n" + saved
    else:
        language, argv = "cpp", [executable, "--background-index=0", "--clang-tidy=0"]
        extensions, source, target = [".cc", ".h"], "caller.cc", "target.h"
        code, column = '#include "target.h"\nint value = locate();\n', 13
        saved = "inline int locate() { return 42; }\n"
        shifted = "inline int decoys() { return 0; }\n\n" + saved
    if scenario == "redirect":
        target = "implementation.py"
        code = "from bridge import locate\nvalue = locate()\n"
    buffer = code + ("#" if language == "python" else "//") + " Unsaved caller note.\n"
    await asyncio.to_thread((workspace / source).write_text, code)
    await asyncio.to_thread((workspace / target).write_text, saved)
    buffers = {str(workspace / source): buffer, str(workspace / target): shifted}
    if scenario == "redirect":
        await asyncio.to_thread((workspace / "bridge.py").write_text, saved)
        buffers[str(workspace / "bridge.py")] = "from implementation import locate\n"
    profile = Path(command[-1])
    configured = await asyncio.to_thread(profile.read_text)
    await asyncio.to_thread(profile.write_text, configured + (
        "\n[wairu.plugins.lsp]\ntimeout = 18\n[wairu.plugins.lsp.servers.live]\n"
        f"command={json.dumps(argv)}\nlanguage={json.dumps(language)}\nextensions={json.dumps(extensions)}\n"
    ))
    reports, pages = [], []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Cross-file navigation"
        if feedback := transport.native_feedback(messages, "reopen"):
            pages.append(json.loads(feedback[1][1]))
            return "The definition was reopened from its observed revision."
        if feedback := transport.native_feedback(messages, "locate"):
            assert feedback[0] == ("call", "lsp")
            report = json.loads(feedback[1][1])
            reports.append(report)
            [location] = report["locations"]
            tool = "read_editor_lines" if location["observed_source"] == "editor" else "read_file_lines"
            assert tool in {row["function"]["name"] for row in body["tools"]}
            return "reopen", tool, location["next_read"]
        return "locate", "lsp", {"operation": "definition", "file_path": source, "line": 2, "character": column}

    class UnsavedEditor(EditorClient):
        async def read_text_file(self, session_id, path, **kwargs):
            self.buffer_reads.append(path)
            return {"content": buffers[path]}

    model.answer = answer
    editor = UnsavedEditor(workspace)
    async with connect(editor) as (connection, _):
        turn = await _prompt(
            connection, await _new(connection, workspace), "Find the definition across my open files.", timeout=60,
        )
        assert turn.stop_reason == "end_turn"
    [report] = reports
    [page] = pages
    assert report["document"]["revision"] == byte_revision(buffer.encode())
    [location] = report["locations"]
    assert location["path"] == target
    assert page["revision"] == location["observed_revision"]
    assert len(page["lines"]) == 1 and "locate()" in page["lines"][0]
    if language_server == "pyright" or location["observed_source"] == "editor":
        assert location["observed_source"] == "editor" and location["range"]["start"]["line"] == 3
        assert location["observed_revision"] == byte_revision(shifted.encode())
        assert "editor_range_conflict" not in location
    else:
        assert location["observed_source"] == "disk" and location["range"]["start"]["line"] == 1
        assert location["observed_revision"] == byte_revision(saved.encode()) and location["editor_range_conflict"]
    assert editor.buffer_reads.count(str(workspace / source)) == 2
    assert editor.buffer_reads.count(str(workspace / target)) == (3 if location["observed_source"] == "editor" else 2)
    assert not editor.permissions and (workspace / target).read_bytes() == saved.encode()
    if scenario == "redirect":
        assert editor.buffer_reads.count(str(workspace / "bridge.py")) == 2
        assert (workspace / "bridge.py").read_bytes() == saved.encode()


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


def test_installed_avui_lsp_checks_revision_before_staging(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement
    from replacement_interactive import Peer

    env, _ = replacement.configure("wairu", tmp_path, "http://127.0.0.1:1")
    env["TERM"] = "xterm-256color"
    profile = tmp_path / "wairu.toml"
    profile.write_text(
        '[llmcore]\ndefault_provider="offline-lsp"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        + profile_toml("push")
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "answer.py"
    source.write_bytes(BUFFER.encode())
    notes = workspace / "notes file.py"
    notes.write_text("first\nsecond\n")
    outside = tmp_path / "outside.py"
    outside.write_text("outside\n")
    (workspace / "outside link.py").symlink_to(outside)
    editor = tmp_path / "nvim"
    editor.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "with open('editor-arguments.jsonl', 'a') as receipt:\n"
        "    receipt.write(json.dumps(sys.argv[1:]) + '\\n')\n"
    )
    editor.chmod(0o700)
    env["VISUAL"] = str(editor)
    launches = workspace / "editor-arguments.jsonl"
    query = b'/lsp definition "answer.py" 1 3\r'
    with Peer([str(entry), "--config", str(profile)], env, workspace, 45, tmp_path / "lsp.log") as peer:
        peer.terminal(b"Enter sends", b"Enter opens model picker")
        peer.send(b'/open "outside link.py" 1\r')
        peer.terminal(b"Choose a file inside the current workspace")
        assert not launches.exists()
        peer.send(b'/open "notes file.py" 2\r')
        peer.terminal(b"Opened notes file.py at line 2")
        peer.send(query)
        peer.terminal(b"Space adds to draft")
        peer.send(b"\x0f")  # Ctrl+O
        peer.terminal(b"Opened answer.py at line 1")
        peer.send(b"\r")
        peer.terminal(b"Language navigation excerpt")
        source.write_bytes(BUFFER.replace("2", "42").encode())
        peer.send(b"\x0f")
        peer.terminal(b"The source changed")
        assert [json.loads(row) for row in launches.read_text().splitlines()] == [
            ["+2", str(notes)], ["+1", str(source)],
        ]
        peer.send(b"\x1b")
        peer.terminal(b"Enter sends", b"Enter opens model picker")
        peer.send(query)
        peer.terminal(b"Space adds to draft")
        peer.send(b" ")
        peer.terminal(b"value = 42")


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
