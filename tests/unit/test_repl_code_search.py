"""Exercise the operator search path through both terminal composer's entry points."""

import hashlib
import json
import os
import stat
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from wairu.repl.commands import REPLCommandHandler

_SEARCH_TERMINAL = """import asyncio
from pathlib import Path

from tests.unit.test_avui_app import ReviewSession
from wairu.tui.avui_app import WairuAvui

class Session(ReviewSession):
    async def _chat(self, prompt):
        Path("submitted.txt").write_text(prompt)
        self.ui.assistant_message("Fixture accepted the staged prompt.")
        return True

asyncio.run(WairuAvui(Session()).run())
"""


async def test_classic_search_reads_live_code_without_opening_a_provider(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    async def provider(*_args):
        pytest.fail("The default identifier search must stay local")

    monkeypatch.setattr("wairu.sessions.code_index_job._client", provider)
    (tmp_path / "native.py").write_text("def reconcile_receipt():\n    return 1\n")
    command = REPLCommandHandler(SimpleNamespace(config_path=None))
    assert await command.handle("/search reconcile_receipt --top 1")
    text = capsys.readouterr().out
    assert "1 match · lexical" in text and "native.py:1" in text and "def reconcile_receipt():" in text
    (tmp_path / "native.py").write_text("# retry  after (timeout)\n# retry after (timeout)\n")
    assert await command.handle("/search --strategy lexical 'retry  after (timeout)'")
    text = capsys.readouterr().out
    assert "1 match · lexical" in text and "native.py:1" in text and "native.py:2" not in text
    command.session._recorded_budget = "fixture-budget"
    assert await command.handle("/search reconcile_receipt --strategy dense")
    text = capsys.readouterr().out
    assert "0 matches · live-keyword" in text and "embedding budget unavailable" in text


async def test_classic_search_scopes_literal_and_regex_search_to_current_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("reconcile_id = 7\nreconcile_name = 8\n")
    (tmp_path / "other.py").write_text("reconcile_id = 99\n")
    (tmp_path / "alias").symlink_to("src", target_is_directory=True)
    command = REPLCommandHandler(SimpleNamespace(config_path=None))

    assert await command.handle("/search reconcile_id --path src")
    text = capsys.readouterr().out
    assert "1 match · lexical" in text and "src/main.py:1" in text and "other.py" not in text
    assert await command.handle(r"/search '^reconcile_\w+ = \d$' --path src/main.py --strategy regex")
    text = capsys.readouterr().out
    assert "2 matches · regex" in text and "Search path" in text
    assert "src/main.py:1" in text and "src/main.py:2" in text

    for args, message in [
        ("id --path alias", "without symlinks"),
        ("id --path ../src", "checkout-relative search path"),
        ("id --path src --strategy sparse", "Choose lexical, regex, or cpp-symbol"),
        ("id --path src --generation retained", "requires current files"),
        ("'[' --strategy regex --path src", "Invalid regex"),
    ]:
        assert await command.handle(f"/search {args}")
        assert message in capsys.readouterr().out


@pytest.mark.parametrize(("pattern", "preview_truncated"), [("(?=reconcile_id)", False), (r"\w+ = .*", True)])
def test_cli_saves_and_verifies_a_scoped_regex_receipt(tmp_path, monkeypatch, pattern, preview_truncated):
    from typer.testing import CliRunner

    from wairu.cli.main import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("reconcile_id = " + "7" * 600 + "\n")
    receipt = tmp_path / "receipt.json"
    runner = CliRunner()
    searched = runner.invoke(app, [
        "index", "search", pattern, "--strategy", "regex",
        "--path", "src/main.py", "--receipt", str(receipt),
    ])
    assert searched.exit_code == 0, searched.output
    report = json.loads(searched.output)
    assert report["search_path"] == "src/main.py" and report["source_root"] == "src"
    [hit] = report["results"]
    assert hit.get("excerpt_truncated", False) is preview_truncated
    assert (hit["column"] < hit["end_column"]) is preview_truncated
    verified = runner.invoke(app, ["index", "verify", str(receipt), "--checkout", str(tmp_path)])
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.output)["source_verified"]


def test_cpp_symbol_search_skips_text_mentions_and_saves_the_current_declaration(tmp_path, monkeypatch):
    pytest.importorskip("tree_sitter_cpp")
    pytest.importorskip("semantiscan.analysis")
    from typer.testing import CliRunner

    from wairu.cli.main import app

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (workspace / "000_notes.cpp").write_text("// chessdawn::Position::make and Position::make_move\n")
    declaration = "int Position::make() const { return 17; }"
    source = workspace / "moves.cpp"
    source.write_text("namespace chessdawn {\n" + declaration + "\n"
                      "int Position::make_unchecked() const { return 9; }\n}\n")
    (workspace / ".gitignore").write_text("ignored.cpp\n")
    (workspace / "ignored.cpp").write_bytes(source.read_bytes())
    runner = CliRunner()

    def search(*args):
        result = runner.invoke(app, ["index", "search", *args])
        assert result.exit_code == 0, result.output
        return json.loads(result.output)

    receipt = tmp_path / "declaration.json"
    report = search("chessdawn::Position::make", "--receipt", str(receipt))
    assert report["strategy_selected"] == "cpp-symbol" and report["generation"] is None
    [hit] = report["results"]
    assert (hit["file_path"], hit["start_line"], hit["content"]) == ("moves.cpp", 2, declaration)
    assert hit["declaration"]["qualified_name"] == "chessdawn::Position::make"
    assert hit["next_read"]["expected_revision"] == hit["file_revision"]
    assert search("Position::make", "--path", "moves.cpp")["results"] == [hit]
    assert search("Position::make_move")["results"] == []
    assert search("::Position::make")["results"] == []
    assert search("Position::make", "--strategy", "lexical", "--path", "000_notes.cpp")["results"]
    verified = runner.invoke(app, ["index", "verify", str(receipt), "--checkout", str(workspace)])
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.output)["source_verified"]
    source.write_text("\n" + source.read_text())
    assert search("Position::make")["results"][0]["start_line"] == 3
    stale = runner.invoke(app, ["index", "verify", str(receipt), "--checkout", str(workspace)])
    assert stale.exit_code == 1 and json.loads(stale.output)["status"] == "source_mismatch"


async def test_default_search_finds_live_imports_and_rechecks_the_dependency_target(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from wairu.repl.code_search import search_workspace
    from wairu.tui.file_picker import DraftFiles

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    async def provider(*_args):
        pytest.fail("A dependency question must stay local by default")

    monkeypatch.setattr("wairu.sessions.code_index_job._client", provider)
    (tmp_path / "store.py").write_text("value = 1\n")
    (tmp_path / "service.py").write_text("from store import value\n")
    report = await search_workspace(SimpleNamespace(config_path=None), "what imports store?")
    assert report["status"] == "success" and report["strategy_requested"] == "local"
    assert report["strategy_selected"] == "dependency"
    [hit] = report["results"]
    assert hit["file_path"] == "service.py"
    files = DraftFiles(tmp_path, [tmp_path])
    assert "from store import value" in files.quote_search_hit(hit)
    (tmp_path / "store.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="Imported source changed since the search"):
        files.quote_search_hit(hit)


@pytest.mark.parametrize("indexed", [False, True])
def test_quote_checks_the_exact_live_or_indexed_span(tmp_path, indexed):
    pytest.importorskip("avui")
    from wairu.plugins.text_edits import byte_revision
    from wairu.tui.file_picker import DraftFiles

    source = tmp_path / "native.py"
    data = "# another line\r\nα😀 verified\r\n".encode()
    source.write_bytes(data)
    if indexed:
        excerpt = "# another line\nα😀 verified"
        locator = {"chunk_id": "fixture", "start_line": 1, "end_line": 2}
    else:
        excerpt = "verified"
        locator = {"content_offset": 3, "start_line": 2, "end_line": 2}
    hit = {
        "status": "current", "source_kind": "working_tree", "file_path": source.name,
        "file_revision": byte_revision(data), "excerpt_revision": byte_revision(excerpt.encode()), "content": excerpt,
        **locator,
    }
    files = DraftFiles(tmp_path, [tmp_path])
    quote = files.quote_search_hit(hit)
    assert f"\n{excerpt}\n" in quote
    if not indexed:
        assert "from column 3 to column 11 exclusive" in quote
    altered = excerpt.replace("verified", "modified")
    with pytest.raises(ValueError, match="does not match its source span"):
        files.quote_search_hit({**hit, "content": altered, "excerpt_revision": byte_revision(altered.encode())})


def test_avui_search_revalidates_the_excerpt_and_stages_it_without_sending(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.code_search_receipt import verify_code_search_receipt

    source = tmp_path / "native.py"
    source.write_text("reconcile_receipt = 'ORIGINAL-SEARCH-EVIDENCE'\n")
    submitted = tmp_path / "submitted.txt"
    saved = tmp_path / "search receipt.json"
    opened = tmp_path / "opened.json"
    editor = tmp_path / "code"
    editor.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\nfrom pathlib import Path\n"
        "Path('opened.json').write_text(json.dumps(sys.argv[1:]))\n"
    )
    editor.chmod(0o700)
    changed_at = None

    def change_and_select():
        nonlocal changed_at
        changed_at = datetime.now(UTC)
        source.write_text("reconcile_receipt = 'UPDATED-SEARCH-EVIDENCE'\n")
        return b"\x0f"

    def send_staged_draft():
        assert not submitted.exists()
        return b"\r"

    def verify_launch():
        assert json.loads(opened.read_text()) == ["--goto", f"{source}:1"]
        assert not submitted.exists()
        return b" "

    def reopen_receipt():
        digest = json.loads(saved.read_text())["sha256"]
        return f'/search --open-receipt "search receipt.json" --expect {digest}\r'.encode()

    command = b"/search --path native.py --strategy regex '^reconcile_.*'\r"
    env = {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color", "VISUAL": str(editor)}
    run_terminal_case([sys.executable, "-B", "-c", _SEARCH_TERMINAL], env, [
        (b"Enter sends", command),
        (b"ORIGINAL-SEARCH-EVIDENCE", change_and_select),
        (b"Source changed since the search", b"\x1bOR"),
        (b"Enter saves receipt", b"search receipt.json\r"),
        # AVUI can repaint just the changed suffix of the save status.
        (b"wairu index verify", b"\x1bOR"),
        (b"Enter saves receipt", b"search receipt.json\r"),
        (b"Receipt path already exists", b"\x1b"),
        (b"Enter inspect", b"\x1b"),
        (b"Enter sends", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(30, 116), line_input=False)
    run_terminal_case([sys.executable, "-B", "-c", _SEARCH_TERMINAL], env, [
        (b"Enter sends", reopen_receipt),
        (b"1 historical", b" "),
        (b"Historical hit", b"\x1b"),
        (b"Enter sends", command),
        (b"UPDATED-SEARCH-EVIDENCE", b"\x0f"),
        (b"Opened native.py at line 1", verify_launch),
        (b"Added to draft (1)", b"\x1b"),
        (b"Search excerpt added to draft", send_staged_draft),
        (b"Fixture accepted the staged prompt", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(30, 116), line_input=False)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    prompt = submitted.read_text()
    assert f'Search excerpt from "native.py" lines 1-1 (sha256:{digest})' in prompt
    assert "reconcile_receipt = 'UPDATED-SEARCH-EVIDENCE'" in prompt
    assert "ORIGINAL-SEARCH-EVIDENCE" not in prompt
    receipt = verify_code_search_receipt(saved, source_root=tmp_path)
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600 and receipt["receipt_verified"]
    assert receipt["source_checks"] == [{"rank": 1, "path": "native.py", "status": "stale"}]
    assert receipt["hits"][0]["excerpt"] == "reconcile_receipt = 'ORIGINAL-SEARCH-EVIDENCE'"
    assert datetime.fromisoformat(receipt["search"]["observed_at"]) <= changed_at


def test_avui_search_panel_keeps_the_prompt_and_adds_multiple_verified_excerpts(tmp_path):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    files = {
        "native.py": "reconcile_receipt = 'FIRST-SEARCH-EVIDENCE'\n",
        "revision.py": "validate_revision = 'SECOND-SEARCH-EVIDENCE'\n",
    }
    for name, code in files.items():
        (tmp_path / name).write_text(code)
    draft = "Compare these checks before proposing any changes."
    submitted = tmp_path / "submitted.txt"

    def send_staged_draft():
        assert not submitted.exists()
        return b"\r"

    run_terminal_case([sys.executable, "-B", "-c", _SEARCH_TERMINAL],
                      {**os.environ, "HOME": str(tmp_path), "TERM": "xterm-256color"}, [
        (b"Enter sends", b"/search\r"),
        (b"Search workspace code", b"\x1b"),
        (b"Enter sends", draft.encode() + b"\x06"),
        (b"Search workspace code", b"reconcile_receipt\r"),
        (b"FIRST-SEARCH-EVIDENCE", b" "),
        (b"Added to draft (1)", b" "),
        (b"Excerpt already added", b"\x06\x01validate_revision\r"),
        (b"SECOND-SEARCH-EVIDENCE", b" "),
        (b"Added to draft (2)", b"\x1b"),
        (b"Search excerpt added to draft", send_staged_draft),
        (b"Fixture accepted the staged prompt", b"/quit\r"),
    ], cwd=tmp_path, dimensions=(30, 116), line_input=False)

    prompt = submitted.read_text()
    assert prompt.startswith(draft + "\n\n")
    for name, code in files.items():
        digest = hashlib.sha256(code.encode()).hexdigest()
        assert prompt.count(f'Search excerpt from "{name}" lines 1-1 (sha256:{digest})') == 1
        assert code in prompt


async def test_avui_search_pins_a_retained_keyword_generation_until_scope_changes(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("semantiscan.retrieval.keyword_snapshot")
    import asyncio

    from avui.backend import HeadlessBackend, HeadlessConfig
    from avui.core import Size
    from avui.runtime import EventEmitter, VirtualClock

    from tests.unit.test_avui_app import ReviewSession, wait_for
    from wairu.repl.code_search import search_workspace
    from wairu.sessions.code_index_job import prepare_index_request, run_index_build
    from wairu.sessions.code_search_receipt import verify_code_search_receipt
    from wairu.tui.avui_app import WairuAvui
    from wairu.tui.file_picker import DraftFiles

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "old.py").write_text("# checkout payment revision stable evidence\n")
    request = prepare_index_request(None, keyword_only=True)
    older = await run_index_build(request)
    (tmp_path / "new.py").write_text("# checkout payment revision new evidence\n")
    newer = await run_index_build(request)
    assert older["status"] == newer["status"] == "success"

    backend = HeadlessBackend(HeadlessConfig(Size(110, 28)))
    host = WairuAvui(ReviewSession(), backend)
    run = asyncio.create_task(host.run())
    emitter = EventEmitter(lambda: 1, VirtualClock(), "code-search-test")

    def key(chord):
        backend.push_event(emitter.emit("input.key.pressed", {"key": chord, "repeat": False}))

    try:
        await wait_for(lambda: host.composer.mounted)
        host.composer.set_text("Check this evidence.")
        key("Ctrl+F")
        await wait_for(lambda: host.code_search is not None)
        view = host.code_search
        await wait_for(lambda: view.tree.focused_widget is view.query)
        key("F2")
        await wait_for(lambda: view.index_choices is not None and view.pending is None)
        assert [scope[1] for _, scope in view.index_choices[1:]] == [newer["generation"], older["generation"]]
        key("Down")
        key("Down")
        key("Enter")
        await wait_for(lambda: view.keyword_scope == ("default", older["generation"]))
        for query in ("checkout payment", "revision evidence"):
            key("Ctrl+F")
            await wait_for(lambda: view.tree.focused_widget is view.query)
            view.query.set_value(query)
            key("Enter")
            await wait_for(lambda: view.report and view.report["query"] == query)
            assert view.report["generation"] == older["generation"]
            assert [hit["file_path"] for hit in view.hits] == ["old.py"]
        key("F3")
        await wait_for(lambda: view.receipt_query is not None)
        view.query.set_value("retained.json")
        key("Enter")
        await wait_for(lambda: view.receipt_query is None and view.pending is None)
        receipt = verify_code_search_receipt(tmp_path / "retained.json", source_root=tmp_path)
        assert receipt["scope"]["generation"] == older["generation"] and receipt["source_verified"]
        assert view.query.value == "revision evidence"
        backend.push_event(emitter.emit("input.text", {"text": " "}))
        await wait_for(lambda: len(view.added) == 1)
        key("F2")
        await wait_for(lambda: view.index_choices is not None and view.pending is None)
        key("Home")
        key("Enter")
        await wait_for(lambda: view.keyword_scope is None)
        view.query.set_value("checkout payment")
        key("Enter")
        await wait_for(lambda: view.report and view.report["generation"] == newer["generation"])
        assert {hit["file_path"] for hit in view.hits} == {"new.py", "old.py"}
        key("Esc")
        await wait_for(lambda: host.code_search is None)
        assert host.composer.value.startswith('Check this evidence.\n\nSearch excerpt from "old.py"')
        digest = receipt["sha256"]
        assert (await search_workspace(host.session, "--open-receipt retained.json"))["results"][0]["status"] == "unchecked"
        restricted = DraftFiles(tmp_path, (tmp_path / "another-directory",))
        refused = await search_workspace(host.session, "--open-receipt retained.json", verify_source=restricted.verify_search_hit)
        assert refused["results"][0]["status"] == "historical"
        host._open_code_search(f"--open-receipt retained.json --expect {digest}")
        reopened = host.code_search
        await wait_for(lambda: reopened.report and reopened.pending is None)
        assert reopened.report["expected_digest_matched"] and reopened.observation is None
        assert reopened.hits[0]["status"] == "current"
        source = tmp_path / "old.py"
        original = source.read_bytes()
        source.write_bytes(original + b"# changed after opening the receipt\n")
        backend.push_event(emitter.emit("input.text", {"text": " "}))
        await wait_for(lambda: "Source changed since the search" in reopened.status.text)
        assert not reopened.added
        source.write_bytes(original)
        backend.push_event(emitter.emit("input.text", {"text": " "}))
        await wait_for(lambda: len(reopened.added) == 1)
        assert f"receipt {digest} · hit #1" in host.composer.value
    finally:
        host.app.stop(reason="test complete")
        await run
