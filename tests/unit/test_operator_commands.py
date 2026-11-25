"""Completion, focused help and the credential input boundary."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory

from wairu.repl.command_input import OperatorHistory, SlashCompleter
from wairu.repl.commands import CommandSpec, REPLCommandHandler


async def test_registry_drives_help_and_alias_completion(capsys):
    handler = REPLCommandHandler(None)
    handler.registry.register(CommandSpec("example", lambda args: True, ("ext",), "Example", "test"))
    completer = SlashCompleter(handler.registry)
    assert [entry.text for entry in completer.get_completions(Document("/ex", 3), None)] == [
        "/example", "/exit", "/export", "/export-md", "/ext",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/usage l", 8), None)] == ["/usage last"]
    assert [entry.text for entry in completer.get_completions(Document("/skills p"), None)] == [
        "/skills packs", "/skills publish",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/council po"), None)] == [
        "/council poll", "/council polls",
    ]
    assert not list(completer.get_completions(Document("/usage l", 4), None))
    assert [entry.text for entry in completer.get_completions(Document("/model default sa"), None)] == [
        "/model default save",
    ]
    assert not list(completer.get_completions(Document("/auth add fixture-key"), None))
    names = [line.split("[cyan]/", 1)[1].split(",", 1)[0].split("[/cyan]", 1)[0]
             for line in handler._format_help().splitlines() if line.startswith("[cyan]/")]
    assert names == sorted(names)
    assert await handler.handle("/help /models")
    output = capsys.readouterr().out
    assert "INSTANCE:MODEL" in output and "/models" in output
    assert await handler.handle("/mode")
    assert "Matches /model" in capsys.readouterr().out


async def test_malformed_credential_command_never_reaches_the_auth_handler(capsys, monkeypatch):
    from wairu import credentials

    async def handle(*args):
        raise AssertionError("Malformed input should have been rejected")

    monkeypatch.setattr(credentials, "handle_credentials", handle)
    handler = REPLCommandHandler(SimpleNamespace())
    marker = "fixture-accidental-key"
    assert await handler.handle("/auth add openai " + marker)
    assert await handler.handle("/login openai " + marker)
    assert await handler.handle("//logout openai " + marker)
    printed = capsys.readouterr().out
    assert "hidden prompt" in printed and marker not in printed


def test_file_history_ignores_potential_secret_input(tmp_path):
    path = tmp_path / "history"
    FileHistory(str(path)).append_string("/login openai old-unsafe-entry")
    history = OperatorHistory(str(path))
    history.append_string("Review the tests")
    history.append_string("  /LoGin openai accidental-entry")
    history.append_string('/providers "add" lab https://example.org/v1?key=accidental-entry model')
    history.append_string("/btw private side question")
    history.append_string("/auth list")
    assert "accidental-entry" not in path.read_text()
    assert list(history.load_history_strings()) == ["Review the tests"]


async def test_new_saves_old_session_and_keeps_pending_turn_address(tmp_path, monkeypatch, capsys):
    from wairu.repl.session import REPLSession

    monkeypatch.setenv("HOME", str(tmp_path))
    session = REPLSession(provider="deepseek", model="test-model", record_turns=True)
    session._pending_recorded_turn = AsyncMock(return_value="pending-turn-id")
    session._session_dir.mkdir(parents=True)

    assert not await REPLCommandHandler(session).handle("/new")
    assert session.fresh_conversation.provider == "deepseek"
    assert session.fresh_conversation.previous_session == session.session_id
    assert session.fresh_conversation.pending_turn == "pending-turn-id"
    assert (session._session_dir / f"{session.session_id}.json").is_file()
    assert "Pending turn pending-turn-id remains" in capsys.readouterr().out

    session.fresh_conversation = None
    session._save_session = AsyncMock(return_value=False)
    assert await REPLCommandHandler(session).handle("/new")
    assert session.fresh_conversation is None
    assert "still open" in capsys.readouterr().out


async def test_markdown_export_skips_internal_rows_and_will_not_overwrite(tmp_path, capsys):
    export_path = tmp_path / "case notes.md"
    session = SimpleNamespace(session_id="first", get_transcript=lambda: [
        {"role": "system", "content": "private assembly"},
        {"role": "user", "content": "Was that safe?"},
        {"role": "tool", "content": "private tool result"},
        {"role": "user", "kind": "steering", "content": "Focus on the final change."},
        {"role": "assistant", "content": "The final change was **reviewed**."},
    ])
    handler = REPLCommandHandler(session)
    assert await handler.handle(f'/export "{export_path}"')
    saved = export_path.read_text()
    assert "## User steering" in saved and "**reviewed**" in saved
    assert "private" not in saved
    assert await handler.handle(f'/export "{export_path}"')
    assert export_path.read_text() == saved
    assert "already exists" in capsys.readouterr().out


async def test_compact_keeps_preview_and_commit_options_distinct(capsys):
    compact = AsyncMock(return_value={
        "proposal": "a" * 64, "estimate": {"source_tokens": 300, "handoff_tokens": 40},
        "source_ids": ["one", "two"], "retained_messages": 9, "text": "An extract.",
    })
    handler = REPLCommandHandler(SimpleNamespace(compact_history=compact))
    assert await handler.handle('/compact --commit ""')
    assert await handler.handle("/compact --keep-recent 0")
    assert await handler.handle("/compact --preview --commit " + "a" * 64)
    compact.assert_not_awaited()
    assert await handler.handle("/compact --preview --keep-recent 9")
    compact.assert_awaited_once_with(keep_recent=9, preview=True, commit=None, summarize=False,
                                     focus=None, offload_images=False)
    assert "300 → 40" in capsys.readouterr().out


async def test_compact_focus_preserves_plain_text_and_renders_declined_draft(capsys):
    compact = AsyncMock(return_value={
        "proposal": None, "estimate": {"source_tokens": 30, "handoff_tokens": 42},
        "summary": {"outcome": "no_additional_reduction", "projection": None},
    })
    handler = REPLCommandHandler(SimpleNamespace(compact_history=compact))
    focus = "Keep the reviewer's decision about café storage."
    assert await handler.handle(f"/compact {focus}")
    assert compact.await_args.kwargs["focus"] == focus
    report = capsys.readouterr().out
    assert "Handoff declined" in report and "no additional reduction" in report
    assert "/compact --commit" not in report

    compact.reset_mock()
    assert await handler.handle('/compact --focus "   "')
    assert await handler.handle('/compact --focus "' + "é" * 1_025 + '"')
    assert await handler.handle('/compact --focus "Check the result" --commit ' + "a" * 64)
    compact.assert_not_awaited()
    assert "2,048 UTF-8 bytes" in capsys.readouterr().out
