"""Completion, focused help and the credential input boundary."""

from types import SimpleNamespace

from prompt_toolkit.document import Document
from prompt_toolkit.history import FileHistory

from wairu.repl.command_input import OperatorHistory, SlashCompleter
from wairu.repl.commands import CommandSpec, REPLCommandHandler


async def test_registry_drives_help_and_alias_completion(capsys):
    handler = REPLCommandHandler(None)
    handler.registry.register(CommandSpec("example", lambda args: True, ("ext",), "Example", "test"))
    completer = SlashCompleter(handler.registry)
    assert [entry.text for entry in completer.get_completions(Document("/ex", 3), None)] == [
        "/example", "/exit", "/ext",
    ]
    assert [entry.text for entry in completer.get_completions(Document("/usage l", 8), None)] == ["/usage last"]
    assert not list(completer.get_completions(Document("/usage l", 4), None))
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
    history.append_string("/auth list")
    assert "accidental-entry" not in path.read_text()
    assert list(history.load_history_strings()) == ["Review the tests"]
