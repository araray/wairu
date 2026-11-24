"""Local slash completion and input handling for interactive terminals."""

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory

CREDENTIAL_COMMANDS = frozenset({"auth", "login", "logout"})


def command_token(line: str) -> str:
    parts = line.lstrip().split(maxsplit=1)
    return parts[0].lstrip("/").lower() if parts and parts[0].startswith("/") else ""


def is_credential_command(line: str) -> bool:
    return command_token(line) in CREDENTIAL_COMMANDS


def credential_command_has_extra_input(line: str) -> bool:
    """Recognize malformed credential lines without copying any input into errors."""
    parts = line.split()
    token = command_token(line)
    if token == "auth":
        args = parts[1:]
        return not (not args or args == ["list"] or (
            len(args) == 2 and args[0] in {"add", "remove"}
        ))
    return token in CREDENTIAL_COMMANDS and len(parts) > 2


class OperatorHistory(FileHistory):
    def append_string(self, string):
        if not is_credential_command(string):
            super().append_string(string)

    def load_history_strings(self):
        return (line for line in super().load_history_strings() if not is_credential_command(line))


class SlashCompleter(Completer):
    def __init__(self, registry):
        self.registry = registry

    def get_completions(self, document, complete_event):
        if document.text_after_cursor:
            return
        prefix = document.text_before_cursor
        for text, summary in self.registry.complete(prefix):
            yield Completion(text, start_position=-len(prefix), display=text.rstrip(), display_meta=summary)
