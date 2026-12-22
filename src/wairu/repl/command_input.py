"""Local slash completion and input handling for interactive terminals."""

import shlex
from io import StringIO

from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory

from wairu.credentials import CredentialError, parse_auth_arguments

CREDENTIAL_COMMANDS = frozenset({"auth", "login", "logout"})
PRIVATE_HISTORY_COMMANDS = CREDENTIAL_COMMANDS | {"btw", "dictate", "draft", "side"}

DRAFT_PARK_PREFIX = "/draft save -\n"


def split_path_argument(arguments):
    """Read a shell-quoted path while leaving subsequent prompt prose intact."""
    stream = StringIO(arguments)
    lexer = shlex.shlex(stream, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return lexer.get_token(), stream.read().strip()


def command_token(line: str) -> str:
    parts = line.lstrip().split(maxsplit=1)
    return parts[0].lstrip("/").lower() if parts and parts[0].startswith("/") else ""


def _provider_key_action(line: str) -> str:
    parts = line.split(maxsplit=1)
    if len(parts) != 2:
        return ""
    try:
        action = shlex.shlex(parts[1], posix=True)
        action.whitespace_split = True
        return (action.get_token() or "").casefold()
    except ValueError:
        text = parts[1].lstrip("\"'").casefold()
        return next((action for action in ("add", "edit", "credentials") if text.startswith(action)), "")


def is_credential_command(line: str) -> bool:
    token = command_token(line)
    return token in CREDENTIAL_COMMANDS or (
        token in {"provider", "providers"} and _provider_key_action(line) in {"add", "credentials", "edit"}
    )


def credential_command_has_extra_input(line: str) -> bool:
    """Recognize malformed credential lines without copying any input into errors."""
    token = command_token(line)
    if token == "auth":
        parts = line.split(maxsplit=1)
        try:
            parse_auth_arguments(parts[1] if len(parts) == 2 else "")
        except CredentialError:
            return True
        return False
    if token in {"provider", "providers"} and _provider_key_action(line) == "credentials":
        try:
            return len(shlex.split(line)) > 3
        except ValueError:
            return True
    return token in CREDENTIAL_COMMANDS and len(line.split()) > 2


class OperatorHistory(FileHistory):
    def append_string(self, string):
        if command_token(string) not in PRIVATE_HISTORY_COMMANDS and not is_credential_command(string):
            super().append_string(string)

    def load_history_strings(self):
        return (line for line in super().load_history_strings()
                if command_token(line) not in PRIVATE_HISTORY_COMMANDS and not is_credential_command(line))


def slash_completion_prefix(draft: str, cursor: int) -> str | None:
    """Complete at a token boundary while leaving later arguments in place."""
    before = draft[:cursor]
    if (not before.lstrip().startswith("/") or "\n" in draft or "\r" in draft
            or (cursor < len(draft) and not draft[cursor].isspace())):
        return None
    return before


class SlashCompleter(Completer):
    def __init__(self, registry):
        self.registry = registry

    def get_completions(self, document, complete_event):
        prefix = slash_completion_prefix(document.text, document.cursor_position)
        if prefix is None:
            return
        for text, summary in self.registry.complete(prefix):
            yield Completion(text, start_position=-len(prefix), display=text.rstrip(), display_meta=summary)
