"""Manage operator-selected OpenAI-compatible endpoints in the active TOML profile."""

from __future__ import annotations

import argparse
import asyncio
import re
import sqlite3
import tomllib
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from wairu.config import get_user_config_path
from wairu.config.profile_write import update_profile
from wairu.credentials import CredentialError, _origin, configured_openrouter_endpoint
from wairu.repl.model_catalog import MODEL_ID

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PROVIDER_ACTIONS = {"add", "changes", "check", "credentials", "default", "edit", "list", "pick", "refresh", "remove"}
PROVIDER_PROTOCOLS = {"openai-chat": "OpenAI Chat Completions", "openai-responses": "OpenAI Responses"}
_ADD_USAGE = ("Use /provider add NAME BASE_URL MODEL [--protocol openai-chat|openai-responses] "
              "[--key-env VARIABLE | --no-key] [--context TOKENS].")
_EDIT_USAGE = ("Use /provider edit NAME [--url BASE_URL] [--model MODEL] "
               "[--protocol openai-chat|openai-responses] [--key-env VARIABLE | --prompt-key | --no-key] "
               "[--context TOKENS | --clear-context] [--apply].")
_REMOVE_USAGE = "Use /provider remove NAME [--apply]."


@dataclass(frozen=True)
class ProviderSetup:
    name: str
    url: str
    model: str
    env: str = ""
    requires_key: bool = True
    context: int | None = None
    protocol: str = "openai-chat"

    def settings(self) -> dict[str, str | int]:
        settings: dict[str, str | int] = {
            "type": "vllm", "transport": "httpx", "base_url": self.url, "default_model": self.model,
            "api_key_env_var": self.env, "wairu_auth": "key" if self.requires_key else "none",
            "responses_api": "always" if self.protocol == "openai-responses" else "never",
        }
        if self.context is not None:
            settings["fallback_context_length"] = self.context
        return settings


class _SetupParser(argparse.ArgumentParser):
    def __init__(self, usage):
        super().__init__(add_help=False, allow_abbrev=False)
        self.usage = usage

    def error(self, message):
        raise ValueError(self.usage)


def _provider_name(value: str) -> str:
    name = value.lower()
    if not _NAME.fullmatch(name):
        raise ValueError("Use a provider name with letters, digits, hyphens or underscores.")
    return name


def _new_provider_name(value: str) -> str:
    name = _provider_name(value)
    if name in _PROVIDER_ACTIONS:
        raise ValueError("Choose a name that is different from a /provider action.")
    return name


def _base_url(value: str) -> str:
    try:
        _origin(value)
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    return value.rstrip("/")


def _chat_model(value: str) -> str:
    if not MODEL_ID.fullmatch(value) or not value.isprintable() or value.startswith("-"):
        raise ValueError("Enter the provider's exact chat model ID.")
    return value


def _key_env(value: str) -> str:
    if value and not _ENV.fullmatch(value):
        raise ValueError("Enter an environment variable name.")
    return value


def _context_length(value: str | int | None) -> int | None:
    if value is None or value == "":
        return None
    try:
        tokens = int(value)
    except ValueError:
        tokens = 0
    if tokens <= 0:
        raise ValueError("Enter a positive token count.")
    return tokens


def _guided_auth(value: str) -> tuple[bool, str]:
    return (False, "") if value == "-" else (True, _key_env(value))


def _protocol(value: str) -> str:
    if not value:
        return "openai-chat"
    if value not in PROVIDER_PROTOCOLS:
        raise ValueError("Choose openai-chat or openai-responses.")
    return value


GUIDED_FIELDS = (
    ("Provider name", "Use letters, digits, hyphens or underscores.", _new_provider_name, ()),
    ("API protocol", "Use openai-chat (default) or openai-responses.", _protocol,
     tuple((label, value) for value, label in PROVIDER_PROTOCOLS.items())),
    ("Base URL", "Include the API path, such as /v1.", _base_url, ()),
    ("Default chat model", "Use the provider's exact model ID.", _chat_model, ()),
    ("Credential source", "Enter a variable name, - for no key, or leave blank for hidden key entry.", _guided_auth,
     (("Enter key in a hidden prompt", ""), ("No key required", "-"))),
    ("Context window", "Enter a token count or leave blank to use the adapter default.", _context_length,
     (("Use adapter default", ""),)),
)


def guided_setup(values) -> ProviderSetup:
    name, protocol, url, model, (requires_key, env), context = values
    return ProviderSetup(name, url, model, env, requires_key=requires_key, context=context, protocol=protocol)


def describe_provider_setup(setup: ProviderSetup) -> str:
    key = setup.env or ("hidden key entry" if setup.requires_key else "no key")
    return f"{setup.name}:{setup.model} · {PROVIDER_PROTOCOLS[setup.protocol]} · {setup.url} · {key}"


async def prompt_provider_setup() -> ProviderSetup | None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import DummyHistory
    from prompt_toolkit.validation import ValidationError, Validator

    class FieldValidator(Validator):
        def __init__(self, read):
            self.read = read

        def validate(self, document):
            try:
                self.read(document.text.strip())
            except ValueError as exc:
                raise ValidationError(message=str(exc), cursor_position=len(document.text)) from None

    prompt = PromptSession(history=DummyHistory(), validate_while_typing=False)
    values = []
    try:
        for label, hint, read, _ in GUIDED_FIELDS:
            value = await prompt.prompt_async(f"{label} · {hint}\n> ", validator=FieldValidator(read))
            values.append(read(value.strip()))
        setup = guided_setup(values)
        prompt.validator = None
        answer = await prompt.prompt_async(f"{describe_provider_setup(setup)}\nSave and select? [y/N] ")
        return setup if answer.strip().casefold() in {"y", "yes"} else None
    except (EOFError, KeyboardInterrupt):
        return None


def parse_provider_setup(parts) -> ProviderSetup:
    parser = _SetupParser(_ADD_USAGE)
    for field in ("name", "url", "model"):
        parser.add_argument(field)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--key-env", default="")
    auth.add_argument("--no-key", action="store_true")
    parser.add_argument("--context", type=int)
    parser.add_argument("--protocol", choices=PROVIDER_PROTOCOLS, default="openai-chat")
    options = parser.parse_args(parts)
    return ProviderSetup(
        _new_provider_name(options.name), _base_url(options.url), _chat_model(options.model),
        _key_env(options.key_env), requires_key=not options.no_key, context=_context_length(options.context),
        protocol=options.protocol,
    )


def parse_provider_edit(parts) -> tuple[str, dict[str, str | int | None], bool]:
    parser = _SetupParser(_EDIT_USAGE)
    parser.add_argument("name")
    parser.add_argument("--url", type=_base_url)
    parser.add_argument("--model", type=_chat_model)
    parser.add_argument("--protocol", choices=PROVIDER_PROTOCOLS)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--key-env", type=_key_env)
    auth.add_argument("--prompt-key", action="store_true")
    auth.add_argument("--no-key", action="store_true")
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--context", type=int)
    context.add_argument("--clear-context", action="store_true")
    parser.add_argument("--apply", action="store_true")
    options = parser.parse_args(parts)
    changes: dict[str, str | int | None] = {}
    if options.url is not None:
        changes["base_url"] = options.url
    if options.model is not None:
        changes["default_model"] = options.model
    if options.protocol is not None:
        changes["responses_api"] = "always" if options.protocol == "openai-responses" else "never"
    if options.key_env is not None or options.prompt_key or options.no_key:
        if options.key_env == "":
            raise ValueError("Enter an environment variable name, or use --prompt-key.")
        changes.update(api_key_env_var=options.key_env or "", wairu_auth="none" if options.no_key else "key")
    if options.context is not None or options.clear_context:
        changes["fallback_context_length"] = _context_length(options.context)
    if not changes:
        raise ValueError(_EDIT_USAGE)
    return _provider_name(options.name), changes, options.apply


def _update_table(original, name, changes, *, edit=False):
    import tomlkit
    from tomlkit.items import InlineTable

    try:
        text = original.decode("utf-8")
        before = tomllib.loads(text)
        document = tomlkit.parse(text)
        if "providers" not in document:
            document.add("providers", tomlkit.table(is_super_table=True))
        providers = document["providers"]
        if not isinstance(providers, MutableMapping):
            raise ValueError
        if changes is None:
            del providers[name]
            if not providers:
                del document["providers"]
        elif edit:
            table = providers[name]
            for key, value in changes.items():
                if value is None:
                    table.pop(key, None)
                else:
                    table[key] = value
        else:
            table = tomlkit.inline_table() if isinstance(providers, InlineTable) else tomlkit.table()
            table.update(changes)
            providers[name] = table
        updated = document.as_string()
        previous = before.pop("providers", {})
        if changes is None:
            del previous[name]
        else:
            previous[name] = {key: value for key, value in {**previous.get(name, {}), **changes}.items()
                              if value is not None}
        if previous:
            before["providers"] = previous
        if tomllib.loads(updated) != before:
            raise ValueError
    except (ValueError, TypeError, tomlkit.exceptions.TOMLKitError):
        raise ValueError("Could not update this provider while preserving the existing TOML profile.") from None
    return updated.encode("utf-8")


def _provider_tables(logical, original):
    from llmcore.api import LLMCore

    try:
        existing = tomllib.loads(original.decode()).get("providers", {})
        effective = LLMCore.load_config(str(logical) if logical.is_file() else None).get("providers", {})
    except (OSError, ValueError, TypeError):
        raise ValueError("Could not read the active TOML config profile.") from None
    if not isinstance(existing, Mapping) or not isinstance(effective, Mapping):
        raise ValueError("Expected a providers table in the TOML config profile.")
    return existing, effective


def _write_profile(config_path, transform):
    logical = Path(config_path) if config_path is not None else get_user_config_path()
    if logical.suffix.lower() != ".toml":
        raise ValueError("Choose a .toml config profile to configure a provider.")
    return update_profile(
        logical, transform, changed_message="The config profile changed during provider setup. Run the command again.",
    )


def _write_new_provider(config_path, name, settings, occupied):
    from llmcore.providers.manager import PROVIDER_MAP

    def add(logical, original):
        existing, effective = _provider_tables(logical, original)
        if name in {instance.casefold() for instance in (*occupied, *existing, *effective, *PROVIDER_MAP)}:
            raise ValueError("That provider name already exists. Choose a new name.")
        return _update_table(original, name, settings)

    return _write_profile(config_path, add)


def _write_provider(config_path, setup, occupied):
    settings = setup.settings()
    return _write_new_provider(config_path, setup.name, settings, occupied), settings


async def save_openrouter_endpoint(config_path, name, model, endpoint, *, key_env="OPENROUTER_API_KEY", session=None):
    """Create a named Chat Completions provider from an unambiguous public endpoint."""
    from wairu.repl.model_endpoints import openrouter_model_endpoints

    name = _new_provider_name(name)
    key_env = _key_env(key_env)
    if not key_env:
        raise ValueError("Enter the name of the key environment variable.")
    report = await openrouter_model_endpoints(model)
    tag = endpoint.casefold()
    matches = [row for row in report["endpoints"]
               if row["tag"].casefold() == tag or row["tag"].casefold().startswith(tag + "/")]
    if len(matches) != 1 or matches[0]["tag"] != endpoint:
        raise ValueError("Choose a tag that selects one exact OpenRouter endpoint from the model catalog.")
    settings = {
        "type": "openrouter", "base_url": "https://openrouter.ai/api/v1",
        "backend": "openai", "responses_api": "never", "api_key_env_var": key_env,
        "default_model": report["model"], "guarded_endpoint": endpoint,
        "provider_preferences": {"only": [endpoint], "allow_fallbacks": False, "require_parameters": True},
    }
    profile = await _add_provider_settings(config_path, name, settings, session)
    return f"Added {name}:{report['model']} · {matches[0]['provider_name']} · {endpoint} · {profile}"


async def openrouter_endpoint_command(session, args):
    parser = _SetupParser("Use /model endpoint-profile NAME AUTHOR/MODEL --endpoint TAG [--key-env VARIABLE].")
    parser.add_argument("name")
    parser.add_argument("model")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--key-env", default="OPENROUTER_API_KEY")
    options = parser.parse_args(args)
    return await save_openrouter_endpoint(
        session.config_path, options.name, options.model, options.endpoint, key_env=options.key_env, session=session,
    )


def _edit_provider(config_path, name, changes):
    def edit(logical, original):
        existing, effective = _provider_tables(logical, original)
        saved = _managed_gateway(existing, name)
        current = effective.get(name, saved)
        if not isinstance(current, Mapping):
            raise ValueError("Could not read this gateway's effective settings.")
        changed_url = "base_url" in changes and changes["base_url"] != current.get("base_url")
        if (changed_url or "wairu_auth" in changes) and current.get("api_key"):
            raise ValueError("Remove the inline API key from the profile before changing this gateway's URL or key source.")
        if changed_url and current.get("api_key_env_var") and "wairu_auth" not in changes:
            raise ValueError("Choose the new endpoint's key source with --key-env, --prompt-key or --no-key.")
        return _update_table(original, name, changes, edit=True)

    return _write_profile(config_path, edit)


def _managed_gateway(existing, name):
    saved = existing.get(name)
    if (not isinstance(saved, Mapping) or saved.get("type") != "vllm"
            or saved.get("transport") != "httpx" or saved.get("wairu_auth") not in ("key", "none")):
        raise ValueError("Choose a gateway created with /provider add in this TOML profile.")
    return saved


def _remove_provider(config_path, name):
    from llmcore.providers.manager import PROVIDER_MAP

    def remove(logical, original):
        existing, _ = _provider_tables(logical, original)
        if name in PROVIDER_MAP:
            raise ValueError("Choose a gateway created with /provider add or a named OpenRouter endpoint profile.")
        settings = existing.get(name)
        if not isinstance(settings, Mapping) or not configured_openrouter_endpoint(settings):
            _managed_gateway(existing, name)
        return _update_table(original, name, None)

    return _write_profile(config_path, remove)


async def edit_provider(session, parts: Sequence[str]) -> tuple[str, bool]:
    name, changes, apply = parse_provider_edit(parts)
    return await _change_provider_profile(session, name, "Updated", _edit_provider, changes, apply=apply)


async def remove_provider(session, parts: Sequence[str]) -> tuple[str, bool]:
    parser = _SetupParser(_REMOVE_USAGE)
    parser.add_argument("name")
    parser.add_argument("--apply", action="store_true")
    options = parser.parse_args(parts)
    name = _provider_name(options.name)
    if name == session.provider:
        raise ValueError("Select another provider with /provider before removing the active gateway.")
    return await _change_provider_profile(session, name, "Removed", _remove_provider, apply=options.apply)


async def _change_provider_profile(session, name, action, change, *args, apply):
    if apply:
        try:
            await session.check_profile_reload()
        except (OSError, sqlite3.Error):
            raise ValueError("Could not check whether this conversation can reload.") from None
    task = asyncio.create_task(asyncio.to_thread(change, session.config_path, name, *args))
    try:
        profile = await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(OSError, ImportError, ValueError):
            await task
        raise
    except (OSError, ImportError):
        raise ValueError("Could not write the active TOML config profile.") from None
    result = f"{action} provider {name} in {profile}."
    if not apply:
        return result + "\nUse /reload to apply the settings in this conversation.", False
    try:
        await session.start_fresh_conversation(reloading=True)
    except ValueError as exc:
        return f"{result}\n{exc}", False
    except (OSError, sqlite3.Error):
        return result + "\nCould not reopen the conversation.\nUse /reload to retry.", False
    return result, True


async def add_provider(session, source: ProviderSetup | Sequence[str]) -> str:
    setup = source if isinstance(source, ProviderSetup) else parse_provider_setup(source)
    profile = await _add_provider_settings(session.config_path, setup.name, setup.settings(), session)
    result = f"Added provider {setup.name} in {profile}."
    if not setup.requires_key:
        return result + f" Select it with /provider {setup.name}."
    if setup.env:
        return result + f" It accepts {setup.env} or a key saved with /auth add {setup.name}."
    return result + f" Save its key with /auth add {setup.name}, or select it to open hidden key setup."


async def _add_provider_settings(config_path, name, settings, session):
    client = getattr(session, "_llmcore", None)
    config = getattr(client, "config", None)
    providers = config.get("providers") if isinstance(config, MutableMapping) else None
    occupied = list(providers) if isinstance(providers, Mapping) else []
    if client is not None:
        occupied.extend(client.get_available_providers())

    async def save():
        saved = await asyncio.to_thread(_write_new_provider, config_path, name, settings, occupied)
        if isinstance(providers, MutableMapping):
            providers.setdefault(name, settings)
        if (completion := getattr(session, "_completion_providers", None)) is not None:
            completion[name] = {key: settings[key] for key in ("type", "default_model")}
        return saved

    task = asyncio.create_task(save())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(OSError, ImportError, ValueError):
            await task
        raise
    except (OSError, ImportError):
        raise ValueError("Could not write the active TOML config profile.") from None
