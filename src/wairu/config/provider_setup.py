"""Add operator-selected OpenAI-compatible endpoints to the active TOML profile."""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import stat
import tomllib
from collections.abc import Mapping, MutableMapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from wairu.config import get_user_config_path
from wairu.credentials import CredentialError, _origin
from wairu.repl.model_catalog import MODEL_ID

_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_ENV = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ADD_USAGE = "Use /provider add NAME BASE_URL MODEL [--key-env VARIABLE | --no-key] [--context TOKENS]."


@dataclass(frozen=True)
class ProviderSetup:
    name: str
    url: str
    model: str
    env: str = ""
    requires_key: bool = True
    context: int | None = None

    def settings(self) -> dict[str, str | int]:
        settings: dict[str, str | int] = {
            "type": "vllm", "transport": "httpx", "base_url": self.url, "default_model": self.model,
            "api_key_env_var": self.env, "wairu_auth": "key" if self.requires_key else "none",
        }
        if self.context is not None:
            settings["fallback_context_length"] = self.context
        return settings


class _SetupParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(_ADD_USAGE)


def parse_provider_setup(parts) -> ProviderSetup:
    parser = _SetupParser(add_help=False, allow_abbrev=False)
    for field in ("name", "url", "model"):
        parser.add_argument(field)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--key-env", default="")
    auth.add_argument("--no-key", action="store_true")
    parser.add_argument("--context", type=int)
    options = parser.parse_args(parts)
    name = options.name.lower()
    if not _NAME.fullmatch(name) or name in {"add", "default", "list", "pick", "refresh"}:
        raise ValueError("Choose a new provider name using letters, digits, hyphens or underscores.")
    try:
        _origin(options.url)
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    if not MODEL_ID.fullmatch(options.model) or not options.model.isprintable() or options.model.startswith("-"):
        raise ValueError("Enter the provider's exact chat model ID.")
    if options.key_env and not _ENV.fullmatch(options.key_env):
        raise ValueError("Use an environment variable name with --key-env.")
    if options.context is not None and options.context <= 0:
        raise ValueError("Use a positive token count with --context.")
    return ProviderSetup(name, options.url.rstrip("/"), options.model, options.key_env,
                         requires_key=not options.no_key, context=options.context)


def _read(filename):
    try:
        descriptor = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Choose a regular TOML config file.")
            return stream.read(), stat.S_IMODE(info.st_mode)
    except FileNotFoundError:
        return b"", 0o600


def _append_table(original, name, settings):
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
        if isinstance(providers, InlineTable):
            table = tomlkit.inline_table()
            table.update(settings)
        else:
            table = tomlkit.table()
            table.update(settings)
        providers[name] = table
        updated = document.as_string()
        expected = {**before, "providers": {**before.get("providers", {}), name: settings}}
        if tomllib.loads(updated) != expected:
            raise ValueError
    except (ValueError, TypeError, tomlkit.exceptions.TOMLKitError):
        raise ValueError("Could not add this provider while preserving the existing TOML profile.") from None
    return updated.encode("utf-8")


def _write_provider(config_path, setup, occupied):
    import fcntl

    from llmcore.api import LLMCore
    from llmcore.providers.manager import PROVIDER_MAP

    logical = Path(config_path) if config_path is not None else get_user_config_path()
    if logical.suffix.lower() != ".toml":
        raise ValueError("Choose a .toml config profile to add a provider.")
    filename = logical.resolve()
    filename.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    directory = os.open(filename.parent, os.O_RDONLY | os.O_DIRECTORY)
    settings = setup.settings()
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        original, mode = _read(filename)
        try:
            existing = tomllib.loads(original.decode()).get("providers", {})
            effective = LLMCore.load_config(str(logical) if filename.exists() else None).get("providers", {})
        except (OSError, ValueError, TypeError):
            raise ValueError("Could not read the active TOML config profile.") from None
        if not isinstance(existing, Mapping) or not isinstance(effective, Mapping):
            raise ValueError("Expected a providers table in the TOML config profile.")
        if setup.name in {name.casefold() for name in (*occupied, *existing, *effective, *PROVIDER_MAP)}:
            raise ValueError("That provider name already exists. Choose a new name.")
        updated = _append_table(original, setup.name, settings)
        temporary = None
        try:
            with NamedTemporaryFile(dir=filename.parent, prefix=".wairu-config-", delete=False) as stream:
                temporary = Path(stream.name)
                os.fchmod(stream.fileno(), mode)
                stream.write(updated)
                stream.flush()
                os.fsync(stream.fileno())
            if logical.resolve() != filename or _read(filename) != (original, mode):
                raise ValueError("The config profile changed during provider setup. Run the command again.")
            os.replace(temporary, filename)
            os.fsync(directory)
        finally:
            if temporary is not None:
                with suppress(FileNotFoundError):
                    temporary.unlink()
    finally:
        os.close(directory)
    return filename, settings


async def add_provider(session, parts) -> str:
    setup = parse_provider_setup(parts)
    client = getattr(session, "_llmcore", None)
    config = getattr(client, "config", None)
    providers = config.get("providers") if isinstance(config, MutableMapping) else None
    occupied = list(providers) if isinstance(providers, Mapping) else []
    if client is not None:
        occupied.extend(client.get_available_providers())

    async def save():
        saved, settings = await asyncio.to_thread(_write_provider, session.config_path, setup, occupied)
        if isinstance(providers, MutableMapping):
            providers.setdefault(setup.name, settings)
        return saved

    task = asyncio.create_task(save())
    try:
        profile = await asyncio.shield(task)
    except asyncio.CancelledError:
        with suppress(OSError, ImportError, ValueError):
            await task
        raise
    except (OSError, ImportError):
        raise ValueError("Could not write the active TOML config profile.") from None
    result = f"Added provider {setup.name} in {profile}."
    if not setup.requires_key:
        return result + f" Select it with /provider {setup.name}."
    if setup.env:
        return result + f" It accepts {setup.env} or a key saved with /auth add {setup.name}."
    return result + f" Save its key with /auth add {setup.name}, or select it to open hidden key setup."
