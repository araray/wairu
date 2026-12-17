"""Local provider key registration and destination-bound keyring lookup."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from ipaddress import ip_address
from pathlib import Path
from stat import S_ISREG
from types import SimpleNamespace
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit


class CredentialError(Exception):
    """A credential operation failed with a message safe to show the operator."""


class ProviderStartupError(ValueError):
    """A local model route could not start, with optional safe diagnostic metadata."""

    def __init__(self, message: str, *, requirement: dict[str, str] | None = None,
                 dependency: dict[str, str] | None = None):
        super().__init__(message)
        self.requirement = requirement
        self.dependency = dependency


class DetachedReviewCredentialsError(ValueError):
    """The interactive credential source cannot serve a detached review."""


AUTH_PROVIDER_OPERATIONS = frozenset({"add", "session", "save", "remove"})
AUTH_DOTENV_FLAGS = {"--env-file": "Read a named key from a dotenv file", "--env-var": "Select the exact variable"}
ProviderKeyStorage = Literal["session", "vault", "file-session", "file-vault"]
_USAGE = ("Use /auth [list], /auth add INSTANCE, /auth session INSTANCE, /auth save INSTANCE or /auth remove INSTANCE. "
          "Add and session accept --env-file FILE --env-var NAME together. Enter key values only at the hidden prompt.")
_UNAVAILABLE = (
    "Linux Secret Service is unavailable. Use /auth session, export the provider's key, or unlock the system keyring."
)
_AMBIGUOUS = "duplicate vault entries"
_DUPLICATE_KEY = "Matching keys exist in the system keyring. Remove duplicates in the keyring or use /auth session."
NEEDS_PROVIDER_KEY = frozenset({"missing", "locked", _AMBIGUOUS})
_INSTANCE = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_ENV_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DBUS = "org.freedesktop.secrets"
_SERVICE = "org.freedesktop.Secret.Service"
_ITEM = "org.freedesktop.Secret.Item"
_ROOT = "/org/freedesktop/secrets"
_COLLECTION = re.compile(r"/org/freedesktop/secrets/collection/[A-Za-z0-9_]+")
_ITEM_PATH = re.compile(r"(?:/[A-Za-z0-9_]+)+")


@dataclass(frozen=True)
class _Provider:
    url: str
    env: tuple[str, ...]
    url_env: str | None = None


_PROVIDERS = {
    "anthropic": _Provider("https://api.anthropic.com", ("ANTHROPIC_API_KEY",), "ANTHROPIC_BASE_URL"),
    "deepinfra": _Provider("https://api.deepinfra.com/v1/openai", ("DEEPINFRA_TOKEN", "DEEPINFRA_API_KEY")),
    "deepseek": _Provider("https://api.deepseek.com", ("DEEPSEEK_API_KEY",)),
    "gemini": _Provider("https://generativelanguage.googleapis.com", ("GOOGLE_API_KEY",), "GOOGLE_GEMINI_BASE_URL"),
    "groq": _Provider("https://api.groq.com/openai/v1", ("GROQ_API_KEY",)),
    "kimi": _Provider("https://api.moonshot.ai/v1", ("MOONSHOT_API_KEY",)),
    "mistral": _Provider("https://api.mistral.ai/v1", ("MISTRAL_API_KEY",)),
    "openai": _Provider("https://api.openai.com/v1", ("OPENAI_API_KEY",), "OPENAI_BASE_URL"),
    "openrouter": _Provider("https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",)),
    "poe": _Provider("https://api.poe.com/v1", ("POE_API_KEY",)),
    "together": _Provider("https://api.together.ai/v1", ("TOGETHER_API_KEY",)),
    "xai": _Provider("https://api.x.ai/v1", ("XAI_API_KEY",)),
    "zai": _Provider("https://api.z.ai/api/paas/v4", ("ZAI_API_KEY", "ZHIPUAI_API_KEY")),
}
_ALIASES = {
    "bigmodel": "zai", "glm": "zai", "google": "gemini", "moonshot": "kimi",
    "zhipu": "zai", "zhipuai": "zai",
}
_OPENAI_COMPATIBLE = {"groq", "together", "xai"}
_PROVIDER_COMMAND_KEYS = frozenset(
    name for spec in _PROVIDERS.values() for name in spec.env
) | {
    "BRIGHTDATA_API_TOKEN", "CMD_API_KEY", "COMMANDCODE_API_KEY", "COMMAND_CODE_API_KEY", "DEEPGRAM_API_KEY",
    "ELEVENLABS_API_KEY", "ELEVEN_API_KEY", "FAL_API_KEY", "FAL_KEY", "FRIENDLIAI_API_KEY",
    "FRIENDLI_API_KEY", "FRIENDLI_TOKEN", "GEMINI_API_KEY", "GLM_API_KEY", "GPUAI_API_KEY",
    "GPU_AI_API_KEY", "HF_TOKEN", "HIGGSFIELD_API_KEY", "HIGGSFIELD_KEY", "HUGGING_FACE_HUB_TOKEN",
    "KIMI_API_KEY", "OLLAMA_API_KEY", "REPLICATE_API_KEY", "REPLICATE_API_TOKEN", "SEMANTIC_SCHOLAR_API_KEY",
    "SERPAPI_API_KEY", "SERPAPI_KEY", "SERPER_API_KEY", "SERP_API_KEY", "TYPESAFE_API_KEY", "VLLM_API_KEY",
}
_PROVIDER_ENV_SECTIONS = ("LLMCORE_PROVIDERS__", "LLMCORE_EMBEDDING__", "LLMCORE_SEARCH_PROVIDERS__")


@dataclass(frozen=True)
class _Binding:
    instance: str
    provider_type: str
    fingerprint: str
    origins: tuple[str, ...]
    env_names: tuple[str, ...] = field(compare=False)

    @property
    def attributes(self) -> tuple[str, ...]:
        return ("application", "wairu", "provider-api-key-v1", self.fingerprint)

    @property
    def destination(self) -> str:
        return ", ".join(self.origins)


class _ProviderKeyring(Protocol):
    def persistent_collection(self) -> str: ...
    def status(self, binding: _Binding) -> str: ...
    def lookup(self, binding: _Binding) -> str | None: ...
    def put(self, binding: _Binding, key: str) -> None: ...
    def remove(self, binding: _Binding) -> bool: ...


class SessionProviderKeys:
    """In-memory terminal credentials bound to the same destination as vault entries."""

    def __init__(self, *, isolated_launch: bool = False) -> None:
        self._keys: dict[str, tuple[str, str]] = {}
        self.isolated_launch = isolated_launch

    def __bool__(self) -> bool:
        return bool(self._keys)

    def put(self, binding: _Binding, key: str) -> None:
        self._keys[binding.instance] = (binding.fingerprint, key)

    def lookup(self, binding: _Binding) -> str | None:
        entry = self._keys.get(binding.instance)
        return entry[1] if entry is not None and entry[0] == binding.fingerprint else None

    def has(self, binding: _Binding) -> bool:
        entry = self._keys.get(binding.instance)
        return entry is not None and entry[0] == binding.fingerprint

    def remove(self, instance: str) -> bool:
        return self._keys.pop(instance, None) is not None

    def clear(self) -> None:
        self._keys.clear()


def _origin(url: str) -> str:
    try:
        if not isinstance(url, str) or not url or any(not 32 < ord(char) < 127 for char in url):
            raise ValueError
        parsed = urlsplit(url)
        host = parsed.hostname
        if (not host or parsed.username is not None or parsed.query or parsed.fragment
                or "?" in url or "#" in url or "\\" in url):
            raise ValueError
        port = parsed.port
        try:
            address = ip_address(host)
        except ValueError:
            if not re.fullmatch(r"[a-z0-9.-]+", host):
                raise
            display_host = host
            loopback = host == "localhost"
        else:
            display_host = f"[{host}]" if address.version == 6 else host
            loopback = address.is_loopback
        if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
            raise ValueError
        return f"{parsed.scheme}://{display_host}" + (f":{port}" if port is not None else "")
    except ValueError:
        raise CredentialError("This provider needs an HTTPS address or an HTTP loopback address without URL credentials.") from None


def provider_adapter_names() -> tuple[str, ...]:
    """Read adapter names from the current llmcore registry."""
    from llmcore.providers import manager

    names = getattr(manager, "provider_type_names", None)
    return names() if names is not None else tuple(manager.PROVIDER_MAP)


def provider_model_card_namespace(name: str | None) -> str | None:
    """Use registered card metadata, with support for older llmcore releases."""
    from llmcore.providers import manager

    namespace = getattr(manager, "provider_model_card_namespace", None)
    if namespace is not None:
        return namespace(name)
    resolve = getattr(manager, "get_provider_type", None)
    adapter = resolve(name) if resolve is not None else manager.PROVIDER_MAP.get(name)
    return (getattr(adapter, "model_card_provider", None) or name) if adapter is not None else None


def _binding(instance: str, provider_type: str, settings: Mapping[str, Any]) -> _Binding:
    kind = _ALIASES.get(provider_type, provider_type)
    if kind == "openai" and instance in _OPENAI_COMPATIBLE:
        kind = instance
    managed_compatible = kind == "vllm" and settings.get("wairu_auth") == "key"
    provider = _Provider("", ()) if managed_compatible else _PROVIDERS.get(kind)
    if not _INSTANCE.fullmatch(instance) or provider is None:
        raise CredentialError("This provider uses its existing environment or SDK credential setup.")
    if kind == "gemini" and (
        settings.get("vertex_ai") or os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() not in {"", "0", "false"}
    ):
        raise CredentialError("Vertex AI uses its existing Google Cloud authentication setup.")
    url = settings.get("base_url")
    # Gemini's SDK configures a Gemini API override via environment only.
    if kind == "gemini":
        url = None
    if provider.url_env and not url:
        override = os.getenv(provider.url_env)
        if override and kind != "gemini":
            raise CredentialError("Set an explicit HTTPS base URL when the provider's endpoint is overridden in the environment.")
        url = override
    if not url:
        if kind == "zai" and str(settings.get("region", "")).lower() == "china":
            url = "https://open.bigmodel.cn/api/paas/v4"
        else:
            url = provider.url
    urls = [url]
    if kind == "deepseek":
        urls.extend([
            settings.get("beta_base_url", "https://api.deepseek.com/beta"),
            settings.get("tools_base_url", "https://api.deepseek.com/v1/tools"),
        ])
    if kind == "poe":
        urls.extend(["https://api.poe.com/v1/models", "https://api.poe.com/usage/current_balance"])
    origins = tuple(dict.fromkeys(_origin(endpoint) for endpoint in urls))
    env_names = provider.env
    if kind == "kimi" and origins[0].removesuffix(":443") == "https://api.kimi.com":
        env_names = ("KIMI_API_KEY",)
    if kind == "openai" and instance != "openai" and origins[0].removesuffix(":443") != "https://api.openai.com":
        env_names = ()
    fallback = settings.get("api_key_env_var")
    if isinstance(fallback, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", fallback):
        env_names = (fallback,) if kind in _OPENAI_COMPATIBLE else (fallback, *env_names)
    elif (not managed_compatible and instance != provider_type and "-" not in instance
          and instance not in provider_adapter_names()):
        env_names = (instance.upper() + "_API_KEY", *env_names)
    digest = hashlib.sha256(json.dumps([instance, provider_type, urls]).encode()).hexdigest()
    return _Binding(instance, provider_type, digest, origins, tuple(dict.fromkeys(env_names)))


class SecretServiceKeyring:
    """Use libsecret for secret transport and D-Bus only for credential metadata."""

    def __init__(self) -> None:
        self._tool = shutil.which("secret-tool")
        self._busctl = shutil.which("busctl")
        self._collection: str | None = None

    @staticmethod
    def _run(args: list[str], *, secret: str | None = None, timeout: int = 4) -> str:
        try:
            result = subprocess.run(
                args, input=secret if secret is not None else "", capture_output=True,
                text=True, encoding="utf-8", check=False, timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError, UnicodeError):
            raise CredentialError(_UNAVAILABLE) from None
        if result.returncode:
            raise CredentialError(_UNAVAILABLE)
        return result.stdout

    def _call(self, path: str, interface: str, method: str, *args: str) -> Any:
        if self._tool is None or self._busctl is None:
            raise CredentialError(_UNAVAILABLE)
        data = self._run([
            self._busctl, "--user", "--json=short", "--timeout=3s", "call", _DBUS, path, interface, method, *args,
        ])
        try:
            return json.loads(data)["data"]
        except (ValueError, KeyError, TypeError):
            raise CredentialError(_UNAVAILABLE) from None

    def _metadata(self, method: str, signature: str, *args: str) -> Any:
        return self._call(_ROOT, _SERVICE, method, signature, *args)

    def persistent_collection(self) -> str:
        if self._collection is None:
            data = self._metadata("ReadAlias", "s", "default")
            if (not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], str)
                    or not _COLLECTION.fullmatch(data[0]) or data[0].endswith("/session")):
                raise CredentialError("Set up a persistent default collection in your system keyring first.")
            self._collection = data[0]
        return self._collection

    def _matching_items(self, binding: _Binding) -> tuple[list[str], list[str], bool]:
        collection = self.persistent_collection()
        data = self._metadata("SearchItems", "a{ss}", "2", *binding.attributes)
        if not (isinstance(data, list) and len(data) == 2 and all(isinstance(items, list) for items in data)
                and all(isinstance(path, str) and _ITEM_PATH.fullmatch(path) for items in data for path in items)):
            raise CredentialError(_UNAVAILABLE)
        prefix = collection + "/"
        unlocked, locked = ([path for path in items if path.startswith(prefix)] for items in data)
        foreign = len(unlocked) + len(locked) != sum(map(len, data))
        return unlocked, locked, foreign or len(unlocked) + len(locked) > 1

    def status(self, binding: _Binding) -> str:
        unlocked, locked, ambiguous = self._matching_items(binding)
        if locked:
            return "locked"
        if ambiguous:
            return _AMBIGUOUS
        return "saved" if unlocked else "missing"

    def lookup(self, binding: _Binding) -> str | None:
        matches = self._matching_items(binding)
        unlocked, locked, ambiguous = matches
        # secret-tool selects globally. A sole match in our collection ties
        # the result to the requested item without opening another collection.
        if not unlocked or locked or ambiguous:
            return None
        value = self._secret_tool("lookup", *binding.attributes).removesuffix("\n")
        return (value or None) if self._matching_items(binding) == matches else None

    def put(self, binding: _Binding, key: str) -> None:
        collection = self.persistent_collection()
        _, _, ambiguous = self._matching_items(binding)
        if ambiguous:
            raise CredentialError(_DUPLICATE_KEY)
        self._secret_tool(
            "store", f"--collection={collection}",
            f"--label=Wairu - {binding.instance} - {binding.destination}",
            *binding.attributes, secret=key, timeout=60,
        )

    def remove(self, binding: _Binding) -> bool:
        unlocked, locked, _ = self._matching_items(binding)
        if locked:
            raise CredentialError("Unlock your system keyring before removing this credential.")
        if not unlocked:
            return False
        for item in unlocked:
            if self._call(item, _ITEM, "Delete") != ["/"]:
                raise CredentialError("Remove this item in your system keyring, then try again.")
        remaining, locked, _ = self._matching_items(binding)
        if remaining or locked:
            raise CredentialError("The system keyring did not remove this credential.")
        return True

    def _secret_tool(self, *args: str, secret: str | None = None, timeout: int = 4) -> str:
        if self._tool is None:
            raise CredentialError(_UNAVAILABLE)
        return self._run([self._tool, *args], secret=secret, timeout=timeout)


def _existing_source(binding: _Binding, settings: Mapping[str, Any]) -> str | None:
    if settings.get("api_key"):
        return "configured key"
    if any(os.getenv(name) for name in binding.env_names):
        return "environment"
    return None


def _system_keyring() -> _ProviderKeyring:
    if os.name == "nt":
        from wairu.config.windows_credentials import WindowsCredentialKeyring

        return WindowsCredentialKeyring()
    return SecretServiceKeyring()


def llmcore_credential_options(
    create: Any, *, session_keys: SessionProviderKeys | None = None,
    resolved_bindings: dict[str, _Binding] | None = None,
) -> dict[str, Any]:
    """Pass the private-store resolver when the installed llmcore supports it."""
    if "provider_api_key_resolver" not in inspect.signature(create).parameters:
        return {}
    vault = _system_keyring()
    available = None

    def resolve(instance: str, provider_type: str, settings: Mapping[str, Any]) -> str | None:
        nonlocal available
        try:
            binding = _binding(instance, provider_type, settings)
        except CredentialError:
            return None
        if _existing_source(binding, settings):
            return None
        if session_keys is not None and (key := session_keys.lookup(binding)):
            if resolved_bindings is not None:
                resolved_bindings[instance] = binding
            return key
        if available is False:
            return None
        if available is None:
            try:
                vault.persistent_collection()
            except CredentialError:
                available = False
                return None
            available = True
        try:
            key = vault.lookup(binding)
        except CredentialError:
            return None
        if key and resolved_bindings is not None:
            resolved_bindings[instance] = binding
        return key

    return {"provider_api_key_resolver": resolve}


@asynccontextmanager
async def open_provider_instance(name: str, settings: dict, *, session_keys: SessionProviderKeys | None = None):
    """Construct one configured provider for inspection without changing the live client."""
    from llmcore.api import LLMCore
    from llmcore.providers.manager import ProviderManager

    resolver = llmcore_credential_options(LLMCore.create, session_keys=session_keys).get("provider_api_key_resolver")
    config = {"providers": {name: settings}, "llmcore.default_provider": name}
    if resolver and callable(create := getattr(ProviderManager, "create", None)):
        manager = await create(config, api_key_resolver=resolver)
    else:
        manager = ProviderManager(config, **({"api_key_resolver": resolver} if resolver else {}))
    try:
        yield manager.get_provider(name)
    finally:
        await manager.close_providers()


async def openrouter_account_settings(name: str, config_path: Path | None) -> dict:
    """Resolve an explicitly configured account at OpenRouter's official API root."""
    from llmcore.providers.openrouter_provider import OPENROUTER_BASE_URL

    try:
        config = await asyncio.to_thread(
            _load_provider_config, SimpleNamespace(config_path=config_path), load_dotenv_file=False,
        )
    except CredentialError as exc:
        raise ValueError(str(exc)) from None
    settings = _provider_entries(config).get(name)
    if settings is None or settings["type"] != "openrouter":
        raise ValueError("The recorded instance must be configured as OpenRouter in the selected profile.")
    base = settings.get("base_url") or OPENROUTER_BASE_URL
    if not isinstance(base, str) or base.rstrip("/") != OPENROUTER_BASE_URL:
        raise ValueError("Generation usage lookups require the official OpenRouter API root.")
    return settings


def _load_provider_config(session: Any, *, load_dotenv_file: bool = True) -> Any:
    from wairu.config import llmcore_config_path

    path = llmcore_config_path(getattr(session, "config_path", None))
    try:
        from llmcore.config import load_config as loader
    except ImportError:
        from llmcore.api import LLMCore

        loader = getattr(LLMCore, "load_config", None)
        options = {}
    else:
        options = {"probe_vector_backend": False}
    keys = getattr(session, "_session_provider_keys", None)
    if (isinstance(keys, SessionProviderKeys) and keys.isolated_launch
            or getattr(session, "_staging_profile_reload", False) is True):
        load_dotenv_file = False
    if not load_dotenv_file:
        if not callable(loader) or "load_dotenv_file" not in inspect.signature(loader).parameters:
            raise CredentialError("Named key import requires llmcore's isolated configuration reader.")
        options["load_dotenv_file"] = False
    if callable(loader):
        try:
            return loader(path, **options)
        except Exception:
            raise CredentialError("Unable to load the effective provider configuration.") from None
    client = getattr(session, "_llmcore", None)
    return getattr(client, "config", None) or getattr(session, "_config", None) or {}


def provider_instance_name(value: Any) -> str | None:
    if isinstance(value, str) and value.isascii() and _INSTANCE.fullmatch(name := value.lower()):
        return name
    return None


def _provider_entries(config: Any, section: str = "providers") -> dict[str, dict[str, Any]]:
    providers = config.get(section, {})
    if not isinstance(providers, Mapping):
        return {}
    items = {}
    for name, settings in providers.items():
        if instance := provider_instance_name(name):
            items[instance] = ({**settings, "type": provider_instance_name(settings.get("type", instance))}
                               if isinstance(settings, Mapping) else {"type": None})
    return items


def provider_command_key_names(config: Any) -> set[str]:
    """Collect provider key variable names without retaining the config or key values."""
    names = set()
    for section in ("providers", "embedding", "search_providers"):
        for instance, settings in _provider_entries(config or {}, section).items():
            if isinstance(name := settings.get("api_key_env_var"), str):
                names.add(name)
            for name in (instance, settings["type"]):
                if name:
                    names.add(f"{name.upper()}_API_KEY")
    return names


def provider_command_environment(client: Any = None, *, key_names: Iterable[str] = ()) -> dict[str, str]:
    """Build a child environment without configured provider keys or their conventional aliases."""
    inherited = os.environ.copy()
    scoped = {name for name in inherited if name.startswith(_PROVIDER_ENV_SECTIONS)}
    selectors = {name for name in scoped if name.endswith("__API_KEY_ENV_VAR")}
    blocked = _PROVIDER_COMMAND_KEYS | provider_command_key_names(getattr(client, "config", None)) | set(key_names)
    blocked |= {inherited[name] for name in selectors}
    blocked |= selectors | {name for name in scoped if name.endswith("__API_KEY")}
    variants = tuple(f"{name}_" for name in blocked if name.endswith("_API_KEY"))
    return {
        name: value for name, value in inherited.items() if name not in blocked and not name.startswith(variants)
    }


def _provider_settings(session: Any, *, config=None, load_dotenv_file=True) -> dict[str, dict[str, Any]]:
    adapter_names = set(provider_adapter_names())
    effective = _load_provider_config(session, load_dotenv_file=load_dotenv_file) if config is None else config
    return {name: settings for name, settings in _provider_entries(effective).items()
            if settings["type"] in adapter_names}


def _managed_gateway(settings):
    return bool(settings and settings.get("type") == "vllm" and settings.get("wairu_auth") in {"key", "none"})


def _pending_gateway_settings(current, saved):
    if current is None and saved is None:
        return []
    if current is None:
        return ["added to profile"]
    if saved is None:
        return ["removed from profile"]
    fields = {
        "adapter": ("type",),
        "gateway address": ("base_url",),
        "API protocol": ("responses_api", "backend", "transport"),
        "default model": ("default_model",),
        "context window": ("fallback_context_length",),
        "credential source": ("api_key_env_var", "wairu_auth", "api_key"),
        "upstream routing": ("provider_preferences", "guarded_endpoint"),
    }
    return [label for label, keys in fields.items() if any(current.get(key) != saved.get(key) for key in keys)]


def pending_gateway_changes(session, *, client=None, instance=None) -> dict[str, list[str]]:
    """Compare the loaded and saved gateway definitions without inspecting the vault."""
    client = client if client is not None else getattr(session, "_llmcore", None)
    active = getattr(client, "config", None)
    if active is None:
        return {}
    adapter_names = set(provider_adapter_names())
    current = _provider_entries(active)
    saved = _provider_entries(_load_provider_config(session))

    def tracked(name: str) -> bool:
        """Only configured chat providers and managed gateways drift route selection."""
        entries = (current.get(name), saved.get(name))
        return any(
            _managed_gateway(settings)
            or (isinstance(settings, Mapping) and settings.get("type") in adapter_names)
            for settings in entries
        )

    names = current.keys() | saved.keys() if instance is None else (instance,)
    return {name: changes for name in names if tracked(name)
            and (changes := _pending_gateway_settings(current.get(name), saved.get(name)))}


def provider_inventory(session: Any, *, instance: str | None = None, config=None) -> dict[str, dict[str, Any]]:
    """Read provider definitions and keyring metadata without returning private configuration."""
    adapter_names = set(provider_adapter_names())
    entries = _provider_entries(_load_provider_config(session) if config is None else config)
    known = {name: settings for name, settings in entries.items()
             if settings["type"] in adapter_names and (instance is None or instance == name)}
    sources, _ = _credential_rows(known, _system_keyring(), getattr(session, "_session_provider_keys", None))
    live = getattr(getattr(session, "_llmcore", None), "config", None)
    active = _provider_entries(live) if live is not None else {}

    def row_for(name: str, settings: Mapping[str, Any]) -> dict[str, Any]:
        changes = _pending_gateway_settings(active.get(name), settings) if live is not None else []
        return {
            "adapter": settings.get("type") if isinstance(settings, Mapping) else None,
            "default_model": model if isinstance(settings, Mapping)
            and isinstance(model := settings.get("default_model"), str) else None,
            "credential": sources[name][0] if name in sources else None,
            "responses_api": policy if isinstance(settings, Mapping)
            and (policy := settings.get("responses_api")) in ("never", "auto", "always") else None,
            **({"pending_gateway_settings": changes} if changes else {}),
        }

    inventory = {name: row_for(name, settings) for name, settings in entries.items()}
    return inventory


def configured_openrouter_endpoint(settings: Mapping[str, Any]) -> str | None:
    endpoint, policy = settings.get("guarded_endpoint"), settings.get("provider_preferences")
    if (settings.get("type") == "openrouter" and isinstance(endpoint, str)
            and re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,160}", endpoint)
            and isinstance(policy, Mapping) and policy.get("only") == [endpoint] and policy.get("allow_fallbacks") is False):
        return endpoint
    return None


def configured_providers(session: Any, *, config=None, load_dotenv_file: bool = True,
                         require_reader: bool = False) -> dict[str, dict[str, str]]:
    """Names and default models from the effective config, even before a client starts."""
    try:
        if require_reader and config is None:
            from llmcore.api import LLMCore

            if not callable(getattr(LLMCore, "load_config", None)):
                raise CredentialError("This llmcore build cannot read the provider profile before startup.")
        providers = _provider_settings(session, config=config, load_dotenv_file=load_dotenv_file)
    except (CredentialError, ImportError):
        if require_reader:
            raise
        return {}
    result = {}
    for name, settings in providers.items():
        row = {key: settings[key] for key in ("type", "default_model") if isinstance(settings.get(key), str)}
        if endpoint := configured_openrouter_endpoint(settings):
            row["upstream_endpoint"] = endpoint
        result[name] = row
    return result


async def read_provider_secret(prompt: str) -> str | None:
    """Read a key from a private terminal prompt with no input history."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import DummyHistory

    if not sys.stdin.isatty():
        raise CredentialError("Adding a key requires an interactive terminal with hidden input.")
    try:
        return await PromptSession(history=DummyHistory(), is_password=True).prompt_async(prompt)
    except (EOFError, KeyboardInterrupt):
        return None
    except (OSError, RuntimeError):
        raise CredentialError("The hidden terminal prompt is unavailable.") from None


async def read_provider_key_storage(instance: str, *, vault_available: bool = True) -> ProviderKeyStorage | None:
    """Choose how to supply and store a key without an editable input field."""
    from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
    from prompt_toolkit.shortcuts import button_dialog

    if not sys.stdin.isatty():
        raise CredentialError("Adding a key requires an interactive terminal with hidden input.")
    buttons = [("Session", "session")]
    if vault_available:
        buttons.append(("Keyring", "vault"))
    bindings = KeyBindings()

    @bindings.add("escape", eager=True)
    @bindings.add("c-c", eager=True)
    def cancel(event):
        event.app.exit(result=None)

    async def select(title, text, choices):
        dialog = button_dialog(title=title, text=f"{text}\nTab moves between choices.",
                               buttons=[*choices, ("Cancel", None)])
        dialog.key_bindings = merge_key_bindings([dialog.key_bindings, bindings])
        return await dialog.run_async()

    hint = "The system keyring is unavailable.\n" if not vault_available else ""
    try:
        choice = await select(f"API key for {instance}", f"{hint}Enter a key or choose a dotenv file.",
                              [*buttons, ("From file", "file")])
        if choice != "file":
            return choice
        if not vault_available:
            return "file-session"
        return await select(f"Import key for {instance}", "Choose where to keep the imported key.",
                            [("Session", "file-session"), ("Keyring", "file-vault")])
    except (EOFError, KeyboardInterrupt):
        return None
    except (OSError, RuntimeError):
        raise CredentialError("The terminal key storage selector is unavailable.") from None


def _credential_rows(
    providers: dict[str, dict], vault: _ProviderKeyring, session_keys: SessionProviderKeys | None = None,
):
    keyring_message = None
    states = {}
    for name, settings in sorted(providers.items()):
        try:
            binding = _binding(name, settings["type"], settings)
        except CredentialError:
            env = settings.get("api_key_env_var")
            if settings.get("api_key"):
                mode = "configured key"
            elif isinstance(env, str) and os.getenv(env):
                mode = "environment"
            elif settings["type"] == "vllm" and settings.get("wairu_auth") == "none":
                mode = "no key required"
            else:
                mode = "local" if settings["type"] in {"ollama", "vllm"} else "external setup"
            states[name] = (mode, None)
            continue
        source = _existing_source(binding, settings)
        if not source and session_keys is not None and session_keys.has(binding):
            source = "session key"
        if not source:
            if keyring_message is None:
                try:
                    vault.persistent_collection()
                except CredentialError as exc:
                    keyring_message = str(exc)
                else:
                    keyring_message = ""
            try:
                source = "missing" if keyring_message else vault.status(binding)
            except CredentialError:
                source = "missing"
        states[name] = (source, binding)
    return states, keyring_message


def credential_states(session: Any, *, config=None, instances=None) -> dict[str, str]:
    """Inspect metadata for the requested provider definitions without reading keys."""
    try:
        providers = _provider_settings(session) if config is None else _provider_settings(session, config=config)
    except CredentialError:
        return {}
    if instances is not None:
        providers = {name: providers[name] for name in instances if name in providers}
    rows, _ = _credential_rows(providers, _system_keyring(), getattr(session, "_session_provider_keys", None))
    return {name: source for name, (source, _) in rows.items()}


def session_only_providers(session: Any) -> frozenset[str]:
    """Find effective memory credentials without opening the vault or reading keys."""
    keys = getattr(session, "_session_provider_keys", None)
    if not keys:
        return frozenset()
    providers = set()
    for name, settings in _provider_settings(session).items():
        try:
            binding = _binding(name, settings["type"], settings)
        except CredentialError:
            continue
        if keys.has(binding) and not _existing_source(binding, settings):
            providers.add(name)
    return frozenset(providers)


def _list_credentials(providers: dict[str, dict], vault: _ProviderKeyring, session_keys=None) -> str:
    rows, keyring_message = _credential_rows(providers, vault, session_keys)
    lines = ["Provider credentials"]
    for name, (source, binding) in rows.items():
        destination = f" · {binding.destination}" if binding else ""
        lines.append(f"  {name} · {source}{destination}")
    if len(lines) == 1:
        lines.append("  No provider instances configured.")
    if keyring_message:
        lines.append(keyring_message)
    lines.append("/auth add PROVIDER saves to the keyring. /auth session PROVIDER keeps the key for this run.")
    lines.append("/auth save PROVIDER saves the current session key to the keyring.")
    lines.append("/auth remove PROVIDER clears the session key and the current destination's vault entry.")
    return "\n".join(lines)


def _require_binding(providers: dict[str, dict], instance: str) -> tuple[_Binding, dict]:
    settings = providers.get(instance.lower())
    if settings is None:
        raise CredentialError("Unknown provider instance. List configured providers with wairu auth list or /auth.")
    return _binding(instance.lower(), settings["type"], settings), settings


def provider_credential_report(session: Any, instance: str | None = None) -> dict:
    """Report effective credential sources and destinations without opening any key."""
    providers = _provider_settings(session)
    if instance is not None:
        name = provider_instance_name(instance)
        if name not in providers:
            raise CredentialError("Unknown provider instance. List configured providers with wairu auth list.")
        providers = {name: providers[name]}
    rows, notice = _credential_rows(providers, _system_keyring())
    entries = []
    for name, (source, binding) in rows.items():
        settings = providers[name]
        names = binding.env_names if binding else (settings.get("api_key_env_var"),)
        names = tuple(value for value in names if isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value))
        environment = next((value for value in names if os.getenv(value)), names[0] if names else None)
        entries.append({"instance": name, "adapter": settings["type"], "source": source,
                        "destination": binding.destination if binding else None, "environment_variable": environment})
    return {"providers": entries, **({"keyring_notice": notice} if notice else {})}


def provider_credential_env(session: Any, instance: str) -> str | None:
    """Return a supported environment variable name suitable for setup instructions."""
    try:
        binding, _ = _require_binding(_provider_settings(session), instance)
    except CredentialError:
        return None
    return next(iter(binding.env_names), None)


def recovery_credential_source(session: Any, instance: str) -> dict:
    """Return only the current credential's source and setup metadata."""
    try:
        settings = _provider_settings(session).get(instance)
    except (CredentialError, ImportError):
        return {}
    if settings is None:
        return {}
    rows, _ = _credential_rows({instance: settings}, _system_keyring(),
                               getattr(session, "_session_provider_keys", None))
    source, binding = rows[instance]
    result = {"source": source}
    if source == "environment":
        names = binding.env_names if binding else (settings.get("api_key_env_var"),)
        if name := next((name for name in names if isinstance(name, str)
                        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and os.getenv(name)), None):
            result["environment_variable"] = name
    elif binding is not None and source in {"saved", "session key"} and (
        not _has_authenticated_client(session, instance) or _private_provider_binding(session, instance) == binding
    ):
        result["replaceable"] = True
    return result


def compatible_provider_needs_key(instance) -> bool:
    """Identify a registered endpoint initialized with the vLLM placeholder."""
    config = getattr(instance, "config", None)
    return (isinstance(config, Mapping) and config.get("wairu_auth") == "key"
            and getattr(instance, "api_key", None) == "EMPTY")


def require_compatible_provider_key(instance, *, provider: str | None = None) -> None:
    if compatible_provider_needs_key(instance):
        requirement = None
        if name := provider_instance_name(provider):
            requirement = {"provider": name}
            variable = instance.config.get("api_key_env_var")
            if isinstance(variable, str) and _ENV_VARIABLE.fullmatch(variable):
                requirement["environment_variable"] = variable
        raise ProviderStartupError(
            "This endpoint needs its own API key. Check /auth and reopen Wairu if the key was just saved.",
            requirement=requirement,
        )


def _has_authenticated_client(session, name: str) -> bool:
    client = getattr(session, "_llmcore", None)
    return (
        client is not None and name in client.get_available_providers()
        and not compatible_provider_needs_key(client.get_provider(name))
    )


def missing_provider_credential(session: Any, provider: str, *, config=None) -> dict[str, str] | None:
    """Report credential metadata for a provider that needs local setup."""
    return first_missing_provider_credential(session, (provider,), config=config)


def first_missing_provider_credential(session: Any, providers: Iterable[str], *, config=None) -> dict[str, str] | None:
    """Check provider readiness in caller order using one configuration and keyring lookup."""
    selected = [name for name in dict.fromkeys(providers) if not _has_authenticated_client(session, name)]
    if not selected:
        return None
    try:
        settings = _provider_settings(session, config=config)
    except (CredentialError, ImportError):
        return None
    chosen = {name: settings[name] for name in selected if name in settings}
    rows, _ = _credential_rows(chosen, _system_keyring(), getattr(session, "_session_provider_keys", None))
    for provider in chosen:
        source, binding = rows[provider]
        if source in NEEDS_PROVIDER_KEY:
            requirement = {"provider": provider}
            if binding and (env := next(iter(binding.env_names), None)):
                requirement["environment_variable"] = env
            return requirement
    return None


def format_missing_provider_credential(requirement: dict[str, str]) -> str:
    provider = requirement["provider"]
    detail = f"API key required for {provider}."
    if variable := requirement.get("environment_variable"):
        return (f"{detail} Export {variable}, unlock the provider's saved key, or run "
                f"`wairu auth add {provider}` with the same config profile.")
    return f"{detail} Check the provider's credential source with `wairu auth list {provider}` using the same config profile."


def provider_dependency_failure(failure: BaseException) -> ProviderStartupError | None:
    """Read only the typed dependency metadata supported by newer llmcore builds."""
    try:
        from llmcore.exceptions import InitializationError, ProviderDependencyError
    except ImportError:
        return None
    if isinstance(failure, InitializationError) and failure.stage == "providers":
        failure = failure.__cause__
    if not isinstance(failure, ProviderDependencyError):
        return None
    package = provider_instance_name(failure.package)
    extra = provider_instance_name(failure.extra)
    if not package or not extra:
        return None
    dependency = {"package": package, "extra": extra}
    instance = provider_instance_name(failure.instance)
    if instance:
        dependency["provider"] = instance
    subject = f"Provider {instance}" if instance else "The selected provider"
    return ProviderStartupError(
        f"{subject} requires the {package} package. Install namandu-llmcore's {extra} extra in Wairu's Python environment.",
        dependency=dependency,
    )


def provider_dependency_issue(client: Any, provider: str) -> ProviderStartupError | None:
    """Read the readiness recorded during client initialization, without retrying it."""
    lookup = getattr(client, "get_provider", None)
    if not callable(lookup):
        return None
    from llmcore.exceptions import ConfigError

    try:
        lookup(provider)
    except (ConfigError, ImportError) as failure:
        return provider_dependency_failure(failure)
    return None


def provider_startup_error(session: Any, provider: str | None) -> ProviderStartupError:
    """Describe a provider-stage failure using configuration metadata only."""
    instance = provider_instance_name(provider)
    try:
        config = _load_provider_config(session)
    except (CredentialError, ImportError):
        config = None
    if config is not None:
        instance = instance or provider_instance_name(config.get("llmcore.default_provider"))
        if instance and (requirement := missing_provider_credential(session, instance, config=config)):
            return ProviderStartupError(format_missing_provider_credential(requirement), requirement=requirement)
    label = f"provider {instance}" if instance else "the configured provider"
    return ProviderStartupError(f"Could not initialize {label}. Run again with `--debug` for provider startup details.")


def unavailable_route_error(client: Any, provider: str, failure: BaseException) -> ProviderStartupError | None:
    """Diagnose a failed direct lookup in a client that loaded other providers."""
    if dependency := provider_dependency_failure(failure):
        return dependency
    config = getattr(client, "config", None)
    if config is None or not callable(getattr(client, "get_available_providers", None)):
        return None
    if dependency := provider_dependency_issue(client, provider):
        return dependency
    requirement = missing_provider_credential(SimpleNamespace(_llmcore=client), provider, config=config)
    if requirement:
        return ProviderStartupError(format_missing_provider_credential(requirement), requirement=requirement)
    return None


def missing_recorded_provider_credential(
    session: Any, provider: str | None, startup_provider: str | None = None,
) -> dict[str, str] | None:
    """Check the recorded destination and any credential needed to initialize its session."""
    if not provider:
        return None
    if startup_provider and startup_provider != provider and getattr(session, "_llmcore", None) is None:
        if requirement := missing_provider_credential(session, startup_provider):
            return requirement
    return missing_provider_credential(session, provider)


def mark_private_provider_credentials(client, bindings: Mapping[str, _Binding]) -> None:
    """Record the source on the adapter that received the private key."""
    if bindings:
        for name in bindings.keys() & set(client.get_available_providers()):
            client.get_provider(name)._wairu_private_key_binding = bindings[name]


def _private_provider_binding(session, name: str) -> _Binding | None:
    if _has_authenticated_client(session, name):
        return getattr(session._llmcore.get_provider(name), "_wairu_private_key_binding", None)
    return None


async def _release_private_provider(session, binding: _Binding) -> bool:
    client = session._llmcore
    name = binding.instance
    manager = getattr(client, "_provider_manager", None)
    # llmcore's unregister_instance refuses the configured default. Keep its
    # default name and routing graph, but remove this exact adapter from lookup.
    providers = getattr(manager, "_providers", None)
    if not isinstance(providers, dict):
        return False
    adapter = providers.get(name)
    if getattr(adapter, "_wairu_private_key_binding", None) != binding:
        return False
    del providers[name]
    released = getattr(client, "_wairu_released_private_providers", set())
    released.add(name)
    client._wairu_released_private_providers = released
    try:
        await adapter.close()
    except Exception:
        # The adapter is already out of the dispatch registry. SDK teardown
        # diagnostics may include sensitive transport details.
        pass
    return True


def released_provider_needs_key(client, name: str | None) -> str | None:
    """Keep a released route from silently resolving to an alias or placeholder."""
    released = getattr(client, "_wairu_released_private_providers", None)
    if not released:
        return None
    if name is None:
        name = getattr(client._provider_manager, "_default_provider_name", None)
    if name in released:
        if name not in client.get_available_providers() or compatible_provider_needs_key(client.get_provider(name)):
            return name
    return None


async def _refresh_private_provider(session, binding: _Binding, settings) -> str:
    name = binding.instance
    if not _has_authenticated_client(session, name):
        return ""
    active = _private_provider_binding(session, name)
    if active is None and _existing_source(binding, settings):
        return ""
    if active != binding or not await _release_private_provider(session, active):
        return " Reopen Wairu to refresh the existing provider client."
    if await session._ensure_provider_ready(name):
        return " The provider client has been refreshed."
    return " The previous client was released. The provider could not be loaded in this session."


async def check_selected_provider_key(client, provider, *, require_default_provider: bool = True):
    """Validate the selected endpoint before handing the client to the host."""
    if provider is None and require_default_provider:
        get = getattr(getattr(client, "config", None), "get", None)
        if callable(get):
            provider = provider_instance_name(get("llmcore.default_provider"))
    if provider is not None and provider in client.get_available_providers():
        try:
            require_compatible_provider_key(client.get_provider(provider), provider=provider)
        except ValueError:
            await client.close()
            raise
    return client


async def load_compatible_provider_key(client, name: str, resolver) -> bool:
    """Replace an unauthenticated placeholder at its configured destination."""
    previous = client.get_provider(name)
    settings = _provider_entries(client.config).get(name)
    register = getattr(getattr(client, "_provider_manager", None), "register_instance", None)
    if settings is None or settings.get("type") != "vllm" or not callable(register) or resolver is None:
        return False
    try:
        if _binding(name, "vllm", settings) != _binding(name, "vllm", previous.config):
            return False
        key = await asyncio.to_thread(resolver, name, "vllm", settings)
        if not key or key == "EMPTY" or client.get_provider(name) is not previous:
            return False
        register(name, "vllm", {**settings, "api_key": key}, replace=True)
    except Exception:
        return False
    try:
        await previous.close()
    except Exception:
        pass
    return True


async def _read_private_input(session: Any, prompt: str) -> str:
    ui = getattr(session, "_ui", None)
    reader = getattr(ui, "prompt_provider_secret", None) if ui is not None else read_provider_secret
    if not callable(reader):
        raise CredentialError("Use the local terminal REPL or AVUI to enter a key securely.")
    value = await reader(prompt)
    if not value:
        raise CredentialError("Credential setup cancelled.")
    return value


async def _read_key(session: Any, prompt: str) -> str:
    return _validate_key(await _read_private_input(session, prompt))


async def _choose_dotenv_source(session: Any, binding: _Binding) -> tuple[Path, str]:
    path = await _read_private_input(
        session, f"Dotenv file path for {binding.instance} ({binding.destination}), input hidden: ",
    )
    variable = await _read_private_input(session, "Exact variable name in that file, input hidden: ")
    return Path(path), variable


def _validate_key(key: str) -> str:
    if len(key) > 4096 or any(not 32 < ord(char) < 127 for char in key):
        raise CredentialError("The key must contain only visible ASCII characters without spaces.")
    return key


def _read_dotenv_key(path: Path, variable: str) -> str:
    """Decode one literal value from the explicitly selected file."""
    from dotenv import dotenv_values

    if not _ENV_VARIABLE.fullmatch(variable):
        raise CredentialError("Use a variable name with letters, digits and underscores, such as OPENROUTER_API_KEY.")
    try:
        descriptor = os.open(path.expanduser(), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            if not S_ISREG(os.fstat(descriptor).st_mode):
                raise CredentialError("Select a regular dotenv file.")
            with os.fdopen(descriptor, encoding="utf-8-sig", closefd=False) as stream:
                key = dotenv_values(stream=stream, interpolate=False).get(variable)
        finally:
            os.close(descriptor)
    except (OSError, ValueError, RuntimeError):
        raise CredentialError("Unable to read the selected dotenv file.") from None
    if not key:
        raise CredentialError("The selected variable is missing or empty in the dotenv file.")
    return _validate_key(key)


def launch_key_destination(config: Any, instance: str) -> str:
    """Fingerprint the same destinations used to bind an imported provider key."""
    binding, _ = _require_binding(_provider_entries(config), instance)
    return binding.fingerprint


def load_launch_provider_key(
    session: Any, instance: str, source: tuple[Path, str], *, scope: str | None = None,
    expected_destination: str | None = None,
    session_keys: SessionProviderKeys | None = None,
) -> SessionProviderKeys:
    """Bind one launch key before constructing any provider."""
    config = _load_provider_config(session, load_dotenv_file=False)
    if scope is not None:
        from wairu.repl.model_catalog import require_provider_scopes

        try:
            require_provider_scopes(config, {instance: scope})
        except ValueError as exc:
            raise CredentialError(str(exc)) from None
    binding, settings = _require_binding(_provider_settings(session, config=config), instance)
    if expected_destination is not None and binding.fingerprint != expected_destination:
        raise CredentialError("The saved provider destination changed. Restore the original provider configuration.")
    if existing := _existing_source(binding, settings):
        raise CredentialError(f"Clear the {existing} credential for {instance} before using --key-from-dotenv.")
    key = _read_dotenv_key(*source)
    if binding.provider_type == "vllm" and key == "EMPTY":
        raise CredentialError("Enter the API key required by this endpoint.")
    keys = session_keys if session_keys is not None else SessionProviderKeys(isolated_launch=True)
    keys.put(binding, key)
    return keys


async def require_launch_provider_key(client, provider, keys, resolved_bindings):
    """Require the selected adapter to have resolved the imported launch key."""
    binding = resolved_bindings.get(provider)
    if provider not in client.get_available_providers() or binding is None or not keys.has(binding):
        await client.close()
        raise CredentialError("The selected provider could not use the dotenv key. Check its configuration.")


def isolated_launch_options(create) -> dict[str, bool]:
    """Require llmcore's isolated factory when a launch uses an explicit key file."""
    if not {"load_dotenv_file", "provider_api_key_resolver"}.issubset(inspect.signature(create).parameters):
        raise CredentialError("--key-from-dotenv requires llmcore's isolated provider factory.")
    return {"load_dotenv_file": False}


async def _recheck_recovery_review(review_unchanged) -> None:
    """Re-run the recovery review guard captured when the key action opened."""
    if review_unchanged is not None:
        await review_unchanged()


async def _register_session_key(
    session, binding: _Binding, settings, *, dotenv_source: tuple[Path, str] | None = None,
    review_unchanged=None,
) -> tuple[bool, str]:
    keys = getattr(session, "_session_provider_keys", None)
    if keys is None:
        raise CredentialError("Session keys require the local terminal REPL or AVUI.")
    if source := _existing_source(binding, settings):
        raise CredentialError(f"The {source} credential for {binding.instance} takes precedence.")
    if (_has_authenticated_client(session, binding.instance)
            and _private_provider_binding(session, binding.instance) != binding):
        raise CredentialError("This provider already has an active client. Reopen Wairu to enter a different key.")
    if dotenv_source is None:
        key = await _read_key(session, f"Enter session-only key for {binding.instance} ({binding.destination}): ")
    else:
        await _recheck_recovery_review(review_unchanged)
        key = await asyncio.to_thread(_read_dotenv_key, *dotenv_source)
    if binding.provider_type == "vllm" and key == "EMPTY":
        raise CredentialError("Enter the API key required by this endpoint.")
    read_settings = _provider_settings if dotenv_source is None else partial(_provider_settings, load_dotenv_file=False)
    providers = await asyncio.to_thread(read_settings, session)
    current, current_settings = _require_binding(providers, binding.instance)
    if (current != binding or _existing_source(current, current_settings)
            or (_has_authenticated_client(session, binding.instance)
                and _private_provider_binding(session, binding.instance) != binding)):
        raise CredentialError("Provider settings changed while entering the key. Select the provider again.")
    await _recheck_recovery_review(review_unchanged)
    keys.put(binding, key)
    from wairu.repl.model_catalog import invalidate_catalog

    await invalidate_catalog(session, binding.instance)
    suffix = await _refresh_private_provider(session, binding, settings)
    target = binding.instance if dotenv_source is None else f"{binding.instance} ({binding.destination})"
    return True, f"Key available for {target} in this interactive session.{suffix}"


async def register_provider_credential(
    session: Any, instance: str, *, allow_session: bool = False, session_only: bool = False,
    active_config=None, expected_binding: _Binding | None = None, dotenv_source: tuple[Path, str] | None = None,
    review_unchanged=None,
) -> tuple[bool, str]:
    """Register a key from private input or one named dotenv entry."""
    try:
        read_settings = _provider_settings
        if dotenv_source is not None:
            read_settings = partial(_provider_settings, load_dotenv_file=False)
        providers = await asyncio.to_thread(read_settings, session)
        binding, settings = _require_binding(providers, instance)
        if expected_binding is not None and binding != expected_binding:
            raise CredentialError("The provider destination changed. Open the key menu again.")
        if active_config is not None:
            current, _ = _require_binding(_provider_entries(active_config), instance)
            if current != binding:
                raise CredentialError("Provider settings changed on disk. Use /reload before setting its key here.")
        if session_only:
            return await _register_session_key(session, binding, settings, dotenv_source=dotenv_source,
                                               review_unchanged=review_unchanged)
        vault = _system_keyring()
        temporary = (dotenv_source is None and allow_session
                     and getattr(session, "_session_provider_keys", None) is not None)
        try:
            await asyncio.to_thread(vault.persistent_collection)
            mode = await asyncio.to_thread(vault.status, binding)
        except CredentialError:
            if not temporary:
                raise
            mode = "locked"
        if mode == _AMBIGUOUS and not temporary:
            raise CredentialError(_DUPLICATE_KEY)
        if temporary:
            vault_available = mode not in {"locked", _AMBIGUOUS}
            if not vault_available and not sys.stdin.isatty():
                return await _register_session_key(session, binding, settings, review_unchanged=review_unchanged)
            ui = getattr(session, "_ui", None)
            choose = getattr(ui, "prompt_provider_key_storage", None) if ui is not None else read_provider_key_storage
            if not callable(choose):
                raise CredentialError("Use the local terminal REPL or AVUI to choose key storage.")
            storage = await (
                choose(binding.instance) if vault_available else choose(binding.instance, vault_available=False)
            )
            if storage == "session":
                return await _register_session_key(session, binding, settings, review_unchanged=review_unchanged)
            if storage == "file-session" or (storage == "file-vault" and vault_available):
                source = await _choose_dotenv_source(session, binding)
                return await register_provider_credential(
                    session, instance, session_only=storage == "file-session", dotenv_source=source,
                    active_config=active_config, expected_binding=binding, review_unchanged=review_unchanged,
                )
            if storage != "vault" or not vault_available:
                raise CredentialError("Credential setup cancelled.")
        if dotenv_source is not None:
            await _recheck_recovery_review(review_unchanged)
            key = await asyncio.to_thread(_read_dotenv_key, *dotenv_source)
        else:
            verb = "Replace" if mode in {"saved", "locked"} else "Enter"
            key = await _read_key(session, f"{verb} key for {binding.instance} ({binding.destination}): ")
        if binding.provider_type == "vllm" and key == "EMPTY":
            raise CredentialError("Enter the API key required by this endpoint.")
        current, current_settings = _require_binding(await asyncio.to_thread(read_settings, session), binding.instance)
        if current.fingerprint != binding.fingerprint:
            raise CredentialError("Provider settings changed during credential setup. Select the provider again.")
        await _recheck_recovery_review(review_unchanged)
        await asyncio.to_thread(vault.put, binding, key)
        from wairu.repl.model_catalog import invalidate_catalog

        keys = getattr(session, "_session_provider_keys", None)
        if keys is not None and keys.has(binding):
            keys.remove(binding.instance)
        await invalidate_catalog(session, binding.instance)
        suffix = " The configured credential source still takes precedence." if _existing_source(current, current_settings) else ""
        suffix += await _refresh_private_provider(session, current, current_settings)
        target = binding.instance if dotenv_source is None else f"{binding.instance} ({binding.destination})"
        return True, f"Saved the credential for {target} in the system keyring.{suffix}"
    except CredentialError as exc:
        return False, str(exc)


async def remove_saved_provider_credential(session: Any, instance: str) -> str:
    """Delete the current destination's saved key without opening a live provider."""
    from wairu.repl.model_catalog import invalidate_catalog

    binding, settings = _require_binding(await asyncio.to_thread(_provider_settings, session), instance)
    removed = await asyncio.to_thread(_system_keyring().remove, binding)
    if removed:
        await invalidate_catalog(session, binding.instance)
        message = f"Removed the saved credential for {binding.instance}."
    else:
        message = f"No saved credential for {binding.instance} at the current destination."
    if source := _existing_source(binding, settings):
        message += f" The {source} credential remains available."
    return message


async def _remove_provider_credentials(session: Any, instance: str, *, expected_binding: _Binding | None = None) -> str:
    from wairu.repl.model_catalog import invalidate_catalog

    instance = instance.lower()
    selected = None
    if expected_binding is not None:
        try:
            selected = _require_binding(await asyncio.to_thread(_provider_settings, session), instance)
        except CredentialError as exc:
            return str(exc)
        if selected[0] != expected_binding:
            return "The provider destination changed. Open the key menu again."
    keys = getattr(session, "_session_provider_keys", None)
    messages = []
    active = _private_provider_binding(session, instance)
    removed_session_key = (keys is not None and (expected_binding is None or keys.has(expected_binding))
                           and keys.remove(instance))
    if removed_session_key:
        await invalidate_catalog(session, instance)
        messages.append(f"Removed the session key for {instance}.")
    binding = None
    try:
        binding, settings = selected or _require_binding(await asyncio.to_thread(_provider_settings, session), instance)
        if await asyncio.to_thread(_system_keyring().remove, binding):
            await invalidate_catalog(session, instance)
            messages.append(f"Removed the saved credential for {instance}.")
    except CredentialError as exc:
        if not messages and (active is None or active != binding):
            return str(exc)
        messages.append(f"Vault removal could not be confirmed. {exc}")
    else:
        if not messages and (active is None or active != binding):
            return f"No Wairu-managed credential for {instance} at the current destination."
        if source := _existing_source(binding, settings):
            messages.append(f"The {source} credential remains available.")
    if active is not None and (active == binding or removed_session_key):
        if await _release_private_provider(session, active):
            await invalidate_catalog(session, instance)
            messages.append(f"Released the active {instance} client.")
            if active == binding and _existing_source(binding, settings):
                if await session._ensure_provider_ready(instance):
                    messages.append("The provider now uses its configured credential source.")
        else:
            messages.append("Reopen Wairu to stop using the current provider client.")
    elif active is not None:
        messages.append("The active client uses the previous destination. Reopen Wairu to use the current settings.")
    elif messages and _has_authenticated_client(session, instance) and not getattr(
        session._llmcore, "_wairu_tracks_private_credentials", False,
    ):
        messages.append("Reopen Wairu to stop using the current provider client.")
    return " ".join(messages)


async def _save_session_provider_credential(session: Any, instance: str, *, expected_binding: _Binding | None = None) -> str:
    from wairu.repl.model_catalog import invalidate_catalog

    keys = getattr(session, "_session_provider_keys", None)
    try:
        binding, settings = _require_binding(await asyncio.to_thread(_provider_settings, session), instance)
        if expected_binding is not None and binding != expected_binding:
            raise CredentialError("The provider destination changed. Open the key menu again.")
        if source := _existing_source(binding, settings):
            raise CredentialError(f"The {source} credential for {binding.instance} takes precedence.")
        key = keys.lookup(binding) if keys is not None else None
        if not key:
            raise CredentialError(f"No session key for {binding.instance} at the current destination.")

        def persist() -> None:
            vault = _system_keyring()
            vault.persistent_collection()
            mode = vault.status(binding)
            if mode == _AMBIGUOUS:
                raise CredentialError(_DUPLICATE_KEY)
            if mode == "locked":
                raise CredentialError("Unlock your system keyring before saving the session key.")
            if mode == "saved":
                if vault.lookup(binding) != key:
                    raise CredentialError(f"A different key is saved for {binding.instance}. Use /auth add {binding.instance} to replace it.")
                return
            vault.put(binding, key)
            if vault.lookup(binding) != key:
                raise CredentialError("Could not verify the saved key. The session key is still available.")

        await asyncio.to_thread(persist)
        message = f"Saved the session key for {binding.instance} in the system keyring."
        try:
            current, settings = _require_binding(await asyncio.to_thread(_provider_settings, session), instance)
        except CredentialError:
            return message + " The session key was kept while provider settings were unavailable."
        if current != binding:
            return message + " The provider destination changed while saving."
        if keys.lookup(binding) != key:
            return message + " The current session key changed while saving."
        keys.remove(binding.instance)
        await invalidate_catalog(session, binding.instance)
        return message + await _refresh_private_provider(session, current, settings)
    except CredentialError as exc:
        return str(exc)


@dataclass(frozen=True)
class ProviderKeyMenu:
    instance: str
    source: str
    binding: _Binding | None
    environment: str | None
    problem: str = ""

    def details(self) -> tuple[str, ...]:
        return (
            f"Credential source · {self.source}",
            *((f"Destination · {self.binding.destination}",) if self.binding else ()),
            *((f"Environment variable · {self.environment}",) if self.environment else ()),
            *((self.problem,) if self.problem else ()),
        )

    def actions(self) -> dict[str, str]:
        if self.binding is None or self.problem or self.source in {"environment", "configured key"}:
            return {}
        if self.source == "session key":
            return {
                "save": "Save session key in the keyring",
                "session": "Replace this session key",
                "add": "Enter a replacement key in the keyring",
                "remove": "Remove Wairu keys for this destination",
                "file-session": "Import a dotenv key for this session",
                "file-vault": "Import a dotenv key into the keyring",
            }
        actions = {"session": "Enter a key for this session"}
        if self.source != _AMBIGUOUS:
            actions["add"] = "Replace key in the keyring" if self.source == "saved" else "Enter a key for the keyring"
        if self.source in {"saved", "locked"}:
            actions["remove"] = "Remove Wairu keys for this destination"
        actions["file-session"] = "Import a dotenv key for this session"
        if "add" in actions:
            actions["file-vault"] = "Import a dotenv key into the keyring"
        return actions


def provider_key_menu(session: Any, instance: str) -> ProviderKeyMenu:
    """Read credential status and the exact binding the operator can manage."""
    instance = instance.lower()
    if not _INSTANCE.fullmatch(instance):
        raise CredentialError("Specify a configured provider instance.")
    settings = _provider_settings(session).get(instance)
    if settings is None:
        raise CredentialError("Unknown provider instance. Use /provider list.")
    rows, _ = _credential_rows({instance: settings}, _system_keyring(),
                               getattr(session, "_session_provider_keys", None))
    source, binding = rows[instance]
    env_names = binding.env_names if binding else (settings.get("api_key_env_var"),)
    names = [name for name in env_names if isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)]
    env = next((name for name in names if os.getenv(name)), names[0] if names else None)
    problem = ""
    active = getattr(getattr(session, "_llmcore", None), "config", None)
    if binding is not None and active is not None:
        try:
            current, _ = _require_binding(_provider_entries(active), instance)
        except CredentialError:
            current = None
        if current != binding:
            problem = "Provider settings changed on disk. Use /reload before managing this key."
    return ProviderKeyMenu(instance, source, binding, env, problem)


async def apply_provider_key_action(session: Any, menu: ProviderKeyMenu, action: str) -> str:
    current = await asyncio.to_thread(provider_key_menu, session, menu.instance)
    binding = current.binding
    if binding is None or menu.binding != binding or menu.source != current.source or action not in current.actions():
        raise CredentialError("The credential source or destination changed. Open the key menu again.")
    if action == "remove":
        return await _remove_provider_credentials(session, current.instance, expected_binding=binding)
    if action == "save":
        return await _save_session_provider_credential(session, current.instance, expected_binding=binding)
    dotenv_source = await _choose_dotenv_source(session, binding) if action.startswith("file-") else None
    _, message = await register_provider_credential(
        session, current.instance, session_only=action in {"session", "file-session"}, expected_binding=binding,
        active_config=getattr(getattr(session, "_llmcore", None), "config", None), dotenv_source=dotenv_source,
    )
    return message


def parse_auth_arguments(args: str) -> tuple[str, str, tuple[Path, str] | None]:
    """Validate the same private command grammar before echo and dispatch."""
    try:
        fields = shlex.split(args)
    except ValueError:
        raise CredentialError(_USAGE) from None
    if fields in ([], ["list"]):
        return "list", "", None
    if len(fields) < 2 or fields[0] not in AUTH_PROVIDER_OPERATIONS or not (instance := provider_instance_name(fields[1])):
        raise CredentialError(_USAGE)
    action, _, *options = fields
    if not options:
        return action, instance, None
    if action in {"add", "session"} and len(options) == 4 and set(options[::2]) == AUTH_DOTENV_FLAGS.keys():
        flags = dict(zip(options[::2], options[1::2]))
        if flags["--env-file"] and not flags["--env-file"].startswith("--") and _ENV_VARIABLE.fullmatch(flags["--env-var"]):
            return action, instance, (Path(flags["--env-file"]), flags["--env-var"])
    raise CredentialError(_USAGE)


async def handle_credentials(session: Any, args: str) -> str:
    """Implement `/auth` using only safe operator-visible messages."""
    try:
        action, instance, source = parse_auth_arguments(args)
    except CredentialError as exc:
        return str(exc)
    if action == "save":
        return await _save_session_provider_credential(session, instance)
    if action in {"add", "session"}:
        active = _has_authenticated_client(session, instance)
        config = getattr(getattr(session, "_llmcore", None), "config", None) if source is not None else None
        saved, message = await register_provider_credential(
            session, instance, session_only=action == "session", dotenv_source=source, active_config=config,
        )
        if not saved:
            return message
        client = getattr(session, "_llmcore", None)
        if client is None:
            saved_route = getattr(session, "_unavailable_saved_route", None)
            if saved_route is not None and saved_route.choice.provider == instance:
                from wairu.repl.startup_route import apply_named_route

                try:
                    route = await apply_named_route(session, saved_route)
                except ValueError as exc:
                    return message + f" The saved route is unavailable. {exc}"
                return message + f" Restored {route}."
            from wairu.repl.route_picker import apply_route

            try:
                requested = getattr(session, "_unavailable_launch_route", None)
                if requested is not None and requested[0] == instance:
                    _, model, effort = requested
                    route = await apply_route(session, provider=instance, model=model, effort=effort,
                                              default_model=model is None)
                else:
                    selecting_new_provider = getattr(session, "provider", None) != instance
                    route = await apply_route(session, provider=instance, default_model=selecting_new_provider)
            except ValueError:
                return message + " Use /provider to select it when ready."
            return message + f" Using {route}."
        if active:
            return message
        if await session._ensure_provider_ready(instance):
            if getattr(session, "provider", None) == instance:
                return message + " This provider is ready for the next request."
            return message + " You can select this provider with /provider now."
        return message + " The provider could not be loaded in this session."
    if action == "remove":
        return await _remove_provider_credentials(session, instance)
    try:
        providers = await asyncio.to_thread(_provider_settings, session)
        keys = getattr(session, "_session_provider_keys", None)
        return await asyncio.to_thread(_list_credentials, providers, _system_keyring(), keys)
    except CredentialError as exc:
        return str(exc)
