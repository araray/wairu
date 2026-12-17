"""Select and read a Fly checkpoint before initializing a runtime."""

import errno
import json
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from wairu.sessions.darwin_attempts import FLY_ATTEMPTS
from wairu.sessions.darwin_effects import fly_checkpoint_lease

MAX_FLY_CHECKPOINT_BYTES = 16 * 1024 * 1024
FLY_DARWIN_ROUTE = "darwin_route"


class FlyRouteError(ValueError):
    """The saved Fly route cannot be admitted under the current profile."""


@dataclass(frozen=True)
class FlyDarwinRoute:
    """The configured adapter and concrete model admitted for a Fly run."""

    provider: str
    model: str
    scope: str
    requested_provider: str | None = field(default=None, compare=False)

    def __post_init__(self):
        from wairu.credentials import provider_instance_name
        from wairu.repl.model_catalog import MODEL_ID

        if (not self.provider or provider_instance_name(self.provider) != self.provider
                or not isinstance(self.model, str) or not MODEL_ID.fullmatch(self.model)
                or not isinstance(self.scope, str) or not re.fullmatch(r"[0-9a-f]{64}", self.scope)
                or (self.requested_provider is not None
                    and provider_instance_name(self.requested_provider) != self.requested_provider)):
            raise FlyRouteError("Invalid saved Darwin Fly route.")

    @classmethod
    def from_extra(cls, extra):
        if FLY_DARWIN_ROUTE not in extra:
            return None
        saved = extra[FLY_DARWIN_ROUTE]
        if (not isinstance(saved, dict) or saved.keys() - {"requested_provider"} != {"version", "provider", "model", "scope"}
                or type(saved["version"]) is not int or saved["version"] != 1):
            raise FlyRouteError("Invalid saved Darwin Fly route.")
        return cls(saved["provider"], saved["model"], saved["scope"], saved.get("requested_provider"))

    @classmethod
    def from_session(cls, session):
        return cls.from_client(session._llmcore, session.provider, session.model)

    @classmethod
    def from_client(cls, client, provider, model):
        from wairu.repl.model_catalog import provider_config_scope

        selected = client.get_provider(provider)
        instance = client._provider_manager.configured_name(selected, preferred=provider)
        scope = provider_config_scope(client, instance)
        model = model or selected.default_model
        if not instance or not scope or not model:
            raise FlyRouteError("Darwin Fly needs a configured provider and model to save a recoverable route.")
        requested = provider.lower() if provider else None
        return cls(instance, model, scope, requested if requested != instance else None)

    def to_dict(self):
        return {"version": 1, "provider": self.provider, "model": self.model, "scope": self.scope,
                **({"requested_provider": self.requested_provider} if self.requested_provider is not None else {})}

    def assert_selection(self, provider, model, *, engine, research):
        from wairu.router import is_auto_model

        if engine != "darwin" or research:
            raise FlyRouteError("Resume this route with Darwin Fly.")
        if provider is not None and provider.lower() not in (self.provider, self.requested_provider):
            raise FlyRouteError("Resume this Darwin Fly checkpoint with its original provider.")
        if model is not None and not is_auto_model(model) and model != self.model:
            raise FlyRouteError("Resume this Darwin Fly checkpoint with its original model.")

    def preflight(self, config_path: Path | None):
        from llmcore.api import LLMCore

        from wairu.repl.startup_route import SavedProviderConfigurationChanged

        try:
            effective = LLMCore.load_config(str(config_path) if config_path else None)
        except Exception:
            raise FlyRouteError("Could not read the profile for the saved Darwin Fly route.") from None
        try:
            self.verify_config(effective)
        except SavedProviderConfigurationChanged as exc:
            raise FlyRouteError(str(exc)) from None

    def verify_config(self, config):
        from wairu.repl.model_catalog import configured_provider_scope
        from wairu.repl.startup_route import SavedProviderConfigurationChanged

        if configured_provider_scope(config, self.provider) != self.scope:
            raise SavedProviderConfigurationChanged(SavedProviderConfigurationChanged.restore_detail)


class FlyCheckpointTooLarge(ValueError):
    """A checkpoint exceeded the local reader's size limit."""


def _open_nonblocking(path, flags):
    return os.open(path, flags | os.O_NONBLOCK)


def read_fly_checkpoint(path: Path) -> dict:
    if os.name == "nt":
        from wairu.plugins.windows_paths import GENERIC_READ, SHARE_DELETE, SHARE_READ, handle_stream, open_path_handle

        handle = open_path_handle(path, GENERIC_READ, share=SHARE_READ | SHARE_DELETE)
        source = handle_stream(handle)
    else:
        source = open(path, "rb", opener=_open_nonblocking)
    with source as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(errno.EINVAL, "Fly checkpoint must be a regular file", path)
        content = stream.read(MAX_FLY_CHECKPOINT_BYTES + 1)
    if len(content) > MAX_FLY_CHECKPOINT_BYTES:
        raise FlyCheckpointTooLarge("Fly checkpoint exceeds the reader's size limit.")
    checkpoint = json.loads(content)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("extra", {}), dict):
        raise ValueError("Invalid Fly checkpoint.")
    session_id = checkpoint.get("session_id", "")
    iteration = checkpoint.get("iteration", 0)
    if not isinstance(session_id, str) or "/" in session_id or "\\" in session_id:
        raise ValueError("Invalid Fly checkpoint session.")
    if type(iteration) is not int or not 0 <= iteration < 2**63:
        raise ValueError("Invalid Fly checkpoint iteration.")
    return checkpoint


def fly_checkpoint_workspace(extra: dict) -> str | None:
    if "checkpoint_workspace" in extra:
        scope = extra["checkpoint_workspace"]
        if not isinstance(scope, str) or not Path(scope).is_absolute():
            raise ValueError("Invalid Fly workspace binding.")
        return scope
    # Older Darwin checkpoints bind individual receipts to the workspace.
    for key in (FLY_ATTEMPTS, "darwin_effect"):
        if isinstance(record := extra.get(key), dict) and isinstance(scope := record.get("workspace"), str):
            return scope
    for key in ("darwin_effect_history", "darwin_recovered_effects"):
        if isinstance(records := extra.get(key), list) and records:
            first = records[0]
            if isinstance(first, dict) and isinstance(scope := first.get("workspace"), str):
                return scope
    return None


def _legacy_workspace(path: Path) -> str | None:
    try:
        return fly_checkpoint_workspace(read_fly_checkpoint(path).get("extra", {}))
    except (OSError, ValueError, RecursionError):
        return None


def select_fly_checkpoint(
    primary: Path, legacy: Path | None, workspace: str, *, leases: ExitStack | None = None,
) -> Path:
    """Use the former default only when it still belongs to this workspace."""
    if leases is not None:
        leases.enter_context(fly_checkpoint_lease(primary).claim())
    if legacy is None or primary.exists() or _legacy_workspace(legacy) != workspace:
        return primary
    if leases is None:
        return legacy

    # The workspace lease covers both paths. An older executable may also
    # hold the legacy file's lease, so recheck its binding after claiming it.
    with ExitStack() as old_lease:
        old_lease.enter_context(fly_checkpoint_lease(legacy).claim())
        if _legacy_workspace(legacy) == workspace:
            leases.enter_context(old_lease.pop_all())
            return legacy
    return primary
