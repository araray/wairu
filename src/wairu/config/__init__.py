# src/wairu/config/__init__.py
"""
Wairu Configuration Module

Handles loading and managing configuration for the Wairu CLI.
Configuration is loaded via llmcore's confy integration.
"""

import importlib.resources
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

__all__ = ["get_default_config_path", "get_user_config_path", "load_default_config"]


def get_default_config_path() -> Path:
    """
    Get the path to the default configuration file shipped with wairu.

    Returns:
        Path to default_config.toml within the package.
    """
    if hasattr(importlib.resources, "files"):
        # Python 3.9+
        config_files = importlib.resources.files("wairu.config")
        return Path(str(config_files / "default_config.toml"))
    else:
        # Fallback for older Python
        with importlib.resources.path("wairu.config", "default_config.toml") as p:
            return p


def get_user_config_path() -> Path:
    """
    Get the path to the user's configuration file.

    Returns:
        Path to ~/.config/wairu/config.toml
    """
    return Path.home() / ".config" / "wairu" / "config.toml"


def get_user_data_dir() -> Path:
    """Locate Wairu's data under an absolute XDG data home or the default."""
    data_home = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not data_home.is_absolute():
        data_home = Path.home() / ".local" / "share"
    return data_home / "wairu"


def read_fly_config(config_path: Path | None) -> dict:
    """Read Fly's selected profile without initializing its runtime."""
    from wairu.config.resolver import read_toml

    path = config_path if config_path is not None and config_path.exists() else get_user_config_path()
    try:
        return read_toml(path)
    except (OSError, ValueError):
        return {}


def fly_checkpoint_paths(config_path: Path | None, workspace: Path) -> tuple[Path, Path | None]:
    """Return the workspace checkpoint and any former default to inspect."""
    config = read_fly_config(config_path)
    autonomous = config.get("autonomous")
    state = autonomous.get("state") if isinstance(autonomous, dict) else None
    path = state.get("path") if isinstance(state, dict) else None
    if path is not None:
        return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve(), None
    state_dir = (get_user_data_dir() / "state").resolve()
    key = sha256(os.fsencode(workspace.resolve())).hexdigest()
    return state_dir / "fly" / f"{key}.json", state_dir / "fly_state.json"


def llmcore_config_path(explicit: str | Path | None) -> str | None:
    """Select the Wairu layer above llmcore's own user configuration."""
    if explicit is not None:
        return str(explicit)
    user = get_user_config_path()
    return str(user) if user.is_file() else None


def load_default_config() -> dict[str, Any]:
    """
    Load the default configuration as a dictionary.

    Returns:
        Default configuration dictionary.
    """
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    config_path = get_default_config_path()

    if config_path.exists():
        with open(config_path, "rb") as f:
            return tomllib.load(f)

    return {}


def get_bundled_prompts_path():
    """Path to the bundled ``wairu-core`` grimoire pack (``src/wairu/prompts``).

    Resolves via ``importlib.resources`` so installed wheels and source
    checkouts both work. Used as the wairu layer of the composed control
    plane (llmcore-builtin < wairu-core < user).
    """
    from pathlib import Path

    if hasattr(importlib.resources, "files"):
        return Path(str(importlib.resources.files("wairu") / "prompts"))
    import wairu as _wairu  # pragma: no cover - py<3.9 fallback, unused

    return Path(_wairu.__file__).parent / "prompts"
