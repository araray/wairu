"""Theme command syntax and saved interactive profile preference."""

from collections.abc import MutableMapping
from pathlib import Path
from shlex import quote

from wairu.config import get_user_config_path
from wairu.config.profile_write import update_profile
from wairu.config.resolver import read_toml

THEME_NAMES = ("terminal", "dark", "light", "high-contrast")
THEME_OPTIONS = (*THEME_NAMES, "auto", "list", "status", "--save")
THEME_HELP = "Choose the AVUI palette. /theme [list|status|NAME [--save]]"


def avui_launch_command(config_path):
    profile = f" --config {quote(str(config_path))}" if config_path is not None else ""
    return f"wairu{profile} run --tui-backend avui"


def parse_theme_command(arguments):
    words = arguments.split()
    if not words:
        return "pick", False
    if words[0] in {"list", "status"} and len(words) == 1:
        return words[0], False
    if len(words) == 1 or (len(words) == 2 and words[1] == "--save"):
        name = "terminal" if words[0] == "auto" else words[0]
        if name in THEME_NAMES:
            return name, len(words) == 2
    raise ValueError(THEME_HELP)


def profile_theme(config_path):
    logical = Path(config_path) if config_path is not None else get_user_config_path()
    try:
        name = read_toml(logical).get("wairu", {}).get("interactive", {}).get("theme", "terminal")
    except (OSError, ValueError, AttributeError):
        return "terminal"
    return name if name in THEME_NAMES else "terminal"


def save_theme(config_path, name):
    import tomlkit
    from tomlkit.items import InlineTable

    if name not in THEME_NAMES:
        raise ValueError("Choose a built-in AVUI theme")
    logical = Path(config_path) if config_path is not None else get_user_config_path()
    if logical.suffix.lower() != ".toml":
        raise ValueError("Choose a .toml config profile to save the theme")

    def edit(_path, original):
        try:
            document = tomlkit.parse(original.decode())
            parent = document
            for key in ("wairu", "interactive"):
                if key not in parent:
                    parent[key] = tomlkit.inline_table() if isinstance(parent, InlineTable) else tomlkit.table(is_super_table=True)
                parent = parent[key]
                if not isinstance(parent, MutableMapping):
                    raise ValueError("The interactive profile must be a TOML table")
            if parent.get("theme") == name:
                return original
            parent["theme"] = name
            return tomlkit.dumps(document).encode()
        except (UnicodeError, tomlkit.exceptions.TOMLKitError) as exc:
            raise ValueError("Could not read the TOML profile to save the theme") from exc

    return update_profile(logical, edit)
