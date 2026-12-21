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


NEXT_VIEWS = ("minuano", "farol", "revoada", "cais")
NEXT_THEMES = (*NEXT_VIEWS, *THEME_NAMES)
NEXT_OPTIONS = (*NEXT_VIEWS, *THEME_OPTIONS, "motion on", "motion off")
NEXT_HELP = "Choose a NEXT view. /theme [list|status|NAME [--save]|motion on|off [--save]]"


def avui_launch_command(config_path, *, next_profile=False):
    profile = f" --config {quote(str(config_path))}" if config_path is not None else ""
    launcher = "wairu-next" if next_profile else "wairu"
    return f"{launcher}{profile} run --tui-backend avui"


def parse_theme_command(arguments, *, next_profile=False):
    words = arguments.split()
    if not words:
        return "pick", False
    if words[0] in {"list", "status"} and len(words) == 1:
        return words[0], False
    if next_profile and words[:1] == ["motion"] and len(words) >= 2:
        if words[1] in {"on", "off"} and words[2:] in ([], ["--save"]):
            return "motion " + words[1], len(words) == 3
    if len(words) == 1 or (len(words) == 2 and words[1] == "--save"):
        name = "terminal" if words[0] == "auto" else words[0]
        if name in (NEXT_THEMES if next_profile else THEME_NAMES):
            return name, len(words) == 2
    raise ValueError(NEXT_HELP if next_profile else THEME_HELP)


def _interactive(config_path):
    logical = Path(config_path) if config_path is not None else get_user_config_path()
    try:
        settings = read_toml(logical).get("wairu", {}).get("interactive", {})
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def profile_theme(config_path, *, next_profile=False):
    settings = _interactive(config_path)
    classic = settings.get("theme")
    if next_profile:
        name = settings.get("next_theme")
        if name in NEXT_THEMES:
            return name
        if classic not in THEME_NAMES:
            return NEXT_VIEWS[0]
    return classic if classic in THEME_NAMES else "terminal"


def profile_motion(config_path):
    return _interactive(config_path).get("next_motion", True) is True


def save_theme(config_path, name, *, next_profile=False):
    if next_profile and name in ("motion on", "motion off"):
        return _save_setting(config_path, "next_motion", name == "motion on")
    if name not in (NEXT_THEMES if next_profile else THEME_NAMES):
        raise ValueError("Choose a built-in AVUI theme")
    return _save_setting(config_path, "next_theme" if next_profile else "theme", name)


def _save_setting(config_path, setting, value):
    import tomlkit
    from tomlkit.items import InlineTable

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
            if parent.get(setting) == value:
                return original
            parent[setting] = value
            return tomlkit.dumps(document).encode()
        except (UnicodeError, tomlkit.exceptions.TOMLKitError) as exc:
            raise ValueError("Could not read the TOML profile to save the theme") from exc

    return update_profile(logical, edit)
