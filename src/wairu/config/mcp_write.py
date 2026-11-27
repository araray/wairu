"""Change a named MCP declaration in the active trusted profile."""

from dataclasses import replace
from pathlib import Path

from wairu.config.profile_write import update_profile
from wairu.plugins.mcp_bridge import load_mcp_server_configs


def set_mcp_profile_enabled(config_path, name, enabled, *, expected=None) -> Path:
    import tomlkit
    from tomlkit.exceptions import TOMLKitError

    from wairu.config import get_user_config_path

    logical = Path(config_path) if config_path is not None else get_user_config_path()

    def change(_logical, original):
        try:
            document = tomlkit.parse(original.decode("utf-8"))
            servers = document.get("wairu", {}).get("mcp", {}).get("servers", {})
            server = servers.get(name)
        except (AttributeError, ValueError, TOMLKitError):
            raise ValueError("Could not read MCP settings in the active config profile.") from None
        if server is None:
            raise ValueError("Choose an MCP server declared in the active config profile.")
        configs = load_mcp_server_configs({"servers": {name: servers.unwrap()[name]}}, strict=True)
        current = configs[0]
        if expected is not None and current != replace(expected, enabled=current.enabled):
            raise ValueError("The MCP server settings changed on disk. Use /config reload first.")
        if current.enabled is enabled:
            return original
        server["enabled"] = enabled
        return document.as_string().encode("utf-8")

    return update_profile(logical, change)
