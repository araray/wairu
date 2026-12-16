"""Local read corrections and compiler read suggestions for Darwin."""

from functools import partial

from wairu.plugins.workspace import repeated_workspace_path, resolve_workspace_path

_FILE_KINDS = {"read_file_lines": "file", "read_file_ranges": "file", "grep": None, "glob": "dir"}


def workspace_read_resolver(tool):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.plugins.builtin.shell import ShellPlugin

    if tool.execution_target == "remote" or tool.requires_approval or not tool.idempotent:
        return None
    handler = tool.handler
    owner = getattr(handler, "__self__", None)
    method = getattr(handler, "__func__", None)
    if tool.name == "read_file" and type(owner) is ShellPlugin and method is ShellPlugin.read_file:
        return partial(resolve_workspace_path, allowed_dirs=owner.allowed_dirs)
    if (tool.name in _FILE_KINDS and type(owner) is FilesPlugin
            and method is getattr(FilesPlugin, tool.name) and getattr(owner, "worker_checkout", None) is None):
        return owner._resolve
    return None


def correct_workspace_reads(name: str, arguments: dict, resolve) -> tuple[dict, list[dict]]:
    """Correct a missing repeated workspace prefix while preserving other fields."""
    if resolve is None or name == "glob" or (name == "grep" and arguments.get("cursor")):
        return arguments, []

    resolutions = []

    def correct(entry, index=None):
        path = entry.get("path")
        if not isinstance(path, str):
            return entry
        suggested = repeated_workspace_path(path, resolve, kind=_FILE_KINDS.get(name, "file"))
        if suggested is None:
            return entry
        resolutions.append({"requested_path": path, "path": suggested,
                            **({"range": index} if index is not None else {})})
        return {**entry, "path": suggested}

    if name == "read_file_ranges":
        if not isinstance(ranges := arguments.get("ranges"), list):
            return arguments, []
        updated = {**arguments, "ranges": [correct(entry, index) if isinstance(entry, dict) else entry
                                           for index, entry in enumerate(ranges, 1)]}
    else:
        updated = correct(arguments)
    return updated, resolutions


def compiler_read_suggestions(locations: list[dict], radius: int) -> list[dict]:
    """Refer to a focused numbered read before opening the rest of a file."""
    reads = []
    for location in locations:
        offset = max(1, location["line"] - radius)
        reads.append({**location, "read_file_lines": {
            "path": location["path"], "offset": offset, "limit": location["line"] + radius - offset + 1,
        }})
    return reads
