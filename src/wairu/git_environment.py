"""Discover Git state from the selected checkout instead of inherited overrides."""

import asyncio
import os
from pathlib import Path

_REPO_ENV = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_QUARANTINE_PATH",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


def repository_environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _REPO_ENV}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    return env


class GitOutputLimit(ValueError):
    """A command exceeded the complete output budget."""


async def read_git_output(cwd: Path, *args: str, limit: int) -> bytes:
    """Read a complete bounded Git response from the selected repository."""
    try:
        process = await asyncio.create_subprocess_exec(
            "git", "--no-pager", "--no-replace-objects", "--literal-pathspecs", "-C", str(cwd), *args,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            env={**repository_environment(), "LC_ALL": "C", "GIT_ALLOW_PROTOCOL": ""},
        )
    except OSError as exc:
        raise ValueError("Git could not start in the selected workspace") from exc
    assert process.stdout is not None
    try:
        async with asyncio.timeout(30):
            try:
                await process.stdout.readexactly(limit + 1)
            except asyncio.IncompleteReadError as end:
                if await process.wait() == 0:
                    return end.partial
                raise ValueError(f"Git {args[0]} failed in the selected workspace") from end
            raise GitOutputLimit(f"Git {args[0]} response exceeds {limit} bytes")
    except TimeoutError as exc:
        raise ValueError(f"Git {args[0]} did not complete in the selected workspace") from exc
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()
