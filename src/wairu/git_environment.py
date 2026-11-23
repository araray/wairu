"""Discover Git state from the selected checkout instead of inherited overrides."""

import asyncio
import hashlib
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic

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


def git_blob_hasher(oid: str, size: int):
    digest = hashlib.sha256() if len(oid) == 64 else hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode("ascii"))
    return digest


@contextmanager
def git_blob_blocks(cwd: Path, oid: str, size: int, *, stop: Event | None = None, timeout: float = 10):
    """Own one bounded Git process and verify its complete object on exhaustion."""
    if len(oid) not in (40, 64) or any(c not in "0123456789abcdef" for c in oid) or size < 0:
        raise ValueError("Expected a complete Git blob identity and byte count")
    deadline = monotonic() + timeout
    finished = Event()
    if stop is not None and stop.is_set():
        raise InterruptedError("Git blob read cancelled")
    try:
        process = subprocess.Popen(
            ["git", "--no-pager", "--no-replace-objects", "-C", str(cwd), "cat-file", "blob", oid],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**repository_environment(), "LC_ALL": "C", "GIT_ALLOW_PROTOCOL": ""},
        )
    except OSError as exc:
        raise ValueError("Could not start Git in the selected workspace") from exc

    def kill():
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def watch():
        while not finished.wait(max(0, min(0.05, deadline - monotonic()))):
            if (stop is not None and stop.is_set()) or monotonic() >= deadline:
                kill()
                return

    def blocks():
        assert process.stdout is not None
        digest = git_blob_hasher(oid, size)
        count = 0
        while block := process.stdout.read(min(65536, size - count + 1)):
            count += len(block)
            if count > size:
                raise ValueError("Git returned more bytes than the selected object length")
            digest.update(block)
            yield block
        status = process.wait()
        if stop is not None and stop.is_set():
            raise InterruptedError("Git blob read cancelled")
        if monotonic() >= deadline:
            raise ValueError("Git blob read did not complete within its time limit")
        if status or count != size or digest.hexdigest() != oid:
            raise ValueError("Git returned bytes that differ from the selected blob identity")

    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield blocks()
    finally:
        finished.set()
        kill()
        with process:
            pass
        watcher.join()


async def _feed_git(process: asyncio.subprocess.Process, data: bytes) -> None:
    assert process.stdin is not None
    try:
        process.stdin.write(data)
        await process.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        process.stdin.close()


async def read_git_output(cwd: Path, *args: str, limit: int, input_bytes: bytes | None = None) -> bytes:
    """Read a complete bounded Git response from the selected repository."""
    try:
        process = await asyncio.create_subprocess_exec(
            "git", "--no-pager", "--no-replace-objects", "--literal-pathspecs", "-C", str(cwd), *args,
            stdin=asyncio.subprocess.DEVNULL if input_bytes is None else asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            env={**repository_environment(), "LC_ALL": "C", "GIT_ALLOW_PROTOCOL": ""},
        )
    except OSError as exc:
        raise ValueError("Git could not start in the selected workspace") from exc
    assert process.stdout is not None
    feed = asyncio.create_task(_feed_git(process, input_bytes)) if input_bytes is not None else None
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
        if feed is not None:
            feed.cancel()
            await asyncio.gather(feed, return_exceptions=True)
        await process.communicate()
