"""Measure one installed Wairu file page in a fresh Python process."""

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
import tracemalloc
from pathlib import Path

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.shell import ShellPlugin


async def measure(path: Path, continuation: bool) -> dict:
    plugin = FilesPlugin({"allowed_dirs": [str(path.parent)], "max_read_size": 256})
    await plugin.initialize()
    args = {"path": str(path), "offset": 1, "limit": 1}
    if continuation:
        first = await plugin.read_file_lines(str(path), limit=500)
        args = first["next_read"]

    tracemalloc.start()
    try:
        page = await plugin.read_file_lines(**args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    with path.open("rb") as raw:
        revision = "sha256:" + hashlib.file_digest(raw, "sha256").hexdigest()
        source_bytes = os.fstat(raw.fileno()).st_size
    assert page["revision"] == revision
    if continuation:
        assert args["expected_revision"] == revision
    return {
        "bytes": source_bytes,
        "page": "continuation" if continuation else "first",
        "total_lines": page["total_lines"],
        "numbered_characters": sum(map(len, page["lines"])),
        "peak_python_bytes": peak,
    }


async def measure_preview(path: Path) -> dict:
    plugin = ShellPlugin({"allowed_dirs": [str(path.parent)], "max_read_size": 256})
    await plugin.initialize()
    tracemalloc.start()
    try:
        preview = await plugin.read_file(str(path))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        source_bytes = os.fstat(stream.fileno()).st_size
        expected = stream.read(256) + "\n... (truncated at 256 chars)"
    assert preview == {"size": source_bytes, "content": expected}
    return {"bytes": preview["size"], "preview_characters": 256, "peak_python_bytes": peak}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=("long-line", "short-lines"))
    parser.add_argument("mib", type=int, help="positive input size in MiB")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="measure the plain read_file preview")
    mode.add_argument("--continuation", action="store_true", help="measure the second page")
    args = parser.parse_args()
    if args.mib < 1:
        parser.error("input size must be positive")
    block = b"a" * 65536 if args.shape == "long-line" else (b"a" * 63 + b"\n") * 1024
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / args.shape
        with path.open("wb") as stream:
            for _ in range(16 * args.mib):
                stream.write(block)
        if args.preview:
            measurement = asyncio.run(measure_preview(path))
        else:
            measurement = asyncio.run(measure(path, args.continuation))
            assert measurement["total_lines"] == (1 if args.shape == "long-line" else args.mib * 16384)
        print(json.dumps(measurement))


if __name__ == "__main__":
    main()
