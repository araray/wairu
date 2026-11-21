"""Compare stable-file responses with a trusted, earlier Wairu file plugin."""

import argparse
import asyncio
import importlib.util
import json
import random
import tempfile
from pathlib import Path

from wairu.plugins import line_reader
from wairu.plugins.builtin.files import FilesPlugin


def load_baseline(path: Path):
    spec = importlib.util.spec_from_file_location("baseline_wairu_files", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load the baseline file plugin from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FilesPlugin


async def compare(baseline: Path, directory: Path) -> None:
    rng = random.Random(43934)
    alphabet = [
        s.encode()
        for s in [
            "a", "漢", "😀", "|", "é", "o\u0301", "\r\n", "\n", "\r", "\v", "\f",
            "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029",
        ]
    ] + [b"\xff", b"\xed\xa0\x80", b"\xc2", b"\xe2\x80", b""]
    fixtures = [b"", b"\n", b"\r\n", b"abc\x00", b"x" * 311]
    fixtures.extend(b"".join(rng.choices(alphabet, k=rng.randrange(200))) for _ in range(495))

    config = {"allowed_dirs": [str(directory)]}
    previous, current = load_baseline(baseline)(config), FilesPlugin(config)
    await previous.initialize()
    await current.initialize()
    path = directory / "sample.bin"
    for case, raw in enumerate(fixtures):
        path.write_bytes(raw)
        count = len(raw.decode(errors="replace").splitlines())
        for trial in range(40):
            line_reader._BLOCK_BYTES = rng.choice([1, 2, 3, 4, 7, 11, 31, 129, 8192, 65536])
            budget = rng.choice([-1, 0, 1, 2, 3, 5, 8, 13, 22, 111, 10000])
            previous.max_read_size = current.max_read_size = budget
            args = {
                "path": str(path),
                "offset": rng.choice([-1, 0, 1, 2, 10, count, count + 1, rng.randint(1, max(count, 1))]),
                "limit": rng.choice([-1, 0, 1, 3, 10, 100]),
                "column_offset": rng.choice([-1, 0, 0, 0, 1, 3, 10, 311]),
                "expected_revision": rng.choice(["", "", "", "", "wrong"]),
            }
            before = await previous.read_file_lines(**args)
            after = await current.read_file_lines(**args)
            if json.dumps(before) != json.dumps(after):
                raise AssertionError(
                    f"Fixture {case}, trial {trial}, block {line_reader._BLOCK_BYTES}, "
                    f"budget {budget}, arguments {args!r}\nPrevious {before!r}\nCurrent {after!r}"
                )
    print(f"{len(fixtures) * 40:,} stable-file JSON responses matched.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="previous builtin/files.py from a trusted release")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(compare(args.baseline, Path(directory)))


if __name__ == "__main__":
    main()
