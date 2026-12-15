"""Print page coordinates for the latest recorded turn or a named turn."""

import argparse
import asyncio
from pathlib import Path

from wairu.host.client import connect_host


async def inspect(workspace: Path, turn_id: str | None) -> None:
    async with connect_host(workspace, read_only=True, command=("wairu-next", "host")) as host:
        if turn_id is None:
            streams = (await host.call("session.list", limit=1))["streams"]
            if not streams:
                print("No recorded turns found in this workspace.")
                return
            turn_id = streams[0]["id"]
        async for page in host.transcript_pages(turn_id, limit=10):
            print(
                f"{turn_id}  records={len(page['records'])}  "
                f"next={page['next_after']}  through={page['through_seq']}  "
                f"state={page['turn_state']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("turn_id", nargs="?")
    args = parser.parse_args()
    asyncio.run(inspect(args.workspace, args.turn_id))
