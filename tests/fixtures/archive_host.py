"""Run the real companion CLI with an archive hook that writes to stdout."""

import json
import os
import sys
from pathlib import Path


def add_archive_noise():
    from wairu.sessions import coding_archive

    complete_archive = coding_archive.complete_archive

    async def noisy_archive(*args):
        print("Archive fixture Python output", flush=True)
        os.write(1, b"Archive fixture native output\n")
        return await complete_archive(*args)

    coding_archive.complete_archive = noisy_archive


def run():
    from wairu.cli.main import main

    add_archive_noise()
    if os.environ.get("WAIRU_TEST_DROP_ARCHIVE_REPLY") == "1":
        from wairu.host.protocol import HostConnection

        reply = HostConnection.reply

        def drop_archive_reply(connection, frame):
            if json.loads(frame).get("method") != "turn.archive":
                return reply(connection, frame)
            with Path("archive-dispatches").open("a") as attempts:
                attempts.write("archive\n")
            response = json.loads(reply(connection, frame))
            assert response["result"]["archive"]["state"] == "archived"
            Path("archive-reply-dropped").touch()
            raise ConnectionError("fixture lost the committed archive reply")

        HostConnection.reply = drop_archive_reply
    sys.argv[1:1] = ["--config", "fixture.toml", "host"]
    main()
