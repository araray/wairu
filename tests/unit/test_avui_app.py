"""Exercise the optional Wairu bridge through a mounted AVUI composer and backend."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("avui")

from avui.backend import HeadlessBackend, HeadlessConfig
from avui.core import Size

from wairu.tui.avui_app import WairuAvui


class ReviewSession:
    def get_transcript(self):
        return [{"role": "user", "content": "Earlier message"}]

    def attach_ui(self, ui):
        self.ui = ui

    async def _chat(self, prompt):
        self.ui.token("Checking.")
        self.ui.assistant_message("Checking.")
        decision = await self.ui.approve(SimpleNamespace(name="patch_file"), {"path": prompt})
        self.ui.assistant_message("Approved." if decision else "Denied.")


async def wait_for(check):
    async with asyncio.timeout(4):
        while not check():
            await asyncio.sleep(0.01)


async def test_composer_can_submit_review_and_decide_exact_pending_request():
    backend = HeadlessBackend(HeadlessConfig(Size(95, 24)))
    session = ReviewSession()
    host = WairuAvui(session, backend)
    run = asyncio.create_task(host.run())

    async def submit(text):
        await wait_for(lambda: not host.composer.submission_pending)
        host.composer.set_text(text)
        assert host.composer.submit()

    try:
        await wait_for(lambda: "Earlier message" in backend.plain_text())
        await submit("parser.py")
        await wait_for(lambda: "/allow 1" in backend.plain_text())
        await submit("/allow 99")
        await wait_for(lambda: not host.composer.submission_pending)
        assert not host.pending.done()
        await submit("/deny 1")
        await wait_for(lambda: "Denied." in backend.plain_text())
        await submit("second.py")
        await wait_for(lambda: "/allow 2" in backend.plain_text())
        await submit("/allow 2")
        await wait_for(lambda: "Approved." in backend.plain_text())
        await submit("/quit")
    finally:
        host.app.stop(reason="test complete")
        await run
    assert session.ui is None
    assert list(b.content for b in host.model.blocks).count("Checking.") == 2


def test_operator_can_type_and_approve_in_a_real_terminal():
    """Typing on first focus must reach the composer and quitting must restore the PTY."""
    import os
    import select
    import struct
    import subprocess
    import sys
    import time

    fcntl = pytest.importorskip("fcntl")
    pty = pytest.importorskip("pty")
    termios = pytest.importorskip("termios")
    from pathlib import Path

    master, slave = pty.openpty()
    process = None
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 105, 0, 0))
        before = termios.tcgetattr(slave)
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**os.environ, "TERM": "xterm-256color"},
            start_new_session=True,
        )
        data = bytearray()

        def expect(marker):
            deadline = time.monotonic() + 8
            while marker not in data:
                assert process.poll() is None and time.monotonic() < deadline, marker
                if select.select([master], [], [], 0.1)[0]:
                    data.extend(os.read(master, 32768))

        expect(b"Enter sends")
        os.write(master, b"review\r")
        expect(b"/allow 1")
        os.write(master, b"/allow 1\r")
        expect(b"Approved.")
        os.write(master, b"/quit\r")
        assert process.wait(timeout=5) == 0
        assert termios.tcgetattr(slave) == before
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
        os.close(slave)


if __name__ == "__main__":
    asyncio.run(WairuAvui(ReviewSession()).run())
