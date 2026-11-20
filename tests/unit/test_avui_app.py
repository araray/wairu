"""Exercise the optional Wairu bridge through a mounted AVUI composer and backend."""

import asyncio
import json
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


def run_terminal_case(command, env, actions, *, cwd=None):
    """Typing on first focus must reach the composer and quitting must restore the PTY."""
    import os
    import select
    import struct
    import subprocess
    import time

    fcntl = pytest.importorskip("fcntl")
    pty = pytest.importorskip("pty")
    termios = pytest.importorskip("termios")

    master, slave = pty.openpty()
    process = None
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 105, 0, 0))
        before = termios.tcgetattr(slave)
        process = subprocess.Popen(
            command,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        data = bytearray()

        def expect(marker):
            deadline = time.monotonic() + 20
            while marker not in data:
                assert process.poll() is None and time.monotonic() < deadline, marker
                if select.select([master], [], [], 0.1)[0]:
                    data.extend(os.read(master, 32768))

        for marker, reply in actions:
            expect(marker)
            data.clear()
            os.write(master, reply + b"\r")
        assert process.wait(timeout=5) == 0
        assert termios.tcgetattr(slave) == before
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
        os.close(slave)


def test_operator_can_type_and_approve_in_a_real_terminal():
    import os
    import sys
    from pathlib import Path

    run_terminal_case(
        [sys.executable, str(Path(__file__).resolve())],
        {**os.environ, "TERM": "xterm-256color"},
        [(b"Enter sends", b"review"), (b"/allow 1", b"/allow 1"), (b"Approved.", b"/quit")],
    )


def test_run_cli_avui_uses_real_session_to_approve_edit(tmp_path):
    import os
    import sys
    from pathlib import Path

    target = tmp_path / "hello.txt"
    target.write_text("old text\n")
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="model"\n'
        '[storage.vector]\ntype=""\n'
        '[storage.session]\ntype="json"\n'
        f"path={json.dumps(str(tmp_path / 'sessions'))}\n"
        '[embedding]\nenabled=false\n[wairu.protocol]\ntool_loop="coding"\n'
        '[wairu.plugins.files]\nallowed_dirs=["."]\n'
    )
    child_env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "TERM": "xterm-256color",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if os.environ.get("PYTHONPATH"):
        child_env["PYTHONPATH"] = os.pathsep.join(
            str(Path(p).resolve()) for p in os.environ["PYTHONPATH"].split(os.pathsep)
        )
    run_terminal_case(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(cfg),
            "run",
            "--tui-backend",
            "avui",
            "--engine",
            "lite",
            "--provider",
            "fixture",
            "--model",
            "model",
        ],
        child_env,
        [
            (b"Enter sends", b"Change hello.txt"),
            (b"/allow 1", b"/allow 1"),
            (b"File updated", b"/quit"),
        ],
        cwd=tmp_path,
    )
    assert target.read_bytes() == b"new text\n"


def run_cli_with_fixture_provider():
    from unittest.mock import AsyncMock

    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.main import main

    backend = AsyncMock(spec=BaseProvider)
    backend.get_name.return_value = "fixture"
    backend.default_model = "model"
    backend.get_max_context_length.return_value = 32000
    backend.get_supported_parameters.return_value = {}
    backend.count_tokens.return_value = 1
    backend.count_message_tokens.return_value = 20
    backend.assistant_replay_metadata.return_value = {}
    backend.extract_response_content.side_effect = lambda raw: raw["message"]["content"]

    async def respond(*, context, tools, **kwargs):
        if not any(m.role == "tool" for m in context):
            assert any(t.name == "patch_file" for t in tools)
            return {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "edit",
                            "type": "function",
                            "function": {
                                "name": "patch_file",
                                "arguments": json.dumps(
                                    {
                                        "path": "hello.txt",
                                        "old_string": "old text",
                                        "new_string": "new text",
                                    }
                                ),
                            },
                        }
                    ],
                }
            }
        return {"message": {"content": "File updated"}}

    backend.chat_completion.side_effect = respond

    def load_fixture(manager):
        manager._providers["fixture"] = backend
        manager._default_provider_name = "fixture"

    ProviderManager._load_configured_providers = load_fixture
    main()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        run_cli_with_fixture_provider()
    else:
        asyncio.run(WairuAvui(ReviewSession()).run())
